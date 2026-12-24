"""
OpenAI-compatible LLM client with profile-driven per-agent routing (ISSUE-032 / EPIC-14).

Every agent in Pipeline 2 talks to a model through :class:`LLMRouter`, never through a
hard-coded URL or model name. Both supported backends implement the same
``POST {base_url}/chat/completions`` contract, so the transport is identical:

* ``--profile laptop``    -> Google Gemini API (``GEMINI_API_KEY`` required)
* ``--profile gemini``    -> Google Gemini API (alias for ``laptop``)
* ``--profile benchmark`` -> vLLM              (``http://localhost:8000/v1``)

Two invariants are enforced here, not left to reviewers:

1. **No tool-calling.** Requests never carry ``tools`` / ``tool_choice``; a response that
   contains ``tool_calls`` raises :class:`ToolCallEmittedError`. Loop termination stays in
   Python (ADK ``LoopAgent`` + our own state), never in the model.
2. **Structured JSON only where declared.** ``component_naming`` sends a JSON schema and
   the backend constrains decoding (vLLM ``guided_json`` / OpenAI ``response_format``).

Usage
-----
>>> from configs.profiles import get_profile
>>> router = LLMRouter(get_profile("laptop"))
>>> reply = await router.complete("codegen_leaf", [{"role": "user", "content": "..."}])

CLI smoke test (works once the server is running):

    python -m src.codegen.llm_client --profile laptop --show-routing
    python -m src.codegen.llm_client --profile laptop --check
"""

import asyncio
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence, Tuple

from configs.profiles import (AGENT_ROLES, DEFAULT_API_KEY, ModelRoute, ServingProfile,
                              available_profiles, get_profile, structured_field, timeout_seconds)

# transport(url, body_bytes, headers, timeout_s) -> (status_code, body_bytes)
Transport = Callable[[str, bytes, Mapping[str, str], float], Tuple[int, bytes]]


class LLMError(RuntimeError):
    """Base class for every failure raised by this module."""


class LLMUnreachable(LLMError):
    """The server is not listening (or the connection dropped)."""


class LLMTimeout(LLMError):
    """The server accepted the connection but did not answer in time."""


class LLMResponseError(LLMError):
    """The server answered, but not with a usable chat completion."""


class ToolCallEmittedError(LLMError):
    """A code-generating agent returned a `tool_calls` payload (forbidden by ISSUE-032)."""


@dataclass(frozen=True)
class LLMResponse:
    role: str
    model: str
    text: str
    latency_ms: float
    finish_reason: Optional[str] = None
    usage: Mapping[str, int] = field(default_factory=dict)

    @property
    def stripped(self) -> str:
        return self.text.strip()


def _urllib_transport(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> Tuple[int, bytes]:
    """Default transport: stdlib only, so the codegen package needs no HTTP dependency."""
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:  # a real HTTP status (4xx/5xx) — retryable above 500
        return e.code, e.read()
    except urllib.error.URLError as e:
        raise LLMUnreachable(
            f"cannot reach {url} ({e.reason}). Verify network/server availability for this profile:\n"
            f"  laptop/gemini : set GEMINI_API_KEY for https://generativelanguage.googleapis.com/v1beta/openai\n"
            f"  benchmark     : vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ --port 8000"
        ) from None
    except TimeoutError:
        raise LLMTimeout(
            f"no response after {timeout}s from {url}. The server may still be loading the model "
            f"or overloaded; retry, or raise MIRROR_UI_LLM_TIMEOUT_S (this is not a down server)."
        ) from None


def _reject_tool_payload(payload: Mapping) -> None:
    """Belt and braces: `ModelRoute.tool_calls` is False by construction, but an explicit check
    (not an `assert`, which `python -O` strips) is what actually keeps tool-calling out."""
    if "tools" in payload or "tool_choice" in payload:
        raise LLMError("refusing to send a tool-calling payload: code agents emit plain text")


_CONTEXT_LIMIT_PATTERNS = (
    re.compile(r"maximum context length is (\d+) tokens.*?\((\d+) in the messages", re.I | re.S),
    re.compile(r"maximum context length is (\d+) tokens.*?(\d+) input tokens", re.I | re.S),
    re.compile(r"maximum context length is (\d+) tokens.*?messages resulted in (\d+) tokens", re.I | re.S),
    re.compile(r"context length (?:is|of) (\d+).*?(\d+) (?:prompt|input) tokens", re.I | re.S),
)
_OLLAMA_CONTEXT_PATTERN = re.compile(r"(\d+)\s+(?:prompt\s+)?tokens\s*>\s*(\d+)\s+context", re.I)


def _parse_context_limit_error(body_text: str) -> Optional[Tuple[int, int]]:
    """Extract (max_context, prompt_tokens) from a vLLM/OpenAI/Ollama 400 context-limit error."""
    for pattern in _CONTEXT_LIMIT_PATTERNS:
        m = pattern.search(body_text)
        if m:
            return int(m.group(1)), int(m.group(2))
    m = _OLLAMA_CONTEXT_PATTERN.search(body_text)
    if m:
        return int(m.group(2)), int(m.group(1))
    return None


_CODEGEN_ROLES = frozenset({"codegen_shell", "codegen_leaf", "repair", "targeted_correction"})
_MIN_CODEGEN_MAX_TOKENS = 768


def _trim_last_user_message(messages: list, drop_chars: int) -> bool:
    """Trim the last user message by roughly `drop_chars` while keeping it non-empty."""
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            content = str(messages[idx].get("content") or "")
            if len(content) <= 256:
                return False
            new_len = max(256, len(content) - max(256, drop_chars))
            if new_len >= len(content):
                return False
            messages[idx] = {**messages[idx], "content": content[:new_len].rstrip() + "\n// ... prompt trimmed"}
            return True
    return False


class LLMRouter:
    """Routes `role -> ModelRoute` and runs chat completions against it."""

    def __init__(self, profile: ServingProfile, *, transport: Optional[Transport] = None,
                 timeout: Optional[float] = None, retries: int = 2, backoff_s: float = 0.5):
        self.profile = profile
        self._transport = transport or _urllib_transport
        self.timeout = timeout if timeout is not None else timeout_seconds()
        self.retries = retries
        self.backoff_s = backoff_s

    # -- routing ---------------------------------------------------------------
    def route(self, role: str) -> ModelRoute:
        return self.profile.route(role)

    def describe(self) -> str:
        return self.profile.describe()

    def __repr__(self) -> str:
        return f"LLMRouter(profile={self.profile.name!r}, base_url={self.profile.base_url!r})"

    # -- request building ------------------------------------------------------
    def build_payload(self, role: str, messages: Sequence[Mapping[str, str]], *,
                      json_schema: Optional[Mapping] = None, max_tokens: Optional[int] = None,
                      temperature: Optional[float] = None) -> dict:
        route = self.route(role)
        if json_schema is not None and not route.structured:
            raise LLMError(
                f"role {role!r} is not a structured role; refusing to send a JSON schema "
                f"(structured roles: {', '.join(r for r in AGENT_ROLES if self.route(r).structured)})"
            )

        payload = {
            "model": route.model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "temperature": route.temperature if temperature is None else temperature,
            "max_tokens": route.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        if json_schema is not None:
            # Exactly ONE structured-output field: some vLLM versions reject a request that sets
            # two, and newer ones deprecate `guided_json`. Which field is used comes from the
            # profile's provider, with MIRROR_UI_STRUCTURED_FIELD as an escape hatch.
            field = structured_field(self.profile.provider)
            if field == "guided_json":
                payload["guided_json"] = dict(json_schema)
            else:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "uir_component_naming", "schema": dict(json_schema),
                                    "strict": True},
                }

        _reject_tool_payload(payload)
        return payload

    # -- request execution -----------------------------------------------------
    async def complete(self, role: str, messages: Sequence[Mapping[str, str]], *,
                       json_schema: Optional[Mapping] = None, max_tokens: Optional[int] = None,
                       temperature: Optional[float] = None) -> LLMResponse:
        route = self.route(role)
        if self.profile.provider == "gemini" and (not route.api_key or route.api_key == DEFAULT_API_KEY):
            raise LLMError(
                f"profile {self.profile.name!r} requires a Google Gemini API key. "
                "Set GEMINI_API_KEY (or MIRROR_UI_LLM_API_KEY), or use --profile benchmark on an A100 40 GB / 80 GB GPU."
            )
        payload = self.build_payload(role, messages, json_schema=json_schema,
                                     max_tokens=max_tokens, temperature=temperature)
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {route.api_key}"}
        url = f"{route.base_url.rstrip('/')}/chat/completions"

        last_error: Optional[LLMError] = None
        context_retried = False
        attempt = 0
        while True:
            started = time.perf_counter()
            try:
                status, raw = await asyncio.to_thread(self._transport, url, body, headers, self.timeout)
            except LLMTimeout:
                raise  # a slow/hung server will not get faster on retry; fail fast instead
            except LLMUnreachable as e:
                last_error = e
            else:
                if 200 <= status < 300:
                    return self._parse(role, route, raw, started)
                full_text = raw.decode("utf-8", "replace")
                if status == 400 and not context_retried:
                    parsed = _parse_context_limit_error(full_text)
                    if parsed is not None:
                        max_context, prompt_tokens = parsed
                        headroom = max_context - prompt_tokens - 64
                        if role in _CODEGEN_ROLES:
                            if headroom >= _MIN_CODEGEN_MAX_TOKENS:
                                payload["max_tokens"] = max(_MIN_CODEGEN_MAX_TOKENS, min(payload["max_tokens"], headroom))
                                body = json.dumps(payload).encode("utf-8")
                                context_retried = True
                                continue
                            # Do not shrink max_tokens below 768 for codegen/repair roles;
                            # trim the last user message instead to recover headroom.
                            needed_tokens = _MIN_CODEGEN_MAX_TOKENS - max(0, headroom)
                            if _trim_last_user_message(payload["messages"], needed_tokens * 4):
                                payload["max_tokens"] = max(_MIN_CODEGEN_MAX_TOKENS, min(payload["max_tokens"], max_context - 64))
                                body = json.dumps(payload).encode("utf-8")
                                context_retried = True
                                continue
                        elif max_context - prompt_tokens >= 256:
                            safe_max_tokens = max(256, headroom)
                            payload["max_tokens"] = safe_max_tokens
                            body = json.dumps(payload).encode("utf-8")
                            context_retried = True
                            continue
                last_error = LLMResponseError(f"HTTP {status} from {url}: {full_text[:400]}")
                if status < 500:  # 4xx: retrying the same request cannot help
                    raise last_error
            if attempt >= self.retries:
                break
            await asyncio.sleep(self.backoff_s * (2 ** attempt))
            attempt += 1
        raise last_error  # type: ignore[misc]

    def _parse(self, role: str, route: ModelRoute, raw: bytes, started: float) -> LLMResponse:
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise LLMResponseError(f"response from {route.base_url} is not JSON: {e}") from None

        choices = data.get("choices") or []
        if not choices:
            raise LLMResponseError(f"no choices in response: {str(data)[:300]}")
        message = choices[0].get("message") or {}
        if message.get("tool_calls"):
            raise ToolCallEmittedError(
                f"role {role!r} returned tool_calls; code agents must emit plain text only. "
                f"Check that the server was started without a tool/reasoning parser for this model."
            )
        content = message.get("content")
        if content is None:
            raise LLMResponseError(f"empty content for role {role!r}: {str(message)[:300]}")

        return LLMResponse(
            role=role,
            model=data.get("model", route.model),
            text=content,
            latency_ms=latency_ms,
            finish_reason=choices[0].get("finish_reason"),
            usage=data.get("usage") or {},
        )


def chat_for(router: "LLMRouter", role: str, **complete_kwargs) -> Callable:
    """Async chat callable for the codegen seam: `chat_for(router, "codegen_leaf")`.

    `LLMRouter.complete()` returns an :class:`LLMResponse`; the codegen layer expects plain text.
    Passing `router.complete` directly would hand an object to `clean_model_output()` and produce
    "garbage JSX" that the Babel gate then rejects on every file.
    """
    async def chat(messages: Sequence[Mapping[str, str]]) -> str:
        reply = await router.complete(role, messages, **complete_kwargs)
        return reply.text

    return chat


def chat_response_for(router: "LLMRouter", role: str, **complete_kwargs) -> Callable:
    """Async chat callable returning the full :class:`LLMResponse` (`text`, `finish_reason`, `usage`)."""
    async def chat(messages: Sequence[Mapping[str, str]]) -> LLMResponse:
        return await router.complete(role, messages, **complete_kwargs)

    return chat


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from src.common.env import load_repo_dotenv

    load_repo_dotenv()
    ap = argparse.ArgumentParser(description="Profile routing smoke test (ISSUE-032).")
    ap.add_argument("--profile", choices=available_profiles(), default=None,
                    help="laptop (default) or benchmark; falls back to MIRROR_UI_PROFILE")
    ap.add_argument("--role", choices=AGENT_ROLES, default=None, help="only test this role")
    ap.add_argument("--show-routing", action="store_true", help="print the resolved routing table and exit")
    ap.add_argument("--check", action="store_true", help="send a 1-token prompt to each role")
    args = ap.parse_args(argv)

    profile = get_profile(args.profile)
    router = LLMRouter(profile)
    print(router.describe())
    if args.show_routing or not args.check:
        return 0

    async def run(roles):
        failures = 0
        for role in roles:
            try:
                reply = await router.complete(role, [{"role": "user", "content": "Reply with OK."}],
                                              max_tokens=8)
                print(f"  ok   {role:<20} {reply.model}  {reply.latency_ms:7.0f} ms  {reply.stripped[:40]!r}")
            except LLMError as e:
                failures += 1
                print(f"  FAIL {role:<20} {type(e).__name__}: {e}")
        return 1 if failures else 0

    roles = [args.role] if args.role else list(AGENT_ROLES)
    return asyncio.run(run(roles))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
