"""
Tests for configs/profiles.py and src/codegen/llm_client.py (ISSUE-032).

Every network call is faked with an injected transport, so these tests run offline and
never need Ollama or vLLM to be installed. Async entry points are driven with
`asyncio.run` to avoid a pytest-asyncio dependency.
"""

import asyncio
import json

import pytest

import configs.profiles as profiles
from configs.profiles import (AGENT_ROLES, ModelRoute, get_profile, structured_field,
                              timeout_seconds)
from src.codegen.llm_client import (LLMError, LLMRouter, LLMResponseError, LLMTimeout,
                                    LLMUnreachable, ToolCallEmittedError, chat_for)


# --- helpers -----------------------------------------------------------------

def completion(content="<button>Sign Up</button>", model=profiles.GEMINI_MODEL, **extra):
    """A minimal OpenAI-shaped chat completion body."""
    body = {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    body.update(extra)
    return json.dumps(body).encode("utf-8")


class FakeServer:
    """Records every request and returns scripted responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, body, headers, timeout):
        self.calls.append({"url": url, "payload": json.loads(body), "headers": dict(headers)})
        status, raw = self.responses.pop(0)
        return status, raw

    @property
    def last_payload(self):
        return self.calls[-1]["payload"]


def router(profile="laptop", transport=None, env=None, **kwargs):
    if env is None and profile in ("laptop", "gemini"):
        env = {"GEMINI_API_KEY": "test-gemini-key"}
    return LLMRouter(get_profile(profile, env=env), transport=transport, backoff_s=0.0, **kwargs)


def run(coro):
    return asyncio.run(coro)


# --- profile routing ---------------------------------------------------------

def test_laptop_profile_routes_every_role_to_gemini_api():
    laptop = get_profile("laptop", env={"GEMINI_API_KEY": "test-key"})

    assert laptop.provider == "gemini"
    assert laptop.base_url == profiles.GEMINI_BASE_URL
    for role in AGENT_ROLES:
        route = laptop.route(role)
        assert route.model == profiles.GEMINI_MODEL
        assert route.base_url == profiles.GEMINI_BASE_URL
        assert route.api_key == "test-key"
        assert route.tool_calls is False


def test_gemini_profile_requires_api_key_at_call_time():
    r = LLMRouter(get_profile("laptop", env={}), transport=FakeServer())
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        run(r.complete("codegen_leaf", [{"role": "user", "content": "hi"}]))


def test_benchmark_profile_splits_heavy_and_light_roles():
    benchmark = get_profile("benchmark", env={})

    assert benchmark.provider == "vllm"
    assert benchmark.route("codegen_shell").model == profiles.BENCHMARK_MODEL_HEAVY
    assert benchmark.route("repair").model == profiles.BENCHMARK_MODEL_HEAVY
    # lightweight naming + leaf agents stay on the 3B model
    assert benchmark.route("component_naming").model == profiles.BENCHMARK_MODEL_LIGHT
    assert benchmark.route("codegen_leaf").model == profiles.BENCHMARK_MODEL_LIGHT


def test_gemini_profile_uses_openai_compat_endpoint_and_gemini_api_key():
    gemini = get_profile("gemini", env={"GEMINI_API_KEY": "test-gemini-key"})

    assert gemini.provider == "gemini"
    assert gemini.base_url == profiles.GEMINI_BASE_URL
    assert structured_field(gemini.provider, env={}) == "response_format"
    for role in AGENT_ROLES:
        route = gemini.route(role)
        assert route.model == profiles.GEMINI_MODEL
        assert route.base_url == profiles.GEMINI_BASE_URL
        assert route.api_key == "test-gemini-key"
        assert route.tool_calls is False


def test_gemini_profile_prefers_mirror_ui_api_key_over_gemini_api_key():
    gemini = get_profile(
        "gemini",
        env={
            "GEMINI_API_KEY": "fallback-key",
            "MIRROR_UI_LLM_API_KEY": "override-key",
        },
    )
    assert gemini.route("codegen_shell").api_key == "override-key"


def test_only_component_naming_is_a_structured_role():
    for name in profiles.available_profiles():
        profile = get_profile(name, env={})
        structured = [role for role in AGENT_ROLES if profile.route(role).structured]
        assert structured == ["component_naming"]


def test_every_profile_routes_every_role():
    for name in profiles.available_profiles():
        profile = get_profile(name, env={})
        assert set(profile.routes) == set(AGENT_ROLES)


@pytest.mark.parametrize("bad", ["gpu", "  ", "LAPTOP2"])
def test_unknown_profile_lists_the_valid_ones(bad):
    with pytest.raises(ValueError) as exc:
        get_profile(bad, env={})
    assert "laptop" in str(exc.value) and "benchmark" in str(exc.value)


def test_empty_name_falls_back_to_the_default_profile():
    assert get_profile("", env={}).name == profiles.DEFAULT_PROFILE


def test_profile_is_case_insensitive_and_env_selects_it():
    assert get_profile("Benchmark", env={}).name == "benchmark"
    assert get_profile(None, env={"MIRROR_UI_PROFILE": "benchmark"}).name == "benchmark"
    assert get_profile(None, env={}).name == profiles.DEFAULT_PROFILE


def test_explicit_name_beats_environment():
    assert get_profile("laptop", env={"MIRROR_UI_PROFILE": "benchmark"}).name == "laptop"


def test_env_overrides_base_url_api_key_and_per_role_model():
    env = {
        "MIRROR_UI_LLM_BASE_URL": "http://10.0.0.5:9000/v1/",
        "MIRROR_UI_LLM_API_KEY": "secret",
        "MIRROR_UI_MODEL_REPAIR": "my-repair-model:latest",
    }
    profile = get_profile("laptop", env=env)

    assert profile.base_url == "http://10.0.0.5:9000/v1"  # trailing slash dropped
    assert profile.route("repair").base_url == "http://10.0.0.5:9000/v1"
    assert profile.route("repair").api_key == "secret"
    assert profile.route("repair").model == "my-repair-model:latest"
    assert profile.route("codegen_shell").model == profiles.LAPTOP_MODEL  # untouched


def test_per_role_model_override_works_without_touching_url_or_key():
    """Regression: the early return ignored MIRROR_UI_MODEL_<ROLE> unless the URL/key also changed.

    This is the documented setup for a vLLM server that only hosts the 7B: without it the leaf and
    naming roles would request a model the server does not have and get a 404.
    """
    profile = get_profile("benchmark", env={"MIRROR_UI_MODEL_CODEGEN_LEAF": "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"})

    assert profile.route("codegen_leaf").model == "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
    assert profile.route("component_naming").model == profiles.BENCHMARK_MODEL_LIGHT  # untouched
    assert profile.base_url == profiles.VLLM_BASE_URL


def test_timeout_env_parsing():
    assert timeout_seconds(env={}) == profiles.DEFAULT_TIMEOUT_S
    assert timeout_seconds(env={"MIRROR_UI_LLM_TIMEOUT_S": "30"}) == 30.0
    with pytest.raises(ValueError):
        timeout_seconds(env={"MIRROR_UI_LLM_TIMEOUT_S": "soon"})
    with pytest.raises(ValueError):
        timeout_seconds(env={"MIRROR_UI_LLM_TIMEOUT_S": "0"})


def test_model_route_rejects_tool_calling_and_bad_values():
    with pytest.raises(ValueError, match="tool_calls"):
        ModelRoute(role="repair", model="m", base_url="http://x/v1", tool_calls=True)
    with pytest.raises(ValueError, match="unknown agent role"):
        ModelRoute(role="nope", model="m", base_url="http://x/v1")
    with pytest.raises(ValueError, match="model must not be empty"):
        ModelRoute(role="repair", model="", base_url="http://x/v1")
    with pytest.raises(ValueError, match="http"):
        ModelRoute(role="repair", model="m", base_url="localhost:11434")


# --- request payload ---------------------------------------------------------

def test_payload_targets_the_routed_model_and_never_carries_tools():
    server = FakeServer((200, completion()))
    answer = run(router(transport=server).complete(
        "codegen_leaf", [{"role": "user", "content": "make a button"}]))

    assert answer.text == "<button>Sign Up</button>"
    assert server.calls[-1]["url"] == f"{profiles.GEMINI_BASE_URL}/chat/completions"
    payload = server.last_payload
    assert payload["model"] == profiles.LAPTOP_MODEL
    assert payload["stream"] is False
    assert "tools" not in payload and "tool_choice" not in payload
    assert payload["messages"] == [{"role": "user", "content": "make a button"}]


def test_benchmark_routing_sends_the_7b_model_for_shell_and_3b_for_leaf():
    server = FakeServer((200, completion()), (200, completion()))
    r = router("benchmark", transport=server)

    run(r.complete("codegen_shell", [{"role": "user", "content": "shell"}]))
    shell_model = server.last_payload["model"]
    run(r.complete("codegen_leaf", [{"role": "user", "content": "leaf"}]))
    leaf_model = server.last_payload["model"]

    assert shell_model == profiles.BENCHMARK_MODEL_HEAVY
    assert leaf_model == profiles.BENCHMARK_MODEL_LIGHT


def test_vllm_requests_guided_json_only():
    """One structured-output field per request: some vLLM versions reject a request that sets two."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    server = FakeServer((200, completion('{"name": "ProductCard"}')))
    answer = run(router("benchmark", transport=server).complete(
        "component_naming", [{"role": "user", "content": "name this"}], json_schema=schema))

    payload = server.last_payload
    assert payload["guided_json"] == schema
    assert "response_format" not in payload
    assert json.loads(answer.text)["name"] == "ProductCard"


def test_gemini_requests_response_format_only():
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    server = FakeServer((200, completion('{"name": "NavBar"}')))
    run(router("laptop", transport=server).complete(
        "component_naming", [{"role": "user", "content": "name this"}], json_schema=schema))

    payload = server.last_payload
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["schema"] == schema
    assert "guided_json" not in payload


def test_structured_field_escape_hatch(monkeypatch):
    assert structured_field("vllm", env={}) == "guided_json"
    assert structured_field("gemini", env={}) == "response_format"
    assert structured_field("vllm", env={"MIRROR_UI_STRUCTURED_FIELD": "response_format"}) == "response_format"
    with pytest.raises(ValueError, match="MIRROR_UI_STRUCTURED_FIELD"):
        structured_field("vllm", env={"MIRROR_UI_STRUCTURED_FIELD": "guided"})




def test_text_role_refuses_a_json_schema():
    r = router(transport=FakeServer())
    with pytest.raises(LLMError, match="not a structured role"):
        r.build_payload("repair", [{"role": "user", "content": "x"}], json_schema={"type": "object"})


# --- transport behaviour -----------------------------------------------------

def test_tool_call_response_is_rejected():
    body = json.dumps({"model": "m", "choices": [{"message": {"content": None,
                        "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]}}]}).encode()
    with pytest.raises(ToolCallEmittedError, match="plain text only"):
        run(router(transport=FakeServer((200, body))).complete("repair", [{"role": "user", "content": "x"}]))


def test_server_errors_are_retried_then_succeed():
    server = FakeServer((503, b"model loading"), (200, completion("ok")))
    answer = run(router(transport=server, retries=2).complete("repair", [{"role": "user", "content": "x"}]))

    assert answer.text == "ok"
    assert len(server.calls) == 2


def test_client_errors_are_not_retried():
    server = FakeServer((400, b"bad request"))
    with pytest.raises(LLMResponseError, match="HTTP 400"):
        run(router(transport=server, retries=2).complete("repair", [{"role": "user", "content": "x"}]))
    assert len(server.calls) == 1


def test_timeout_is_not_retried():
    """3 retries x 120 s would be six minutes of waiting on a hung server."""
    calls = []

    def slow(url, body, headers, timeout):
        calls.append(1)
        raise LLMTimeout("no response")

    with pytest.raises(LLMTimeout):
        run(router(transport=slow, retries=2).complete("repair", [{"role": "user", "content": "x"}]))
    assert len(calls) == 1, "a slow server will not get faster on retry"


def test_timeout_message_does_not_blame_a_down_server(monkeypatch):
    import urllib.error
    from src.codegen import llm_client

    def slow(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm_client.urllib.request, "urlopen", slow)
    with pytest.raises(LLMTimeout) as exc:
        run(router(transport=None, retries=2).complete("repair", [{"role": "user", "content": "x"}]))
    message = str(exc.value)
    assert "MIRROR_UI_LLM_TIMEOUT_S" in message
    assert "Start the server" not in message


def test_unreachable_server_raises_actionable_error_after_retries():
    def down(url, body, headers, timeout):
        raise LLMUnreachable("cannot reach")

    with pytest.raises(LLMUnreachable):
        run(router(transport=down, retries=1).complete("repair", [{"role": "user", "content": "x"}]))


def test_default_transport_explains_how_to_start_the_server(monkeypatch):
    import urllib.error
    from src.codegen import llm_client

    def boom(*a, **k):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(llm_client.urllib.request, "urlopen", boom)
    with pytest.raises(LLMUnreachable) as exc:
        run(router(transport=None, retries=0).complete("repair", [{"role": "user", "content": "x"}]))
    message = str(exc.value)
    assert "GEMINI_API_KEY" in message and "vllm serve" in message


def test_malformed_response_bodies_are_rejected():
    with pytest.raises(LLMResponseError, match="not JSON"):
        run(router(transport=FakeServer((200, b"<html>oops</html>"))).complete(
            "repair", [{"role": "user", "content": "x"}]))

    empty = json.dumps({"choices": []}).encode()
    with pytest.raises(LLMResponseError, match="no choices"):
        run(router(transport=FakeServer((200, empty))).complete("repair", [{"role": "user", "content": "x"}]))

    null_content = json.dumps({"choices": [{"message": {"content": None}}]}).encode()
    with pytest.raises(LLMResponseError, match="empty content"):
        run(router(transport=FakeServer((200, null_content))).complete(
            "repair", [{"role": "user", "content": "x"}]))


def test_response_carries_usage_and_latency():
    answer = run(router(transport=FakeServer((200, completion()))).complete(
        "repair", [{"role": "user", "content": "x"}]))

    assert answer.usage["total_tokens"] == 15
    assert answer.latency_ms >= 0
    assert answer.model == profiles.LAPTOP_MODEL


def test_chat_for_returns_plain_text_not_an_llm_response():
    """Regression: passing `router.complete` itself handed an object to clean_model_output."""
    server = FakeServer((200, completion("export default function A(){return null}")))
    chat = chat_for(router(transport=server), "codegen_leaf")

    text = run(chat([{"role": "user", "content": "make a button"}]))

    assert isinstance(text, str)
    assert text.startswith("export default function A")
    assert server.last_payload["model"] == profiles.LAPTOP_MODEL


def test_chat_for_plugs_into_generate_jsx_async():
    """The wiring documented in codegen_agent.py must produce JSX, not a repr of an object."""
    from src.codegen.codegen_agent import generate_jsx_async

    server = FakeServer((200, completion('```jsx\nexport default function SignUp(){return <button>Sign Up</button>}\n```')))
    r = router(transport=server)

    jsx = run(generate_jsx_async({"id": "btn", "type": "button", "text": "Sign Up"},
                                 chat=chat_for(r, "codegen_leaf")))

    assert jsx.startswith("export default function SignUp")
    assert "```" not in jsx


def test_payload_guard_rejects_tool_calling():
    """`assert` disappears under `python -O`; the guard is a real check on the built payload."""
    from src.codegen.llm_client import _reject_tool_payload

    _reject_tool_payload({"model": "m", "messages": []})  # no exception
    for payload in ({"tools": []}, {"tool_choice": "auto"}, {"messages": [], "tools": [{}]}):
        with pytest.raises(LLMError, match="tool-calling"):
            _reject_tool_payload(payload)


def test_describe_lists_profile_and_every_role():
    text = router("benchmark").describe()

    assert "benchmark" in text and "vllm" in text
    assert all(role in text for role in AGENT_ROLES)
