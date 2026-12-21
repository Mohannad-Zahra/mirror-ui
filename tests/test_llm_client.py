"""Tests for per-role max_tokens and adaptive HTTP 400 context retry in LLMRouter (#128)."""

import asyncio
import json

import pytest

from configs.profiles import get_profile
from src.codegen.llm_client import LLMResponseError, LLMRouter, _parse_context_limit_error


def _completion_bytes(text="<div />"):
    return json.dumps({
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }).encode("utf-8")


class _ScriptedServer:
    def __init__(self, responses):
        self.responses = list(responses)
        self.payloads = []

    def __call__(self, url, body, headers, timeout):
        self.payloads.append(json.loads(body))
        return self.responses.pop(0)


def test_per_role_max_tokens_differentiated():
    expected = {
        "component_naming": 512,
        "codegen_shell": 3072,
        "codegen_leaf": 2048,
        "repair": 3072,
        "correction_planner": 768,
        "targeted_correction": 3072,
    }
    for profile_name in ("laptop", "benchmark"):
        profile = get_profile(profile_name, env={})
        for role, tokens in expected.items():
            assert profile.route(role).max_tokens == tokens


@pytest.mark.parametrize("body,expected", [
    (
        "This model's maximum context length is 4096 tokens. However, your request has 5120 tokens "
        "(2048 in the messages, 3072 in the completion).",
        (4096, 2048),
    ),
    (
        "'max_tokens' is too large: 3072. This model's maximum context length is 4096 tokens "
        "and your request has 2000 input tokens.",
        (4096, 2000),
    ),
    (
        "This model's maximum context length is 8192 tokens. However, your messages resulted in 8500 tokens.",
        (8192, 8500),
    ),
    (
        "the prompt is too long: 4500 tokens > 4096 context length",
        (4096, 4500),
    ),
    ("invalid request payload", None),
])
def test_parse_context_limit_error(body, expected):
    assert _parse_context_limit_error(body) == expected


def test_http_400_context_limit_retries_once_even_with_zero_retries():
    err_body = (
        '{"error": {"message": "This model\'s maximum context length is 4096 tokens. '
        'However, your request has 4500 tokens (2000 in the messages, 2500 in the completion)."}}'
    ).encode("utf-8")
    server = _ScriptedServer([(400, err_body), (200, _completion_bytes("<button>OK</button>"))])
    router = LLMRouter(get_profile("laptop", env={"GEMINI_API_KEY": "test-key"}), transport=server, retries=0, backoff_s=0.0)

    resp = asyncio.run(router.complete("codegen_shell", [{"role": "user", "content": "hi"}]))

    assert resp.text == "<button>OK</button>"
    assert len(server.payloads) == 2
    assert server.payloads[0]["max_tokens"] == 3072
    assert server.payloads[1]["max_tokens"] == 4096 - 2000 - 64


def test_http_400_context_limit_does_not_retry_twice():
    err_body = (
        b"This model's maximum context length is 4096 tokens. "
        b"However, your request has 4500 tokens (2000 in the messages, 2500 in the completion)."
    )
    server = _ScriptedServer([(400, err_body), (400, err_body)])
    router = LLMRouter(get_profile("laptop", env={"GEMINI_API_KEY": "test-key"}), transport=server, retries=2, backoff_s=0.0)

    with pytest.raises(LLMResponseError):
        asyncio.run(router.complete("codegen_leaf", [{"role": "user", "content": "hi"}]))

    assert len(server.payloads) == 2


def test_http_400_context_limit_skips_retry_when_headroom_below_256():
    err_body = (
        b"This model's maximum context length is 4096 tokens. "
        b"However, your request has 4200 tokens (3900 in the messages, 300 in the completion)."
    )
    server = _ScriptedServer([(400, err_body)])
    router = LLMRouter(get_profile("laptop", env={"GEMINI_API_KEY": "test-key"}), transport=server, retries=2, backoff_s=0.0)

    with pytest.raises(LLMResponseError):
        asyncio.run(router.complete("codegen_leaf", [{"role": "user", "content": "hi"}]))

    assert len(server.payloads) == 1
