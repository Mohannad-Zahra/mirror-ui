"""
Runtime serving profiles and per-agent model routing (ISSUE-032 / EPIC-14).

A 4 GB personal laptop cannot serve a 7B model, while a 16 GB+ GPU should not be
held back by a 3B one. Both are supported here through *configuration*, so no
downstream agent hard-codes a model name or a port.

Profiles
--------
``laptop``     Google Gemini API via its OpenAI-compatible endpoint (requires
               ``GEMINI_API_KEY`` or ``MIRROR_UI_LLM_API_KEY``). The legacy local
               3B Ollama backend has been removed.
``benchmark``  vLLM serving ``Qwen2.5-Coder-7B-Instruct-AWQ`` for the heavy roles and
               ``Qwen2.5-Coder-3B-Instruct`` for the lightweight ones (naming / leaves),
               intended for A100 40 GB / 80 GB GPUs.
``gemini``     Alias for the Gemini API profile (same endpoint and key handling as ``laptop``).

Roles (the routing unit)
------------------------
``component_naming``     ComponentNamingAgent            (structured JSON output)
``codegen_shell``        CodeGenAgent, page shell        (text only)
``codegen_leaf``         CodeGenAgent, leaf/sibling      (text only)
``repair``               RepairAgent                     (text only)
``correction_planner``   CorrectionPlannerAgent          (text only)
``targeted_correction``  TargetedCorrectionAgent         (text only)

Zero tool-calling
-----------------
Every route sets ``tool_calls=False``. Code-generating agents must emit plain text:
Qwen2.5-Coder's ``hermes`` tool parser mismatches under vLLM, and the validation
loops are Python-controlled (``src/codegen/llm_client.py`` enforces this and raises
if a server ever returns a ``tool_calls`` payload).

Environment overrides (no code change needed):
    MIRROR_UI_PROFILE            laptop | benchmark          (default: laptop)
    MIRROR_UI_LLM_BASE_URL       overrides the profile base URL
    MIRROR_UI_LLM_API_KEY        overrides the API key ("EMPTY" by default)
    MIRROR_UI_MODEL_<ROLE>       e.g. MIRROR_UI_MODEL_REPAIR=my-model:latest
    MIRROR_UI_LLM_TIMEOUT_S      per-request timeout, seconds (default: 120)
"""

import os
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Optional

# The routing unit: one entry per (agent, purpose) pair that needs its own model.
AGENT_ROLES = (
    "component_naming",
    "codegen_shell",
    "codegen_leaf",
    "repair",
    "correction_planner",
    "targeted_correction",
)

# Roles that must return schema-constrained JSON (guided/structured decoding).
STRUCTURED_ROLES = ("component_naming",)

# Structured decoding uses ONE field per request: some vLLM versions reject a request that sets
# more than one structured-output option, and newer ones are deprecating `guided_json`.
STRUCTURED_FIELD_BY_PROVIDER = {"vllm": "guided_json"}
DEFAULT_STRUCTURED_FIELD = "response_format"
STRUCTURED_FIELDS = ("response_format", "guided_json")

DEFAULT_PROFILE = "laptop"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_TIMEOUT_S = 120.0

# vLLM's default port and Gemini's OpenAI-compatible endpoint.
VLLM_BASE_URL = "http://localhost:8000/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

# Model identifiers as served by each backend (HF repo id for vLLM, or Gemini model id).
BENCHMARK_MODEL_HEAVY = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
BENCHMARK_MODEL_LIGHT = "Qwen/Qwen2.5-Coder-3B-Instruct"
GEMINI_MODEL = "gemini-4-hydrogen"
LAPTOP_MODEL = GEMINI_MODEL


@dataclass(frozen=True)
class ModelRoute:
    """One resolved (role -> model, endpoint) assignment."""

    role: str
    model: str
    base_url: str
    api_key: str = DEFAULT_API_KEY
    temperature: float = 0.2
    max_tokens: int = 3072
    structured: bool = False
    # Invariant, not a knob: code-generating agents emit text only (see module docstring).
    tool_calls: bool = False

    def __post_init__(self):
        if self.role not in AGENT_ROLES:
            raise ValueError(f"unknown agent role {self.role!r}; expected one of {AGENT_ROLES}")
        if self.tool_calls:
            raise ValueError("tool_calls must stay False: code agents emit plain text (ISSUE-032)")
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must be an http(s) URL, got {self.base_url!r}")

    def describe(self) -> str:
        kind = "structured-json" if self.structured else "text"
        return f"{self.role:<20} {self.model:<42} {kind:<14} {self.base_url}"


@dataclass(frozen=True)
class ServingProfile:
    """A named hardware envelope plus the per-role routing inside it."""

    name: str
    description: str
    hardware: str
    base_url: str
    provider: str
    routes: Mapping[str, ModelRoute]

    def __post_init__(self):
        missing = [r for r in AGENT_ROLES if r not in self.routes]
        if missing:
            raise ValueError(f"profile {self.name!r} is missing routes for {missing}")

    def route(self, role: str) -> ModelRoute:
        if role not in self.routes:
            raise ValueError(f"unknown agent role {role!r}; expected one of {AGENT_ROLES}")
        return self.routes[role]

    def describe(self) -> str:
        lines = [f"profile: {self.name}  ({self.provider})", f"hardware: {self.hardware}",
                 f"base_url: {self.base_url}", "", *[r.describe() for r in self.routes.values()]]
        return "\n".join(lines)


def _routes(base_url: str, heavy: str, light: str, structured: tuple = STRUCTURED_ROLES,
            api_key: str = DEFAULT_API_KEY) -> Mapping[str, ModelRoute]:
    """Heavy/light model assignment: naming and leaf leaves use `light`, the rest `heavy`."""
    assignment = {
        "component_naming": light,
        "codegen_shell": heavy,
        "codegen_leaf": light,
        "repair": heavy,
        "correction_planner": heavy,
        "targeted_correction": heavy,
    }
    max_tokens_by_role = {
        "component_naming": 512,
        "codegen_shell": 3072,
        "codegen_leaf": 2048,
        "repair": 3072,
        "correction_planner": 768,
        "targeted_correction": 3072,
    }
    return MappingProxyType({
        role: ModelRoute(role=role, model=model, base_url=base_url, api_key=api_key,
                         max_tokens=max_tokens_by_role[role], structured=role in structured)
        for role, model in assignment.items()
    })


LAPTOP = ServingProfile(
    name="laptop",
    description="Google Gemini API via its OpenAI-compatible endpoint (requires GEMINI_API_KEY).",
    hardware="Hosted Gemini API (no local LLM GPU required)",
    base_url=GEMINI_BASE_URL,
    provider="gemini",
    routes=_routes(GEMINI_BASE_URL, heavy=GEMINI_MODEL, light=GEMINI_MODEL),
)

BENCHMARK = ServingProfile(
    name="benchmark",
    description="Evaluation runs on an A100 40 GB / 80 GB GPU (vLLM, 7B AWQ heavy roles + 3B light roles).",
    hardware="A100 40 GB / 80 GB VRAM",
    base_url=VLLM_BASE_URL,
    provider="vllm",
    routes=_routes(VLLM_BASE_URL, heavy=BENCHMARK_MODEL_HEAVY, light=BENCHMARK_MODEL_LIGHT),
)

GEMINI = ServingProfile(
    name="gemini",
    description="Optional Google Gemini API via its OpenAI-compatible endpoint.",
    hardware="Hosted Gemini API (no local LLM GPU required)",
    base_url=GEMINI_BASE_URL,
    provider="gemini",
    routes=_routes(GEMINI_BASE_URL, heavy=GEMINI_MODEL, light=GEMINI_MODEL),
)

PROFILES: Mapping[str, ServingProfile] = MappingProxyType({
    "laptop": LAPTOP,
    "benchmark": BENCHMARK,
    "gemini": GEMINI,
})


def available_profiles() -> tuple:
    return tuple(PROFILES)


def get_profile(name: Optional[str] = None, env: Optional[Mapping[str, str]] = None) -> ServingProfile:
    """Resolve a profile by name, with env-var overrides applied.

    `name` wins over ``MIRROR_UI_PROFILE`` which wins over ``DEFAULT_PROFILE``.
    Raises ValueError for an unknown profile, listing the valid ones.
    """
    env = os.environ if env is None else env
    resolved = name or env.get("MIRROR_UI_PROFILE") or DEFAULT_PROFILE
    key = resolved.strip().lower()
    if key not in PROFILES:
        raise ValueError(
            f"unknown profile {resolved!r}; expected one of {available_profiles()} "
            f"(pass --profile laptop|benchmark or set MIRROR_UI_PROFILE)"
        )
    profile = PROFILES[key]

    base_override = env.get("MIRROR_UI_LLM_BASE_URL")
    api_key = env.get("MIRROR_UI_LLM_API_KEY", DEFAULT_API_KEY)
    if profile.provider == "gemini" and api_key == DEFAULT_API_KEY:
        gemini_key = (env.get("GEMINI_API_KEY") or "").strip()
        if gemini_key:
            api_key = gemini_key
    model_overrides = {role: env[f"MIRROR_UI_MODEL_{role.upper()}"] for role in AGENT_ROLES
                       if env.get(f"MIRROR_UI_MODEL_{role.upper()}")}

    if not base_override and api_key == DEFAULT_API_KEY and not model_overrides:
        return profile

    base_url = (base_override or profile.base_url).rstrip("/")
    routes = {
        role: replace(route,
                      base_url=base_url,
                      api_key=api_key,
                      model=env.get(f"MIRROR_UI_MODEL_{role.upper()}", route.model))
        for role, route in profile.routes.items()
    }
    return replace(profile, base_url=base_url, routes=MappingProxyType(routes))


def structured_field(provider: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Which request field carries the JSON schema: `guided_json` (vLLM <=0.x) or `response_format`.

    Override with ``MIRROR_UI_STRUCTURED_FIELD`` if your server version wants the other one, and
    confirm it on the real server: ``--check --role component_naming``.
    """
    env = os.environ if env is None else env
    override = env.get("MIRROR_UI_STRUCTURED_FIELD")
    if override:
        if override not in STRUCTURED_FIELDS:
            raise ValueError(f"MIRROR_UI_STRUCTURED_FIELD must be one of {STRUCTURED_FIELDS}, "
                             f"got {override!r}")
        return override
    return STRUCTURED_FIELD_BY_PROVIDER.get(provider, DEFAULT_STRUCTURED_FIELD)


def timeout_seconds(env: Optional[Mapping[str, str]] = None) -> float:
    """Per-request timeout; `MIRROR_UI_LLM_TIMEOUT_S` overrides the default."""
    env = os.environ if env is None else env
    raw = env.get("MIRROR_UI_LLM_TIMEOUT_S")
    if raw is None:
        return DEFAULT_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"MIRROR_UI_LLM_TIMEOUT_S must be a number, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"MIRROR_UI_LLM_TIMEOUT_S must be positive, got {value}")
    return value
