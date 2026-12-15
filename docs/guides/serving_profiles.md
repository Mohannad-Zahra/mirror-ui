# Serving Profiles & Per-Agent Model Routing

Ref: `ISSUE-032` (EPIC-14) · Code: `configs/profiles.py`, `src/codegen/llm_client.py` · Tests: `tests/test_serving_profiles.py`

Mirror-UI must run on a **4 GB personal laptop** and on a **16 GB+ evaluation GPU**. Rather than
maintaining two code paths, the hardware envelope is a *configuration*: one `--profile` flag
selects a routing table, and every agent asks the router for its model by **role**, never by name.

```bash
python -m src.codegen.llm_client --profile laptop    --show-routing
python -m src.codegen.llm_client --profile benchmark --show-routing
python -m src.codegen.llm_client --profile laptop    --check      # 1-token round-trip per role
```

---

## 1. The two profiles

| | `--profile laptop` | `--profile benchmark` |
| --- | --- | --- |
| Hardware | GTX 1650-class, **4 GB VRAM** + CPU | Kaggle P100 16 GB / 2×T4, or Azure GPU |
| Server | **Ollama** (OpenAI-compatible) | **vLLM** (OpenAI-compatible) |
| Base URL | `http://localhost:11434/v1` | `http://localhost:8000/v1` |
| Model | `qwen2.5-coder:3b` (Q4_K_M) | `Qwen2.5-Coder-7B-Instruct-AWQ` + `Qwen2.5-Coder-3B-Instruct` |
| Purpose | Offline dev, plumbing, local execution | Benchmarks, ablations, Benchmark Gates 1 & 2 |

Both expose the **same** `POST /v1/chat/completions` contract, so `src/codegen/llm_client.py`
has one transport and the profile only changes `base_url` and model ids.

---

## 2. Routing table (per agent role)

| Role | Agent | Laptop | Benchmark | Output |
| --- | --- | --- | --- | --- |
| `component_naming` | `ComponentNamingAgent` | 3B | **3B** | structured JSON (`guided_json`) |
| `codegen_shell` | `CodeGenAgent` (page shell) | 3B | **7B AWQ** | text/JSX |
| `codegen_leaf` | `CodeGenAgent` (leaf / sibling) | 3B | **3B** | text/JSX |
| `repair` | `RepairAgent` | 3B | **7B AWQ** | text/JSX |
| `correction_planner` | `CorrectionPlannerAgent` | 3B | **7B AWQ** | text |
| `targeted_correction` | `TargetedCorrectionAgent` | 3B | **7B AWQ** | text/JSX |

The 3B/7B split is the *starting* routing (spec §2.5). The final table is locked empirically by
**Benchmark Gate 2 (`ISSUE-050`)** — changing it means editing one dict in `configs/profiles.py`,
not touching any agent.

---

## 3. Starting the laptop profile (Ollama)

```bash
# 1. Install Ollama (https://ollama.com/download), then:
ollama serve                       # default port 11434

# 2. Pull a 3B coder quantized to fit 4 GB VRAM
ollama pull qwen2.5-coder:3b       # 3B, ~2 GB on disk / ~2.6 GB resident at Q4_K_M

# 3. Smoke test the routing
python -m src.codegen.llm_client --profile laptop --check
```

If your Ollama tag differs (`qwen2.5-coder:3b-instruct-q4_K_M`, …), do **not** edit code:

```bash
MIRROR_UI_MODEL_REPAIR=qwen2.5-coder:3b-instruct-q4_K_M \
MIRROR_UI_MODEL_CODEGEN_SHELL=qwen2.5-coder:3b-instruct-q4_K_M \
python -m src.codegen.llm_client --profile laptop --show-routing
```

**VRAM notes (4 GB envelope)**
- Keep `num_ctx` modest (Ollama default 2048–4096) — a long UIR prompt at 8k context is what
  actually blows the budget, not the weights.
- Run **one** completion at a time; the fan-out loop (`ISSUE-034`) must bound concurrency
  (`max_concurrency=1` on 4 GB) or the queue just serializes while latency graphs look worse.
  Ollama serves a single model instance; extra in-flight requests wait rather than parallelise.
- The RAG embedder stays on **CPU** (`Qwen3-Embedding-0.6B`) so it never competes with the 3B
  model for VRAM.

---

## 4. Starting the benchmark profile (vLLM)

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.85

# 3B for the lightweight roles — either a second server on another port, or
# point those roles at the 7B (routing is per role):
MIRROR_UI_MODEL_COMPONENT_NAMING=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
MIRROR_UI_MODEL_CODEGEN_LEAF=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
python -m src.codegen.llm_client --profile benchmark --check
```

> **Single-endpoint limitation (current):** one profile = one `base_url`, so all roles share a
> server. Serving the 7B and 3B side by side needs two endpoints; that is deferred to
> **Benchmark Gate 2**, where the real question is *whether the 3B split is worth it at all*.
> Until then, `benchmark` mixes 7B and 3B **model ids against one endpoint** — on a server that
> only hosts the 7B, set the two `MIRROR_UI_MODEL_*` overrides above.

---

## 5. Environment variables

| Variable | Effect | Default |
| --- | --- | --- |
| `MIRROR_UI_PROFILE` | `laptop` \| `benchmark` when `--profile` is absent | `laptop` |
| `MIRROR_UI_LLM_BASE_URL` | Overrides the profile's base URL (remote/tunnelled server) | per profile |
| `MIRROR_UI_LLM_API_KEY` | Bearer token sent to the server | `EMPTY` |
| `MIRROR_UI_MODEL_<ROLE>` | Override one role's model, e.g. `MIRROR_UI_MODEL_REPAIR` | per profile |
| `MIRROR_UI_STRUCTURED_FIELD` | `guided_json` \| `response_format` for schema-constrained roles | per provider |
| `MIRROR_UI_LLM_TIMEOUT_S` | Per-request timeout in seconds | `120` |

Precedence: `--profile` flag → `MIRROR_UI_PROFILE` → `laptop`.

---

## 6. Zero tool-calling (non-negotiable)

Code-generating agents emit **plain text only**. `ModelRoute.tool_calls` is `False` by
construction and `build_payload()` asserts that neither `tools` nor `tool_choice` is ever sent;
if a server returns a `tool_calls` payload, `ToolCallEmittedError` is raised.

Why: Qwen2.5-Coder's `hermes` tool parser does not round-trip reliably under vLLM, so a
tool-driven loop silently degrades. Loop termination belongs to Python (ADK `LoopAgent` +
`session.state`), never to the model.

Structured output is therefore expressed with **schema-constrained decoding**, not a tool call:
`component_naming` sends **exactly one** field per request, chosen by the profile's provider —

| Provider | Field sent |
| --- | --- |
| `vllm` | `guided_json` |
| `ollama` (any OpenAI-compatible server) | `response_format` (`json_schema`) |

Sending both is *not* safe: some vLLM versions reject a request that sets more than one
structured-output option, and newer ones are deprecating `guided_json`. If your build wants the
other field, set `MIRROR_UI_STRUCTURED_FIELD=guided_json|response_format` and confirm it against
the real server before relying on it:

```bash
python -m src.codegen.llm_client --profile benchmark --check --role component_naming
```

### Known gap: `naming.py` bypasses the router

`src/codegen/naming.py` (`vllm_namer`) still builds its own HTTP request with its own `guided_json`
field, so the `component_naming` route is defined here but not yet used by the componentization
step. Wiring it through `LLMRouter` is a follow-up (ISSUE-029 follow-up), not part of ISSUE-032.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `LLMUnreachable: cannot reach http://localhost:11434/v1` | server not running | `ollama serve` / `vllm serve ...` |
| `HTTP 404 ... model not found` | Ollama tag mismatch | `ollama list`, then `MIRROR_UI_MODEL_<ROLE>=...` |
| `HTTP 400 ... guided_json` | backend too old for guided decoding | upgrade vLLM, or drop `structured` for that role |
| `ToolCallEmittedError` | server started with a tool/reasoning parser | restart without it; code agents stay text-only |
| `CUDA out of memory` on 4 GB | context too long + 7B model | `--profile laptop`, `qwen2.5-coder:3b`, lower `num_ctx` |
| `LLMTimeout: no response after 120s` | server alive but loading/overloaded | raise `MIRROR_UI_LLM_TIMEOUT_S`; timeouts are **not** retried (3 × 120 s would be six minutes) |
| Very slow laptop runs | concurrent fan-out on a single server | bound `max_concurrency` (see `ISSUE-034`) |

---

## 8. What `ISSUE-032`'s acceptance criteria need, and where

| Acceptance criterion | Status | How to verify |
| --- | --- | --- |
| `--profile laptop` completes a mock single-component pass on 4 GB without OOM | ⏳ needs hardware | `--check`, then a single `codegen_leaf` call on the login-form example |
| `--profile benchmark` answers within 30 s on Kaggle T4/P100 | ⏳ needs hardware | `--check` with timing printed per role |
| Code agents emit zero `tool_calls`; structured agents pass schema validation | ✅ implemented + unit-tested | `pytest tests/test_serving_profiles.py -q` |
| `docs/guides/serving_profiles.md` documents commands, hardware, routing, parser constraints | ✅ this document | — |
