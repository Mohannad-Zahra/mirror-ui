# Serving Profiles & Per-Agent Model Routing

Ref: `ISSUE-032` (EPIC-14) · Code: `configs/profiles.py`, `src/codegen/llm_client.py` · Tests: `tests/test_serving_profiles.py`

Mirror-UI supports hosted API inference, remote cloud GPU notebooks, and local high-VRAM GPU serving through configuration rather than code forks. One `--profile` flag selects a routing table, and every agent asks the router for its model by **role**, never by name.

```bash
python -m src.codegen.llm_client --profile laptop    --show-routing
python -m src.codegen.llm_client --profile benchmark --show-routing
python -m src.codegen.llm_client --profile benchmark --check      # 1-token round-trip per role
```

---

## 1. Available Profiles

| Profile | Target Tier | Provider / Endpoint | Model Assignment |
| :--- | :--- | :--- | :--- |
| `--profile laptop` | Hosted API (no local LLM GPU required) | Google Gemini OpenAI-compatible API (`generativelanguage.googleapis.com/v1beta/openai`) | `GEMINI_MODEL` via `GEMINI_API_KEY` |
| `--profile gemini` | Hosted API (alias of `laptop`) | Google Gemini OpenAI-compatible API | `GEMINI_MODEL` via `GEMINI_API_KEY` |
| `--profile benchmark` | `>= 24 GB VRAM` / `>= 40 GB VRAM` | **vLLM** (`http://localhost:8000/v1` or remote tunnel) | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` + `Qwen/Qwen2.5-Coder-3B-Instruct` |

All profiles expose the same `POST /v1/chat/completions` contract, so `src/codegen/llm_client.py` uses one transport and the profile only changes `base_url`, credentials, and model IDs.

---

## 2. Routing Table (Per Agent Role)

| Role | Agent | `laptop` / `gemini` | `benchmark` | Output |
| :--- | :--- | :--- | :--- | :--- |
| `component_naming` | `ComponentNamingAgent` | `GEMINI_MODEL` | **3B** | structured JSON (`guided_json` / `response_format`) |
| `codegen_shell` | `CodeGenAgent` (page shell) | `GEMINI_MODEL` | **7B AWQ** | text/JSX |
| `codegen_leaf` | `CodeGenAgent` (leaf / sibling) | `GEMINI_MODEL` | **3B** | text/JSX |
| `repair` | `RepairAgent` | `GEMINI_MODEL` | **7B AWQ** | text/JSX |
| `correction_planner` | `CorrectionPlannerAgent` | `GEMINI_MODEL` | **7B AWQ** | text |
| `targeted_correction` | `TargetedCorrectionAgent` | `GEMINI_MODEL` | **7B AWQ** | text/JSX |

Gate 2 confirmed the hybrid `3B` + `7B-AWQ` split with `18.3 GB` peak VRAM. Updating assignments only requires editing `configs/profiles.py`.

---

## 3. Remote Cloud GPU Offloading via `.env` (Recommended Without `>= 24 GB VRAM`)

When the local host does not have `>= 24 GB VRAM`, run `notebooks/remote_model_server.ipynb` on Google Colab or Kaggle:

1. Start the notebook on a GPU runtime (`>= 24 GB VRAM` default for single `7B-AWQ`; set `DUAL_SLM = True` on `>= 40 GB VRAM` to also serve `3B`).
2. Run Cells 1-4 to launch vLLM, `ScreenVLM`, CPU `EasyOCR`, CPU `LPIPS`/`CLIP`, and the `cloudflared` HTTPS quick tunnel.
3. Copy `.env.example` to `.env` in the repository root and paste the values printed by Cell 4:

```env
MIRROR_UI_REMOTE_URL=https://your-tunnel.trycloudflare.com
MIRROR_UI_REMOTE_API_KEY=your-printed-api-key
MIRROR_UI_LLM_BASE_URL=https://your-tunnel.trycloudflare.com/v1
MIRROR_UI_LLM_API_KEY=your-printed-api-key
MIRROR_UI_PROFILE=benchmark
```

`src/common/env.py` automatically loads `.env` (without overriding already-set environment variables) in `run_pipeline.py`, `run_codegen_pipeline.py`, `src/demo/app.py`, and `src/codegen/llm_client.py`.

---

## 4. Starting the Local Benchmark Profile (vLLM)

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
  --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.85

# When hosting only the 7B model on one endpoint, route lightweight roles to it:
MIRROR_UI_MODEL_COMPONENT_NAMING=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
MIRROR_UI_MODEL_CODEGEN_LEAF=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ \
python -m src.codegen.llm_client --profile benchmark --check
```

---

## 5. Environment Variables

| Variable | Effect | Default |
| :--- | :--- | :--- |
| `MIRROR_UI_PROFILE` | `laptop` \| `benchmark` \| `gemini` when `--profile` is absent | `laptop` |
| `MIRROR_UI_REMOTE_URL` | Base URL for remote FastAPI vision/OCR/metrics server | unset |
| `MIRROR_UI_REMOTE_API_KEY` | `X-API-Key` header sent to remote FastAPI server | unset |
| `MIRROR_UI_LLM_BASE_URL` | Overrides the profile's LLM base URL (remote/tunnelled server) | per profile |
| `MIRROR_UI_LLM_API_KEY` | Bearer token sent to the LLM server | `EMPTY` |
| `GEMINI_API_KEY` | API key used automatically by `laptop` / `gemini` profiles | unset |
| `MIRROR_UI_MODEL_<ROLE>` | Override one role's model, e.g. `MIRROR_UI_MODEL_REPAIR` | per profile |
| `MIRROR_UI_STRUCTURED_FIELD` | `guided_json` \| `response_format` for schema-constrained roles | per provider |
| `MIRROR_UI_LLM_TIMEOUT_S` | Per-request timeout in seconds | `120` |
| `MIRROR_UI_EMBEDDER_DEVICE` | Device for RAG embedder | `cpu` |
| `MIRROR_UI_TRACE` | OpenTelemetry JSON output path | unset |

Precedence: `--profile` flag -> `MIRROR_UI_PROFILE` -> `laptop`.

---

## 6. Zero Tool-Calling (Non-Negotiable)

Code-generating agents emit **plain text only**. `ModelRoute.tool_calls` is `False` by construction and `build_payload()` asserts that neither `tools` nor `tool_choice` is ever sent; if a server returns a `tool_calls` payload, `ToolCallEmittedError` is raised.

Structured output uses **schema-constrained decoding**, sending exactly one field per request:

| Provider | Field sent |
| :--- | :--- |
| `vllm` | `guided_json` |
| `gemini` / OpenAI-compatible | `response_format` (`json_schema`) |

Override with `MIRROR_UI_STRUCTURED_FIELD=guided_json|response_format` if needed and verify with:

```bash
python -m src.codegen.llm_client --profile benchmark --check --role component_naming
```

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `LLMUnreachable` | Server not running or tunnel expired | Restart `notebooks/remote_model_server.ipynb` or local `vllm serve` and update `.env` |
| `HTTP 401` / `403` | API key mismatch | Confirm `MIRROR_UI_REMOTE_API_KEY`, `MIRROR_UI_LLM_API_KEY`, or `GEMINI_API_KEY` in `.env` |
| `HTTP 400 ... guided_json` | Backend does not support `guided_json` | Set `MIRROR_UI_STRUCTURED_FIELD=response_format` |
| `ToolCallEmittedError` | Server started with a tool/reasoning parser | Restart without it; code agents stay text-only |
| `LLMTimeout: no response after 120s` | Server loading or overloaded | Raise `MIRROR_UI_LLM_TIMEOUT_S`; timeouts are not retried automatically |

---

## 8. Acceptance Status

| Acceptance Criterion | Status | How to Verify |
| :--- | :--- | :--- |
| Remote GPU offloading via `.env` + `notebooks/remote_model_server.ipynb` | Implemented | Copy printed Cell 4 block into `.env` and run `--check` |
| `--profile benchmark` live routing on `>= 24 GB VRAM` / `>= 40 GB VRAM` | Verified (Gate 2) | `python -m src.codegen.llm_client --profile benchmark --check` |
| Code agents emit zero `tool_calls`; structured agents pass schema validation | Implemented + unit-tested | `pytest tests/test_serving_profiles.py -q` |
| `docs/guides/serving_profiles.md` synced with `configs/profiles.py` | Updated | This document |
