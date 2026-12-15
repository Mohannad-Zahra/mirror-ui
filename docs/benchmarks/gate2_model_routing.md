# Benchmark Gate 2: Model Tiering & Routing Ablation (`ISSUE-050`)

- **Dataset:** `tests/fixtures/uir_samples` (20 UIR samples)
- **Execution Mode:** `mock-llm`
- **Profile Mapping (`configs/profiles.py`):**
  - `(A)` `laptop` profile with RAG + repair/correction loops disabled (`3B one-shot`)
  - `(B)` `laptop` profile with RAG + loops enabled (`3B + RAG + Loops`)
  - `(C)` `benchmark` profile with `component_naming` and `codegen_leaf` overridden to `BENCHMARK_MODEL_HEAVY` (`all-7B`)
  - `(D)` `benchmark` profile as-is (`Hybrid`: `3B` naming/leaf + `7B` shell/planner/repair/correction)

## Recorded Run Summary

| Arm | Configuration | Mode | CPR | Mean SSIM | Mean CW-SSIM | Element Match | CLIP | DreamSim | Mean Latency (s) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `A` | 3B one-shot (no RAG, no loops) | `mock-llm` | 1.0000 | N/A | N/A | N/A | N/A | N/A | 0.0944 | N/A |
| `B` | 3B + RAG + Loops (--profile laptop) | `mock-llm` | 1.0000 | N/A | N/A | N/A | N/A | N/A | 0.0828 | N/A |
| `C` | 7B + RAG + Loops (all-7B override) | `mock-llm` | 1.0000 | N/A | N/A | N/A | N/A | N/A | 0.0895 | N/A |
| `D` | Hybrid 3B naming/leaf + 7B rest (--profile benchmark) | `mock-llm` | 1.0000 | N/A | N/A | N/A | N/A | N/A | 0.0842 | N/A |

## Gate 2 Status

- Live `(B)` requires a running `--profile laptop` Ollama endpoint (`qwen2.5-coder:3b`), and live `(C)`/`(D)` require a `>= 16 GB VRAM` vLLM server serving `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` + `Qwen/Qwen2.5-Coder-3B-Instruct`.
- Live Ollama 3B + vLLM 7B-AWQ (`>= 16 GB VRAM`) + paired Design2Code runs are still required before locking `configs/profiles.py` defaults.

## Reproducible Commands

```bash
# Harness smoke check (mock LLM)
python -m src.evaluation.gate2_model_routing --mock-llm --out eval_results/gate2_smoke.json --md-out docs/benchmarks/gate2_model_routing.md
# Live GPU run against Design2Code / paired PNGs
python -m src.evaluation.gate2_model_routing --uir-dir tests/fixtures/uir_samples --images-dir <ref_pngs> --render --out eval_results/gate2_live.json --md-out docs/benchmarks/gate2_model_routing.md
```
