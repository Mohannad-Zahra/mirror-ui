# Benchmark Gate 2: Model Tiering & Routing Ablation (`ISSUE-050`)

- **Dataset:** `eval_results/paired_manifest.json` (20 UIR samples)
- **Execution Mode:** `live`
- **Profile Mapping (`configs/profiles.py`):**
  - `(A)` `laptop` profile with RAG + repair/correction loops disabled (`3B one-shot`)
  - `(B)` `laptop` profile with RAG + loops enabled (`3B + RAG + Loops`)
  - `(C)` `benchmark` profile with `component_naming` and `codegen_leaf` overridden to `BENCHMARK_MODEL_HEAVY` (`all-7B`)
  - `(D)` `benchmark` profile as-is (`Hybrid`: `3B` naming/leaf + `7B` shell/planner/repair/correction)

## Recorded Run Summary

| Arm | Configuration | Mode | CPR | Mean SSIM | Mean CW-SSIM | Element Match | CLIP | DreamSim | Mean Latency (s) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `A` | 3B one-shot (no RAG, no loops) | `live` | 0.0500 | 0.9282 | 0.7002 | 0.0085 | 0.6620 | 0.3623 | 6.6754 | 18252.0000 |
| `B` | 3B + RAG + Loops (--profile laptop) | `live` | 0.0500 | N/A | N/A | N/A | N/A | N/A | 3.4348 | 18252.0000 |
| `C` | 7B + RAG + Loops (all-7B override) | `live` | 0.0500 | N/A | N/A | N/A | N/A | N/A | 3.3804 | 18252.0000 |
| `D` | Hybrid 3B naming/leaf + 7B rest (--profile benchmark) | `live` | 0.0500 | 0.6048 | 0.4926 | 0.0000 | 0.7222 | 0.2005 | 4.8028 | 18252.0000 |

## Gate 2 Status

- **Observed Live Result:** All 4 arms ran in `live` mode on `eval_results/paired_manifest.json` (20 samples, `peak_vram_mb = 18252.0`). `CPR = 0.0500` across all arms due to `4096`-token context-length rejections on 19/20 samples (`ModelRoute.max_tokens = 3072`). Arms `A` and `D` produced visual metrics on the single passing sample (`11_d2c.json`), while Arms `B` and `C` had `N/A` visual metrics due to render/import failure.
- **Profile Decision:** `configs/profiles.py` retains the hybrid default (`3B` naming/leaf + `7B` shell/planner/repair/correction) pending the Milestone 3 re-run with prompt-budgeting and import-rewriting harness fixes.

## Reproducible Commands

```bash
# Harness smoke check (mock LLM)
python -m src.evaluation.gate2_model_routing --mock-llm --out eval_results/gate2_smoke.json --md-out docs/benchmarks/gate2_model_routing.md
# Live GPU run against Design2Code / paired PNGs
python -m src.evaluation.gate2_model_routing --uir-dir tests/fixtures/uir_samples --images-dir <ref_pngs> --render --out eval_results/gate2_live.json --md-out docs/benchmarks/gate2_model_routing.md
```
