# CodeGen Evaluation Results (`ISSUE-045`)

Baseline and live GPU evaluation runs produced by `src/evaluation/person2_eval.py`:
- `--mock-llm` baseline: 20 schema-validated UIR v1.0.0 samples in `tests/fixtures/uir_samples/`.
- Live `--profile laptop` and `--profile benchmark` runs: 20 paired Design2Code samples (`eval_results/paired_manifest.json`).

```bash
python -m src.evaluation.person2_eval --mock-llm --out eval_results/person2_eval.json
```

| Mode | Samples | Compilation Pass Rate | Mean SSIM | Mean CW-SSIM | Mean CLIP | Mean Element Match |
|---|---|---|---|---|---|---|
| `--mock-llm` (live `@babel/parser` gate via `tools/node_modules/@babel/parser`) | 20 | **1.0000** (`20/20` compiled, `mean_latency_s = 0.1056`) | `N/A` (UIR-only) | `N/A` (UIR-only) | `N/A` (no `--render`) | `N/A` (`--render` off) |
| `--profile laptop` (`qwen2.5-coder:3b` via vLLM, live `--render`) | 20 | **0.0000** (`0/20` compiled, `mean_latency_s = 3.8715`) | `N/A` | `N/A` | `N/A` | `N/A` |
| `--profile benchmark` (`Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` + `3B` via vLLM, live `--render`) | 20 | **0.0500** (`1/20` compiled at Babel gate, `mean_latency_s = 3.4429`) | `N/A` | `N/A` | `N/A` | `N/A` |

## Observed Live Run Findings

- **Context-length rejections (`19/20` samples):** Against a `4096`-token vLLM context window, `prompt_tokens + ModelRoute.max_tokens (3072)` exceeded `4096` for 19 of the 20 Design2Code samples (`5 KB` to `137 KB` UIRs), returning HTTP `400` and failing `src/App.jsx` generation (`validation_status = "missing_entrypoint"`).
- **Relative import resolution (`11_d2c.json`):** On the single sample that passed `@babel/parser` (`11_d2c.json`), Vite bundling failed during rendering with `Failed to resolve import "./TextBlock" from ".render/src/App.jsx"`, leaving visual metrics (`SSIM`, `CW-SSIM`, `CLIP`, `Element Match`) as `N/A`.
- **Follow-up:** Prompt-budgeting, adaptive `max_tokens` retry, and relative import rewriting in `FileAssemblyTool` are scheduled for Milestone 3 re-evaluation.
