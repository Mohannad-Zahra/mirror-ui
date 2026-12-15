# CodeGen Evaluation Results (`ISSUE-045`)

Baseline harness run produced by `src/evaluation/person2_eval.py` over the 20 schema-validated UIR v1.0.0 samples in `tests/fixtures/uir_samples/`.

```bash
python -m src.evaluation.person2_eval --mock-llm --out eval_results/person2_eval.json
```

| Mode | Samples | Compilation Pass Rate | Mean SSIM | Mean CW-SSIM | Mean CLIP | Mean Element Match |
|---|---|---|---|---|---|---|
| `--mock-llm` (live `@babel/parser` gate via `tools/node_modules/@babel/parser`) | 20 | **1.0000** (`20/20` compiled, `mean_latency_s = 0.1056`) | `N/A` (UIR-only) | `N/A` (UIR-only) | `N/A` (no `--render`) | `N/A` (`--render` off) |

> Live `--profile laptop` (`qwen2.5-coder:3b`) and `--profile benchmark` (`Qwen/Qwen2.5-Coder-7B-Instruct-AWQ`) evaluations require running inference servers and paired reference screenshots (`--manifest <manifest.json> --render` or `--images-dir <dir> --render`, optionally with `--enable-deep-metrics`).
