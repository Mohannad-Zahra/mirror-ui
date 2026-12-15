# CodeGen Evaluation Results (`ISSUE-045`)

Baseline harness run produced by `src/evaluation/person2_eval.py` over the 20 schema-validated UIR v1.0.0 samples in `tests/fixtures/uir_samples/`.

```bash
python -m src.evaluation.person2_eval --mock-llm --out eval_results/person2_eval.json
```

| Mode | Samples | Compilation Pass Rate | Mean SSIM | Mean CLIP | Mean Element Match |
|---|---|---|---|---|---|
| `--mock-llm` (offline harness check; requires `tools/node_modules/@babel/parser` for live Babel gate) | 20 | `N/A` (`validator_unavailable` without `@babel/parser`; `1.0000` with injected validator in tests) | `N/A` (UIR-only) | `N/A` (no `DeepMetrics`) | `N/A` (`--render` off) |

> Live `--profile laptop` (`qwen2.5-coder:3b`) and `--profile benchmark` (`Qwen/Qwen2.5-Coder-7B-Instruct-AWQ`) evaluations require running inference servers, `npm install` inside `tools/`, and paired reference images (`--images-dir <dir> --render`).
