# Benchmark Gate 1: RAG Embedding Model Evaluation (`ISSUE-049`)

- **Query Set:** `tests/fixtures/rag_benchmark_queries.json` (30 queries across `page_shell`, `section`, `component`)
- **Decision Rule:** Retain `qwen3-0.6b` (CPU) as universal default if `Recall@3` is within `<= 3%` (`0.03`) of `qwen3-8b`; otherwise promote `qwen3-4b` for `--profile benchmark`.

## Observed Results

| Embedder | Device | Recall@3 | MRR | Mean Query Latency (ms) | Peak RSS (MB) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|
| `hash` | `cpu` | 1.0000 | 0.9667 | 1.715 | 147.8 | 0.0 |
| `qwen3-0.6b` | `cpu` | 1.0000 | 1.0000 | 403.806 | 2251.2 | 0.0 |
| `qwen3-4b` | `cuda` | 1.0000 | 1.0000 | 62.063 | 2001.4 | 7883.7 |
| `qwen3-8b` | `cuda` | 1.0000 | 1.0000 | 81.390 | 2023.3 | 14600.5 |

## Gate 1 Status

- **Status:** `decided`
- **Active Default (`configs/config.py`):** `qwen3-0.6b`
- **Notes:** `qwen3-0.6b` Recall@3 is within `0.0000` (`<= 0.03`) of `qwen3-8b`; retaining CPU `0.6B` default.

## Reproducible Commands

```bash
# Smoke check (deterministic HashEmbedder)
python -m src.evaluation.gate1_embeddings --embedders hash --out eval_results/gate1_smoke.json --md-out docs/benchmarks/gate1_embeddings.md
# CPU baseline
python -m src.evaluation.gate1_embeddings --embedders qwen3-0.6b --device cpu --out eval_results/gate1_0.6b.json
# Benchmark GPU arms (>= 16 GB VRAM for 4B; >= 24 GB VRAM for 8B FP16)
python -m src.evaluation.gate1_embeddings --embedders qwen3-4b qwen3-8b --device cuda --out eval_results/gate1_gpu.json
```
