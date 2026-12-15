# Benchmark Gate 1: RAG Embedding Model Evaluation (`ISSUE-049`)

- **Query Set:** `tests/fixtures/rag_benchmark_queries.json` (30 queries across `page_shell`, `section`, `component`)
- **Decision Rule:** Retain `qwen3-0.6b` (CPU) as universal default if `Recall@3` is within `<= 3%` (`0.03`) of `qwen3-8b`; otherwise promote `qwen3-4b` for `--profile benchmark`.

## Observed Results

| Embedder | Device | Recall@3 | MRR | Mean Query Latency (ms) | Peak RSS (MB) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|
| `hash` | `cpu` | 1.0000 | 0.9667 | 1.400 | 92.5 | 0.0 |
| `qwen3-0.6b` | `CPU` | Pending | Pending | Pending | Pending | Pending |
| `qwen3-4b` | `>= 16 GB VRAM` | Pending | Pending | Pending | Pending | Pending |
| `qwen3-8b` | `>= 24 GB VRAM` | Pending | Pending | Pending | Pending | Pending |

## Gate 1 Status

- **Status:** `pending_remote_gpu_arms`
- **Active Default (`configs/config.py`):** `qwen3-0.6b`
- **Notes:** Full Gate 1 decision requires both qwen3-0.6b and qwen3-8b measurements (>= 24 GB VRAM for 8B FP16).

## Reproducible Commands

```bash
# Smoke check (deterministic HashEmbedder)
python -m src.evaluation.gate1_embeddings --embedders hash --out eval_results/gate1_smoke.json --md-out docs/benchmarks/gate1_embeddings.md
# CPU baseline
python -m src.evaluation.gate1_embeddings --embedders qwen3-0.6b --device cpu --out eval_results/gate1_0.6b.json
# Benchmark GPU arms (>= 16 GB VRAM for 4B; >= 24 GB VRAM for 8B FP16)
python -m src.evaluation.gate1_embeddings --embedders qwen3-4b qwen3-8b --device cuda --out eval_results/gate1_gpu.json
```
