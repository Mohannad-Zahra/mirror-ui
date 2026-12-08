# Calibration Results (US-03: Stages 4 & 5)

Calibrated against 200 screens from Hugging Face [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico) (`ui-screenshots-and-hierarchies-with-semantic-annotations/test-00000-of-00001.parquet`), scaled to `MAX_IMAGE_DIMENSION = 1280`.

## Stage 4: `CONTAINMENT_THRESHOLD` (ISSUE-016 / UQ-03)

Command:
```bash
python -m src.calibration.containment --rico-dir data/rico/semantic_annotations --samples 200 --out docs/calibration/containment.json
```

| Threshold | Mean TED | Mean Norm TED | Samples |
|---|---|---|---|
| 0.70 | 1.9350 | 0.2657 | 200 |
| **0.75** | **1.9350** | **0.2656** | **200** |
| 0.80 | 1.9900 | 0.2683 | 200 |
| 0.85 | 1.9650 | 0.2639 | 200 |
| 0.90 | 1.9900 | 0.2654 | 200 |

**Selected:** `CONTAINMENT_THRESHOLD = 0.75` (committed in `configs/config.py`).

## Stage 5: `GAP_THRESHOLDS_PX` (ISSUE-019 / UQ-04)

Command:
```bash
python -m src.calibration.gaps --rico-dir data/rico/semantic_annotations --samples 200 --out docs/calibration/gaps.json
```

- **Samples:** 200 screens, **208** multi-child containers
- **Method:** Jenks natural breaks (`k = 4`) on 1-px gap histogram `[0, 200]` px
- **Selected:** `GAP_THRESHOLDS_PX = (11, 37, 91)` (`< 11` → `none`, `< 37` → `small`, `< 91` → `medium`, `>= 91` → `large`; committed in `configs/config.py`)
