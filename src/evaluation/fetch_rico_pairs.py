"""
Download paired RICO screenshots and semantic annotations from Hugging Face
for Stage 2A IoU evaluation (ISSUE-025).

Usage:
    python -m src.evaluation.fetch_rico_pairs --limit 100
    python -m src.evaluation.fetch_rico_pairs --out-dir data/rico --limit 100
"""

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from PIL import Image

from src.calibration.rico import parse_rico_dict

RICO_HF_DATASET = "creative-graphic-design/Rico"
RICO_HF_PARQUET = (
    "ui-screenshots-and-hierarchies-with-semantic-annotations/"
    "test-00000-of-00001.parquet"
)

_ANNOTATION_KEYS = (
    "ui_hierarchy",
    "semantic_annotations",
    "annotation",
    "hierarchy",
    "json",
)
_IMAGE_KEYS = ("image", "screenshot", "img")


def _extract_image(row: Mapping[str, Any]) -> Optional[Image.Image]:
    raw = None
    for key in _IMAGE_KEYS:
        if key in row and row[key] is not None:
            raw = row[key]
            break
    if raw is None:
        return None
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, Mapping):
        if raw.get("bytes") is not None:
            return Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
        if raw.get("path"):
            return Image.open(raw["path"]).convert("RGB")
    if isinstance(raw, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw)).convert("RGB")
    return None


def _build_parquet_group_node(group: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    bounds_list = group.get("bounds")
    if not isinstance(bounds_list, list) or not bounds_list:
        return None
    # Already a normal node dict whose bounds is [l, t, r, b]
    if isinstance(bounds_list[0], (int, float)) and len(bounds_list) == 4:
        return dict(group)

    labels = group.get("component_label") or []
    klasses = group.get("klass") or []
    children: List[Dict[str, Any]] = []
    for idx, b in enumerate(bounds_list):
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        lbl = labels[idx] if idx < len(labels) else None
        kl = klasses[idx] if idx < len(klasses) else None
        comp_label = str(lbl) if lbl is not None else str(kl or "container")
        children.append(
            {
                "bounds": [int(v) for v in b],
                "componentLabel": comp_label,
                "children": [],
            }
        )
    if not children:
        return None

    group_bounds = [
        min(c["bounds"][0] for c in children),
        min(c["bounds"][1] for c in children),
        max(c["bounds"][2] for c in children),
        max(c["bounds"][3] for c in children),
    ]
    return {
        "bounds": group_bounds,
        "componentLabel": "Group",
        "children": children,
    }


def _extract_annotation(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    raw = None
    for key in _ANNOTATION_KEYS:
        if key in row and row[key] is not None:
            raw = row[key]
            break
    if raw is not None:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return None
        if not isinstance(raw, dict):
            return None
        root = (raw.get("activity") or {}).get("root", raw)
        if not isinstance(root, dict) or not isinstance(root.get("bounds"), list):
            return None
        return raw

    root_bounds = row.get("bounds")
    if not isinstance(root_bounds, (list, tuple)) or len(root_bounds) != 4:
        return None
    children: List[Dict[str, Any]] = []
    for ch in row.get("children") or []:
        if isinstance(ch, Mapping):
            node = _build_parquet_group_node(ch)
            if node is not None:
                children.append(node)
    return {
        "bounds": [int(v) for v in root_bounds],
        "componentLabel": str(row.get("klass") or row.get("componentLabel") or "container"),
        "children": children,
    }


def iter_rico_hf_rows(
    dataset_id: str = RICO_HF_DATASET,
    data_file: str = RICO_HF_PARQUET,
) -> Iterable[Mapping[str, Any]]:
    """Stream rows from the Hugging Face RICO semantic-annotations parquet."""
    from datasets import load_dataset

    return load_dataset(
        "parquet",
        data_files=f"hf://datasets/{dataset_id}/{data_file}",
        split="train",
        streaming=True,
    )


def fetch_rico_pairs(
    out_dir: Path = Path("data/rico"),
    limit: int = 100,
    rows: Optional[Iterable[Mapping[str, Any]]] = None,
) -> List[Dict[str, str]]:
    """
    Save up to `limit` paired RICO screenshots and JSON annotations under `out_dir`,
    returning and writing `manifest.json`.
    """
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    ann_dir = out_dir / "semantic_annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    source_rows = rows if rows is not None else iter_rico_hf_rows()
    manifest: List[Dict[str, str]] = []
    t0 = time.monotonic()
    print(f"[fetch_rico_pairs] Streaming up to {limit} paired RICO samples...", flush=True)

    for row in source_rows:
        if len(manifest) >= limit:
            break
        img = _extract_image(row)
        ann = _extract_annotation(row)
        if img is None or ann is None or parse_rico_dict(ann) is None:
            continue

        idx = len(manifest)
        sample_id = f"{idx:04d}"
        img_path = images_dir / f"{sample_id}.png"
        ann_path = ann_dir / f"{sample_id}.json"

        img.save(img_path, format="PNG")
        ann_path.write_text(json.dumps(ann), encoding="utf-8")

        manifest.append(
            {
                "id": sample_id,
                "image": str(img_path),
                "annotation": str(ann_path),
            }
        )
        if len(manifest) == 1 or len(manifest) % 10 == 0 or len(manifest) == limit:
            print(
                f"[fetch_rico_pairs] Saved {len(manifest)}/{limit} samples ({time.monotonic() - t0:.1f}s elapsed)",
                flush=True,
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch paired RICO screenshots and annotations from Hugging Face."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/rico"))
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    manifest = fetch_rico_pairs(out_dir=args.out_dir, limit=args.limit)
    print(f"Saved {len(manifest)} paired RICO samples to {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
