"""
Opt-in live end-to-end test calling a hosted Qwen2-VL-7B Space + real PaddleOCR.

Run with:
    MIRROR_UI_REMOTE_E2E=1 pytest -m remote -s tests/test_e2e_remote.py
"""

import os
from pathlib import Path

import pytest

from src.codegen.ingestion import ingest_ui_tree
from src.vision.pipeline import run_pipeline
from src.vision.stage2a_vlm import Qwen2VLInference

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.remote
@pytest.mark.skipif(
    os.environ.get("MIRROR_UI_REMOTE_E2E") != "1",
    reason="Set MIRROR_UI_REMOTE_E2E=1 to run live remote Qwen2-VL e2e test",
)
def test_live_remote_qwen2vl_end_to_end(tmp_path):
    vlm = Qwen2VLInference(use_remote=True)
    out = run_pipeline(
        str(FIXTURES / "cards_page.png"),
        output_dir=str(tmp_path / "remote_out"),
        vlm_engine=vlm,
        save_debug_image=True,
    )
    doc = ingest_ui_tree(out["uir_path"])
    assert doc["image_dimensions"] == {"width": 1600, "height": 1000}
