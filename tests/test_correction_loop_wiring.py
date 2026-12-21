"""Mocked end-to-end tests for Phase 5 tiered correction loop and CLI/helper wiring."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import run_codegen_pipeline
from src.codegen.correction import (
    CorrectionResult,
    Iteration,
    Target,
    apply_deterministic_patches,
    node_paths,
    run_correction_loop_async,
)
from src.evaluation import _pipeline2_helper


def _sample_uir_doc():
    return {
        "schema_version": "1.0",
        "modality": "screenshot",
        "image_dimensions": {"width": 1280, "height": 800},
        "root": {
            "id": "root",
            "type": "container",
            "bounds": {"x": 0, "y": 0, "w": 1280, "h": 800},
            "direction": "column",
            "children": [
                {
                    "id": "card_1",
                    "type": "card",
                    "parent_id": "root",
                    "bounds": {"x": 40, "y": 40, "w": 400, "h": 240},
                    "children": [
                        {
                            "id": "btn_save",
                            "type": "button",
                            "parent_id": "card_1",
                            "bounds": {"x": 60, "y": 200, "w": 140, "h": 40},
                            "text": "Save",
                            "style_hints": {"background": "#2563eb"},
                            "children": [],
                        }
                    ],
                },
                {
                    "id": "footer_note",
                    "type": "text_block",
                    "parent_id": "root",
                    "bounds": {"x": 40, "y": 720, "w": 200, "h": 24},
                    "text": "Footer",
                    "children": [],
                },
            ],
        },
    }


def test_node_paths_resolves_inlined_leaves_to_parent_split_file():
    doc = _sample_uir_doc()
    names = {"root": "App", "card_1": "CardOne"}
    paths = node_paths(doc, names)
    assert paths["root"] == "src/App.jsx"
    assert paths["card_1"] == "src/components/CardOne.jsx"
    # Inlined leaf under split card resolves to card file
    assert paths["btn_save"] == "src/components/CardOne.jsx"
    # Inlined leaf directly under root falls back to src/App.jsx
    assert paths["footer_note"] == "src/App.jsx"


def test_apply_deterministic_patches_stretch_bg_text_and_preserves_uir_id():
    doc = _sample_uir_doc()
    visual_context = {
        "nodes": {
            "btn_save": {"text_color": "#ffffff"},
        }
    }
    files = {
        "src/components/CardOne.jsx": (
            'import React from "react";\n'
            "export default function CardOne() {\n"
            '  return (<button data-uir-id="btn_save" className="w-full bg-[#ff0000] text-[#000000]">Save</button>);\n'
            "}\n"
        )
    }
    targets = [
        Target(
            node_id="btn_save",
            path="src/components/CardOne.jsx",
            reason="LAYOUT_HORIZONTAL_STRETCH: rendered width 1280px exceeds reference width 140px",
        )
    ]

    updated, count = apply_deterministic_patches(
        files, targets, visual_context=visual_context, ui_tree=doc
    )
    jsx = updated["src/components/CardOne.jsx"]
    assert count == 1
    assert 'data-uir-id="btn_save"' in jsx
    assert "w-[140px]" in jsx
    assert "w-full" not in jsx
    assert "bg-[#2563eb]" in jsx
    assert "bg-[#ff0000]" not in jsx
    assert "text-[#ffffff]" in jsx


def test_run_correction_loop_async_awaits_correct_and_rolls_back_on_regression():
    async def _run():
        doc = _sample_uir_doc()
        names = {"root": "App", "card_1": "CardOne"}
        files_v1 = {
            "src/App.jsx": "export default function App() { return <div data-uir-id=\"root\" />; }\n",
            "src/components/CardOne.jsx": "export default function CardOne() { return <div data-uir-id=\"card_1\" className=\"p-2\" />; }\n",
        }
        files_v2 = dict(files_v1)
        files_v2["src/components/CardOne.jsx"] = "export default function CardOne() { return <div data-uir-id=\"card_1\" className=\"p-4\" />; }\n"

        eval_calls = {"n": 0}
        correct_calls = {"n": 0}

        async def _eval(cand):
            eval_calls["n"] += 1
            if eval_calls["n"] == 1:
                return {
                    "mirror_score": 0.60,
                    "visual_composite": 0.58,
                    "visual_metrics": {"ssim": 0.58},
                    "visual_discrepancies": [
                        {"node_id": "card_1", "magnitude": 0.3, "dx": 0.3, "dy": 0.0, "dw": 0.0, "dh": 0.0}
                    ],
                    "render_is_blank_page": False,
                }
            if eval_calls["n"] == 2:
                # Score regression after correction -> best must remain v1
                return {
                    "mirror_score": 0.40,
                    "visual_composite": 0.40,
                    "visual_metrics": {"ssim": 0.40},
                    "visual_discrepancies": [
                        {"node_id": "card_1", "magnitude": 0.4, "dx": 0.4, "dy": 0.0, "dw": 0.0, "dh": 0.0}
                    ],
                    "render_is_blank_page": False,
                }
            # Blank page on iteration 3 -> must NOT overwrite best
            return {
                "mirror_score": 0.99,
                "visual_composite": 0.99,
                "render_is_blank_page": True,
            }

        async def _correct(curr, targets):
            correct_calls["n"] += 1
            return CorrectionResult(
                files=files_v2,
                changed={"src/components/CardOne.jsx": files_v2["src/components/CardOne.jsx"]},
            )

        res = await run_correction_loop_async(
            files_v1,
            evaluate=_eval,
            correct=_correct,
            component_names=names,
            ui_tree=doc,
            max_iterations=3,
        )
        assert len(res.history) == 3
        assert correct_calls["n"] == 2
        assert res.best.iteration == 1
        assert res.best.score == pytest.approx(0.60)
        assert res.files["src/components/CardOne.jsx"] == files_v1["src/components/CardOne.jsx"]

    asyncio.run(_run())


def test_run_correction_loop_async_handles_render_exceptions_and_validation_failure():
    async def _run():
        doc = _sample_uir_doc()
        names = {"root": "App", "card_1": "CardOne"}
        files = {
            "src/App.jsx": "export default function App() { return <div data-uir-id=\"root\" />; }\n",
            "src/components/CardOne.jsx": "export default function CardOne() { return <div data-uir-id=\"card_1\" />; }\n",
        }
        calls = {"n": 0}

        async def _flaky_eval(_cand):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient playwright crash")
            return {
                "mirror_score": 0.92,
                "visual_composite": 0.90,
                "visual_metrics": {"ssim": 0.90},
                "visual_discrepancies": [],
            }

        res = await run_correction_loop_async(
            files,
            evaluate=_flaky_eval,
            component_names=names,
            ui_tree=doc,
            max_iterations=2,
        )
        assert calls["n"] == 2
        assert res.accepted is True
        assert any("transient playwright crash" in w for w in res.warnings)

        # Compile/syntax validator failure rolls back without accepting
        async def _bad_validator(_cand):
            return SimpleNamespace(status="syntax_failed")

        res_bad = await run_correction_loop_async(
            files,
            evaluate=_flaky_eval,
            validator=_bad_validator,
            component_names=names,
            ui_tree=doc,
            max_iterations=2,
        )
        assert res_bad.accepted is False
        assert res_bad.stop_reason == "no_change"

    asyncio.run(_run())


def test_pipeline2_helper_arm3_arm2_syntax_repairs_and_render_history(tmp_path: Path):
    uir_path = Path("tests/fixtures/uir_samples/01_login_form.json")

    async def _ok_validator(_paths, cwd=None):
        return {}

    # Arm 3: deterministic compiler only, 0 LLM calls
    with patch.object(_pipeline2_helper, "generate_tree", side_effect=AssertionError("should not call generate_tree")):
        res3 = asyncio.run(
            _pipeline2_helper.evaluate_one_uir_async(
                uir_path,
                arm=3,
                use_rag=False,
                use_loops=False,
                render=False,
                validator=_ok_validator,
                work_dir=tmp_path / "arm3",
            )
        )
    assert res3["arm"] == 3
    assert res3["compiled"] is True
    assert (tmp_path / "arm3" / uir_path.stem / "src" / "App.jsx").is_file()

    # Arm 2: invalid JSON patch reply falls back cleanly to unpatched skeleton
    class _FakeRouter:
        def __init__(self, _profile):
            pass

    async def _bad_json_chat(_messages):
        return "not valid json {{"

    fake_syntax = SimpleNamespace(
        status="auto_fixed",
        files={"src/App.jsx": "export default function App() { return <div />; }\n"},
        repair_rounds=2,
    )

    with (
        patch.object(_pipeline2_helper, "LLMRouter", _FakeRouter),
        patch.object(_pipeline2_helper, "chat_for", return_value=_bad_json_chat),
        patch.object(_pipeline2_helper, "run_syntax_loop", return_value=fake_syntax),
    ):
        res2 = asyncio.run(
            _pipeline2_helper.evaluate_one_uir_async(
                uir_path,
                arm=2,
                use_rag=False,
                use_loops=True,
                render=False,
                validator=_ok_validator,
                work_dir=tmp_path / "arm2",
            )
        )
    assert res2["arm"] == 2
    assert res2["compiled"] is True
    assert res2["syntax_repairs"] == 2

    # Render history reads Iteration dataclass attributes directly
    fake_rr = SimpleNamespace(
        ok=True,
        screenshot=tmp_path / "fake.png",
        boxes={"root": {"x": 0, "y": 0, "w": 1280, "h": 800}},
        viewport=(1280, 800),
        console_errors=(),
        rendered_texts=("Login",),
        dom_styles={},
        is_blank_page=False,
        error=None,
        stage="done",
        detail="",
        stderr="",
    )
    fake_rr.screenshot.write_bytes(b"png")

    fake_cmp = SimpleNamespace(
        composite=0.77,
        mirror_score=0.81,
        metrics={"ssim": 0.75, "cw_ssim": 0.79, "clip": 0.80, "elements": 0.82},
        matching=SimpleNamespace(pairs={}, missing=(), extra=()),
        missing_texts=(),
        to_state=lambda: {
            "visual_composite": 0.77,
            "mirror_score": 0.81,
            "stretch_violations": [],
            "visual_metrics": {"ssim": 0.75, "cw_ssim": 0.79, "clip": 0.80, "elements": 0.82},
            "visual_discrepancies": [],
            "visual_missing_nodes": [],
            "visual_extra_nodes": [],
        },
    )

    fake_loop_res = SimpleNamespace(
        files={"src/App.jsx": "export default function App() { return <div />; }\n"},
        history=(
            Iteration(
                index=1,
                score=0.72,
                decision="revise",
                mirror_score=0.74,
                metrics={"ssim": 0.70, "cw_ssim": 0.72, "clip": 0.75},
            ),
            Iteration(
                index=2,
                score=0.81,
                decision="accept",
                mirror_score=0.81,
                metrics={"ssim": 0.75, "cw_ssim": 0.79, "clip": 0.80},
            ),
        ),
    )

    async def _fake_render(*_args, **_kwargs):
        return fake_rr

    async def _fake_loop(*_args, **_kwargs):
        return fake_loop_res

    with (
        patch.object(_pipeline2_helper, "render_page", side_effect=_fake_render),
        patch.object(_pipeline2_helper, "compare_render", return_value=fake_cmp),
        patch.object(_pipeline2_helper, "run_correction_loop_async", side_effect=_fake_loop),
        patch.object(_pipeline2_helper, "viewport_from_image", return_value=(1280, 800)),
        patch.object(_pipeline2_helper, "LLMRouter", _FakeRouter),
        patch.object(_pipeline2_helper, "chat_for", side_effect=lambda _r, role: _pipeline2_helper.build_mock_chat_for_role()(role)),
    ):
        res_hist = asyncio.run(
            _pipeline2_helper.evaluate_one_uir_async(
                uir_path,
                mock_llm=False,
                arm=1,
                use_rag=False,
                use_loops=True,
                render=True,
                validator=_ok_validator,
                work_dir=tmp_path / "hist",
            )
        )
    assert res_hist["iterations"] == 2
    assert len(res_hist["render_history"]) == 2
    assert res_hist["render_history"][0]["iteration"] == 1
    assert res_hist["render_history"][0]["ssim"] == pytest.approx(0.70)
    assert res_hist["render_history"][1]["mirror_score"] == pytest.approx(0.81)


def test_cli_accepts_arm_and_no_correction_flags(tmp_path: Path):
    parser = run_codegen_pipeline.build_parser()
    args = parser.parse_args([
        "--input", "tests/fixtures/uir_samples/01_login_form.json",
        "--arm", "3",
        "--no-correction",
    ])
    assert args.arm == 3
    assert args.no_correction is True

    async def _ok_validator(_paths, cwd=None):
        return {}

    out_dir = tmp_path / "cli_arm3"
    code = run_codegen_pipeline.main(
        [
            "--input", "tests/fixtures/uir_samples/01_login_form.json",
            "--output", str(out_dir),
            "--arm", "3",
            "--no-rag",
            "--no-correction",
            "--no-render",
        ],
        validator=_ok_validator,
    )
    assert code == 0
    assert (out_dir / "src" / "App.jsx").is_file()
