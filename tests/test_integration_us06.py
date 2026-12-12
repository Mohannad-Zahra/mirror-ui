"""
Story-level integration test for US-06 (GitHub #59): render the generated page, score it against
the profile, correct only the failing components, and emit the best candidate.

The two BDD scenarios of the story are walked end to end over the real stage functions:

* Scenario 1 — a syntax-cleared page is rendered at the source viewport, scored, and the failing
  region is reported as a UIR node id.
* Scenario 2 — a score below the threshold becomes a targeted correction limited to the named
  component, the render stage refuses a page that has not passed its syntax gate again, and the
  highest-scoring candidate is what gets assembled.

No browser, node or model is involved: the screenshot is a synthetic image written at the profile's
size, and the comparison runs the real metric ensemble on it. The ADK wiring of these same stages
is pinned by the per-agent tests (test_browser_render_agent.py, test_visual_comparison_agent.py,
test_correction_agent.py, test_assembly_agent.py), which need google-adk; the iteration cap itself
lives in CorrectionPlannerAgent and is pinned there.
"""

from pathlib import Path
from typing import Any, Dict, Mapping

import pytest
from PIL import Image

from src.codegen.assembly import assemble, choose_candidate
from src.codegen.browser_render import may_render, viewport_from_image
from src.codegen.correction import (DEFAULT_THRESHOLD, decide, exit_condition,
                                    targets_from_state)
from src.codegen.syntax_gate import STATUS_FIXED, STATUS_PASSED
from src.codegen.visual_comparison import compare_render

PROFILE_SIZE = (320, 240)
HEADER_BAND = (0, 0, 320, 60)
FOOTER_BAND = (0, 180, 320, 60)

TREE = {
    "id": "page", "type": "container", "component_name": "App",
    "image_dimensions": {"width": PROFILE_SIZE[0], "height": PROFILE_SIZE[1]},
    "bounds": {"x": 0, "y": 0, "w": PROFILE_SIZE[0], "h": PROFILE_SIZE[1]},
    "children": [
        {"id": "header", "type": "header", "component_name": "Header",
         "bounds": {"x": 0, "y": 0, "w": 320, "h": 60}},
        {"id": "footer", "type": "footer", "component_name": "Footer",
         "bounds": {"x": 0, "y": 180, "w": 320, "h": 60}},
    ],
}

COMPONENT_NAMES = {"page": "App", "header": "Header", "footer": "Footer"}

FILES = {
    "src/App.jsx": "import Header from './components/Header';\n"
                   "import Footer from './components/Footer';\n\n"
                   "export default function App() {\n"
                   "  return <div><Header /><Footer /></div>;\n}\n",
    "src/components/Header.jsx": "export default function Header() {\n  return <h1>hi</h1>;\n}\n",
    "src/components/Footer.jsx": "export default function Footer() {\n  return <p>bye</p>;\n}\n",
}

FIXED_FILES = dict(FILES, **{
    "src/components/Footer.jsx": "export default function Footer() {\n"
                                 "  return <p className=\"mt-24\">bye</p>;\n}\n",
})


def write_png(path: Path, size: tuple, bands) -> Path:
    """A white page with one grey band per (box, colour): moving a band changes the pixels."""
    image = Image.new("RGB", size, (255, 255, 255))
    for (x, y, w, h), colour in bands:
        for row in range(y, min(y + h, size[1])):
            for column in range(x, min(x + w, size[0])):
                image.putpixel((column, row), colour)
    image.save(path)
    return path


def loop_state(score: float, **extra: Any) -> Dict[str, Any]:
    """The session state the correction loop runs on, after one scored render."""
    state: Dict[str, Any] = {
        "ui_tree": TREE,
        "component_names": COMPONENT_NAMES,
        "codegen_files": dict(FILES),
        "validation_status": STATUS_PASSED,
        "render_status": "rendered",
        "visual_composite": score,
        "visual_discrepancies": [
            {"node_id": "footer", "magnitude": 0.45, "iou": 0.30,
             "dx": 0.0, "dy": -90.0, "dw": 0.0, "dh": 0.0},
        ],
        "visual_missing_nodes": [],
        "visual_extra_nodes": [],
    }
    state.update(extra)
    return state


# --- Scenario 1 ---------------------------------------------------------------

def test_scenario_1_a_syntax_cleared_page_is_rendered_at_the_source_viewport(tmp_path: Path) -> None:
    """Given syntax-valid source files and the target image, the render is the profile's own size.

    The gate comes first: a page that has not passed its syntax check is never handed to the
    browser, because Vite answers 200 for a page it cannot transform.
    """
    profile = write_png(tmp_path / "profile.png", PROFILE_SIZE,
                        [(HEADER_BAND, (200, 200, 200)), (FOOTER_BAND, (120, 120, 120))])

    assert may_render(STATUS_PASSED) is True
    assert may_render(STATUS_FIXED) is True
    assert may_render("syntax_failed") is False
    assert may_render(None) is False

    assert tuple(viewport_from_image(profile)) == PROFILE_SIZE


def test_scenario_1_the_score_maps_the_failing_region_to_a_uir_node_id(tmp_path: Path) -> None:
    """Given the render, the comparison scores it and names the node that is wrong, not "the page"."""
    bands = [(HEADER_BAND, (200, 200, 200)), (FOOTER_BAND, (120, 120, 120))]
    profile = write_png(tmp_path / "profile.png", PROFILE_SIZE, bands)
    # The header is reproduced; the footer band landed 90px too high.
    shot = write_png(tmp_path / "shot.png", PROFILE_SIZE,
                     [(HEADER_BAND, (200, 200, 200)), ((0, 90, 320, 60), (120, 120, 120))])

    render_boxes = {"header": {"x": 0, "y": 0, "w": 320, "h": 60},
                    "footer": {"x": 0, "y": 90, "w": 320, "h": 60}}
    result = compare_render(TREE, shot, render_boxes, input_image=profile,
                            render_size=PROFILE_SIZE, decide=False)

    assert 0.0 <= result.composite <= 1.0
    assert result.warnings == (), "a render at the source size must not be stretched"

    # The moved band shares no pixels with where the UIR puts the footer, so it is reported as a
    # node that is absent from the render; either way the report names a UIR node, not "the page".
    named = set(result.matching.missing) | {
        d.node_id for d in result.matching.ranked() if d.loud}
    assert "footer" in named, result.brief()
    assert "header" not in named, result.brief()

    state = result.to_state()
    assert state["visual_composite"] == pytest.approx(round(result.composite, 4))
    assert "footer" in set(state["visual_missing_nodes"]) | {
        d["node_id"] for d in state["visual_discrepancies"]}


# --- Scenario 2 ---------------------------------------------------------------

def test_scenario_2_only_the_implicated_component_is_targeted() -> None:
    """A score under the threshold revises the node that moved, and leaves the rest alone."""
    state = loop_state(0.42)

    assert decide(state["visual_composite"], DEFAULT_THRESHOLD) == "revise"

    targets = targets_from_state(state)
    assert [target.node_id for target in targets] == ["footer"]
    assert targets[0].path == "src/components/Footer.jsx"
    assert all("Header" not in target.path for target in targets)


def test_scenario_2_a_corrected_page_is_re_gated_before_it_is_rendered_again() -> None:
    """Syntax is re-checked before the re-render: a correction that breaks the page stops there."""
    assert may_render(STATUS_PASSED) is True
    assert may_render("needs_repair") is False


def test_scenario_2_the_best_candidate_across_iterations_is_the_one_emitted(tmp_path: Path) -> None:
    """Two iterations: the first revises, the second is accepted, and iteration 2 is what is written."""
    emitted: Mapping[str, Any] = {}
    files = dict(FIXED_FILES)
    for number, score in ((1, 0.42), (2, 0.91)):
        expected = decide(score, DEFAULT_THRESHOLD)
        if expected == "revise":
            state = loop_state(score, correction_iterations=number,
                               correction_decision="revise")
            continue
        state = loop_state(score, correction_iterations=number, correction_decision="accept",
                           correction_stop_reason="accepted",
                           best_files=dict(files), best_score=score, best_iteration=number,
                           best_accepted=True)
        emitted = state
        assert exit_condition(state) is True
        break

    assert expected == "accept"
    assert emitted["correction_iterations"] == 2

    chosen = choose_candidate(emitted)
    assert chosen.source == "best"
    assert chosen.score == pytest.approx(0.91)
    assert chosen.iteration == 2
    assert chosen.accepted is True
    assert chosen.files["src/components/Footer.jsx"] == files["src/components/Footer.jsx"]

    result = assemble(emitted, str(tmp_path / "out"), write=False)
    assert result.exit_code == 0
    assert result.report["best_score"] == pytest.approx(0.91)
    assert result.report["best_iteration"] == 2
    assert result.report["accepted"] is True
    assert result.report["candidate_source"] == "best"
    assert "Footer" in result.report["components_generated"]


def test_scenario_2_a_run_that_never_accepts_still_emits_its_best_iteration(tmp_path: Path) -> None:
    """Bounded by the iteration cap: the best of a rejected run is emitted, and the report says so."""
    cap = 3
    scores = [0.30, 0.55, 0.70]
    assert len(scores) == cap

    best_score = max(scores)
    best_iteration = scores.index(best_score) + 1
    for score in scores:
        assert decide(score, DEFAULT_THRESHOLD) == "revise"

    state = loop_state(scores[-1], correction_iterations=cap, correction_decision="revise",
                       correction_stop_reason="max_iterations",
                       best_files=dict(FILES), best_score=best_score,
                       best_iteration=best_iteration, best_accepted=False)

    assert exit_condition(state) is False, "a rejected run is ended by the cap, not by an accept"

    chosen = choose_candidate(state)
    assert chosen.source == "best"
    assert chosen.score == pytest.approx(0.70)
    assert chosen.iteration == 3
    assert chosen.accepted is False

    result = assemble(state, str(tmp_path / "out"), write=False)
    assert result.report["best_score"] == pytest.approx(0.70)
    assert result.report["stop_reason"] == "max_iterations"
    assert result.report["accepted"] is False
    assert result.exit_code == 0, "the page compiled at least once, so the run is kept"
