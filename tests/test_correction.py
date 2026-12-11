"""
Tests for ISSUE-042 (GitHub #43): CorrectionPlannerAgent + TargetedCorrectionAgent.

The model is faked everywhere except the prompt-shape assertions. What is under test is the contract
around it, because that is what decides whether the loop converges or quietly rots the page:

  * the accept is Python's (`decide`), not the model's, and a `None` score is never an accept;
  * a brief that names no node id from the diff never reaches the correction agent;
  * only the files the targets name are ever sent to the model, so a passing component comes back
    byte-identical — as a property of the code path, not of the reply;
  * the loop stops at `max_iterations`, and the files it returns are the best-scoring snapshot even
    when a later iteration was worse.
"""

import asyncio

import pytest

from src.codegen.correction import (DEFAULT_MAX_ITERATIONS, DEFAULT_THRESHOLD, MAX_TARGETS,
                                    STATE_BEST_FILES, STATE_BEST_SCORE, STATE_CORRECTION_STOP,
                                    BestCandidate, Target, brief_names_a_target, build_planner_prompt,
                                    build_rewrite_prompt, decide, describe_delta, deterministic_brief,
                                    exit_condition, node_paths, plan_correction, rewrite_targets,
                                    run_correction_loop, targets_from_state)

UI_TREE = {
    "id": "root", "component_name": "App", "type": "screen",
    "children": [
        {"id": "header", "component_name": "Header", "type": "text", "children": []},
        {"id": "cta", "component_name": "Cta", "type": "button", "children": []},
    ],
}
NAMES = {"root": "App", "header": "Header", "cta": "Cta"}
FILES = {
    "src/App.jsx": "export default function App() {\n  return <Header />;\n}\n",
    "src/components/Header.jsx": "export default function Header() {\n  return <h1>hi</h1>;\n}\n",
    "src/components/Cta.jsx": "export default function Cta() {\n  return <button>go</button>;\n}\n",
}


def stale(score):
    """A scored iteration that still has one node worth correcting."""
    return visual_state(score, discrepancies=[delta("header", 0.4, dy=0.4)])


def scenario(coro):
    return asyncio.run(coro)


def delta(node, magnitude, **axes):
    return {"node_id": node, "magnitude": magnitude, "iou": 0.2, "dx": 0.0, "dy": 0.0,
            "dw": 0.0, "dh": 0.0, **axes}


def visual_state(score, *, discrepancies=(), missing=(), extra=()):
    return {"visual_composite": score, "visual_accept": score >= DEFAULT_THRESHOLD,
            "visual_discrepancies": list(discrepancies),
            "visual_missing_nodes": list(missing),
            "visual_extra_nodes": list(extra)}


# --- the decision -------------------------------------------------------------

def test_a_score_at_the_threshold_is_an_accept():
    assert decide(0.85) == "accept"
    assert decide(0.8499) == "revise"


def test_no_score_is_never_an_accept():
    """A missing render is not a perfect one: `None` must not compare as `>= threshold`."""
    assert decide(None) == "revise"


def test_the_exit_condition_reads_the_recorded_decision():
    assert exit_condition({"correction_decision": "accept"}) is True
    assert exit_condition({"correction_stop_reason": "accepted"}) is True
    assert exit_condition({"correction_decision": "revise"}) is False


# --- what to fix --------------------------------------------------------------

def test_each_node_maps_to_the_file_fanout_would_have_written():
    paths = node_paths(UI_TREE, NAMES)
    assert paths["root"] == "src/App.jsx"
    assert paths["header"] == "src/components/Header.jsx"


def test_the_missing_node_is_ranked_above_a_moved_one():
    """A component that is not on the page is not a placement problem."""
    state = visual_state(0.4, discrepancies=[delta("cta", 0.9, dx=0.5)],
                         missing=["header"])
    assert [t.node_id for t in targets_from_state(state, component_names=NAMES, ui_tree=UI_TREE)] == \
        ["header", "cta"]


def test_a_node_with_no_component_file_is_not_a_target():
    """The extra element belongs to no UIR node, so there is nothing to aim a rewrite at."""
    state = visual_state(0.3, extra=["banner"])
    assert targets_from_state(state, component_names=NAMES, ui_tree=UI_TREE) == ()


def test_a_rounding_sized_difference_is_not_worth_a_component_rewrite():
    state = visual_state(0.8, discrepancies=[delta("cta", 0.005, dx=0.004)])
    assert targets_from_state(state, component_names=NAMES, ui_tree=UI_TREE) == ()


def test_the_target_count_is_capped():
    many = {"id": "root", "component_name": "App", "children": [
        {"id": f"n{i}", "component_name": f"N{i}", "children": []} for i in range(9)]}
    state = visual_state(0.2, discrepancies=[delta(f"n{i}", 0.5) for i in range(9)])
    targets = targets_from_state(state, component_names={f"n{i}": f"N{i}" for i in range(9)},
                                 ui_tree=many)
    assert len(targets) == MAX_TARGETS


def test_the_reason_carries_the_measured_direction():
    """Numbers the component can act on: '6% too low' rather than 'looks off'."""
    assert describe_delta({"dy": 0.06, "dx": -0.03}) == "6% too low, 3% too left"
    assert describe_delta({"dh": -0.2}) == "20% too short"


# --- the brief ----------------------------------------------------------------

def test_the_computed_brief_names_ids_files_and_says_what_to_leave_alone():
    targets = (Target("header", "src/components/Header.jsx", "40% too low"),)
    brief = deterministic_brief(targets, 0.42)
    assert "header" in brief and "src/components/Header.jsx" in brief
    assert "0.42" in brief and "byte-identical" in brief


def test_a_generic_brief_does_not_name_a_target():
    targets = (Target("header", "src/components/Header.jsx", "40% too low"),)
    assert brief_names_a_target("Make the page closer to the design.", targets) is False
    assert brief_names_a_target("", targets) is False
    assert brief_names_a_target("Move header down 40px.", targets) is True


def test_the_planner_prompt_carries_the_diff_not_the_picture():
    targets = (Target("header", "src/components/Header.jsx", "40% too low"),)
    messages = build_planner_prompt(0.42, targets)
    user = messages[-1]["content"]
    assert "header" in user and "src/components/Header.jsx" in user and "0.42" in user


def test_a_specific_brief_from_the_planner_is_kept():
    async def chat(messages):
        return "Move header down by 40% of its height and widen it 5%."

    plan = scenario(plan_correction(chat, visual_state(0.42, discrepancies=[delta("header", 0.4)]),
                                    component_names=NAMES, ui_tree=UI_TREE))
    assert plan.source == "model"
    assert plan.targets[0].node_id == "header"


def test_a_brief_that_names_no_node_is_replaced_by_the_computed_one():
    """'Make it better' is exactly the instruction that makes the loop rewrite what was right."""
    async def chat(messages):
        return "The page looks different from the design. Please improve it."

    plan = scenario(plan_correction(chat, visual_state(0.42, discrepancies=[delta("header", 0.4)]),
                                    component_names=NAMES, ui_tree=UI_TREE))
    assert plan.source == "template"
    assert "header" in plan.brief
    assert plan.warnings and "named no target" in plan.warnings[0]


def test_a_planner_that_is_down_still_produces_a_usable_brief():
    async def chat(messages):
        raise ConnectionError("model server is gone")

    plan = scenario(plan_correction(chat, visual_state(0.42, discrepancies=[delta("header", 0.4)]),
                                    component_names=NAMES, ui_tree=UI_TREE))
    assert plan.source == "template" and "header" in plan.brief


def test_with_no_mappable_node_the_plan_says_so():
    async def chat(messages):
        raise AssertionError("the planner must not be asked when there is nothing to fix")

    plan = scenario(plan_correction(chat, visual_state(0.2, extra=["banner"]),
                                    component_names=NAMES, ui_tree=UI_TREE))
    assert plan.targets == () and plan.warnings


# --- the rewrite --------------------------------------------------------------

def test_only_the_named_component_is_sent_and_the_others_come_back_identical():
    """Acceptance criterion 3: a passing component file is unchanged."""
    seen = []

    async def chat(messages):
        seen.append(messages[-1]["content"])
        return "export default function Header() {\n  return <h1 style={{marginTop: 24}}>hi</h1>;\n}\n"

    targets = (Target("header", "src/components/Header.jsx", "40% too low"),)
    result = scenario(rewrite_targets(FILES, targets, chat, brief="move header down"))

    assert seen and "Header.jsx" in seen[0] and "Cta" not in seen[0]
    assert set(result.changed) == {"src/components/Header.jsx"}
    assert result.files["src/App.jsx"] == FILES["src/App.jsx"]
    assert result.files["src/components/Cta.jsx"] == FILES["src/components/Cta.jsx"]
    assert "marginTop" in result.files["src/components/Header.jsx"]


def test_a_reply_that_changes_nothing_is_not_a_correction():
    async def chat(messages):
        return FILES["src/components/Header.jsx"]

    result = scenario(rewrite_targets(FILES, (Target("header", "src/components/Header.jsx", "x"),), chat))
    assert result.unchanged and result.rejected["src/components/Header.jsx"].startswith("unchanged")


def test_a_reply_that_lost_the_export_is_refused():
    """The page would stop compiling, and the loop would spend a browser boot to find out."""
    async def chat(messages):
        return "function Header() {\n  return <h1>hi</h1>;\n}\n"

    result = scenario(rewrite_targets(FILES, (Target("header", "src/components/Header.jsx", "x"),), chat))
    assert result.unchanged and "export" in result.rejected["src/components/Header.jsx"]


def test_one_failing_component_does_not_lose_the_others():
    async def chat(messages):
        if "Cta" in messages[-1]["content"]:
            raise TimeoutError("slow model")
        return "export default function Header() {\n  return <h1>A</h1>;\n}\n"

    targets = (Target("header", "src/components/Header.jsx", "x"),
               Target("cta", "src/components/Cta.jsx", "y"))
    result = scenario(rewrite_targets(FILES, targets, chat))
    assert set(result.changed) == {"src/components/Header.jsx"}
    assert any("Cta.jsx" in path for path in result.failed)


def test_a_target_with_no_file_is_reported_not_written():
    async def chat(messages):
        raise AssertionError("no file, no prompt")

    result = scenario(rewrite_targets({}, (Target("header", "src/components/Header.jsx", "x"),), chat))
    assert result.unchanged and result.warnings


def test_the_rewrite_prompt_carries_the_problem_and_the_whole_file():
    messages = build_rewrite_prompt(Target("header", "src/components/Header.jsx", "40% too low"),
                                    FILES["src/components/Header.jsx"], "brief text")
    user = messages[-1]["content"]
    assert "40% too low" in user and "brief text" in user and "export default function Header" in user


# --- best candidate -----------------------------------------------------------

def test_the_best_candidate_survives_a_regression():
    """Acceptance criterion 5."""
    best = BestCandidate()
    best.offer(0.70, 1, {"a": "one"})
    best.offer(0.55, 2, {"a": "two"})
    assert best.score == 0.70 and best.files == {"a": "one"} and best.iteration == 1


def test_a_repeat_score_keeps_the_earlier_candidate():
    best = BestCandidate()
    best.offer(0.70, 1, {"a": "one"})
    assert best.offer(0.70, 2, {"a": "two"}) is False
    assert best.files == {"a": "one"}


def test_a_missing_score_never_becomes_the_best_candidate():
    best = BestCandidate()
    assert best.offer(None, 1, {"a": "x"}) is False
    assert best.found is False


# --- the loop -----------------------------------------------------------------

def test_an_accepted_score_ends_the_loop_without_a_single_model_call():
    """Acceptance criterion 1."""
    def correct(files, targets):
        raise AssertionError("an accepted candidate must not be corrected")

    result = run_correction_loop(FILES, evaluate=lambda f: stale(0.93), correct=correct,
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "accepted" and result.iterations == 1
    assert result.files == FILES and result.best.accepted is True


def test_a_revise_then_accept_takes_exactly_two_renders():
    scores = iter([0.40, 0.95])

    def correct(files, targets):
        out = dict(files)
        out["src/components/Header.jsx"] = "export default function Header() {\n  return <h1>B</h1>;\n}\n"
        from src.codegen.correction import CorrectionResult
        return CorrectionResult(files=out, changed={"src/components/Header.jsx": out["src/components/Header.jsx"]})

    result = run_correction_loop(FILES, evaluate=lambda f: stale(next(scores)), correct=correct,
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "accepted" and result.iterations == 2
    assert "B" in result.files["src/components/Header.jsx"]
    assert [h.decision for h in result.history] == ["revise", "accept"]


def test_the_loop_stops_at_max_iterations_even_if_it_never_accepts():
    """Acceptance criterion 4 — the guard that makes an endless loop impossible."""
    calls = []

    def correct(files, targets):
        from src.codegen.correction import CorrectionResult
        calls.append(1)
        out = dict(files)
        out["src/components/Header.jsx"] = f"export default function Header() {{ return <h1>{len(calls)}</h1>; }}\n"
        return CorrectionResult(files=out, changed={"src/components/Header.jsx": out["src/components/Header.jsx"]})

    result = run_correction_loop(FILES, evaluate=lambda f: stale(0.30),
                                 correct=correct, max_iterations=3,
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "max_iterations"
    assert result.iterations == 3 and len(calls) == 2  # the third render is not corrected
    assert result.accepted is False


def test_a_correction_that_changed_nothing_stops_the_loop():
    """Another render would photograph the same page: stop instead of spending a browser boot."""
    from src.codegen.correction import CorrectionResult

    result = run_correction_loop(FILES, evaluate=lambda f: stale(0.30),
                                 correct=lambda files, targets: CorrectionResult(files=dict(files)),
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "no_change" and result.iterations == 1


def test_nothing_to_fix_is_a_stop_not_a_generic_instruction():
    result = run_correction_loop(FILES, evaluate=lambda f: visual_state(0.30, extra=["banner"]),
                                 correct=lambda files, targets: pytest.fail("nothing to correct"),
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "nothing_to_fix"


def test_the_files_returned_are_the_best_iteration_not_the_last():
    """Acceptance criterion 5, end to end: iteration 2 wins even though iteration 3 ran."""
    scores = iter([0.40, 0.80, 0.50])
    from src.codegen.correction import CorrectionResult

    def correct(files, targets):
        out = dict(files)
        out["src/components/Header.jsx"] = f"export default function Header() {{ return <h1>v{len(out['src/components/Header.jsx'])}</h1>; }}\n"
        return CorrectionResult(files=out, changed={"src/components/Header.jsx": out["src/components/Header.jsx"]})

    result = run_correction_loop(FILES, evaluate=lambda f: stale(next(scores)), correct=correct,
                                 max_iterations=3, threshold=0.85,
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.best.score == 0.80 and result.best.iteration == 2
    assert result.files == result.best.files
    assert result.stop_reason == "max_iterations"


def test_a_run_of_no_renders_is_not_an_accept_and_keeps_nothing():
    from src.codegen.correction import CorrectionResult
    result = run_correction_loop(FILES, evaluate=lambda f: {"visual_composite": None},
                                 correct=lambda files, targets: CorrectionResult(files=dict(files)),
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "nothing_to_fix" and result.best.found is False


def test_a_zero_iteration_budget_is_a_programming_error():
    with pytest.raises(ValueError):
        run_correction_loop(FILES, evaluate=lambda f: {}, correct=lambda f, t: None, max_iterations=0)


def test_the_loop_result_is_flat_enough_to_serialize():
    result = run_correction_loop(FILES, evaluate=lambda f: visual_state(0.91),
                                 correct=lambda f, t: None, component_names=NAMES, ui_tree=UI_TREE)
    state = result.to_state()
    assert state[STATE_BEST_SCORE] == 0.91
    assert state[STATE_BEST_FILES] == FILES
    assert state[STATE_CORRECTION_STOP] == "accepted"
    import json
    json.dumps(state)


def test_a_reply_that_drops_an_import_is_refused():
    """The quiet way a rewrite deletes a component it was never asked about.

    The page still compiles, so nothing complains — the next iteration just reports that node as
    `missing` and the brief after that aims a correction at a component that was never wrong.
    """
    app = ('import Hero from "./components/Hero";\n'
           'import Footer from "./components/Footer";\n\n'
           'export default function App() {\n  return <div><Hero /><Footer /></div>;\n}\n')

    async def chat(messages):
        return ('import Hero from "./components/Hero";\n'
                'export default function App() {\n  return <div><Hero /></div>;\n}\n')

    result = scenario(rewrite_targets({"src/App.jsx": app},
                                      (Target("root", "src/App.jsx", "5% too low"),), chat))
    assert result.unchanged
    assert "dropped import" in result.rejected["src/App.jsx"]


def test_an_import_that_was_only_reordered_is_not_a_loss():
    """The guard must not refuse a legitimate rewrite: same specifiers, different order."""
    async def chat(messages):
        return ('import Footer from "./components/Footer";\n'
                'import Hero from "./components/Hero";\n\n'
                'export default function App() {\n  return <div><Footer /><Hero /></div>;\n}\n')

    app = ('import Hero from "./components/Hero";\nimport Footer from "./components/Footer";\n\n'
           'export default function App() {\n  return <div><Hero /><Footer /></div>;\n}\n')
    result = scenario(rewrite_targets({"src/App.jsx": app},
                                      (Target("root", "src/App.jsx", "5% too low"),), chat))
    assert set(result.changed) == {"src/App.jsx"}


def test_a_model_that_never_answered_is_not_reported_as_no_change():
    """`no_change` claims the loop converged; an outage is not convergence."""
    async def chat(messages):
        raise ConnectionError("model server is gone")

    targets = (Target("header", "src/components/Header.jsx", "40% too low"),)
    result = scenario(rewrite_targets(FILES, targets, chat))
    assert result.unchanged and result.failed
    assert result.all_failed(targets) is True


def test_the_loop_says_correction_failed_when_every_call_failed():
    async def chat(messages):
        raise ConnectionError("model server is gone")

    def correct(files, targets):
        return scenario(rewrite_targets(files, targets, chat))

    result = run_correction_loop(FILES, evaluate=lambda f: stale(0.30), correct=correct,
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "correction_failed"


def test_a_rejected_reply_is_still_no_change_not_a_failure():
    """A vague or no-op reply is the model working and saying nothing useful — that is `no_change`."""
    async def chat(messages):
        return FILES["src/components/Header.jsx"]

    def correct(files, targets):
        return scenario(rewrite_targets(files, targets, chat))

    result = run_correction_loop(FILES, evaluate=lambda f: stale(0.30), correct=correct,
                                 component_names=NAMES, ui_tree=UI_TREE)
    assert result.stop_reason == "no_change"
