"""
Tests for ISSUE-043 (GitHub #44): OutputAssemblyAgent's two halves — picking the candidate and
writing it.

The interesting failures here are not "did it write a file":
  * it must write iteration 2's code when iteration 3 scored worse (acceptance criterion 1);
  * a path from the model must not be able to write outside the output directory;
  * `exit_code` must mean "the pipeline produced compiling JSX", not "the disk worked";
  * the report must exist and say which candidate it describes, even when the run failed.
"""

import json
from pathlib import Path

import pytest

from src.codegen.assembly import (DEFAULT_OUTPUT_DIR, REPORT_FILENAME, Candidate, UnsafePath,
                                  assemble, build_report, choose_candidate, components_generated,
                                  compiled_at_least_once, missing_imports, read_report, safe_relative,
                                  target_path)

APP = 'import Hero from "./components/Hero";\nexport default function App() {\n  return <Hero />;\n}\n'
HERO = "export default function Hero() {\n  return <h1>v1</h1>;\n}\n"
HERO_V2 = "export default function Hero() {\n  return <h1>v2</h1>;\n}\n"
HERO_V3 = "export default function Hero() {\n  return <h1>v3</h1>;\n}\n"

ITERATION_1 = {"src/App.jsx": APP, "src/components/Hero.jsx": HERO}
ITERATION_2 = {"src/App.jsx": APP, "src/components/Hero.jsx": HERO_V2}
ITERATION_3 = {"src/App.jsx": APP, "src/components/Hero.jsx": HERO_V3}


# --- which candidate ----------------------------------------------------------

def test_the_best_candidate_is_written_not_the_last_iteration(tmp_path):
    """Acceptance criterion 1: iteration 2 scored best, so iteration 2 is what lands on disk."""
    state = {"best_files": ITERATION_2, "best_score": 0.80, "best_iteration": 2,
             "codegen_files": ITERATION_3, "visual_composite": 0.50,
             "validation_status": "passed", "correction_iterations": 3}
    result = assemble(state, str(tmp_path))
    assert result.files["src/components/Hero.jsx"] == HERO_V2
    assert (tmp_path / "src/components/Hero.jsx").read_text() == HERO_V2
    assert result.report["best_score"] == 0.80 and result.report["best_iteration"] == 2


def test_without_a_loop_the_current_files_are_written_and_the_report_says_so():
    state = {"codegen_files": ITERATION_1, "validation_status": "passed"}
    candidate = choose_candidate(state)
    assert candidate.source == "current" and candidate.files == ITERATION_1


def test_the_best_candidate_wins_over_the_current_one_when_both_exist():
    candidate = choose_candidate({"best_files": ITERATION_2, "best_score": 0.8,
                                  "codegen_files": ITERATION_3})
    assert candidate.source == "best" and candidate.files == ITERATION_2


# --- paths --------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["../evil.jsx", "/etc/passwd", "C:\\Windows\\x.jsx",
                                 "src/../../evil.jsx", ""])
def test_a_path_that_leaves_the_output_directory_is_refused(bad):
    with pytest.raises(UnsafePath):
        safe_relative(bad)


def test_a_backslash_separator_is_normalised_not_trusted():
    assert safe_relative("src\\components\\Hero.jsx") == "src/components/Hero.jsx"


def test_nothing_is_written_outside_the_output_directory(tmp_path):
    inner = tmp_path / "out"
    state = {"codegen_files": {"../escaped.jsx": "boom", "src/App.jsx": APP},
             "validation_status": "passed"}
    result = assemble(state, str(inner))
    assert not (tmp_path / "escaped.jsx").exists()
    assert result.exit_code == 1 and result.errors
    assert (inner / "src/App.jsx").exists()


def test_target_path_refuses_a_symlink_style_escape(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(UnsafePath):
        target_path(str(tmp_path / "out"), "../outside.jsx")


# --- the exit code ------------------------------------------------------------

def test_a_compiled_page_exits_zero(tmp_path):
    """Acceptance criterion 3, positive half."""
    result = assemble({"codegen_files": ITERATION_1, "validation_status": "auto_fixed"}, str(tmp_path))
    assert result.exit_code == 0 and result.report["exit_code"] == 0


def test_a_render_implies_a_compile_even_if_the_status_moved_on():
    assert compiled_at_least_once({"render_status": "rendered"}) is True
    assert compiled_at_least_once({"validation_status": "syntax_failed"}) is False
    assert compiled_at_least_once({}) is False


def test_a_page_that_never_compiled_still_writes_but_exits_one(tmp_path):
    result = assemble({"codegen_files": ITERATION_1, "validation_status": "syntax_failed"}, str(tmp_path))
    assert result.exit_code == 1
    assert (tmp_path / "src/App.jsx").exists()
    assert read_report(str(tmp_path))["exit_code"] == 1


def test_no_files_at_all_is_a_failure_not_an_empty_success(tmp_path):
    result = assemble({"validation_status": "passed"}, str(tmp_path))
    assert result.exit_code == 1 and result.errors
    assert json.loads((tmp_path / REPORT_FILENAME).read_text())["exit_code"] == 1


# --- the report ---------------------------------------------------------------

def test_the_report_has_the_four_required_keys(tmp_path):
    """Acceptance criterion 2."""
    state = {"codegen_files": ITERATION_1, "validation_status": "passed",
             "correction_iterations": 3, "best_score": None}
    assemble(state, str(tmp_path))
    report = read_report(str(tmp_path))
    for key in ("best_score", "total_iterations", "components_generated", "exit_code"):
        assert key in report
    assert report["total_iterations"] == 3
    assert report["components_generated"] == ["App", "Hero"]


def test_the_report_is_written_next_to_the_code_not_in_the_repository(tmp_path):
    result = assemble({"codegen_files": ITERATION_1, "validation_status": "passed"}, str(tmp_path))
    assert result.report_path == str(Path(tmp_path) / REPORT_FILENAME)
    assert Path(result.report_path).is_file()


def test_the_report_lists_the_files_actually_written(tmp_path):
    result = assemble({"codegen_files": ITERATION_1, "validation_status": "passed"}, str(tmp_path))
    assert result.report["files"] == ["src/App.jsx", "src/components/Hero.jsx"]
    assert sorted(result.written) == result.report["files"]


def test_a_dry_run_reports_without_writing(tmp_path):
    result = assemble({"codegen_files": ITERATION_1, "validation_status": "passed"},
                      str(tmp_path / "never"), write=False)
    assert result.report["exit_code"] == 0
    assert not (tmp_path / "never").exists()


# --- imports ------------------------------------------------------------------

def test_every_component_app_imports_is_written(tmp_path):
    """Acceptance criterion 4."""
    result = assemble({"codegen_files": ITERATION_1, "validation_status": "passed"}, str(tmp_path))
    assert result.report["missing_imports"] == []
    assert (tmp_path / "src/components/Hero.jsx").is_file()


def test_an_import_with_no_file_is_reported(tmp_path):
    broken = {"src/App.jsx": 'import Gone from "./components/Gone";\nexport default function App() { return <Gone />; }\n'}
    result = assemble({"codegen_files": broken, "validation_status": "passed"}, str(tmp_path))
    assert result.report["missing_imports"] == ["./components/Gone"]
    assert result.warnings and "not generated" in result.warnings[0]


def test_react_is_not_reported_as_a_missing_file():
    assert missing_imports({"src/App.jsx": 'import { useState } from "react";\n'}) == []


def test_the_components_list_is_the_component_names_not_the_paths():
    assert components_generated({"src/App.jsx": "", "src/components/Hero.jsx": "",
                                 "codegen_report.json": "{}"}) == ["App", "Hero"]


def test_build_report_is_pure_and_has_no_timestamp():
    """A report with a clock in it cannot be compared between runs."""
    report = build_report(Candidate(ITERATION_1, 0.8, 2, "best", True), {}, written=["src/App.jsx"],
                          missing=[], exit_code=0)
    assert "generated_at" not in report and report["candidate_source"] == "best"


def test_the_default_output_directory_is_not_the_repository_root():
    assert DEFAULT_OUTPUT_DIR.split("/")[0] == "out"


def test_the_state_keys_are_the_ones_the_loop_writes():
    """`assembly` spells the keys out to stay independent; this is what stops them drifting."""
    try:
        from src.codegen import correction
    except ImportError:  # a tree without ISSUE-042: nothing to compare against
        pytest.skip("the correction loop is not present")
    from src.codegen import assembly
    assert assembly.STATE_BEST_FILES == correction.STATE_BEST_FILES
    assert assembly.STATE_BEST_SCORE == correction.STATE_BEST_SCORE
    assert assembly.STATE_CORRECTION_ITERATIONS == correction.STATE_CORRECTION_ITERATIONS
    assert assembly.STATE_CORRECTION_STOP == correction.STATE_CORRECTION_STOP


def test_imports_are_resolved_from_the_shell_that_imports_them(tmp_path):
    """A shell under `src/pages/` resolves `./components/Hero` inside `src/pages/`, not in `src/`."""
    files = {"src/pages/App.jsx": 'import Hero from "./components/Hero";\n',
             "src/pages/components/Hero.jsx": "export default function Hero() { return null; }\n"}
    assert missing_imports(files) == []


def test_an_import_that_points_at_the_wrong_directory_is_still_reported():
    files = {"src/pages/App.jsx": 'import Hero from "./components/Hero";\n'}
    assert missing_imports(files) == ["./components/Hero"]


def test_one_unwritable_file_does_not_lose_the_rest_or_the_report(tmp_path):
    """`src/App.jsx` existing as a directory is a real Windows failure, not a hypothetical."""
    (tmp_path / "src" / "App.jsx").mkdir(parents=True)
    result = assemble({"codegen_files": {"src/App.jsx": APP, "src/components/Hero.jsx": HERO},
                       "validation_status": "passed"}, str(tmp_path))
    assert result.exit_code == 1 and result.errors
    assert (tmp_path / "src/components/Hero.jsx").read_text() == HERO
    assert read_report(str(tmp_path))["exit_code"] == 1


def test_two_keys_for_one_file_keep_the_first_and_say_so(tmp_path):
    result = assemble({"codegen_files": {"src/App.jsx": "first", "src/./App.jsx": "second"},
                       "validation_status": "passed"}, str(tmp_path))
    assert (tmp_path / "src/App.jsx").read_text() == "first"
    assert result.warnings and "name" in result.warnings[0]


def test_an_output_directory_that_cannot_be_created_is_reported_not_raised(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("i am not a directory")
    result = assemble({"codegen_files": {"src/App.jsx": APP}, "validation_status": "passed"},
                      str(blocker / "out"))
    assert result.exit_code == 1 and result.errors and result.written == []
