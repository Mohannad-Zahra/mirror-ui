# JSX validation and repair (ISSUE-035 / ISSUE-036)

`src/codegen/syntax_gate.py` is loop #1's gate: it runs `tools/babel_validate.js` over the files the
fan-out generated, fixes what a string edit can fix, and says what needs the model.

```
generated files ──▶ babel_validate.js ──▶ classify ──▶ auto-fix ──▶ re-validate
                                    │                        │
                                    │                        └─▶ status=auto_fixed
                                    └─▶ needs_model ──▶ RepairAgent (#37) ──▶ re-validate
```

## Classify

| Babel reason code | what it means | class |
| --- | --- | --- |
| `MissingClosingTagElement` | `<div><p>x</div>` | **needs model** |
| `UnterminatedJsxContent` | the tag never closes | **needs model** |
| `UnterminatedString` | `className="p-4` | **needs model** |
| `UnexpectedToken` **and** the error's column lands on an attribute comma | `<a b="1", c="2">` | **auto-fixable** |
| `UnexpectedToken` otherwise | `{1+1</div>` | **needs model** |
| `FileReadError` | the file does not exist | **unrecoverable** — never sent to the model |
| anything unknown | a future Babel code | **needs model** (never guess) |

Two assumptions in the issue text do not survive contact with the parser, so they are handled here:

- **Missing semicolons are not errors.** JavaScript inserts them, Babel stays silent, so there is
  nothing to auto-fix. Only the trailing-comma case is a real auto-fix.
- **A trailing comma is reported as a generic `UnexpectedToken`.** The reason code cannot classify
  it, so the classifier inspects the **error's own column**: Babel's `col` is 1-based and points at
  the offending token, so `col - 1` is the comma itself. Measured on @babel/parser 7.x for a comma
  mid-line, a comma at end of line and `<div a="1",>` — all three point exactly at the comma
  (`test_real_babel_points_its_error_at_the_comma` pins it, so a parser upgrade cannot move it
  silently). The comma must also be at tag level: outside strings and outside `{...}`, otherwise
  it belongs to an expression and is left alone.

  Scanning the whole file for "commas at tag level" instead was a **bug that corrupted working
  code**: in `const small = width < 640` the `<` looks like a tag opener, so the commas of
  `const sizes = [1, 2, 3]` were read as attribute separators, deleted, and the broken file was
  handed on to the RepairAgent. `fix_attribute_commas()` now removes **only** the commas the
  errors point at — never "every comma in the file" — and `tests/test_syntax_gate.py` keeps that
  case (`test_a_less_than_comparison_does_not_make_commas_fixable`,
  `test_real_babel_keeps_an_array_next_to_a_less_than_comparison`).
  A structural scan still exists for `fix_attribute_commas(source)` with no errors (the
  `apply_auto_fixes` alias and unit tests), but it is a *guess* and `validate_files` never uses it.

## Auto-fix

`fix_attribute_commas(source, errors)` replaces an attribute comma with a **space**: dropping it
produces `className="p-4"id="x"`, which does not parse either. Multi-line tags keep their line
breaks (the comma was the separator, and a newline is a separator too). Everything else is left
untouched, and every auto-fix is **re-validated** rather than assumed — the fixer removes nothing
the error list did not name.

## Status

Per file: `ok` · `auto_fixed` · `repaired` · `syntax_failed` · `missing` (a `FileReadError`, which is
never sent to the model). For the batch:

| status | meaning | loop action |
| --- | --- | --- |
| `passed` | every file parses | exit |
| `auto_fixed` | a string edit fixed it, re-validated clean | exit |
| `needs_repair` | at least one file needs the model; `repair_payload()` carries the code + errors | RepairAgent (#37) |
| `syntax_failed` | repair attempts exhausted, or no RepairAgent wired | exit, page is not shippable |

`syntax_failed` is deliberately a status and not an exception: a page that cannot be repaired still
has to report *which* file and *which* error, so the pipeline can decide between rendering the rest
or failing the run.

`ValidationOutcome` counts two different things: `rounds` are the validate→fix passes inside one
`validate_files` call, `repair_rounds` are the attempts `run_syntax_loop` made on top of them.
Adding them together (the older `rounds += 1`) made the summary lie.

## What reaches the RepairAgent

`repair_payload()` carries **only repairable** files (`needs_model`). `unrecoverable` means
`FileReadError`: there is no source, so a payload entry would carry `code: ""` and the model would
invent a whole component and "fix" it. `failing()` still lists both (the caller has to know a file
is missing), but a batch with nothing repairable ends in `syntax_failed` instead of looping on an
empty payload.

## ADK: where `syntax_failed` comes from

`JSXValidatorAgent` calls `validate_files()` once per ADK pass, and that call can only ever report
`needs_repair` — it has no attempt counter of its own. Without one, a file the model never fixes
keeps the `LoopAgent` spinning until *its* limit and the last status anyone sees is still
`needs_repair`, so acceptance criterion 4 held only outside ADK.

`advance_status(status, attempts)` fixes that: `needs_repair` bumps `repair_attempts` in session
state, and once `MAX_REPAIR_ATTEMPTS` repairs have been asked for and the file is still broken the
status becomes `syntax_failed` and the pass escalates; any clean pass resets the counter, so the
next page starts fresh. The comparison is `attempts > max_attempts`: the first `needs_repair` pass
is the one that asks for the *first* repair, not a failed attempt — `>=` silently allowed two
repairs where three were configured. It is a plain function in
`syntax_gate.py` precisely so it can be tested without ADK installed
(`test_the_adk_counter_makes_needs_repair_terminal_at_max_attempts`).

`validation_errors` in session state holds the **structured** errors (`line`/`col`/`code`/`message`),
not pre-formatted strings: the RepairAgent needs the position both to point the model at the line
and to keep a fix inside the error's window.

## What the gate does **not** catch

Babel parses these happily, so they are out of scope and must be handled elsewhere:

| source | problem | handled by |
| --- | --- | --- |
| empty file | no component at all | fan-out assembly warnings |
| no `export default` | import resolves to `undefined` | `fanout.ensure_default_export()` |
| `class=` instead of `className` | React warns, renders wrong | a semantic pass (not this issue) |
| `style="color:red"` | React rejects the prop type at render | a semantic pass (not this issue) |

## Usage

```python
from src.codegen.syntax_gate import validate_files, run_syntax_loop

outcome = await validate_files(result.files)          # auto-fix + classify
if outcome.needs_repair:
    payload = outcome.repair_payload()                # {path: {code, errors, messages}}

# with the repair agent plugged in (ISSUE-036):
outcome = await run_syntax_loop(result.files, repair, max_iterations=3)
```

In ADK, `JSXValidatorAgent` reads `codegen_files` from session state, writes back the fixed content,
stores `validation_status`, and escalates only on a terminal status so a `LoopAgent` gives
`RepairAgent` its turn.

---

# RepairAgent (ISSUE-036 / GitHub #37)

`src/codegen/repair.py` is the model half of the loop: it takes the failing file plus its exact
Babel errors, asks for a minimal fix, and refuses anything that looks like a rewrite.

```python
from src.codegen.repair import make_repair
from src.codegen.syntax_gate import run_syntax_loop

outcome = await run_syntax_loop(files, make_repair(lambda role: chat_for(router, role)),
                                max_iterations=MAX_REPAIR_ATTEMPTS)
```

## Prompt

The file is shown **with line numbers** (`4|       <p>expensive`), so `line 4, col 6` in the error
list is unambiguous, and the model is told to return the file without them. The system prompt is
blunt about scope:

> Fix ONLY the errors listed. Change nothing else: no renaming, no reformatting, no new imports, no
> comments, no "improvements". Keep every line that is not implicated by an error byte-identical.

The reply goes through `clean_model_output()` (fences, prose) and `strip_line_numbers()` (models
echo the numbering surprisingly often).

## Three guards

| guard | rejects when | why |
| --- | --- | --- |
| unchanged | the reply is the same file | a failed attempt, not a repair |
| too much change | the repair rewrote more than `max(30% of the lines, 3 lines)` | acceptance criterion 2: a repair that rewrites the component is not a repair |
| out of scope (`enforce_window=True`) | a changed line is further than `window` (3) lines from any reported error | stops a "fix" that quietly restyles the component |

How much the repair changed is measured as `changed_extent()`: for every changed block, the longer
of the two sides. Counting only original lines made an insertion cost one line whatever its size,
so a model could paste twelve new lines into a 23-line file, score 0.04 and pass. The *window*
check still speaks original line numbers (a line the model added has none).

The percentage is the intent, but it needs a floor: fan-out produces many 3–6 line leaf
components, where a single changed line is already 33% — a correct one-line fix was rejected.
`change_allowance()` returns `max(30% of the lines, MIN_CHANGED_LINES = 3)`.

A rejected reply is **not applied**; it counts as a failed attempt, so a model that keeps rewriting
the file ends in `status="syntax_failed"` rather than shipping a page nobody reviewed.

## Model

`make_repair(chat_for_role, role="repair")` uses the `repair` routing role from ISSUE-032 — the 7B
on `--profile benchmark`, the 3B on `--profile laptop`. No tool calls: the router refuses to build a
tool-calling payload, and the prompt asks for plain text.

## ADK

`RepairAgent` reads `validation_errors` (structured: `line`/`col`/`code`/`message`) and `codegen_files` from session state, applies the accepted
repairs, and leaves the session open so `JSXValidatorAgent` runs again in the same `LoopAgent`
iteration. `build_repair_agent(chat_for_role)` binds the model seam, since ADK builds agents from
the class and a pydantic field cannot hold a callable.
