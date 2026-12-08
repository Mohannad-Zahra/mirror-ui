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
| `UnexpectedToken` **and** the source has a comma between JSX attributes | `<a b="1", c="2">` | **auto-fixable** |
| `UnexpectedToken` otherwise | `{1+1</div>` | **needs model** |
| `FileReadError` | the file does not exist | **unrecoverable** — never sent to the model |
| anything unknown | a future Babel code | **needs model** (never guess) |

Two assumptions in the issue text do not survive contact with the parser, so they are handled here:

- **Missing semicolons are not errors.** JavaScript inserts them, Babel stays silent, so there is
  nothing to auto-fix. Only the trailing-comma case is a real auto-fix.
- **A trailing comma is reported as a generic `UnexpectedToken`.** The reason code cannot classify
  it, so the classifier inspects the source: braces are counted *inside a JSX tag only* (the braces
  of the enclosing function body are not attribute syntax and hide every comma), strings are
  skipped, and commas inside `{...}` expression containers are left alone.

## Auto-fix

`fix_attribute_commas()` replaces an attribute comma with a **space**: dropping it produces
`className="p-4"id="x"`, which does not parse either. Multi-line tags keep their line breaks.
Everything else is left untouched, and every auto-fix is **re-validated** rather than assumed.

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
