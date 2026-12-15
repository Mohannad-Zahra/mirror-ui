# Render (ISSUE-038 / GitHub #39, ISSUE-053, ISSUE-040 / GitHub #41, ISSUE-041 / GitHub #42)

## The project the generated files live in (ISSUE-053)

The fan-out produces **code, not a project**: `src/App.jsx` + `src/components/*.jsx`. Vite needs a
shell around it, and no render issue owned that shell — which is the quietest failure mode in the
whole pipeline: the page still renders, it is just unstyled, every visual score collapses, and the
correction loop starts "fixing" components that were never broken.

```
tools/react_template/         staged by                       browser gets
├── index.html         ──▶  render_project.stage_project ──▶  tools/.render/
├── package.json                                              ├── index.html
├── vite.config.js                                            ├── package.json
└── src/                                                      ├── vite.config.js
    ├── main.jsx                                              └── src/
    ├── index.css                                                 ├── main.jsx
    └── App.jsx (placeholder)                                     ├── index.css
                                                                  ├── App.jsx      ← generated
                                                                  └── components/  ← generated
```

`stage_project(files, project_dir=None, archive=None)` validates the map and stages it:

| rule | why |
| --- | --- |
| `src/App.jsx` is required | without the page shell there is nothing to render, and a blank screenshot is worse than an error |
| absolute paths and `..` are refused | the file map comes from a model |
| `\` is normalized | Windows paths from a model or a log |
| empty files are refused | Vite renders nothing for them, silently |
| the shell files cannot be overwritten | `index.html`, `package.json`, `vite.config.js`, `src/main.jsx`, `src/index.css` are ours; a model that writes one breaks the page in a way it cannot see |
| the previous stage is cleared first | a component from an earlier attempt must not appear in this iteration's screenshot (tracked in `.mirror-ui-generated.json`, so only generated files are removed) |
| source is written with `newline=""` | a line ending rewritten by Python would make the rendered file differ from the one the syntax gate approved |
| `archive=` copies the iteration's source aside | ISSUE-041 needs it after the next iteration has overwritten the root |

**Why a staged copy rather than a per-attempt project, and why it must sit under `tools/`.**
Measured: a copy of the template at `/tmp/x` fails with `Cannot find package
'@vitejs/plugin-react'`. Plugins and `@import "tailwindcss"` resolve by walking up to
`tools/node_modules`, so a render root outside `tools/` renders **unstyled instead of failing**.
`stage_project()` therefore refuses any root outside `tools/`, and the scratch root is
`tools/.render` (gitignored) rather than the template itself, which keeps the template pristine in
git.

`tools/react_template` is a workspace member of `tools/package.json`, so `npm install` in `tools/`
installs React, Vite and Tailwind exactly once — no `node_modules` is copied per render.

### Tailwind, and why the test reads computed style

Tailwind v4 needs no `tailwind.config.js` and no PostCSS file: `@tailwindcss/vite` is registered in
`tools/react_template/vite.config.js` and `src/index.css` is one line, `@import "tailwindcss"`.
Arbitrary values such as `bg-[#2563eb]` compile with no extra setup. Dependencies resolve from
`tools/node_modules`, so the alias layer that used to live in `vite.preview.config.mjs` is gone.

"It looks styled" is not evidence, so `tests/test_render_project.py` renders
`<div className="p-4 bg-red-500">` and asks Chromium:

| measured | value |
| --- | --- |
| `paddingTop` for `p-4` | `16px` |
| `font-size` for `text-2xl` | `24px` |
| `bg-red-500` | `oklch(0.637 0.237 25.331)` → `rgb(251, 44, 54)` |

Tailwind v4's palette is OKLCH and differs from v3 (`red-500` used to be `rgb(239, 68, 68)`), so the
assertion is "opaque red", not a hex constant — a palette revision must not fail the suite.

**The render root is gitignored, and Tailwind skips ignored paths.** `tools/.render/` is in
`tools/.gitignore`, so a scanner that honours `.gitignore` would never see the generated components
and would render them unstyled — silently. Measured: it does not happen today (`tracking-[3px]`,
which appears **only** in a generated component inside `tools/.render`, compiles to 3px), and
`tests/test_render_project.py` now stages into that same root to keep it that way. `src/index.css`
also declares `@source "."` so the scan no longer depends on `.gitignore` semantics at all.

# Render tool (ISSUE-038 / GitHub #39)

```
generated files ──▶ vite_render.mjs ──▶ http://127.0.0.1:<free port>
                     │
                     └─▶ compiles every .jsx/.tsx/.css itself, else exit 1
```

`tools/vite_render.mjs` is the first half of the render loop: it boots Vite over a generated
project and returns a URL that `playwright_shoot.mjs` (ISSUE-039) can screenshot. `#40` and `#41`
build on the contract below.

## Contract

One JSON line in, one JSON line out. On success the process **stays alive**, because the server has
to outlive the answer — the caller keeps the pipe open and closes it when it is done.

| in / out | shape |
| --- | --- |
| stdin | `{"project_dir": "...", "timeout_ms": 60000, "port": 5173}` |
| stdout (ok) | `{"url": "http://127.0.0.1:5173/", "port": 5173, "modules": 4, "boot_ms": 1088}` |
| stdout (fail) | `{"error": "...", "module": "/src/App.jsx", "stderr": "..."}` |
| exit | `0` running · `1` boot/compile/setup failure · `2` bad request |

5173 is tried first with `strictPort: false`, so a stale server can never be rendered instead of the
current code: if the port is taken, Vite moves to the next free one and `resolvedUrls` is what gets
reported. **Vite runs in-process** (`createServer`), so there is no child process to leak.

## What was measured, not assumed

**Vite answers `/` with 200 even when a component cannot be transformed.** The error only surfaces
when the module itself is requested:

```
GET /            -> 200      (the shell)
GET /src/App.jsx -> 500      body: const error = {"message":"Transform failed ..."}
```

A renderer that trusts the boot would screenshot a blank page and hand a score of ~0 to the
correction loop, which would then "fix" components that were never broken. So after the boot the
tool calls `server.transformRequest()` on every `.jsx`/`.tsx`/`.css` under `src/`, turning the first
failure into the error above.

**`src/` only.** `vite.config.js` sits next to it and is Node code: transforming it means compiling
`@vitejs/plugin-react` and Babel as if a browser had asked for them. It works today, which is the
problem — the day a plugin stops being browser-safe, every render fails with an error that has
nothing to do with the generated code. That is also how a stylesheet whose `@import` cannot resolve is caught — it used to boot
cleanly and render unstyled. The list length is returned as `modules`.

**A missing import is a compile error too.** `transformRequest` resolves the module's imports, so
`Failed to resolve import "./components/Nope.jsx"` is reported before a browser ever sees the page.

**The check itself used to produce blank pages.** Measured: transforming modules before Vite's
dependency optimizer settles memoizes a stale `?v=` hash; the page then loads, every dependency
request returns `504 (Outdated Optimize Dep)`, React never mounts. `server.moduleGraph.invalidateAll()`
after the check is the fix, and both suites pin it — the Node suite by fetching each dependency URL
the served module claims, the Python suite by reading computed style in Chromium.

## Lifecycle

| event | what happens |
| --- | --- |
| stdin closes | `server.close()`, exit 0 — the normal path, and the one that survives a crashed Python process (its end of the pipe closes with it) |
| `SIGTERM` / `SIGINT` | same clean shutdown |
| the parent process disappears | a one-second `ppid` watch notices and shuts down (verified with a wrapper that exits mid-flight) |
| Vite cannot start | `{"error": "vite could not start: ..."}`, exit 1 |

Because the server is in-process, "nothing is left running" is not something the code has to
achieve — it is a property of the process exiting.

## Tests

- `tools/test/vite_render.test.mjs` — the template is a servable project, valid project,
  no-`node_modules` project, dependency URLs that must answer, compile error, missing import,
  unresolvable stylesheet, missing `index.html`, missing directory, invalid stdin, missing
  `project_dir`, stdin-close releases the port, `SIGTERM` releases the port, orphaned parent.
- `tests/test_vite_render.py` — the Python seam ISSUE-040 uses.

Both skip when Node or `tools/node_modules/vite` is absent (`cd tools && npm install`).

---

# Screenshot (ISSUE-039 / GitHub #40)

`tools/playwright_shoot.mjs` photographs the page `vite_render.mjs` is serving.

| in / out | shape |
| --- | --- |
| stdin | `{"url": "...", "viewport_width": 1280, "viewport_height": 800, "output_path": "...", "timeout_ms": 30000}` |
| stdout (ok) | `{"screenshot_path": "...", "width": 1280, "height": 800, "bytes": 5040, "navigation_ms": 718}` |
| stdout (fail) | `{"error": "timeout", "detail": "...", "url": "..."}` |
| exit | `0` written · `1` timeout / size mismatch / navigation failure · `2` bad request |

## When is a page "ready"?

`waitUntil: "networkidle"` alone is not enough: React renders after the bundle executes, and a
webfont can swap in after the network goes quiet. The tool waits for `networkidle`, then
`document.fonts.ready`, then two animation frames, and runs the page with `reducedMotion: "reduce"`.

That was not enough. Measured: a shot taken immediately after `networkidle` came back as a **single
colour** — Vite reloads the page when its dependency optimizer finishes, and a frame grabbed in that
window is blank yet passes every size check. So the tool waits for the page to actually *mount*
(an element inside `#root`, or inside `<body>` when there is no root), stamps the page with a
marker, and only shoots if the marker survives a settle window — a reload wipes it, and the
navigation is retried. If nothing ever mounts, the run fails with `mounted: false` and keeps the
blank frame for debugging; `allow_blank: true` opts out for a legitimately empty page.

The measurable consequence, asserted in both suites: **two runs over the same project produce
byte-identical PNGs**. `VisualComparisonAgent` (ISSUE-041) scores images, so a screenshot that
flickers would show up as a visual regression and send a component that never changed into the
correction loop.

## Trust the file, not the request

The PNG's IHDR chunk is parsed after writing: `width`/`height` in the output are the file's real
dimensions. If they disagree with the requested viewport the run fails — a silently resized
screenshot would make every downstream score wrong in a way nobody can see.

A stale file at `output_path` is deleted **before** the run starts, so a failed attempt can never be
mistaken for the current one. On timeout (the navigation never settles) the tool writes nothing at
all, which is what "no PNG written" in the acceptance criteria means.

## The two tools together

```
vite_render.mjs ──{"url"}──▶ playwright_shoot.mjs ──{"screenshot_path","width","height"}──▶ ISSUE-041
        │                              │
   refuses to run              refuses to photograph
   a project that              a page that did not settle
   cannot compile
```

`tests/test_playwright_shoot.py` covers exactly this seam: a real Vite project, a real Chromium, a
900×600 PNG, byte-identical repeats, and a broken project that never reaches the shooter because
ISSUE-038 refused to hand out a URL.

## The agent that owns the order (ISSUE-040 / GitHub #41)

The two tools each answer one question and neither knows the sequence. `BrowserRenderAgent` is the
only place that does, and the sequence is the whole issue:

```
validation_status ─▶ must be passed/auto_fixed, or nothing is rendered
        │
        ▼
stage_project(codegen_files) ─▶ vite_render.mjs ─▶ playwright_shoot.mjs ─▶ Artifact + state
        │                            │                      │
    layout refused              compile refused        render refused
        └────────────────────────┴──────────────────────┴──▶ status="render_failed"
                                                              + stage + stderr
```

Three properties are deliberate:

| property | why |
| --- | --- |
| one `render_failed` status, with `stage` and `stderr` beside it | the caller's next move is the same whether the layout, the compiler or the browser refused; a status per failure mode only invites a chain of `if`s |
| the Vite process is stopped in a `finally` | it stays alive until its stdin closes, so a screenshot that throws would leave a dev server holding the port and the *next* iteration would fail with `EADDRINUSE` for a reason nobody would trace back here |
| a PNG that is not the requested size is a failure | the profile sets the render size, and ISSUE-041 compares against the input image; a quietly scaled screenshot would corrupt every score without ever erroring. With `full_page=True` only the **width** is compared — a full-page shot is as tall as the content, and comparing the height there would fail every full-page render |
| the viewport's *source* is recorded | `render_viewport_source` is `state`, `image` or `default`. "Same resolution as the input image" is only true for the first two, and a report that cannot tell them apart is how a default becomes a claim |
| one render directory per process | a `mkdtemp()` per invocation left a directory of PNGs behind for every iteration; one render at a time is already an invariant here, and an earlier iteration's PNG survives as an Artifact version |

The agent refuses to render a page the syntax gate has not cleared, and it does **not** escalate on
`render_failed`: a failed iteration still belongs to the loop, and the previous candidate's
screenshot is still what the comparison stage should look at.

Where the size comes from, in order: `render_viewport` in session state → the profile image
(`input_image` on the agent, or `input_image_path` in state, read with `viewport_from_image()` →
1280x800. A profile that cannot be read is an error, never a silent fall back: the agent would
otherwise render at a size the report claims came from the image.

`src/codegen/browser_render.py` holds all of the above as plain Python — `render_staged()` takes its
launcher and shooter as arguments, so "the server is stopped even when the shooter raises" is a
tested fact on any machine, not an observation about this one. `tests/test_browser_render.py` covers
both layers: 24 tests, including a real Vite boot, a real compile error, and a real 320×240 Chromium
screenshot read back from the PNG header. `tests/test_browser_render_agent.py` adds 10 for the ADK
shell (skipped without `google-adk`).

`RenderOutcome.width`/`height` are the **PNG's** dimensions, and `viewport` is what was asked for —
with `full_page` the two differ, and ISSUE-041 needs the height the page actually has. Both land in
session state (`render_width`/`render_height` and `render_viewport_width`/`render_viewport_height`).

## Comparing the render with the profile (ISSUE-041 / GitHub #42)

The renderer produces a PNG; the comparison stage has to turn it into something a correction can act
on. Two questions, deliberately separated:

| question | answer | what it is for |
| --- | --- | --- |
| how different do the two pictures look? | SSIM over luminance (+ LPIPS/CLIP when a `DeepMetrics` engine is installed) | "is this candidate better than the last one" |
| what is different, and where? | one diff per UIR node, from `[data-uir-id]` boxes | aiming a correction at one component |

"42% similar" does not tell a model what to change; a loop fed only a scalar rewrites everything and
regresses what was already right.

**The boxes come from the same page load.** `playwright_shoot.mjs` gained an opt-in `collect_boxes`:
it reads `getBoundingClientRect()` for every `[data-uir-id]` while the page is still open and returns
`{id: {x, y, w, h}}` in document coordinates. A second boot would cost another Vite start and could
photograph a different render. A `display:none` node is reported as a zero box rather than dropped —
"the node exists but takes no space" is a real finding; an id used twice keeps the first element and
reports the duplicate.

**The scale is the whole trick.** UIR bounds are in profile pixels (1170×2532); the render is
1280×800. `scale_boxes` scales the two axes independently — scaling both by the width pushes every
lower box off the page and blames the components for it. Only the reference is scaled: the render's
boxes are what the browser actually did.

**Pairing is by geometry, not by order.** `scipy.optimize.linear_sum_assignment` (a
Jonker-Volgenant implementation) on `1 - IoU`: an element inserted in the middle of a page shifts
every index after it, so index pairing reports ten wrong diffs and hides the one real problem. A node
the render never produced is `missing`; an element with no UIR node is `extra` (a wrapper the model
invented).

**Equal weights, and only over the metrics that answered.** The issue starts equal and UQ-05
calibrates against 20–30 hand-labelled pairs. A metric that is not installed is recorded as
`unavailable` — it is left out of both the numerator and the denominator, never counted as zero.

**DreamSim once per iteration.** `VisualComparator.compare()` runs every iteration and never touches
it; `decide()` is the accept/reject check and is its only caller. A test asserts the call count, so
"DreamSim only at the decision" is a fact rather than a code-reading.

**No profile image is not a perfect score.** Without the input image the pixel half is unavailable
and the geometry half still runs; the composite is renormalised over what exists. Recording a 1.0
SSIM against nothing would be a lie with a number attached.

## ISSUE-042 — the correction loop

ISSUE-041 answers *how different, and where*; ISSUE-042 answers *what to do about it*, once per
iteration, and stops.

```
visual_composite ─▶ decide(score, threshold) ── accept ─▶ done (best_candidate = this snapshot)
                          │ revise
                          ▼
          targets_from_state ─▶ brief ─▶ rewrite_targets ─▶ codegen_files ─▶ render again
```

**The accept is Python's, not the model's.** `decide()` is the `exit_condition`: 0.86 against 0.85
does not need a sampler's opinion, and a loop whose exit depends on one sometimes does not exit.
A `None` score — an iteration whose render produced nothing comparable — is a `revise`, never an
accept: a missing measurement is not a pass.

**The brief must name a node, and the prose cannot aim anything.** The planner is asked to name ids
from the diff it was just given; a reply that names none ("the page looks different, please improve
it") is replaced by the computed brief, which is built from the measured numbers. Even when the
model's prose is kept, aiming is done by the `Target`s, not by parsing the reply: `rewrite_targets`
iterates over that tuple, so a file the diff did not name is never sent to the model and comes back
byte-identical. That is what "a passing component file is unchanged" means here.

**Only nodes the UIR knows can be corrected.** An `extra` element has no UIR node id, so there is no
file to rewrite; it is shown to the planner (it is real) but it is never a target. A missing node is
ranked above a moved one — a component that is not on the page is not a placement problem.

**A rewrite may not delete an import.** The quiet version of "a passing component changed": the page
still compiles, the component is simply not on it any more, and the next iteration reports that node
`missing` and aims a correction at a component that was never wrong. A reply that drops a specifier
the file had is rejected, alongside the empty, unchanged and export-less replies.

**Two independent stops.** `max_iterations` (default 3, because every iteration costs a Vite boot, a
Chromium launch and a PNG) and `no_change`: a correction that returned every file unchanged would
have the next iteration photograph the same bytes and score identically, so the loop stops and says
so instead of spending the boot. `nothing_to_fix` is the third: no node maps to a component file, and
a generic "make it better" is exactly how a loop regresses a page it had already got right.
`correction_failed` is the fourth and is not a stop at all: when every model call raised, nothing
changed *because nothing was asked successfully*, and calling that `no_change` would claim a
convergence that did not happen.

**The best candidate is kept, not the last one.** `BestCandidate` only replaces the winner on a
strictly higher score, and ties keep the earlier iteration — same score in fewer renders is the
better answer and the one a human already saw. Regression is the normal case here: a correction aimed
at one node moves the page and the next score is often worse, so writing "whatever ran last" to disk
would ship the worst page of the run.

The loop is plain Python (`run_correction_loop`) with `evaluate` and `correct` injected, so all four
guarantees are tested without a browser or a model; `CorrectionPlannerAgent` and
`TargetedCorrectionAgent` are the ADK shells that supply them.

State written by the pair: `correction_decision`, `correction_targets`, `correction_brief`,
`correction_brief_source` (`model` | `template`), `correction_iterations`, `correction_stop_reason`,
`correction_changed`, `correction_rejected`, `correction_warnings`, and `best_score` / `best_files` /
`best_iteration` / `best_accepted` for ISSUE-043.
