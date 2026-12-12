# Writing the output (ISSUE-043)

The pipeline ends here: everything before this point lives in a `files` dict and a score in session
state, and this turns that into something a human can open.

**The best candidate is written, not the last one.** A correction loop usually ends on a worse
iteration than its best, so writing `codegen_files` would ship the worst page of the run. The report
names the iteration it wrote (`best_iteration`) next to `best_score`, so a mismatch between the score
and what is on disk is a fact rather than a suspicion. When no loop ran there is no best candidate,
and the current files are written — with `candidate_source: "current"` in the report, because a
report that claims a score for files that were never scored is the kind of thing that gets quoted.

**A file name from a model is untrusted.** Component names come from the UIR, so `../` in an output
path is model output reaching the filesystem. `safe_relative` refuses absolute paths, drive letters
and any path that resolves outside the output directory; the refusal fails the run (`exit_code=1`)
rather than skipping the file, because a page missing a component is not a warning.

**One unwritable file does not lose the rest, or the report.** A `src/App.jsx` that exists as a
directory, a read-only tree, a name the filesystem refuses: each is recorded against its path, the
other files are still written, the run exits 1 and `codegen_report.json` is still produced. A partial
directory with an audit trail beats a traceback and nothing on disk. Two keys that normalise to the
same file (`src/App.jsx` and `src/./App.jsx`) keep the first and say so, rather than letting dict
order decide which one wins.

**`exit_code` is about the pipeline, not the disk.** 0 means a snapshot was produced *and* the
syntax gate passed at least once (or the page rendered, which ISSUE-040 only does after the gate).
Files written with exit 1 is a legal outcome: "here is what we have and it does not compile" beats an
empty directory. The report is written either way.

`codegen_report.json` carries the four keys the issue asks for — `best_score`, `total_iterations`,
`components_generated`, `exit_code` — plus `best_iteration`, `accepted`, `candidate_source`,
`stop_reason`, `files`, `missing_imports` and `warnings`. No timestamp: a report with a clock in it
cannot be compared between two runs.

Imports are checked against what was written (`missing_imports`), resolved from the shell's own
directory — a shell under `src/pages/` resolves `./components/Hero` inside `src/pages/`, so "all
component files referenced by `App.jsx` exist" is a measured statement rather than an assumption
about the fan-out or about where the shell lives.
