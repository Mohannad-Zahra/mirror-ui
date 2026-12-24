# Mirror-UI Workspace Guardrails

- **No local hardware references in repo/PRs**: Never mention local PC hardware constraints in committed documentation, commit messages, or PR descriptions. Use `--profile laptop`, `--profile benchmark`, and target GPU tiers (`>= 16 GB VRAM`, `>= 24 GB VRAM`) instead.
- **Strict benchmark integrity**: Never fabricate unrun benchmark metrics. Mark unrun GPU or live-LLM arms as `Pending`, and keep GitHub issues open until all acceptance criteria are verified with live runs.
- **Local-only notes**: Keep `docs/local_sequential_orchestration.md` out of git commits.
