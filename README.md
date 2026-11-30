# Universal Phonetic Backbone research workspace

This is the canonical local research repository for the Universal Phonetic
Backbone (UPB) campaign. DGX machines are optional current compute resources,
not the project identity. The workspace is deliberately separate from release
repository history.

- `PLAN.md` is the single campaign plan.
- `AGENTS.md`, `STATE.md`, `FINDINGS.md` and `EXPERIMENTS.md` are the fresh
  session handoff and cumulative evidence index.
- `EXPERIMENTS.jsonl` is the cumulative machine-readable registry.
- `OVERNIGHT_LOG.md` and `NEXT.md` are continuation notes; `PLAN.md` remains
  the only authoritative TODO list.
- `scripts/` contains every new experiment source needed to reproduce the
  worker runs; no unique source is kept only on a DGX.

The immutable Mixed23 parent and tokenizer are referenced by SHA in
`EVIDENCE.json`. Checkpoints and large datasets remain on configured external
evacuation trees, with relative paths and hashes recorded in the registry.

For local or distributed execution, copy `config/local.env.example` to the
ignored `config/local.env` and set paths/hosts for the current environment.

The parent repository's release branches are not modified or merged by this
workspace.
