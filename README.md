# UPB Dual-DGX research workspace

This is the canonical local research repository for the active Dual-DGX
campaign. It is deliberately separate from the release repository history.

- `PLAN.md` is the single campaign plan.
- `AGENTS.md`, `STATE.md`, `FINDINGS.md` and `EXPERIMENTS.md` are the fresh
  session handoff and cumulative evidence index.
- `EXPERIMENTS.jsonl` is the cumulative machine-readable registry.
- `OVERNIGHT_LOG.md` and `NEXT.md` are the current continuation state.
- `scripts/` contains every new experiment source needed to reproduce the
  worker runs; no unique source is kept only on a DGX.

The immutable Mixed23 parent and tokenizer are referenced by SHA in
`EVIDENCE.json`. Checkpoints and large datasets remain on the verified DGX
evacuation trees, with their paths and hashes recorded in the registry.

The parent repository's release branches are not modified or merged by this
workspace.
