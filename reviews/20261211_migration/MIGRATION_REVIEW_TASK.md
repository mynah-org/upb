Independent review of a repository migration and of its documentation, read-only. This repository was moved today from a nested checkout to this standalone public repository. Do not modify any file; do not run anything that imports torch.

Check, by reading the files (and `git log`, `git show` where useful), and report numbered findings with severity (BLOCKER / HIGH / MEDIUM / LOW), the file and what is wrong:
1. Publication risk in the CURRENT tree and, by sampling `git log --stat` and a few historical commits, in the history: credentials or tokens; names of clients, companies or private persons; recordings, weights or dataset dumps; private machine details beyond user-level paths. Say what you sampled.
2. Whether `LICENSE`, `THIRD_PARTY.md` and `docs/reproducibility.md` state correctly and sufficiently what is and is not covered, and whether anything in the tree looks like third-party code or data without attribution.
3. Internal consistency of `AGENTS.md`, `README.md`, `STATE.md`, `PLAN.md`, `FINDINGS.md`, `docs/*.md`: contradictions, pointers to files that do not exist, statements presented as verified that the repository does not support, rules that conflict.
4. Execution contracts: do `experiments/r9/next/validation/stage.sh`, `run_validation_cpu.sh`, `run_prep_cpu.sh`, `make_validation_entries.py`, `make_tonight_entries.py` and `tools/coordinator/run_agent.sh` still make sense from this repository's root (relative paths, imports of sibling modules, assumptions about the old nested location)? Name any path that only existed in the old layout.
5. `tools/coordinator/run_agent.sh`: defects (locking, exit codes, provider fallback, quoting), and what `docs/coordinator.md` claims beyond what is tested.
6. Whether the commit-id change is handled well enough for a reader who follows an id cited in the ledger or in a review (`docs/provenance/COMMIT_MAP_20261211.tsv`).
End with the three most important corrections, and a section "NOT VERIFIED".
