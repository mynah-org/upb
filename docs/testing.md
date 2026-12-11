# Tests, validation on real checkpoints, reproducing a readout

Never run bare `pytest` on the development machine (name the pure files: `importorskip` does not skip where torch
is installed). On a worker, never release several entries of a wrapper that has not run before: one first, then read
its output files.

- **Pure tests** (development machine): every `tests/test_*.py` that does not import torch, e.g.
  `python3 -m pytest -q tests/test_relational_shuffle.py tests/test_exposure_audit2.py tests/test_holdouts.py`.
  The pure set of 2026-12-11 (270 tests): `test_intervene_spec`, `test_eos_replay`, `test_identity`, `test_holdouts`,
  `test_access_gate`, `test_shuffle_audit`, `test_validation_compare`, `test_derive_proof`, `test_relational_shuffle`,
  `test_exposure_audit2`, `test_unshared_modifier`, `test_eos_fit_adapter`, `test_unk_drift`, `test_tonight_entries`,
  `test_reuse_table`, `test_xz_table` (each `tests/<name>.py`).
- **Torch tests** (`test_intervene_torch.py`, `test_objective3.py`, `test_upbn_*.py`, smoke tests): on a worker's CPU
  through its `cpu.sh` wrapper with `UPB_MODEL_TESTS=1`. Never on the development machine. The worker-side runners
  (`run_validation_cpu.sh`, `run_prep_cpu.sh`) run the WHOLE staged test directory, torch tests included: that is
  intended there.
- **Mutation runs**: `reviews/20261211_gap_cycle/run_mutations.py`, `reviews/20261211_afternoon/run_mutations_pm.py`
  (each mutation is applied to a copy; killed = a test fails). Add a mutation with every new check.
- **Validating new code on a worker** (nothing is deployed into the campaign tree): `experiments/r9/next/validation/`
  — `stage.sh WORKER` (own staging directory), `run_validation_cpu.sh`, the four HELD GPU smokes
  (`make_validation_entries.py`), `run_prep_cpu.sh`. Runbook: `../reviews/20261211_gap_cycle/VALIDATION_RUNBOOK.md`.
  These wrappers and the entry generators hard-code the workers' layout (`docs/dgx.md`) on purpose: they are
  worker-side contracts for the present machines, not portable scripts. A shell wrapper's first run is its test: run ONE entry and read its directory before releasing the rest.
- **Reproducing a readout**: a readout directory holds `source_hashes.sha256`, the evaluator's contract and the
  panel hash; rerun the same wrapper with the same checkpoint and panel into a NEW directory and compare with
  `experiments/r9/v3` readout checks. Ledger evidence records (`runs/AUDIT-EVIDENCE/`) bind tests to a source digest.
- CPU tests passing says nothing about the GPU path; a green exit code is not a pass until the content was read.
