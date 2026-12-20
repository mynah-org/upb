# grad_probe3 — review reconciliation (2026-12-20)

Independent review: `REVIEW_gradprobe_opencode.md` (OpenCode wrapper,
`opencode/muse-ember-1.1-free#max`, read-only). Verdict:
**APPROVE-WITH-FIXES**. All three BLOCKING findings fixed by the
coordinator before queueing:

- **B1 (decision rule):** allocation now needs `ceil(n/2)` groups
  (was floor); interference counts `layer_*` groups only (design
  wording). Boundary tests added (exact-3, layer-filter, odd/even
  halves, strict thresholds, noise_pt binding): 14 tests, all pass
  locally (torch present on dev machine; suite is worker-safe).
- **B2 (estimand):** docstring now labels the estimand honestly —
  deterministic plain-loss gradient at the fork in eval/dropout-0,
  NOT the recipe training-time distribution (B3b recipe: train mode,
  text/voice dropout 0.2, history_noise 0.0, fbm 4, twin_weight 0 —
  verified from the B3b train config on dgx2). Anchor-vanishing at
  the fork is exact for identical conditioning; dropout-mode shift
  accepted pre-data as a known limitation, recorded in `results.json`
  provenance (`mode` field).
- **B3 (fail-closed):** positive-size validation; non-finite loss or
  gradient-energy aborts with SystemExit (a NaN can no longer be
  labelled NO_CONFLICT); cached rows per task must be non-empty.

Non-blocking dispositions: N1 noise-band scale mismatch is the
pre-registered conservative heuristic — accepted, and raw per-group
pair-cos lists now saved in results for post-hoc recalibration;
mean-energy includes residual variance (stated limitation);
N2 always-None parameter counts recorded per task, `--freeze-modules`
non-empty refused (reference recipe freeze is empty, verified);
N3 donor-language-exists refusal added (mirrors acquire3), atomic_fixed
parents with missing donor segments refused; N4 atomic write
(tmp+replace), provenance block (seed, fbm, manifest SHAs, model dir).

Deferred (recorded): secondary hidden-state cosine parent-vs-B3b —
not implemented; primary cosine decision is unaffected. Parent-hash
enforcement lives in queueing (entry asserts path; results record SHA).

Verification: `python3 -m pytest -q tests/test_grad_probe3.py` →
14 passed; `py_compile` clean. GPU/worker execution still PROVISIONAL
until the queued run's output files are read (exit 0 is not a pass).
