# Addendum to IMPL_STATUS.md (2026-12-21, independent review)

Appended by the independent implementation review of commits
`0b95c4d1` + `f7256339` (see `REVIEW.md` in this directory). The
original `reviews/20261220_trackc/IMPL_STATUS.md` is unchanged.

Supersedes IMPL_STATUS gaps 1–2 as *implemented*: `--prefill-capture`
full-sequence capture with `prefill_offset__<cond>` /
`segments__<cond>` extras, and the anchored prefill-hook mode in
`activation_patching.py`, both landed in the two commits above.

Status as committed (`f7256339` tree, measured on a clean export):
`VERDICT: FAIL` — do not queue GPU entries yet.

- Suites on clean export: 244 passed, 2 failed
  (`AttributeError: substitution_span`). Live dirty tree: 248 passed.
  `anchored_span.py` substitution helpers (+27 lines) and their tests
  (+21 lines) are uncommitted; committing them closes F1 only.
- Blocking: F2 pair-mode writer drops unequal-length prefill matrices
  (insertion stratum cannot produce anchored donors).
- Before GPU: F3 wildcard leak, F5 applied-check, F9 geometry asserts;
  worker smoke must close F4/F6 runtime questions, alpha=0 bit-parity,
  and sibling deployment of `anchored_span.py`.
- Confirmed sound on read + pure tests: offset geometry, alpha=0
  identity, decode inertness / double-prefill refusal, legacy
  invariance except F3.
