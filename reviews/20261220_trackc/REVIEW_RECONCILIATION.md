# Track C donor_pairing — review reconciliation (2026-12-20)

Independent review: `REVIEW_opencode.md` (OpenCode wrapper,
`opencode/muse-ember-1.1-free#max`, read-only tools only, workspace
hash unchanged). Verdict: **APPROVE-WITH-FIXES**.

## Findings disposition

- **B1 (BLOCKING, CONFIRMED, FIXED by coordinator):** absent-key
  `instrument.json` gained the `donor_pairing` field description
  unconditionally. Fixed: `fields` excludes `donor_pairing` unless a
  pairing is declared (`activation_patching.py` instrument build).
- **Required test (reviewer req. 2, ADDED):**
  `test_donor_pairing_donor_not_selected_isolated` — donor base not
  among selected pairs; positive leg discriminates a host-hash check
  (donor file carries donor-pair hash), negative leg a skipped check;
  plus mismatched `preflight_donors` without `all_pairs` refusal.
- **N1 (NON-BLOCKING, ACCEPTED with amended claim):** in-memory API
  returns (`preflight_panel` ctx, `preflight_donors` records) gain
  additive keys even absent the spec key; normalised spec, `spec_sha`
  and all main-path file records are unchanged absent B1. The
  receipt's "byte-identical" claim is narrowed accordingly: file
  artifacts identical, API returns additive-only.
- **N2 (ACCEPTED):** standalone `preflight_donors` now validates
  coverage upfront (`SpecError` vs legacy `KeyError`/ignored extras) —
  fail-closed tightening; `main` already refused these cases.
- **N3/N4 (CONFIRMED by inspection):** no silent host fallback;
  provenance complete on the `main` path. Parity-item and
  standalone-helper edges noted; worker smoke must assert per-item
  fields (reviewer req. 3, below).
- **N5 (ACCEPTED as smoke-gated):** pure tests do not exercise the
  generate closure or `main`; disclosed in the receipt NOT-verified
  list. The worker smoke (below) is mandatory before falsifier cells.
- **NITs noted** (empty `{}` pairing accepted; message wording) —
  no change; traceable either way.

## Verification after fixes (coordinator-run)

`python3 -m pytest -q tests/test_activation_patching.py` → **119 passed**
(118 pre-existing + 1 new isolated test; subagent's 118 reproduced
before the B1 fix, 119 after).

## Deployment gate (NOT yet done)

1. Symmetric deploy (SHA-256 + env fingerprint both workers) only
   when a worker is idle — §60 chains were RUNNING on both at fix time;
   never update a tree under an active process.
2. ONE smoke entry first on mismatched topology: assert marker,
   instrument, run record `donor_pairing`/`donor_pairing_mismatched`,
   per-item `donor_base`/`donor_mismatched`, and one donor-hash
   refusal in `patch_failures.jsonl`. Read output files (exit 0 ≠ pass).
3. Only then queue falsifier cells (~0.1–0.2 GPU-h) per Neon #15 Q1.

Status: implementation VERIFIED at pure-test level on the final
revision; GPU path PROVISIONAL until the smoke. Falsifier results,
when run, stay diagnostic per §57/§60 forms.
