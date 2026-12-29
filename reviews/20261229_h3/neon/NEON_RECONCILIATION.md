# Neon High validator review — coordinator reconciliation

Date: 2026-12-29. Reviewer output: `neon/NEON_ANSWER.txt`, verdict
**ACCEPT WITH FIXES** (6 blocking items), marker + 3 files confirmed
(contract .md was truncated in the bundle at the R8 heading; R8+ was
independently amended by the coordinator after the Helium review and is
marked LAN-pending below).

All blocking items were fixed in `preprocess_contract.py` +
`tests/test_eos_preprocess.py` and re-verified by run: **24 passed** in
`test_eos_preprocess.py` (112 across the Mac suite incl. C3/budget/
objective3). Status per item:

1. **`_check_mask` fail-open — FIXED.** Missing/empty/non-string
   `alignment_status` now quarantines (`MISSING_ALIGNMENT_STATUS` /
   `INVALID_ALIGNMENT_STATUS`, no `.strip()` crash); non-bool
   `progress_mask` → `INVALID_PROGRESS_MASK`; consistency judged only on
   explicit bools. Pinned by `test_mask_requires_explicit_status_and_bool`.
2. **Trim provenance/margin fail-open — FIXED.** `trim_applied` must be an
   exact bool (`MISSING_TRIM_APPLIED`/`INVALID_TRIM_APPLIED`; `"false"`
   no longer coerces True); margin validity (finite, range, False⇒0.0)
   is unconditional in provenance; trimmed rows require finite `cut_s`
   (`MISSING_CUT_S`/`CUT_S_OUT_OF_RANGE`, `cut_s ≤ duration` enforced);
   `TRIM_INSIDE_SPEECH` is emitted independently of the end-range verdict.
   `original_duration_s` validated when present.
3. **Alignment/evidence bypasses — FIXED.** Aligned rows must record a
   finite `alignment_final_end_s` (`MISSING_ALIGNMENT_END` /
   `INVALID_ALIGNMENT_END`); alignment-claiming evidence on unaligned
   rows → `EVIDENCE_ALIGNMENT_CONTRADICTION`.
4. **Frames/provenance/duration crashes & skips — FIXED.** `n_frames`
   required on encoded rows (`MISSING_N_FRAMES`), exact-integer enforced
   via `_int_like` (40.9/NaN/True → `INVALID_N_FRAMES`, no truncation, no
   crash), `n_frames ≥ 1`; whitespace-only provenance strings rejected
   (`_nonempty_str`); non-finite `speech_start_s` →
   `INVALID_SPEECH_START` (no silent 0.0 default); `from_dict` no longer
   float-coerces `internal_pauses_s` (raw values validated downstream)
   and no longer falls back from explicit `speech_end_s: null` to the
   stale alias.
5. **Receipt accounting — FIXED.** `n_progress_masked` and duration
   guardrails now use the accepted-rows population at every level
   (per-language sums reconcile; quarantined rows cannot pollute
   guardrails). Constants emit `frame_s = 1/fps`, `n_frames_tolerance`,
   and `encode_rounding_policy`.
6. **Test gaps — FIXED.** Added coverage for every listed gap (slot
   invariant, ±1 boundary, pause/duration/range variants, evidence
   codes, mask variants, 0.25/0.2501 and quiet-final 0.039/0.041
   boundaries, legacy 0.1 margin, aliases, empty pool, receipt
   populations). The RMS-only mutant is now a true mutation — a
   `RowValidator` subclass with the evidence gate deleted — and the
   negative-control test asserts it accepts the row the real contract
   quarantines.

Non-blocking items also adopted: injectable-fps consistency,
`n_frames ≥ 1`, explicit-null alias semantics, `row_id`/`language`
required.

Post-Neon Helium amendments (same day, also test-pinned):
`stit_speech_bounds`-only ends require corroboration
(`STIT_ONLY_UNCORROBORATED`); masked rows require
`quiet_final_verified=True` (`QUIET_FINAL_UNVERIFIED`);
`eos_frame` renamed `post_speech_start_frame` (alias retained);
trim sample offsets + `dropped_long_rescued` validated when present.
NOT verified: detector calibration on real worker audio (LAN-pending);
all-False-mask NaN safety in `objective3.py` (LAN test, contract R6).
