# Prep-window reconciliation (coordinator, 2026-12-29)

Independent reviews of this window's implementations:
- **Neon XHigh** (`neon/NEON_ANSWER.txt`, 22,469 B, marker-confirmed,
  4 files inlined): **ACCEPT WITH FIXES** — 11 blocking items.
  All applied by the coordinator before commit:
  - B1 native-EOS authority is opt-in when M-R2 ON (controller sees
    every frame; no unstepped preemption).
  - B2 controller stepped in-loop when `mimi is None`;
    `hit_max_frames` decided after Drain.
  - B3 StepResult.frame validated against the stepped entry;
    mismatch fails closed as FAILED_NUMERICAL, emit_n clamped ≥ 0.
  - B4 verifier fed per-frame inside `_step_pending` (no lookahead,
    no discarded-frame ingestion); verifier time now in overhead.
  - B5 single-shot decode wrapped in `torch.no_grad()`.
  - B6 finiteness check before any EOS logic (+inf EOS can no
    longer classify COMPLETE_NATIVE_EOS).
  - B7 numerical-failure Drain discards the unstepped tail (never
    yields unverified audio). One pre-existing test encoded the
    defective yield; updated to the corrected semantics.
  - B8 controller loader fail-closed on missing env path, parents
    guard, spec/rollback hardening, canonical module name
    "controller" (shared FrameSignals identity).
  - B9 verifier `forward()` rejects 2D [T, D] (2D only in step()).
  - B10 conv T==0 clean empty returns; strict buffer
    dim/shape validation; stored state contiguous.
  - B11 BENCH.md path sanitized: bench now defaults to synthetic
    noise (local wav only via UPB_BENCH_WAV_GLOB, basename printed).
  Minor Neon items also applied: OFF receipt completeness string
  unified ("failed"), `unstepped_frames` in OFF receipt, helpers
  with mr2=None raises fail-closed, z_cond cloned before heads,
  boundary validation before seeding, verifier lifecycle is
  caller-owned (reset at start, wrapper never closes).
- **Helium XHigh Track C** (`helium/HELIUM_ANSWER.txt`): NO GO for
  feature certification; see addendum appended to
  PHONETIC_VERIFIER.md. Two g50_dp.py bugs it found are fixed with
  regression tests.

Re-run evidence (Mac, this commit): prep suite 205 passed
(test_serving_mr2, test_verifier_candidates, test_mr2_faults,
test_arch_prototypes incl. 2 new Helium regression tests,
test_c3_controller, test_eos_preprocess, test_ema_diagnostics).

Stubs-only limitation unchanged: real pocket_tts/weights/Mimi
chunk parity, CUDA-graph regime, and all acoustic accuracy claims
remain LAN-unverified.
