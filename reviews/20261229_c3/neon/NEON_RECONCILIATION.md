# Neon High C3 implementation review — coordinator reconciliation

Date: 2026-12-29. Reviewer output: `neon/NEON_ANSWER.txt`, verdict
**ACCEPT WITH FIXES** (6 blocking items), marker + 4 files confirmed.
All fixes below were applied to `controller.py` / `replay.py` /
`tests/test_c3_controller.py` in this window and re-verified by test run
(132 passed across `test_c3_controller.py`, `test_budget_fresh.py`,
`test_objective3.py`, `test_anchor_vel.py`, `test_anchor_eos28.py`).
Status per item: **FIXED** (code + pinning test), **FIXED-DOCUMENTED**
(contract text, behavior intentionally retained), **DEFERRED-LAN**.

## Blocking item 1 — replay stop_frame, module identity, None handling — FIXED

- `StepResult.frame` now carries the controller-effective index (max of
  caller index and internal count, decided inside `step()`); `replay()`
  reads it directly and never recomputes. Pinned by
  `test_stuck_frame_index_replay_uses_controller_frame`.
- Module-identity trap removed by duck-typing (`_is_signals_like` checks
  attribute presence, not class identity); a `FrameSignals` loaded under
  any module name is accepted.
- Dict forms: `None` rms encodes silence (−80 dBFS, documented); `None`
  frame_index defaults to the enumerated position. FrameSignals form
  preserves `rms_db=None`, and the controller fails closed on it when RMS
  is enabled. Unknown/misspelled dict keys now raise `ValueError`.
  `frame_index` sequences are honored in dict-of-sequences form.

## Blocking item 2 — fail-closed validation — FIXED

- `progress_remaining` outside `[−1e-4, 1+1e-4]` → `FAILED_NUMERICAL`
  (a raw logit wired as post-sigmoid output can no longer silently clamp
  to a false completion). Pinned by `test_progress_out_of_range_fails_closed`.
- `rms_db` range-guarded (−200…+50 dBFS) before `10**(db/20)`: no
  `OverflowError` path remains. Non-finite/non-integer `frame_index` →
  `FAILED_NUMERICAL`, not an exception.
- Missing *enabled* signals latch `uncertain`: missing EOS (preset A/F),
  missing ending (E/F), missing progress (all progress presets). Preset F
  can no longer emit `COMPLETE_FULL` with absent ending/EOS; E/F on
  ending-absent sequences now end `FAILED_UNCERTAIN_END`. Pinned by
  `test_missing_required_signals_fail_closed` and the updated
  `test_premature_native_eos_progress_high`.
- `ControllerConfig.__post_init__` now validates `jump_eps` (finite,
  (0,1]), `jump_sustain`, `progress_warmup_frames`, `ending_threshold`,
  `eos_veto`, and RMS ratios (finite, 0 < exit ≤ enter). Pinned by
  `test_config_validation_rejects_bad_values`.

## Blocking item 3 — EOS countdown semantics and preset-F hang — FIXED

- Countdown parity with Track A `controller_gen.py` is **retained
  deliberately** (arm + decrement on the crossing frame, so N fires at
  `t_cross+N−1` and 0≡1) and now documented on `_update_eos`; the
  coordinator verified the identical code shape in
  `reviews/20261229_night/stage0/controller_gen.py` (lines ~254–258,
  before the `isfinite` guard at line 263).
- Sticky-0 reuse fixed: when EOS drops to/below threshold while the
  countdown sits at 0, the expiry is voided and re-armable; dead
  `_eos_expired_ever` replaced by a diagnostic expiry counter. Pinned by
  `test_f_eos_vote_fires_and_stale_expiry_rearms` (early spike → drop →
  re-rise votes only after the new countdown, t39).
- Preset-F silent hang fixed: recovery now also enters when progress is
  complete but unconfirmed (vetoed hangover + no ending/EOS confirmation),
  ending in explicit `FAILED_UNCERTAIN_END` instead of a 60 s bounded hang.
  Pinned by `test_f_unconfirmed_completion_recovers_instead_of_hanging`.
  The short-click `0 < active_frames < min_active` case takes the same
  path (recovery entry requires only `active_frames > 0`).

## Blocking item 4 — preset B floor deviation — FIXED-DOCUMENTED

- Default `rms_floor_db` lowered −48 → −60 dBFS (Neon's suggested value);
  with −60 the exit clamp engages only below p90 < −38 dBFS and enter
  below p90 < −46 dBFS. The module docstring now states the deviation
  plainly: preset B is "Track A v1 + floor/stall guard", **not** bit-exact
  v1, and an exact-v1 control remains available via `rms_floor_db`
  override. The winsorized-p90 median collapse on >50%-quiet histories is
  retained Track-A parity behavior and documented as such.
- Pinned behaviorally by `test_rms_floor_boundary_minus55` (−55 dBFS
  speech is active under −60, stalled under −48).

## Blocking item 5 — serving contract documentation — FIXED-DOCUMENTED

`FrameSignals` docstring now specifies: progress = post-sigmoid head
output on `z_cond.float()`; ending = raw logit on the same `z_cond.float()`;
EOS under CFG = `out_eos(z_guided)` (deployment must document its branch);
rms is post-decode for frame t while heads are pre-sample for frame t, so
callers step once per emitted frame and break after emission at
`StepResult.frame`. Also fixed in code: Branch-2 RMS path now requires
`_progress_run >= 2` (no single-frame dip bypass;
`test_quiet_final_consonant_progress_veto` D stop 49→50), progress
running-min/jump stats ignore the first `progress_warmup_frames` (default
3) frames, and `_state()` never reports completion states while
`uncertain` is latched.
**DEFERRED-LAN:** fractional-eps length scaling (a 0.05 fraction is 0.1 s
on a 2 s utterance but 0.8 s on a 16 s one). Not fixed by design in this
window: eps values are calibration parameters for the Gate-0 audit on real
captures, to be swept per length stratum and preregistered before the
held-out validation. Recorded as an open risk in `LAN_PLAN.md`.
Clock control must likewise use a causally computed reference duration —
stated in the LAN plan Gate 0.

## Blocking item 6 — mutation-surviving test gaps — FIXED (12 of 10 listed)

Added: stuck frame_index (controller + replay), F eos_vote + re-arm,
mid-recovery resume retains attempts, transient `prog=None` latch,
jump small/short no-false-positive, NaN on unused signal, winsorized
click, replay prefix invariance, ClockTracker `signals()` +
`reference_seconds`, −55 dBFS floor boundary, out-of-range progress,
missing-signal fail-closed, config validation. Two straight-line docs
deliberately not "fixed": the exact recovery stop frame is pinned
implicitly by the resume test's attempt count, and the 1-ULP IEEE-754
boundary in `build()` fixtures is recorded as a known fragility (tests
pass; a benign refactor touching fixture interpolation must re-pin).
Suite: 35 tests in `test_c3_controller.py`, all passing.

## Non-blocking notes accepted without code change

- GPU→CPU sync packing (one transfer per frame for eos/progress/ending):
  serving-wrapper guidance for the LAN live-smoke step; recorded in
  `LAN_PLAN.md` step 3 prerequisites.
- `O(512 log 512)` per-frame RMS cost confirmed acceptable at 12.5 fps.
- Confirmed invariants (bounded termination for integer indices,
  uncertain-never-success, counted recovery) were re-verified by the
  coordinator against the patched source during the fix pass.

## Verdict of this reconciliation

All six blocking items are closed or explicitly deferred with reasons and
LAN falsifiers. The controller is **CPU-VERIFIED / SYNTHETIC-ONLY**:
fail-closed behavior is demonstrated on synthetic adversarial sequences;
no claim is made about real-audio serving performance until the LAN Gate-0
audit and live smoke (steps 1–3 of `LAN_PLAN.md`) run.
