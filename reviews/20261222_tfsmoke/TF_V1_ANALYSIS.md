# TF v1 analysis (2026-12-22) + TF v3 corrected design

Data: D3A3000 pt11r3 + PAR23 pt11 (COMPLETE, fail-closed verified);
pv cells queued (pv11r2 dgx, PAR pv r2 dgx2) on the assign_prompts fix.

Measured (judged pt, n=34): D3A3000 good 5/early 7/late 22; PAR23
4/7/23. Free-run D3A3000 same items: 25/7/1. stop-gt_len median 0
(real crossings 34/34 logit[stop]>-1). TF early == free early 6/7.
Logit@Tend (audio clock): TF median -11.5 (6% > -1); free-run good
items -8.9 at Tend-1 (spike-like head, no ramp). TF/free logit
cross-correlation median lag -14.5 frames (pace+leading silence).

Reading: under GT history the head fires at stream/audio end
(trailing silence included), not at labelled content end. PAR and
D3A3000 share the profile -> TF/E6 do not explain the PAR->D3A EOS
difference. Naive TF v2 trim (sec.64b, smoke queued pt11v2) is
non-discriminating by causality (Neon): pre-trim states identical
to v1; post-trim free-tail firing confounds stream-end tracking
with discontinuity response. sec.64b decision bands superseded.

## TF v3 design (preregister next window before running)
Script: tf_eos.py extensions (new flags, default off):
- --trim-frac F: truncate GT at round(F * Tend_frames) for judged
  items (F in {1.0, 0.5}); Tend = midpoint of [end_min,end_max]*FPS.
- --silence-continue S: after trim, feed Mimi-encoded silence latents
  (encode 3 s of digital silence once per run, normalized identically)
  for S frames instead of free-running the model tail.
Cells per judged item (paired): {trim 1.0, trim 0.5} x {silence-cont}
on pt (34) + pv (90), arms PAR23 + D3A3000. Primary endpoint:
uncensored firing rate (logit > -1 strictly; loop-end never counts)
within [trim, trim+12] + paired delta-logit at k in {3,6,12}.
A1 both-fire-only-at-Tend / A2 both-fire / B neither -> branch per
Neon reconciliation (reviews/20261222_neon_h8/RECONCILIATION.md).
Cost ~0.2-0.5 GPU-h/cell-set; smoke one entry first.
Also owed: _eos_loss longest-in-batch label-drop audit (objective3)
and TF pause/stretch probe design for any future H8 claim.
