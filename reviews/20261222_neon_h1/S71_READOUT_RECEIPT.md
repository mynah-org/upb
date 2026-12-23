# §71 EOS follow-up readout (2026-12-23, descriptive-pattern)

Cells (D3A3000, items_gt Tend_GT clock, tf_eos dgx1 sha 9a722d1a3174c42c;
independent review of the sec.71 delta: no blocking defect,
`reviews/20261223_a2acoustic/REVIEW_tf71.md`). BASE = sec.66 BASE cells
(matched items via q2_readout paired restriction; denominators stated).
Pre-insert identity exact (0 divergent) in every cell.
Raw readout JSON: `q2_s71_pv.json`, `q2_s71_pt.json` (this directory).

## FREEZE50 (insert 50 frames at midpoint, full content)

| panel | n | median d_orig | median d_manip | window fired | median Δlogit k3 |
|---|---|---|---|---|---|
| pv | 159 | +50 | 0 | 150/159 | +0.27 |
| pt | 100 | +50 | 0 | 100/100 | -0.10 |

Firing shifts by exactly the inserted length at K=50, as at K=25
(sec.66): insertion tracking is exact at both doses. 6 pv items fire
during the insert (censored in d_manip terms; d_orig median unaffected).

## DELETE_ABS (fixed D=25 deleted at midpoint, both panels)

| panel | n applied | median d_orig | median d_manip | window fired | median Δlogit k3 |
|---|---|---|---|---|---|
| pv | 104 | +8.5 | +33.5 | 42/104 | -5.54 |
| pt | 100 | -17.0 | +8.0 | 51/100 | -6.18 |

Locked predictions: pure TIMER -> d_manip ~ +25 both panels;
RESIDUAL/PROGRESS -> d_manip ~ 0 both panels with the sec.66 panel
divergence collapsing. **Neither holds: no convergence** (d_manip gap
25.5 frames between panels; pv overshoots +25, pt sits between 0 and
+25), and logits are strongly depressed on both panels (cf. BASE
window 143/159 pv, 96/100 pt). Even at fixed D=25 the midpoint deletion
derails firing (delayed, suppressed, logit-depressed) rather than
revealing a clean clock reading — the DELETE family is
operationalisation-limited by discontinuity, as Neon consultation #2
anticipated from the sec.66 pt DELETE pattern. The sec.66 DELETE panel
divergence (pv d_manip +2.0, pt +58.5 at D~13/36) is not resolved by
fixing D; it changes sign/magnitude with D, consistent with derailment
rather than clock geometry.

## FREEZE_TRUNC50 (insert 50 + truncate 50)

| panel | n applied | median d_orig = d_manip | window fired | median Δlogit k3 |
|---|---|---|---|---|
| pv | 28 | +2.0 | 19/28 | -3.82 |
| pt | 100 | +1.0 | 65/100 | -2.77 |

Logit depression at the original clock grows with truncated amount
(K=25: ~-2.0 both panels; K=50: -3.82 pv / -2.77 pt) — monotone in
missing content, as the progress-gating prediction requires. pv
applied n is small (28: tail > 50 frames is rare on this panel).

## §71 decision (descriptive-pattern, locked)

- FREEZE50 exact +50 shift: tracking of inserted time is exact. (Consistent
  with both timer and progress-x-silence; insertions do not discriminate.)
- DELETE_ABS: **no coherent pattern** (locked coherence required
  cross-panel convergence). DELETE-family cells are retired as clock
  probes: discontinuity derailment dominates at D=25 as at D~13/36.
- FREEZE_TRUNC dose-monotone depression: content-progress modulation of
  EOS logits confirmed at K=50.
- Timer-vs-pure-progress remains OPEN after §71 (see sec.66 corrigendum
  S69-02). The discriminating cells are §71b TRUNC_ONLY (no midpoint
  discontinuity; Tend_manip = Tend_orig - 25 observable) and RATE_SLOW
  (full content, uniform warp), queued behind the pv11/pt11 dumps.
  H8-lite stays excluded (sec.64c trigger unmet); H1 not reopened.
- No promotion; research cells only. Queue note: first §71 dispatch
  failed all 7 entries pre-execution (brace interpolation, zero GPU-h),
  recovered via requeue (STATE 2026-12-23).
