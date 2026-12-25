# EOS-invariance proxy scan over existing artifacts (2026-12-25 night)

Method: `eosinv_scan.py` over existing evaluator `results.json` artifacts on
dgx1 (0 GPU-h). Bands are duration-ratio PROXIES (premature <0.8, late >1.25,
cap = hit_max_frames); denominators include reference silence, so these are
not content-completion measurements (`ANALYSIS_existing.md` §1). Panels differ
across artifacts unless stated; cross-artifact claims below rest only on the
matched pair.

Receipts: `scan_v1.json` (14 artifacts), `scan_pt_v1.json` (FREECAP/pt = D3A3000).

## Matched panel: G1-original-EMA vs A0-EMA (n=127, seed 11, same readout)

| artifact | median ratio | premature<0.8 | late>1.25 | cap |
|---|---|---|---|---|
| G1-original-ema-matched | 0.978 | 18/127 [.092–.213] | 26/127 | 3/127 |
| A0-ema-matched | 0.976 | 21/127 [.111–.240] | 26/127 | 1/127 |

The cumulative DE→ES→PT acquisitions from G1 to A0 leave the EOS proxy bands
statistically indistinguishable on this matched panel (overlapping Wilson
intervals, near-identical medians and late counts). This is proxy-level
invariance evidence for the first three cumulative steps — not a content
verdict, and not evidence about later steps (AR) or other panels.

RAW vs EMA on G1 (same panel): cap 23/127 (raw) vs 3/127 (EMA); late 41 vs 26.
Weight averaging materially reduces cap/late proxies. A1-ema (3 seeds pooled,
n=381): premature 54 [.110–.180], late 81, cap 18 — same proxy regime as A0.

## Unmatched panels (recorded, not compared as deltas)

- A0PREV per-language (seed 11): it prem 11/28, es 24/76, de 42/100, en 3/30.
- AB6n step-1000 arms: gen_qx (AR-heavy panel, n=407) premature 194/407
  [.429–.525], median ratio 0.805; gen_zx 66/146; gen_hx 45/100; gen_sx 20/58;
  gen_pv 41/188 late 26 cap 8. Panels differ per cell; no cross-cell delta
  claimed.
- FREECAP/pt = D3A3000 on pt100 seed 11: premature 18/100 [.117–.267],
  late 2/100, cap 0/100 ([0–.037] upper bound still above a 2% caps gate at
  this n — caps8 leg needs n≥~150 to certify).
- D3b gallery (ANALYSIS_existing.md): premature-proxy 21/78, ar 9/10 median
  0.695 — Arabic remains the worst premature-proxy language in every panel
  measured.

## Reading

EOS proxy pathology is present from G1 onward and does not measurably worsen
across DE/ES/PT acquisition on the one matched panel available; it also does
not improve. The AR step and PT steps show the worst language-local proxies,
consistent with §58–§62 readouts. A permanent versioned EOS battery
(PROTOCOL.md) on matched panels per acquisition remains the correct
instrument; tonight's scan is its P0 rescoring layer over existing artifacts,
not a substitute.
