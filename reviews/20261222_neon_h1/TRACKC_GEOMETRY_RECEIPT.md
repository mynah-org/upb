# Track C post-A3 geometry check (3b, analysis only, 2026-12-22 night)

Inputs: Gate-0A captures (15 pairs, transferred read-only from dgx2
`exp/nc1/PTPREFILL-CAPTURE-GATE0A`, 126 MB npz set) — same pairs as A3.
Script: `trackc_geometry.py` (this dir); raw `trackc_geometry.json`.

Method: per pair, A1-anchored L12 delta = prefill row at segment
position d+1 (first segment after the single differing symbol;
anchored_span.segment_suffix_span k=1), mod − host. LOPO mean over the
other 14 pairs (the vector A3 C1 applied at alpha=1.0).

## Results (A1 suffix position d+1)

| quantity | value |
|---|---|
| delta norm median (min–max) | 7.42 (spread CV 0.19) |
| pairwise cosine between pair deltas | median 0.34 |
| cos(d_i, LOPO_i) | median 0.60 (min 0.50) |
| attenuation along own direction (LOPO projected, own units) | **median 0.38** (0.29–0.62) |
| LOPO norm / median own norm | 0.62 |

At the differing position d itself (A2 segment-final, for contrast):
cos_to_lopo median 0.76, attenuation median 0.64, pairwise cos 0.59.

## Reading

The A1 suffix position (d+1) is where per-pair deltas are *least*
shared across pairs: LOPO steering delivers only ~0.38 of an own-pair
delta along each pair's own direction. Gate-0b transplant (+1.15 pooled)
replaced rows outright (full donor rows at the A1 span); A3 C1's
effective own-direction dose is ~0.38× that geometry before any
downstream nonlinearity. This quantitatively accounts for a large part
of the Gate-0b→A3 gap (clean gap median +3.43; C1 median +0.212, floor
0.857) without impugning the measurement chain: C9 identity is exact,
dose C2<C1 monotone, falsifiers in-band. Remaining gap sources
(mean-delta vs full-row transplant structure; probe-direction alignment
of the shared component; downstream propagation) are NOT resolved here.

## Consequence for the next Track C cell (design input, not a claim)

A2-position (d) LOPO steering is the motivated alternative intervention:
same pairs, same falsifier battery (identity C9-style alpha=0, wrong-
delta, distant-span, KV-bypass), anchored mode A2 instead of A1, where
geometry predicts ~0.64 own-units median (vs 0.38). If A2 steering also
fails the sec.65 floor while geometry says dose is adequate, the
limiting stage is downstream of the representation (probe/decoding),
which would redirect Track C to propagation interventions. Requires its
own preregistration before queueing; A3 verdict itself unchanged
(INCONCLUSIVE stands).
