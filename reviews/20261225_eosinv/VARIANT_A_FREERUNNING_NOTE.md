# Variant (a) heads on free-running generations (2026-12-25 night)

Captures: FREECAP/pt (D3A3000, 100 items, natural EOS −1.0, seed 11) and
FREECAP/pt_mismatch (100 items, deterministic IPA derangement, 0 fixed
points) via `tf_freecap.py` (hash bd80e136... deployed; smoke-verified
npz/trace alignment 3/3, steps 455). Heads retrained exactly as
`screen_a.py` (closed-form ridge, speaker-disjoint even-speaker train split).

Receipts: `eval_v1.json` (TF-transfer, on-track only), `eval_v2.json`
(+ free_div + free-trained block), `pathology_v1.json` (natural defects).

## 1. TF -> free-running transfer on on-track generations (specificity)

| arm | dim | TF div terminal AUC | free terminal p (mean) | free terminal m p90 | clock MAE |
|---|---|---|---|---|---|
| z | 1024 | 0.837 | 0.900 | 0.334 | 0.121 |
| z+L12+L20 | 3072 | 0.853 | 0.881 | 0.630 | 0.077 |

TF-trained heads do not false-fire wildly on correct free-running text:
p_hat ends near 0.88–0.90. Specificity holds at terminal frame; z+L12+L20
m_hat p90 (0.63) is high — frame-level m_hat is not clean free-running.

## 2. Deranged-prefix mismatch: measured null (design correction)

Free-running generations conditioned on a wrong IPA plan are faithful to
that plan. TF-transfer terminal AUC on pt_mismatch vs pt: z 0.499,
z+L12+L20 0.503. Free-trained arms (speaker-disjoint, all taps incl. Z):
AUC 0.41–0.52 (z .413, Z .524, z+Z .410, zL12L20 .432, ZL12L20 .452,
all .434). This is the expected result, not a head failure: there is no
internal plan/realization disagreement to detect. Z carries no
plan-mismatch signal in this design (its .524 is the max of six arms at
n=47+47 — noise-range). Any future variant-(a) free-running divergence
test MUST use natural defects against the model's own plan (below), or
audio-side manipulations; wrong-prefix generation cannot test m_hat.

## 3. Natural defects: premature-proxy generations (n=18 vs 80 in-band)

Labels = duration-ratio proxy (<0.8 premature; FREECAP/pt ev results).

| arm | p_terminal median prem / inband | AUC p (prem lower) | AUC m_framemax (prem higher) |
|---|---|---|---|
| z | 0.887 / 0.904 | 0.615 | 0.424 |
| z+L12+L20 | 0.841 / 0.885 | 0.724 | 0.384 |

Reading: terminal p_hat is directionally lower when the model stops early
(AUC 0.72 best arm) but remains ~0.84 — it does not saturate to 1.0 at EOS
(no hard H-PARALLEL jump), and it does not fall to the realized fraction
either. m_hat does not flag natural premature stops (AUC < 0.5).
Against INDUCTION_PREREG gates (terminal AUC ≥0.85 forms; block serving if
p_hat > 0.85 at verified premature stops): zL12L20 median 0.841 sits at the
block boundary with proxy labels — **advisory/diagnostic only, no serving
use**. The frozen cursor readout is weak-moderate on natural defects.

## Conclusion

Variant (a) as built (TF-trained linear heads) is a teacher-forced-regime
belief monitor. Free-running natural-defect sensitivity: p_hat weak
(AUC .72, labels noisy, n=18), m_hat absent. This supports the pre-existing
branch logic: (a) does not clear serving gates; Level-II induced
representation (variant b/c) remains the open scientific branch but its
preregistration gates (L*≥12 localization, H-PARALLEL, R_oracle≥0.50,
owner GO for training change) are unmet tonight — no training launched.
M3 premise check: Z-side plan signal absent where plan==realization by
construction; M3's discriminating tests are the latent-manipulation arms
in M3_FEASIBILITY.md, still pending REAL_MIMI_RT capture.

NOT verified: content-level labels for the 18 premature-proxy items
(duration-ratio proxy only); m_hat behaviour on repetitions/babble
free-running (no such captures exist); any serving claim.
