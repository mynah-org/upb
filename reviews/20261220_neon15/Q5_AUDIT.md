# Q5 audit — PT substitution matrix Δ + replay exposure (2026-12-20)

Neon #15 Q5 step 1 (CPU, 0 GPU-h). Script: `q5_audit.py` run on dgx via
`cpu.sh`; output `q5_audit.json` (this directory). Edit-distance ops
diag-first backtrace (same preference as the §59 decomposition;
parent ins 116 / del 610 reproduced exactly).

## Substitution Δ vs parent (PT panel, n=168)

| arm | Δins | Δdel | Δsub(signed) | top-5 pair share of positive Δsub | top ref phones by Δsub |
|---|---|---|---|---|---|
| STEP4 (§58 A1-recipe diag) | +16 | +21 | +32 | 0.367 | ɐ 51, ʊ 39, ɹ 15, ɨ 13 |
| A1 (§58, 1000nat) | +45 | +29 | +46 | 0.259 | ɐ 47, ʊ 32, ɾ 18, ə 14 |
| A2 (§58, boosted) | +56 | +37 | +190 | 0.451 | ɐ 106, ɨ 53, ʊ 29, ɹ 24 |
| B1 (§59, 1000nat s23) | +47 | +52 | +21 | 0.340 | ɐ 67, ʊ 37, ɨ 15 |
| B2 (§59, PT×3 s23) | +60 | +31 | +177 | 0.446 | ɐ 98, ʊ 43, ɨ 40, ŋ 21 |
| B3 (§59, 2000nat s23) | −25 | −22 | −71 | 0.270 | ʊ 21, ɹ 20, ɐ 16 |

## Reading (MEASURED; mechanism INCONCLUSIVE)

- Erosion is **diffuse** (top-5 share 0.26–0.45), led by vowel-quality
  drift (ɐ→a dominant pair in every eroding arm; ʊ, ɨ, ə next), not by
  a few concentrated contrasts. Q5's "contrast-targeted" replay is
  therefore phone-class-targeted (vowel quality in diverse contexts),
  not pair-targeted.
- Boosted arms (A2, B2) **double** the dominant ɐ erosion (106/98 vs
  47/67) and raise Δsub ~4× over their natural counterparts: more PT
  share = more of the same drift. Confirms the §59 dose finding from
  the substitution side.
- B3 (2000 natural) is negative on all three op classes vs parent —
  its PT improvement is broad-based subs+ins+del reduction, not a
  trade-off reshuffle.

## Exposure (PT replay manifest, staging-step4 pool)

196 unique rows, **28 speakers**, 2,853.5 manifest seconds (~14.6 s/row).
At the B3 recipe (2,000 steps × batch 8, replay share 0.75, PT row
share 196/3,021 ≈ 6.5%): ≈778 PT draws expected, i.e. each unique PT
row replayed ~4× on average, from only 28 speakers. Exposure is
narrow in speaker/context diversity even where seconds are ample —
consistent with diffuse vowel drift surviving replay.

## Next per Neon Q5 ordering (training changes gated on the probe)

1. Gradient-cosine / representation-drift probe (~0.1–0.2 GPU-h) —
   interference vs allocation discrimination; owed before any recipe
   change.
2. Then, in order: (1) phone-class-targeted (vowel-quality) replay
   with expanded speaker/context coverage at matched speech-seconds;
   (2) short low-LR consolidation branch from the 1,000-step
   checkpoint; (3) functional distillation only if (1)(2) falsified.
No replay change is preregistered yet; §61 design waits on R1 + EOS.
