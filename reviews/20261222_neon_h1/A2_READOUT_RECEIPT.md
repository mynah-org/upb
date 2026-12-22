# Track C A2 (sec.68) readout receipt (2026-12-22 night)

Cells on dgx1 (activation_patching 9237dea2, sec.68 A2 unlock):
A2-C9 smoke PASS (identity exact, see below), batch C1/C2/C3 PASS.
Readout `readout_a2.py` on dgx1 (cpu.sh): thresholds reproduce the
frozen Gate-0a values exactly (probe_frozen −4.857163,
probe_primary −6.958065, posterior_f5 −2.093172); 15 pairs, 60 cell
items, 0 skipped dirs. Raw: A2_READOUT.json (this dir). Worker-side
decide initially failed on a parents[2] path bug in the /tmp copy
(IndexError); fixed by upward repo-root search, verdict reproduced
identically on worker and locally.

## Numbers (per-pair estimand, probe_frozen)

| quantity | value |
|---|---|
| clean gap median (15 pairs) | +3.430 (replicates A3/Gate-0b) |
| floor (25% of gap) | 0.857 |
| A2-C1 (tgt a1.0) median d | **+3.384** (CI95 [0.798, 4.486]) |
| A2-C2 (tgt a0.5) median d | +1.277 |
| A2-C3 (wrong a1.0) median d | +0.205 |
| S = median[d(C1)−d(C3)] | +2.954, CI95 [1.118, 3.602] |
| A2-C9 identity | exact_zero true, token_exact true (n=14 usable, 1 cap-excluded) |
| cap excluded | C1 1, C3 1, C9 1 (frames ≥240) |

## Verdict (sec.68 locked rule): SUPPORTED-directional

Median d(C1) +3.384 ≥ floor 0.857; S CI95 lower bound +1.118 > 0;
dose monotone (C2 +1.277 ≤ C1). For contrast, A3's A1 cell read
C1 median +0.212 (INCONCLUSIVE, below floor) on identical pairs —
the A2 segment-final site delivers ~16× the A1 suffix site's median
effect, consistent with the geometry prediction (attenuation 0.64
own-units at d vs 0.38 at d+1 measured on captures; the causal
readout ratio is larger than the geometric ratio, so geometry is a
contributing, not sole, explanation).

Scope of the claim: directional causal control of the nasal modifier
by LOPO steering at the differing segment, on these 15 PT pairs,
probe_frozen leg. Not a compositional-generalisation claim (no held-
out modifier/host combinations here), not acoustic-realisation
evidence (probe leg only, as sec.65/68 define), and C1's CI95 lower
bound (0.798) sits just below the floor — the SUPPORTED gate rests
on the point median + specificity CI as preregistered, not on the
C1 CI excluding the floor. Next per sec.68: propagation/acoustic
legs and held-out-combination tests need their own preregistrations.
