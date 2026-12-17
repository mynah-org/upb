# Night-2 receipt — 2026-12-16→17 (autonomous continuation)

Budget ≈142+ used / 380 (guard reads at queueing). Incident recovered:
dgx disk gate (373 GB free < 375 GB required) refused three trains;
25 GB of regenerable derived checkpoints (BBI α grid s11, gdose grafts)
moved dgx→dgx2 hash-verified to `exp/nc1/E1-DERIVED-moved-20261217/`
(receipts moved with them) — move-aside, no evidence deleted.

## Dose isolation (§33) — language-specific dose effect

| arm | donor | PV500 caps | target PER@500 |
|---|---|---|---|
| FR R3 (B3, night-1) | 722 rows/3 h | 10/13 | 0.105 |
| FR R1 (§33) | 238 rows/0.97 h | **4/3** | 0.132/0.140 |
| DE R1 (night-1) | 241 rows/1 h | 1/0 | 0.079/0.082 |
| DE R2 (§33) | 484 rows/2 h | **1/1** | 0.077/0.075 |

Same language FR: cutting unique donor hours 3→1 cuts caps 13→3-4.
Same language DE: doubling 1→2 h does not raise caps. Caps are not a
universal dose law — FR content/readers interact with dose. DE remains
the positive control (acquisition + retention at both doses).

## Sequential cumulative (§34 SEQ-DEES)

W2→DE@500→ES@500 (seed 11): ES PER 0.093 (direct-ES 0.087; vs ZS2
−0.043 CI<0) — second acquisition works. DE retention Δ **+0.0372**
CI [+0.027,+0.048] — past the §34 falsifier (+0.03): the second step
measurably erodes the first language (not erasure: 0.121 vs ZS 0.226).
PV macro +0.0169 caps 7. Cumulative building at this recipe interferes.

## Contrasts (CPU subagent, reviews/20261217_contrasts/)

- DE `ç|x`: Real→Real validated (AUC 0.956, recall 0.942, FA 0.038,
  CODEC tier not done). Applied: ç judged-positive **0.996/0.991 @500
  vs 0.314 zero-shot** — DE acquired the new segment.
- ES `ɾ|r` and lenition: INCONCLUSIVE on two instruments (missing:
  surface-realisation labels / continuancy probe). No ES phoneme claim.

## Tamil gate

Real floor PER **0.479 > 0.40 → INVALID_EVALUATOR** (coverage 1.000;
zero retroflex phones emitted). Tamil acquisition stays OFF until a
valid recogniser/instrument exists. (reviews/20261217_floor_late/)

## M1/M2 (boundary_gaps.py, Neon #4)

M2 shipped SHIP-WITH-FIXES → all blocking defects fixed + 9 regression
tests (fail on old revision), worker smokes re-run. Status Experimental;
generation-side gaps remain unquotable until human-fixture calibration
(CTC blank inflation vs data_N spillover — opposite signs, never pool).

## T3 fragment donor (§35)

Pre-check: B3@500 on FR-frag panel caps 8/98 (W2 1/98; full panel ~1/100).
T3 (frag donor, 704 rows sliced from R3 by data_N words[] + trough cuts,
receipted; two fail-closed recoveries: receipt fields, dev speaker
disjointness): **PV500 caps 3/2, FR-frag caps 0/98 both seeds** —
fragment donor training prevents caps. Costs: full-FR PER +0.040/+0.037
vs B3 (material → mechanism verdict INCONCLUSIVE per Neon guard), and a
donor-seconds confound (fragments expose ~1/3 seconds/step; FRA-R1 shows
dose alone also cuts caps). Late-stop falsifiers do not fire (FULL
trail>5s 1/100 vs B3 3/100; max-gap scale retained ≈1.0×).

## Not verified / next

- Codec tier for ç cell; ES contrast instruments; Tamil recogniser.
- T3 donor-seconds matched control (full-utterance donor at matched
  seconds/step) — the discriminating follow-up.
- DE promotion still blocked (s23 retention CI-upper +0.0236 > +0.015;
  codec tier pending) despite acquisition + ç measured.
- M1 human fixture (owner labelling) before any pause claim.
