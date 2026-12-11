# Night of 2026-12-11/12: results as they are read (appended; reading rules in NIGHT_PLAN.md)

Rates are "judged marked at the expected position" by the pair probe unless a line says otherwise. Tables:
`results/night/iv_tables/`, `results/night/identity/`. Paired differences: speaker bootstrap on common tokens.

## 1. Necessity on zˤ — hybrid zˤ-held-out arm, whole held-out panel (read 22:10 UTC)
150 marked tokens (122 speakers), 24 plain-twin tokens; every token scored under every intervention (unread 0).

| intervention at inference | marked rate on zˤ | paired difference from untouched | false alarm on plain z |
|---|---|---|---|
| none | 0.727 [0.656, 0.794] | — | 0.042 |
| pharyngeal feature removed (lane and interaction input) | 0.073 [0.033, 0.117] | −0.653 [−0.729, −0.577] | 0.000 |
| modifier lane's contribution removed (feature still read by the interaction term) | 0.087 [0.045, 0.132] | −0.640 [−0.715, −0.564] | 0.000 |
| interaction term off | 0.693 [0.620, 0.763] | −0.033 [−0.084, +0.013] | 0.042 |
| norm-matched random vector ADDED to the marked token | 0.553 [0.472, 0.632] | −0.173 [−0.240, −0.113] | 0.000 |
| encoder OUTPUT of the token replaced by plain z's | 0.067 [0.028, 0.108] | −0.660 [−0.735, −0.583] | 0.000 |
| encoder outputs of the NEIGHBOURS replaced | 0.667 [0.593, 0.738] | −0.060 [−0.103, −0.021] | 0.042 |

Reading, by the rules written before:
- **Necessity SUPPORTED**: removing the feature brings the rate to the plain twin's false-alarm level with no unread
  token, and a random vector of the same size costs 0.17, not 0.65: the drop is not fragility to a perturbation of
  that size (the model is somewhat sensitive to it: 0.17 is not zero).
- **Path**: the modifier lane carries it; the interaction term's contribution is not distinguishable from zero here
  (−0.03, interval spanning zero: not an equivalence).
- **Where**: at the token. Replacing the token's own encoder output removes the effect; replacing its neighbours'
  costs 0.06 (interval excluding zero: a small contextual contribution, not co-necessity).
- Not licensed by this table: sufficiency (the plain-z injection cells are running), composition, identity.

## 2. What the recogniser decodes at the zˤ position (EXPLORATORY: not the calibrated identity rule)
The phone recogniser has no pharyngealised symbols; its free decoding, aligned to the expected phones, says whether
the consonant at the position is decoded as the BASE z, as another consonant, or is missing. The row of real
recordings is the ceiling of this reading. No threshold, no copy-synthesis condition, no held-out split: counts only.

| system (150 zˤ tokens each) | decoded as z | marked AND decoded as z | marked, decoded otherwise | decoded s | deleted |
|---|---|---|---|---|---|
| real recordings | 0.87 | 121 (0.81) | 18 | 2 | 1 |
| hybrid parent (no Kabyle) | 0.77 | 31 | 7 | 19 | 4 |
| hybrid seen arm | 0.78 | 112 (0.75) | 30 | 0 | 4 |
| hybrid held-out, seed 1 | 0.75 | 78 (0.52) | 31 | 0 | 10 |
| hybrid held-out, seed 2 | 0.67 | 69 (0.46) | 37 | 11 | 6 |
| hybrid held-out, seed 3 | 0.53 | 66 (0.44) | 56 | 22 | 8 |
| flat seen arm | 0.78 | 86 (0.57) | 29 | 0 | 4 |
| flat held-out | 0.77 | 22 (0.15) | 8 | 4 | 0 |
| shuffled held-out, seed 1 (NDR-01) | 0.09 | 0 | 33 | 19 | 30 |
| atomic held-out (`<unk>` row) | 0.02 | 1 | 62 | 0 | 21 |
| hybrid held-out, modifier lane removed | 0.87 | 10 | 3 | 0 | 1 |
| hybrid held-out, output replaced by z's | 0.85 | 7 | 3 | 5 | 0 |
| hybrid held-out, random vector added | 0.69 | 58 | 25 | 11 | 7 |
| hybrid held-out, interaction off | 0.72 | 80 | 24 | 0 | 10 |

Reading (exploratory; every sentence needs the calibrated rule before it is a finding):
- The modifier probe alone overstates the held-out result as a statement about the SEGMENT: of the hybrid held-out
  tokens judged marked (0.71-0.81), those also decoded as z are 0.44-0.52 of all tokens, against 0.81 on real
  recordings and 0.75 for the hybrid seen arm. Still three times the flat held-out arm (0.15).
- Seed 3, the seed with the highest marked rate (0.81), is the one with the fewest z decodings (0.53) and 22 tokens
  decoded as s: part of its marked tokens look devoiced. The three seeds differ more on this reading than on the probe.
- **The atomic `<unk>` arm's 0.42 and the shuffled arm's marked tokens are not z**: 1 and 0 tokens are marked and
  decoded as z. Whatever those arms produce at the position, the recogniser does not hear the base consonant. This
  is direct support for "not a floor of the segment" and, for the shuffled arm, for reading NDR-01 as a control
  that produces another sound.
- Removing the modifier lane gives the decoding profile of real plain z (0.87 as z, 13 marked): the intervention
  yields a plain z, not a damaged token.

## 3. Sufficiency on plain z — hybrid zˤ-held-out arm, plain-twin panel (read 22:30 UTC)
111 plain z tokens (84 speakers) in sentences without any emphatic; all scored in every cell.

| intervention on plain z | judged marked | paired difference from the untouched run |
|---|---|---|
| none (through the launcher) | 0.036 [0.009, 0.075] | — |
| pharyngeal feature injected | 0.486 [0.396, 0.584] | +0.451 [0.359, 0.549] |
| injected, interaction term off | 0.477 [0.392, 0.570] | +0.441 [0.355, 0.533] |
| norm-matched random vector added | 0.027 [0.000, 0.061] | −0.009 [−0.028, 0.000] |

Recogniser decoding of the same tokens (exploratory): decoded as z 0.955 untouched, 0.84 injected, 0.82 injected
without interaction, 0.91 with the random vector.
- **Sufficiency SUPPORTED** by the rule written before: injecting the feature on a plain z, in sentences with no
  emphatic, makes about half the tokens judged marked; a random vector of the same size does nothing. The interaction
  term is not needed for it. The rate (0.49) is below the held-out zˤ rate in emphatic sentences (0.73): the feature
  alone does not give all of it (context, or the scorer's expectation of z at that position, may account for the rest).
- Together with section 1: on this arm the pharyngeal feature in the modifier lane is necessary and sufficient for
  the probe's "marked" verdict at the token. This is a statement about one acquisition seed of one parent and about
  the probe's verdict, not about consonant identity.

## 4. Voicing: an acoustic rule that FAILED its calibration, and what its scores show (exploratory)
`experiments/r9/next/voicing.py`: periodicity and low-band energy of the consonant window. Calibrated on real
recordings (z, zˤ voiced; s, sˤ voiceless; threshold on half the speakers, rates on the other half): the best
variant (two-feature score, window ±0.12 s) reaches AUC 0.90 / 0.90 and balanced accuracy 0.84 / 0.83 on z|s and
zˤ|sˤ; the gate is 0.90 and 0.85. **Status: rejected** (three window widths were tried on the same report half; no
further tuning). No voicing statement is licensed tonight.
The uncalibrated scores, share of tokens above the fitted threshold (real: z 0.78, zˤ 0.81, s 0.20, sˤ 0.15):

| system | zˤ tokens | plain z tokens |
|---|---|---|
| hybrid seen | 0.94 | 0.88 |
| hybrid held-out, seed 1 | 0.87 | 0.88 |
| hybrid held-out, seed 2 | 0.63 | 0.71 |
| hybrid held-out, seed 3 | 0.61 | 0.61 |
| hybrid parent | 0.65 | 0.79 |
| flat held-out | 0.81 | 0.83 |
| hybrid held-out seed 1, modifier lane removed | 0.79 | 0.83 |
| hybrid held-out seed 1, random vector added | 0.69 | 0.88 |

Reading (exploratory, two uncalibrated readings that agree): seeds 2 and 3 score lower on zˤ, where the recogniser
decodes s for 11 and 22 tokens — but their PLAIN z tokens score lower too (0.71, 0.61 on 24 tokens), and seed 1
shows no loss with the lane at full strength (0.87, against 0.79 with the lane removed). So what looks like
devoicing follows the SEED, not the modifier: it does not support "the modifier lane disturbs voicing", and it
agrees with the science review's reading (`review/NEON_SCIENCE_REVIEW3.md`, point 1): the interference hypothesis
is not licensed by seed 1. The lane-removal cells on seeds 2 and 3 (queued) are the direct test.

## 5. Joint holdout {zˤ, ðˤ}, hybrid arm (XJH; read 22:40 UTC; the matched flat arm's panel is still queued)
zˤ panel, 150 marked and 24 plain tokens, all scored. Hybrid arm trained without zˤ AND ðˤ, seed 1.

| arm | marked rate on zˤ | false alarm on z | paired difference from the single holdout, seed 1 |
|---|---|---|---|
| single holdout (no zˤ), seeds 1 / 2 / 3 | 0.727 / 0.707 / 0.813 | 0.04 / 0.00 / 0.08 | — / −0.02 [−0.10, 0.06] / +0.09 [0.01, 0.17] |
| **joint holdout (no zˤ, no ðˤ)** | **0.593 [0.513, 0.671]** | 0.00 | **−0.133 [−0.221, −0.046]** |
| flat, single holdout | 0.200 | 0.04 | −0.527 |
| hybrid parent | 0.253 | 0.21 | −0.473 |

By the rule written before: the joint arm is below the single holdout's three seeds and the paired interval against
seed 1 excludes zero → **part of the held-out zˤ rate depends on a voiced-obstruent emphatic (ðˤ) being trained**;
most of it does not: 0.59 with no false alarm is still far above the flat arm and the parent. One seed; the claim
"hybrid advantage without ðˤ" waits for the flat joint arm's panel (trained; readout at the end of worker 1's lane).

## 6. Extended causal cells on zˤ (hybrid held-out arm, seed 1; read 23:05 UTC)
| intervention | marked rate | decoded as z (exploratory) |
|---|---|---|
| none | 0.727 | 0.75 |
| modifier lane and interaction both removed | 0.073 | — |
| whole modifier lane removed (every modifier) | 0.087 | — |
| **another modifier instead (labialised: an untrained row of the same size, 5.38 against 5.28)** | **0.060 [0.026, 0.099]** | **0.90** (no token decoded as s) |

- The marking is specific to the pharyngeal DIRECTION: an untrained modifier of the same size at the same place
  gives the false-alarm level. Size alone does nothing.
- The same cell answers the science review's "norm swamping" alternative for the base consonant: a modifier of that
  size that is NOT pharyngeal leaves z decoded as z in 0.90 of the tokens (plain z: 0.87-0.96). So the lower z rate
  of pharyngealised tokens (0.75 here, 0.78 in the seen arms, 0.87 on real zˤ) goes with pharyngealisation itself —
  the recogniser on pharyngealised audio, or a real effect of the pharyngeal direction — not with the lane's size.
  Exploratory reading; the calibrated identity rule is still missing.

## 7. Joint holdout: marking transfers, the BASE does not (read 23:15 UTC; exploratory readings, large effect)
The modifier probe gave the joint-holdout hybrid arm (no zˤ, no ðˤ in acquisition) 0.59 on zˤ (section 5). The two
readings that look at the consonant itself say those tokens are not z:

| arm (150 zˤ tokens) | decoded as z | marked AND decoded as z | decoded s | deleted | acoustic voicing score above threshold |
|---|---|---|---|---|---|
| real recordings | 0.87 | 121 | 2 | 1 | 0.81 (real sˤ: 0.15, real s: 0.20) |
| hybrid seen, seeds 1 / 2 / 3 | 0.78 / 0.79 / 0.86 | 112 / 100 / 118 | 0 / 3 / 4 | 4 / 5 / 2 | 0.94 (seed 1) |
| hybrid, zˤ held out, seeds 1 / 2 / 3 | 0.75 / 0.67 / 0.53 | 78 / 69 / 66 | 0 / 11 / 22 | 10 / 6 / 8 | 0.87 / 0.63 / 0.61 |
| **hybrid, zˤ AND ðˤ held out** | **0.07** | **3** | **54** | 25 | **0.27** |
| flat, zˤ held out, seeds 1 / 2 / 3 | 0.77 / 0.85 / 0.87 | 22 / 9 / 21 | 4 / 2 / 4 | 0 / 0 / 3 | 0.81 (seed 1) |

In the same joint-holdout arm PLAIN z is intact: 22 of 24 tokens decoded as z, voicing score above threshold for
0.70. Of its zˤ tokens judged marked, 29 are decoded s, 21 a, 15 deleted. Both readings are uncalibrated (the
decoding has no pharyngealised symbols; the voicing rule failed its gate at balanced accuracy 0.83), but they are
independent of each other and agree, and the effect is not marginal.

Donor exposure in acquisition (tokens in the rows the trainer keeps; at most 3,000 donor rows are drawn per run):

| holdout | ðˤ (voiced fricative) | rˤ (sonorant) | tˤ (voiceless stop) | sˤ (voiceless sibilant) |
|---|---|---|---|---|
| zˤ | 3,056 | 910 | 1,075 | 330 |
| zˤ and ðˤ | 0 | 622 | 872 | 280 |
| zˤ and sˤ (XZS, queued) | 2,999 | 856 | 1,042 | 0 |

Reading:
- **What transfers to an unseen segment is the pharyngeal marking; the base consonant's voicing comes with the
  donors.** With the voiced emphatic ðˤ trained (3,056 tokens) the held-out zˤ is mostly a voiced z-like sibilant;
  with only sˤ and tˤ as obstruent donors it is mostly a voiceless, s-like one — the model then realises "sibilant
  + pharyngeal" as the emphatic sibilant it knows, sˤ. HYPOTHESIS (strongly suggested, not established): the
  modifier lane's pharyngeal direction is not independent of voicing; it carries what its donors have in common.
- This replaces the evening's "the modifier interferes with identity at its trained strength" with a sharper claim:
  the interference depends on DONOR COMPOSITION, not on the lane's size (the size control, section 6, is clean;
  seed 1 with ðˤ trained is clean).
- Consequence for every earlier number: "held-out zˤ marked at 0.71-0.81" is a statement about pharyngeal marking.
  As a statement about the segment, the single holdout gives 0.44-0.52 (marked and decoded as z) and the joint
  holdout about 0.02. The flat arms keep z (0.77-0.87) because they do not mark it.
- Prediction written before the XZS result (zˤ and sˤ held out; donors ðˤ 2,999, tˤ, rˤ): held-out zˤ stays
  voiced and z-like (as in the single holdout), and held-out sˤ is pulled towards a VOICED sibilant (more tokens
  decoded z than in the day's sˤ-held-out arm). If instead sˤ stays voiceless there, the base's own voicing wins
  when the donors disagree, and the joint-holdout result needs another explanation.

Next experiment this designs (not queued: it needs filtered donor manifests and their audit): **graded donor
exclusion**. Hold zˤ out and give the acquisition 0, 10 %, 30 %, 100 % of the ðˤ rows (same rows otherwise, same
seed), hybrid and flat; read marked rate, decoded-as-z and the acoustic voicing score per dose. A monotone rise of
"marked and z" with the ðˤ dose, flat staying at its floor, would establish the donor dependence; a step at any
non-zero dose would say a few examples of a voiced emphatic are enough. About 0.9 GPU-h per arm.
