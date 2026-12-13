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

## 8. Further causal cells on zˤ (hybrid held-out arm, seed 1; read 23:30 UTC)
Whole held-out panel, 150 zˤ tokens of 122 speakers, no unread token; difference against the untouched arm on the
same tokens, speaker bootstrap. Table: `results/night/iv_tables/` (zx_ext4).

| intervention | marked rate | difference | plain z judged marked (24) |
|---|---|---|---|
| none | 0.727 [0.656, 0.794] | — | 0.04 |
| core made voiceless at the token, modifier kept (zˤ → the core of s + pharyngeal) | 0.573 [0.493, 0.650] | −0.153 [−0.231, −0.077] | 0.04 |
| encoder OUTPUT at the token moved half-way to plain z's | 0.060 [0.026, 0.099] | −0.667 [−0.738, −0.593] | 0.00 |
| encoder output at the token replaced by plain z's (read earlier) | 0.067 | −0.660 | 0.00 |
| encoder output of the neighbours replaced (read earlier) | 0.667 | −0.060 [−0.103, −0.021] | 0.04 |

- The marking survives a change of the BASE (0.57 with a voiceless core): it is carried by the modifier, on a base
  it was never paired with in training either. What that token then sounds like (an sˤ?) is the identity reading,
  pending.
- Half the dose at the encoder output already removes the marking completely (0.06, the plain level). The response
  to the output is not linear in the spherical dose: the strength sweep on the modifier lane (0 … 1.5) is the
  measurement of the curve; this cell only says the half-way point is already below threshold.
- Seeds 2 and 3 of the random-vector control and the remaining plain-z cells are scored but not yet tabulated.

## 9. sˤ held out: what the recogniser decodes at the sˤ position (EXPLORATORY, same limits as section 2)
57 sˤ tokens, all read. "marked and s" = judged marked by the probe AND decoded as s.

| arm | decoded as s | marked and s (of 57) | marked, not s | most frequent other decoding |
|---|---|---|---|---|
| real speech | 0.91 | 39 | 5 | — |
| hybrid parent (no Kabyle) | 0.79 | 8 | 0 | — |
| hybrid, all segments seen | 0.68 | 29 | 10 | deleted 3 |
| **hybrid, sˤ held out** | **0.89** | **26** | 3 | — |
| flat, all segments seen | 0.79 | 24 | 4 | f 3 |
| **flat, sˤ held out** | **0.54** | **14** | 12 | **f 15** |
| shuffled, sˤ held out (defective control, NDR-01) | 0.18 | 5 | 22 | deleted 10 |

- On the marking alone the two held-out arms were not separated (hybrid 0.51, flat 0.46, difference +0.10
  [−0.06, 0.27]). Read as a SEGMENT (marked and still an s) the hybrid held-out arm gives 26 of 57 and the flat one
  14 of 57; the flat arm turns 15 tokens into f. Exploratory: one seed, uncalibrated decoding, no interval yet
  (paired speaker bootstrap of the joint outcome to be computed with the calibrated rule).
- This is the opposite side of section 7: for sˤ the remaining donors (tˤ, the voiceless emphatic, and ðˤ, zˤ) leave
  the hybrid's base intact (0.89 against 0.91 on real speech); for zˤ without ðˤ the base moved to the voiceless
  donors. Consistent with "the base follows what the donors share", not a test of it; XZS is the test.

## 10. Content completion: the first calibration of a completion rule FAILS on Kabyle (read 23:45 UTC)
Controls with a known answer, 192 real Kabyle recordings (8 skipped), STIT's tail verifier, three candidate rules.
Share judged COMPLETE:

| control (truth) | exact (every phone) | tolerant (P(≥2 missing) < 0.5) | coverage ≥ 0.9 |
|---|---|---|---|
| complete recording (complete) | 0.45 | 0.51 | 0.57 |
| complete, last reference phone wrong (complete) | 0.02 | 0.36 | 0.47 |
| cut before the last phone (one phone missing) | 0.01 | 0.37 | 0.48 |
| cut at 70 % of the phones (truncated) | 0.00 | 0.00 | 0.00 |
| complete + 4 s of other speech (complete) | 0.51 | 0.54 | 0.63 |
| cut at 70 % + 4 s of other speech (truncated) | 0.14 | 0.20 | 0.24 |

- No rule is usable as a completion label on Kabyle: half of the COMPLETE real recordings are judged incomplete by
  every rule (0.45-0.57). The verifier is specific on clean truncation (0 of 192) and loses that under later speech
  (0.14-0.24 of truncated items judged complete), which is exactly what a head-silenced dump contains.
- What the owner's hypothesis predicted is visible and measured: the exact rule calls "complete with a wrong final
  phone" incomplete (0.02), the tolerant rules do not separate it from one missing phone (0.36 against 0.37) — a
  single doubtful phone is not evidence of truncation — but they also miss half of the complete items, so
  tolerance alone does not give a label.
- Cause not established. Candidates: the phone recogniser on Kabyle (it has no Kabyle training; 8 of 200 texts do
  not even map), references that are cuts of longer sentences, the neutralisation table. The same controls are now
  running on the seven parent languages of the preservation panel (12 recordings each — a first look, small), where
  the stop failures were measured and the recogniser is on firmer ground.
- Decision: NO EOS refit is released. The labels of the dump-labelling tool stay unvalidated supervision until a
  completion rule passes these controls (complete ≥ 0.9 judged complete, truncated ≤ 0.05, under later speech too).
  Thresholds were not relaxed. The control set and the rules are a candidate STIT capability (generic completion
  assessment); UPB keeps only the EOS-head training and calibration.

### 10b. The same controls on the parent languages (read 00:05 UTC; 12 recordings per language — a first look)
Share judged complete, tolerant rule (exact rule in brackets); `measured` = recordings whose phones map.

| language | measured | complete | wrong final phone | one phone missing | cut at 70 % | cut at 70 % + other speech |
|---|---|---|---|---|---|---|
| it | 12 | 1.00 (1.00) | 0.83 (0.00) | 0.83 (0.00) | 0.00 | 0.08 |
| en | 12 | 0.83 (0.67) | 0.75 (0.00) | 0.67 (0.00) | 0.00 | 0.33 |
| cs | 12 | 0.92 (0.83) | 0.75 (0.17) | 0.75 (0.00) | 0.00 | 0.25 |
| sw | 12 | 0.83 (0.67) | 0.83 (0.00) | 0.83 (0.00) | 0.00 | 0.25 |
| hi | 6 of 12 | 0.50 (0.17) | 0.50 | 0.50 | 0.00 | 0.00 |
| yo | 3 of 12 | 0.33 (0.00) | 0.33 | 0.33 | 0.00 | 0.00 |
| xh | 1 of 12 | — | — | — | — | — |

- With 12 items an observed 12 of 12 still allows a true rate of 0.76; none of this is a calibration. What it shows:
  on it / en / cs / sw the tolerant rule does what was asked of it — a wrong final phone is not a truncation (0.75-0.83
  judged complete, against 0.00-0.17 for the exact rule) and a clean 30 % cut is never judged complete — at the
  price, by construction, of not seeing ONE missing phone (0.67-0.83).
- Exact final-phone recognition IS an over-restrictive proxy for content completion where the recogniser is good:
  it rejects 17-33 % of complete recordings in en / cs / sw and every complete recording with a deviant last phone.
- Two things still block a label: later speech makes 8-33 % of truncated items look complete (the rule must be
  applied to the audio UP TO the candidate stop, not to the whole dump — which the prefix method of the labelling
  tool does, and which these controls did not yet test), and hi / xh / yo / kab are not covered (phones that do not
  map, or a recogniser that does not follow the language).
- Next (CPU, no release depends on it): the same controls at 100+ recordings per language from the training-side
  evaluation manifests of it / en / cs / sw; a prefix-evaluated variant of the two "other speech" controls; then, only
  if complete ≥ 0.9 and truncated ≤ 0.05 hold with intervals, labels for those four languages only.

## 11. Controls completed (read 00:05 UTC)
**Random vector added to the modifier lane at the zˤ tokens, three seeds** (hybrid held-out arm, 150 tokens):
0.553 / 0.653 / 0.653 against 0.727 untouched (−0.173 [−0.240, −0.113], −0.073 [−0.141, −0.007], −0.073
[−0.134, −0.014]). A disturbance of that size costs 7-17 points; the removals cost 64-66.

**Plain z, final table** (111 tokens, 84 speakers, every token scored in every cell; `zt_final`):

| cell | judged marked | difference against the null edit |
|---|---|---|
| null edit | 0.036 [0.009, 0.075] | — |
| pharyngeal modifier injected | 0.486 [0.396, 0.584] | +0.450 [0.359, 0.549] |
| injected, interaction term off | 0.477 [0.392, 0.570] | +0.441 [0.355, 0.533] |
| interaction term off, nothing injected | 0.036 | 0.000 |
| random vector, seeds 1 / 2 / 3 | 0.027 / 0.036 / 0.036 | −0.009 / 0.000 / 0.000 |

Tool defect found on the way and fixed (to be entered in the ledger): a cell whose scoring had not finished shrank
the inventory of EVERY system in the table (111 tokens read as 66). The table tool now refuses exports with
different reference inventories. No published table was affected (each was read after its scoring ended; inventories
150 and 111 as stated).

## 12. sˤ held out: removing the pharyngeal feature, hybrid AND flat (read 00:05 UTC)
57 sˤ tokens and 45 plain s, all scored. Each arm against its own untouched output on the same tokens.

| arm (sˤ never in training) | untouched | pharyngeal feature removed at the token | difference | plain s judged marked |
|---|---|---|---|---|
| hybrid | 0.509 [0.375, 0.643] | 0.053 [0.000, 0.113] | −0.456 [−0.589, −0.327] | 0.04 → 0.02 |
| flat | 0.456 [0.328, 0.582] | 0.140 [0.055, 0.236] | −0.316 [−0.441, −0.182] | 0.09 → 0.09 |

- In BOTH arms the marking of a segment never seen in training depends on the pharyngeal feature of its input: the
  flat encoder also composes sˤ from its features. Feature-driven composition is therefore not specific to the
  modifier lane; on sˤ the two architectures are not separated on marking (section 9 of the day readout) and both
  are causally feature-driven here.
- What still separates them is on zˤ (flat held-out 0.09-0.20 against 0.71-0.81, three seeds) and, exploratory, on
  the base consonant of sˤ (section 9 above). Why the flat encoder composes sˤ and not zˤ is open; the donor
  account of section 7 predicts it (the voiceless donors tˤ and — for zˤ's arm — sˤ itself carry "sibilant /
  voiceless + pharyngeal"; nothing voiced and sibilant does), and XZS and the graded donor exclusion test it.
- The flat arm keeps 0.14 after removal (hybrid 0.05): intervals overlap; not a difference.

### 10c. Larger run on it / cs / en: INVALID as a calibration (kept; read 00:35 UTC), and the labels of the two dumps
- The only larger parent-language panel on the worker (67 / 52 / 49 recordings) is the cross-voice panel: its rows
  are PAIRS of the same sentence, one of them with an edited reference (k written as q). The "other speech" appended
  to a truncated item was therefore often the same sentence, and half of the references do not match their audio.
  Its numbers (truncated + other speech judged complete 0.50-0.70; Italian clean cuts 0.21) measure that confound,
  not the rule, and are not used. Files kept under `COMPLETION/` on the worker; summaries not copied as evidence.
- Valid so far: Kabyle at 192 recordings (no rule usable) and the 12-per-language first look (section 10b).
- A proper control set needs: ≥ 100 recordings per language with unique texts, the appended speech taken from a
  different text (and, as a second control, a different language), and the prefix-evaluated variant. That is a STIT
  capability with fixtures, not an experiment script; proposed for the day, CPU only.
- Dump labels with the mapping fallback (v5, thresholds unchanged): 131 of 402 items labelled for the hybrid
  held-out arm, 134 of 402 for the flat seen arm; 240-242 rejected as "text never complete", 28 with phones that do
  not map. One third labelled, by a rule that has not passed its controls: NOT sufficient reliable supervision.
  **No EOS refit released.**

## 13. Modifier strength sweep on held-out zˤ (hybrid held-out arm, seed 1; read 00:45 UTC)
The modifier lane of the zˤ tokens multiplied by a factor at inference (1.00 = the model as trained; 0 = lane
removed). Speakers split once, before reading, by `sha256("upb-sweep-split/1|speaker")` (even = selection). Every
token scored in every cell. Judged marked:

| factor | selection (77 tokens, 63 speakers) | report (73 tokens, 59 speakers) | whole panel (150) | plain z, whole panel (24) |
|---|---|---|---|---|
| 0 | 0.09 | 0.08 [0.03, 0.15] | 0.09 | 0.00 |
| 0.25 | 0.05 | 0.08 [0.03, 0.15] | 0.07 | 0.00 |
| 0.50 | 0.05 | 0.08 [0.03, 0.15] | 0.07 | 0.00 |
| 0.75 | 0.64 | 0.58 [0.46, 0.69] | 0.61 | 0.04 |
| **1.00** | **0.79** | 0.66 [0.55, 0.76] | 0.73 | 0.04 |
| 1.25 | 0.70 | 0.70 [0.59, 0.81] | 0.70 | 0.04 |
| 1.50 | 0.60 | 0.67 [0.56, 0.78] | 0.63 | 0.04 |

- The response is a THRESHOLD, not a slope: nothing up to half strength (the level of the removed lane), most of the
  effect at 0.75. This agrees with the half-dose cell at the encoder output (section 8).
- The selection half picks the trained strength (1.00). On the report half the trained strength gives 0.66 and
  stronger factors 0.70 and 0.67: no gain shown from amplifying (intervals overlap widely; not evidence that there
  is none). The trained modifier sits on the plateau, about a quarter above the threshold.
- Plain z is not made marked by any factor (the factor is applied to zˤ tokens only; this column is a check of
  side effects on neighbours).
- Pending for the same cells: the base-consonant decoding per factor (does a stronger modifier cost the z?), the
  seen arm and seeds 2 / 3, and sˤ.

## 14. Strength sweep: other seeds, the seen arm, and sˤ (read 01:50 UTC; whole panels, every token scored)
| arm | factor 0 | 0.50 | 0.75 | 1.00 (trained) | 1.50 |
|---|---|---|---|---|---|
| hybrid, zˤ held out, seed 1 | 0.09 | 0.07 | 0.61 | 0.73 | 0.63 |
| hybrid, zˤ held out, seed 2 | 0.09 | 0.15 | — | 0.71 | — |
| hybrid, zˤ held out, seed 3 | 0.15 | 0.17 | 0.70 | 0.81 | — |
| hybrid, zˤ SEEN in training | 0.16 | 0.55 | — | 0.95 | 0.96 |
| hybrid, sˤ held out (57 tokens) | 0.05 (feature removed) | 0.14 | — | 0.51 | 0.67 |

- **The threshold replicates over the three acquisition seeds** of the held-out arm: half strength is at the level
  of the removed lane (0.07-0.17), three quarters gives most of the effect (0.61, 0.70).
- **The seen arm is graded instead**: half strength keeps 0.55 [0.47, 0.63] of 0.95. A model that has heard zˤ needs
  less of the modifier; a model that composes it needs nearly all of it. The lane is necessary in the seen arm too
  (0.16 [0.11, 0.22] without it): having seen zˤ did not move the marking into the core.
- **sˤ held out gains from amplification**: 0.67 [0.53, 0.79] at 1.5 against 0.51, +0.158 [0.017, 0.304] on the
  same 57 tokens; plain s unchanged (0.04). One comparison on one seed, no selection / report split (the panel is
  too small to halve), one of several cells read tonight: a HYPOTHESIS that the trained strength is below the
  plateau for sˤ, to be confirmed on other seeds and with the base-consonant reading before it is used.
- **Side observation, seen arm**: plain z in the same sentences is judged marked in 0.33 of 24 tokens when zˤ is
  untouched and in 0.00 when the lane of the zˤ tokens is removed (−0.33 [−0.55, −0.16]); 0.08 at half strength.
  The false alarms on plain z of the seen arm follow the neighbouring zˤ: the model spreads the marking over the
  word or sentence (as Kabyle does: emphasis spreads), it does not confuse z with zˤ in isolation. 24 tokens; a
  panel of plain z WITHOUT any emphatic nearby already exists (the plain-twin panel) and reads 0.04 for the
  held-out arm — the seen arm's reading on it is the check, queued for the day.

## 15. Joint reading per strength: the modifier costs the base consonant (EXPLORATORY decoding, read 02:00 UTC)
Same 150 zˤ tokens; "decoded as z" is the uncalibrated recogniser reading of sections 2 and 9 (real zˤ: 0.87,
121 marked and z). Hybrid arm with zˤ held out, seed 1:

| factor | judged marked | decoded as z | marked AND z (of 150) | deleted |
|---|---|---|---|---|
| 0 | 0.09 | 0.87 | 10 | 1 |
| 0.25 | 0.07 | 0.87 | 8 | 1 |
| 0.50 | 0.07 | 0.89 | 8 | 1 |
| **0.75** | 0.61 | **0.85** | **76** | 8 |
| **1.00 (trained)** | 0.73 | 0.75 | **78** | 10 |
| 1.25 | 0.70 | 0.47 | 54 | 20 |
| 1.50 | 0.63 | 0.20 | 14 | 34 |

- **The marking and the base trade against each other above the threshold.** Up to half strength the token is a
  plain z (0.87-0.89, the real-speech level). At 0.75 the marking is there and the base is still intact (0.85); at
  the trained strength the base starts to go (0.75); beyond it the token is destroyed (deletions and back vowels:
  0.47, then 0.20). The joint outcome is flat between 0.75 and 1.00 (76 and 78 of 150) and collapses after.
- So amplifying is not a way to more zˤ: the marked-rate plateau of section 13 hides a falling base. The trained
  strength is at the upper edge of the usable window, not below it. This is the measured form of the identity
  interference: the modifier direction, scaled up, overwrites what makes the token a z.
- Seed 3 at 0.75: marked 0.70, z 0.65, 70 marked and z (trained strength, section 2: 66): the same flat joint
  outcome; 21 tokens decoded as s at 0.75 in that seed.
- Seen arm: 0.50 → z 0.85, 74 marked and z; 1.00 → 0.78, 112; 1.50 → 0.65, 95. The same trade, later and milder.
- **sˤ held out**: 0.50 → s 0.96, 8 marked and s; 1.00 → 0.89, 26; 1.50 → 0.84, **34** (real speech 39 of 57). For sˤ
  the joint outcome still RISES at 1.5: the base tolerates the stronger modifier (0.84) and the marking gains. The
  trained strength is below the usable optimum for sˤ and at its edge for zˤ — one seed each for the high factors.
- **Base swap** (the voiceless core with the pharyngeal modifier, section 8): decoded as z 0.02, as s 62 of 150,
  judged marked 86 of 150. The core decides the base, the modifier decides the marking: the two inputs act on two
  separable properties of the output — until the modifier is strong enough to damage the base.
- Flat arm, sˤ held out: removing the pharyngeal feature brings "decoded as s" from 0.54 back to 0.84 (the 15 f
  disappear). In the flat encoder the feature that marks is also what breaks the base.
- Limits: recogniser decoding, not the calibrated identity rule; one seed for most cells; no interval on the joint
  outcome yet. Hypotheses that follow (not claims): (a) a per-segment or learned strength would serve sˤ and zˤ
  better than one global scale; (b) keeping the modifier orthogonal to the directions that carry manner and voicing
  of the core would widen the window; (c) the flat encoder's failure mode is base destruction, the hybrid's is
  under-marking. Each has a cheap test on existing checkpoints before any training.

## 16. Joint holdout {zˤ, sˤ}: both arms, both panels (XZS; read 03:45 UTC)
Neither sibilant emphatic in training (ðˤ 2,999, tˤ 1,042, rˤ 856 tokens remain). One seed per arm. Marking by the
calibrated probe with speaker bootstrap; "decoded" is the exploratory recogniser reading.

| | zˤ judged marked (150) | plain z marked (24) | zˤ decoded z | zˤ marked AND z | sˤ judged marked (57) | plain s marked (45) | sˤ decoded s | sˤ marked AND s |
|---|---|---|---|---|---|---|---|---|
| real speech | — | — | 0.87 | 121 | — | — | 0.91 | 39 |
| hybrid, single holdout | 0.727 | 0.04 | 0.75 | 78 | 0.509 | 0.04 | 0.89 | 26 |
| **hybrid, {zˤ, sˤ} out** | **0.693** [0.623, 0.760] | 0.04 | **0.78** | **80** | **0.333** [0.214, 0.458] | 0.00 | 0.86 | 18 |
| hybrid, {zˤ, ðˤ} out | 0.593 | 0.00 | 0.07 | 3 | — | — | — | — |
| flat, single holdout | 0.200 | 0.04 | 0.77 | 22 | 0.456 | 0.09 | 0.54 | 14 |
| **flat, {zˤ, sˤ} out** | **0.060** [0.026, 0.099] | 0.04 | 0.83 | 7 | **0.140** [0.053, 0.236] | 0.02 (1 unread) | 0.89 | 7 |

Paired differences on the same tokens:
- hybrid − flat, both with {zˤ, sˤ} out: zˤ **+0.633 [0.560, 0.705]**; sˤ **+0.193 [0.088, 0.305]**; plain twins 0.00
  and −0.02.
- hybrid, {zˤ, sˤ} out − single holdout: zˤ −0.033 [−0.122, 0.052] (no loss shown; not equivalence);
  sˤ −0.175 [−0.304, −0.051].
- flat, {zˤ, sˤ} out − single holdout: zˤ −0.140 [−0.207, −0.073]; sˤ −0.316 [−0.436, −0.200].

Reading:
- **The flat encoder's composition of a sibilant emphatic rested on the OTHER sibilant emphatic.** With both out it
  is at the false-alarm level on zˤ (0.06) and near it on sˤ (0.14). What looked like feature composition in the flat
  arm on sˤ (sections 9 of the day and 12 here) was largely transfer from the nearest seen neighbour (zˤ).
- **The hybrid encoder keeps zˤ whole without any sibilant emphatic**: marking 0.69, base 0.78, 80 tokens marked and
  z against 78 in the single holdout and 121 on real speech. Its sˤ drops (0.33; 18 marked and s) but stays above
  the flat arm. With this holdout the two architectures ARE separated on sˤ, which the single holdout could not
  show.
- **Prediction written before the result (section 7): half right.** "zˤ stays voiced while ðˤ is in training":
  confirmed (0.78 decoded z, no s). "sˤ is pulled toward a voiced sibilant": NOT confirmed — sˤ stays s (0.86; one
  token decoded z). The donor account must be narrower than stated: a held-out emphatic loses its base when NO
  remaining emphatic obstruent shares its voicing (zˤ without ðˤ: the donors were tˤ and sˤ, both voiceless), and
  keeps it when one does (sˤ here still has tˤ; zˤ here still has ðˤ). Two holdouts, one seed each: a hypothesis
  with one confirming and one disconfirming detail on record; the graded exclusion of ðˤ is the direct test.
- Why the hybrid's sˤ MARKING falls without zˤ while its zˤ marking does not fall without sˤ is open (ðˤ, six times
  more frequent than any voiceless emphatic, may carry most of the modifier's training; the strength result of
  section 15 — sˤ below its optimum at the trained strength — points the same way).
- Limits: one seed per arm; the flat joint-holdout arm {zˤ, ðˤ} is still to be read; decodings uncalibrated.

## 17. A second, independently trained hybrid parent (P2H; read 06:55 UTC)
Parent 2: the matched parents' recipe with another seed (20261212), 8,000 steps; then the seen arm and the
zˤ-held-out arm with acquisition seed 1. Same panel (150 zˤ and 24 plain z tokens, every token scored).

| | parent without Kabyle | Kabyle acquired, zˤ SEEN | Kabyle acquired, zˤ HELD OUT | plain z judged marked (held-out arm) |
|---|---|---|---|---|
| hybrid parent 1 | 0.253 [0.188, 0.327] | 0.947 [0.909, 0.980] | 0.727 / 0.707 / 0.813 (acquisition seeds 1 / 2 / 3) | 0.04 / 0.00 / 0.08 |
| **hybrid parent 2** | 0.233 [0.169, 0.300] | 0.920 [0.873, 0.960] | **0.780 [0.715, 0.841]** (acquisition seed 1) | 0.04 |
| flat parent (one parent) | — | — | 0.200 / 0.09 / 0.18 | 0.04 |

- Parent 2 against parent 1 on the same tokens, held-out arms of acquisition seed 1: +0.053 [−0.021, 0.130]. Against
  the flat held-out arm: +0.580 [0.493, 0.662], false alarms equal.
- **Parent-level replication, stated separately from acquisition-seed replication**: the held-out marking is now
  observed on TWO independently trained hybrid parents (0.73 and 0.78 with the same acquisition seed), each starting
  from the same level without Kabyle (0.25 and 0.23). Acquisition-seed replication (three seeds) exists for parent 1
  only. The FLAT side still rests on ONE parent: "hybrid above flat" is replicated over hybrid parents, not over
  flat parents — a flat parent 2 is the missing cell.
- Two parents are two: this is an observation on a second parent, not an estimate of parent-to-parent variance.
- The seen arm of parent 2 has 0.08 false alarms on plain z where parent 1's has 0.33 (24 tokens; intervals overlap).
- Base consonant of parent 2's arms: decoding running (reported when read).

## 18. The matched flat arm of the joint holdout {zˤ, ðˤ}, and the base consonant on parent 2 (read 07:05 UTC)
**Joint holdout {zˤ, ðˤ}, both arms** (one seed each; 150 zˤ, 24 plain z, every token scored):

| arm | zˤ judged marked | plain z judged marked | decoded as z (exploratory) | marked AND z |
|---|---|---|---|---|
| hybrid, {zˤ, ðˤ} out | 0.593 [0.513, 0.671] | 0.00 | 0.07 (54 tokens decoded s) | 3 |
| flat, {zˤ, ðˤ} out | 0.073 [0.034, 0.116] | 0.08 | pending | pending |
| flat, zˤ out only | 0.200 | 0.04 | 0.77 | 22 |

- hybrid − flat on the MARKING, same tokens: +0.520 [0.434, 0.600]; the flat arm loses what it had (0.20 → 0.07,
  −0.127 [−0.189, −0.066]) when ðˤ is removed too.
- With the matched control read, the architecture-level statement that the evidence supports is about the marking
  only: **in three holdouts (zˤ; zˤ + sˤ; zˤ + ðˤ) the hybrid encoder produces the pharyngeal marking on a zˤ it never
  saw and the flat encoder does not** (0.73 / 0.69 / 0.59 against 0.20 / 0.06 / 0.07; one flat parent, one seed in
  the joint holdouts). It does NOT extend to "the hybrid composes the segment": in the {zˤ, ðˤ} holdout the hybrid's
  marked tokens are not z (3 of 150 marked and z). Marking transfer and segment composition are two findings.

**Base consonant on the second hybrid parent** (exploratory decoding, same 150 tokens):

| | decoded as z | marked AND z |
|---|---|---|
| real speech | 0.87 | 121 |
| parent 1, zˤ held out (acquisition seeds 1 / 2 / 3) | 0.75 / 0.67 / 0.53 | 78 / 69 / 66 |
| **parent 2, zˤ held out** | **0.76** | **90** |
| parent 1 / parent 2, zˤ seen | 0.78 / 0.79 | 112 / 110 |
| parent 2 without Kabyle | 0.85 | 33 |

The joint outcome on parent 2 (90 of 150) is at or above parent 1's three acquisition seeds (66-78); the seen arms of
the two parents agree (112 and 110).

## 19. First relational parent (REL1: every core deranged, modifier relations kept; read 07:20 UTC)
Rules written beforehand: NIGHT_PLAN.md, "Relational parents". Same panel, every token scored, acquisition seed 1.

| arm | zˤ judged marked | plain z judged marked | against hybrid held-out | against flat held-out |
|---|---|---|---|---|
| REL1, zˤ seen | 0.660 [0.582, 0.737] | 0.04 | — | — |
| **REL1, zˤ held out** | **0.333 [0.260, 0.409]** | 0.00 | −0.393 [−0.483, −0.305] | +0.133 [0.045, 0.224] |
| hybrid, zˤ held out (true cores) | 0.727 | 0.04 | — | +0.527 |
| flat, zˤ held out | 0.200 | 0.04 | −0.527 | — |
| hybrid, zˤ seen | 0.947 | 0.33 | | |

- Validity gate "the seen arm acquires zˤ": passed (0.66 − 0.04 = 0.62 ≥ 0.5), though the seen arm itself is lower
  than the true-core hybrid's (0.66 against 0.95). Gates still open: the relational parent's own panel (queued last
  in the lane) and the other emphatics of the held-out arm.
- By the rule fixed beforehand the held-out result falls in the THIRD case — between flat and hybrid, both intervals
  excluding zero — which reads **INCONCLUSIVE at parent level** until the second map is read: a parent whose cores
  are deranged but whose modifier relations are true gives a third of the held-out tokens, above the flat encoder and
  well below the true-core hybrid. If REL2 agrees, the provisional reading is that true core geometry (or another
  property that the derangement also changes: the map stretches core distances, 8.0 against 6.8) contributes about
  0.4 of the 0.5 hybrid-over-flat difference, and the modifier relation alone about 0.13. Not a claim yet.

## 20. Second relational parent (REL2, the bounded map) and the parent-level verdict (read 07:40 UTC)
| arm | zˤ judged marked | plain z | against hybrid held-out | against flat held-out |
|---|---|---|---|---|
| REL2 (bounded derangement), zˤ seen | 0.967 [0.935, 0.993] | 0.04 | — | — |
| **REL2, zˤ held out** | **0.607 [0.527, 0.685]** | 0.00 | −0.120 [−0.217, −0.026] | +0.407 [0.304, 0.506] |
| REL1 (free derangement), zˤ held out | 0.333 [0.260, 0.409] | 0.00 | −0.393 | +0.133 |
| REL1, zˤ seen | 0.660 | 0.04 | | |
| hybrid, true cores, held out / flat held out | 0.727 / 0.200 | 0.04 / 0.04 | | |

- **Verdict by the rule fixed beforehand: INCONCLUSIVE at parent level** — the two maps disagree (0.33 and 0.61), and
  neither falls in the "no detectable difference from hybrid" case (both intervals against hybrid exclude zero) nor
  in the "at the flat level" case (both are above flat with intervals excluding zero). Recorded as such; the
  validity gate on the relational parents' own panels is still queued.
- What the two maps show together, as an observation and not a claim: with the modifier relations kept and the
  cores deranged, the held-out marking is still acquired above the flat encoder, and how much of it survives
  follows how the cores were deranged — the bounded map keeps 0.61 of the hybrid's 0.73 and a seen arm equal to the
  hybrid's (0.97), the free map 0.33 and a weaker seen arm (0.66). HYPOTHESIS for the next cycle: the marking needs
  the modifier relation AND a core geometry in which the base of the held-out segment still lies near where its
  trained neighbours' bases lie; a graded series of derangements (distance moved as the dose) tests it. Two maps,
  one acquisition seed each, core distances not matched between maps: nothing more can be said.
- For the record of predictions: no prediction was written for the ORDER of the two maps; the plan only said both
  had to agree for a parent-level reading. They did not.

## 21. Relational parents before the acquisition, and each arm against its OWN parent (2026-12-12, 08:40 UTC)

Panel `kab_zx2` (150 held-out zˤ, 122 speakers; 24 plain z twins, 22 speakers); all tokens scored, none unread;
speaker bootstrap. Tables: `results/night/iv_tables/RELPE_084023.json`, `REL1OWN_084033.json`, `REL2OWN_084034.json`,
`HYBP2OWN_084034.json`. Reading: judged marked at the expected position — modifier marking, not base identity.

| parent (no acquisition) | zˤ marked | twin z judged marked | vs hybrid parent 1 (zˤ) |
|---|---|---|---|
| hybrid parent 1 | 0.253 [0.19, 0.33] | 0.208 [0.07, 0.41] | — |
| hybrid parent 2 | 0.233 [0.17, 0.30] | 0.167 [0.04, 0.33] | −0.020 [−0.09, 0.05] |
| flat parent | 0.347 [0.28, 0.43] | 0.292 [0.14, 0.46] | +0.093 [0.01, 0.17] |
| relational 1 (free map) | 0.253 [0.19, 0.32] | 0.292 [0.12, 0.50] | 0.000 [−0.06, 0.06] |
| relational 2 (bounded map) | 0.233 [0.17, 0.30] | 0.417 [0.23, 0.62] | −0.020 [−0.10, 0.06] |

Before any acquisition every parent judges about a quarter of the held-out zˤ tokens "marked" and a similar or
larger share of the plain twins: the parents do not separate the pair (the relational 2 parent marks MORE twins than
targets). The intervals of the differences between parents contain zero for the hybrid and relational ones; that is
not evidence that the parents are equal.

| arm vs its own parent (paired, 150 zˤ) | held-out zˤ | gain over own parent | twin false alarm (24) | twin change vs parent |
|---|---|---|---|---|
| hybrid parent 2, held-out arm | 0.780 | **+0.547 [0.47, 0.62]** | 0.042 | −0.125 [−0.32, 0.05] |
| hybrid parent 2, seen arm | 0.920 | +0.687 [0.62, 0.76] | 0.083 | −0.083 [−0.27, 0.08] |
| relational 1, held-out arm | 0.333 | **+0.080 [−0.01, 0.17]** | 0.000 | −0.292 [−0.50, −0.12] |
| relational 1, seen arm | 0.660 | +0.407 [0.32, 0.49] | 0.042 | −0.250 [−0.50, −0.04] |
| relational 2, held-out arm | 0.607 | **+0.373 [0.28, 0.47]** | 0.000 | −0.417 [−0.62, −0.23] |
| relational 2, seen arm | 0.967 | +0.733 [0.66, 0.80] | 0.042 | −0.375 [−0.59, −0.14] |

What this adds to section 20:
- The validity gate of the relational arms is met in the sense that the parents were scored on the same panel with
  no unread token and start at the hybrid parents' level; the low held-out rate of relational 1 is therefore a small
  GAIN (+0.08, interval containing zero — not evidence of no gain), not a low starting point.
- Relational 2's held-out gain (+0.37) is real against its own parent and smaller than either hybrid parent's
  (+0.55 for parent 2). The two relational maps still disagree, so the parent-level verdict of section 20
  (INCONCLUSIVE by the pre-written rule) stands unchanged.
- In every arm the acquisition REMOVES twin false alarms that the parent had (to 0-2 of 24): the acquired behaviour
  separates the pair, the parents' quarter of "marked" judgements does not.
- Not measured here: base identity of the relational arms' outputs (decoding queued separately); only 24 twins.

## 22. Seed replication of the joint holdout {zˤ, sˤ} (stage XZS, seeds 2 and 3; read 09:06 and 09:32 UTC)

Reading rule written before any result (`experiments/r9/next/make_night6_entries.py`): a claim is replicated in a
seed when hybrid − flat is positive with an interval excluding zero, the hybrid rate reaches its floor (zˤ 0.50, sˤ
0.25) and the difference of the twin false alarms is not positive with an interval excluding zero; it stands over
seeds only if BOTH new seeds satisfy it. Same panels, prompts and scorer as seed 1; every token scored, none unread;
speaker bootstrap; paired on tokens. Tables: `results/night/iv_tables/XZSS2_*.json`, `XZSS3_*.json`.

| held-out zˤ (150 tokens, 122 speakers; 24 plain z twins) | hybrid | flat | hybrid − flat | twin false alarm hybrid / flat | twin difference |
|---|---|---|---|---|---|
| seed 1 (section 16) | 0.69 | 0.06 | +0.63 [0.56, 0.71] | — | — |
| seed 2 | 0.720 [0.65, 0.79] | 0.227 [0.16, 0.30] | **+0.493 [0.40, 0.59]** | 0.042 / 0.000 | +0.042 [0.00, 0.14] |
| seed 3 | 0.807 [0.75, 0.87] | 0.120 [0.07, 0.18] | **+0.687 [0.62, 0.75]** | 0.042 / 0.000 | +0.042 [0.00, 0.14] |

| held-out sˤ (57 tokens, 53 speakers; 45 plain s twins, 24 speakers) | hybrid | flat | hybrid − flat | twin false alarm hybrid / flat | twin difference |
|---|---|---|---|---|---|
| seed 1 (section 16) | 0.33 | 0.14 | +0.19 [0.09, 0.31] | — | — |
| seed 2 | 0.526 [0.39, 0.66] | 0.175 [0.09, 0.28] | **+0.351 [0.20, 0.50]** | 0.089 / 0.089 | 0.000 [−0.12, 0.13] |
| seed 3 | 0.597 [0.47, 0.72] | 0.193 [0.10, 0.30] | **+0.404 [0.28, 0.53]** | 0.089 / 0.044 | +0.044 [−0.05, 0.17] |

**Verdict by the rule: both claims REPLICATED over acquisition seeds** (zˤ: both new seeds satisfy the three
conditions; sˤ: both new seeds satisfy them with the 0.25 floor).

What the numbers say beyond the rule:
- The hybrid advantage on the held-out voiced emphatic is stable across three acquisition seeds (+0.49 to +0.69).
  The flat arm is not constant: 0.06, 0.23, 0.12 — the flat encoder's held-out marking varies with the seed more
  than the hybrid's does (0.69, 0.72, 0.81).
- Held-out sˤ is HIGHER in the new seeds (0.53, 0.60) than in seed 1 (0.33): the seed-1 value was the low one of
  three. The failed prediction of section 16 about sˤ (recorded there) is not revised by this; what changes is the
  size of the effect to explain.
- Twin false alarms: hybrid 1 of 24 on z in both seeds (flat 0); on s 4 of 45 in both seeds (flat 4 and 2). The
  intervals of the differences contain zero — with 24 and 45 twins that is not evidence of equal false-alarm rates.

Scope: one hybrid parent and one flat parent (seeds vary the ACQUISITION only: this is acquisition-seed replication,
not parent-level replication — for parents see sections 17, 19-21). Marking at the expected position, not base
identity: the base consonant of these arms was not decoded.

## 23. Core-lane holdout: q held out of the acquisition (stage XQH; read 09:55 UTC)

Panel `kab_qx2` (433 q tokens, 235 speakers; 73 plain k twins, 58 speakers), pair q|k, hybrid parent 1, one
acquisition seed; every token scored, none unread. Table: `results/night/iv_tables/XQH_094952_qk.json`.

| system | q judged marked | twin k judged marked | vs parent (q) |
|---|---|---|---|
| hybrid parent (no acquisition) | 0.090 [0.06, 0.12] | 0.041 | — |
| seen arm (q among the donor rows) | 0.781 [0.74, 0.82] | 0.041 | +0.691 [0.65, 0.74] |
| **held-out arm (every q donor segment excluded)** | **0.046 [0.03, 0.07]** | 0.014 | **−0.044 [−0.08, −0.01]** |

Reading: with q excluded from the donor rows the model does NOT produce a q that the probe marks — the held-out
rate is at (slightly below) the parent's level, against 0.78 when q is seen. Unlike the emphatics, whose mark is one
modifier bit added to a base the model already has, q differs from k in the CORE lane (place); the hybrid encoder's
factorisation did not let the backbone build that place from its features in this arm.
**Hypothesis "composition holds beyond the modifier lane (place + manner)": NOT SUPPORTED by this arm** — recorded as
a failed prediction for the hybrid design, with these limits: one parent, one seed; exposure condition (13 of the
parents' 11,412 pretraining rows carry the symbol q, realisation unverified — it could only have helped); the probe
separates q from k and says nothing else about what was produced at the position (not decoded); no flat arm with q
held out was run, so nothing is said about hybrid versus flat here.

## 24. Joint reading of the day's arms: modifier marking × decoded base (EXPLORATORY; read 12:00 UTC)

Owner's instruction: report identity and marking jointly, not marking alone. Method and limits as in section 12:
the phone recogniser's decode at the token's position (`identity_extract.py`, `identity_summary.py`); it has no
pharyngealised symbols, so it says whether the consonant is decoded as the expected BASE; no threshold, no
copy-synthesis condition; the ceiling of the reading is the row of REAL recordings. Counts over all tokens, no
intervals (exploratory). Summaries: `results/night/identity/summary_d12_{zx,sx,q}*.json`.
**Acoustic voicing check: NOT applied** — the voicing rule failed its calibration gate (section 4) and stays
unvalidated; no voicing statement is made for these arms.

### zˤ panel (150 tokens): "marked AND decoded as z"
| system | marked | decoded z | **marked AND z** | main other decodings |
|---|---|---|---|---|
| real recordings (ceiling) | 139 | 130 | **121** | a 7, o 4 |
| hybrid parent 1 | 38 | 116 | 31 | s 19 |
| hybrid parent 1, zˤ held out | 109 | 112 | **78** | deleted 10, ɔ 6 |
| hybrid parent 2 (HYBP2) | 35 | 128 | 33 | deleted 8 |
| HYBP2, zˤ held out | 117 | 114 | **90** | ɔ 14, o 6 |
| relational parent 1 | 38 | 126 | 36 | deleted 8, s 6 |
| relational parent 1, zˤ held out | 50 | 134 | 45 | — |
| relational parent 2 | 35 | 117 | 32 | dʒ 9, s 9 |
| relational parent 2, zˤ held out | 91 | 36 | **15** | deleted 29, v 19, a 11, ɔ 10 |
| relational parent 2, seen arm | 145 | 129 | 126 | ɔ 9 |
| joint holdout (zˤ + sˤ), hybrid seed 1 | 104 | 117 | **80** | v 8 |
| joint holdout, hybrid seed 2 | 108 | 41 | **25** | v 21, ɔ 17, deleted 16, ð 13 |
| joint holdout, hybrid seed 3 | 121 | 76 | **65** | deleted 14, v 10 |
| joint holdout, flat seed 1 / 2 / 3 | 9 / 34 / 18 | 125 / 133 / 129 | **7 / 26 / 17** | — |

### sˤ panel (57 tokens): "marked AND decoded as s"
| system | marked | decoded s | **marked AND s** | main other decodings |
|---|---|---|---|---|
| real recordings (ceiling) | 44 | 52 | **39** | — |
| hybrid parent 1 | 8 | 45 | 8 | — |
| joint holdout, hybrid seed 1 / 2 / 3 | 19 / 30 / 34 | 49 / 35 / 42 | **18 / 21 / 24** | f 10 (seed 2), f 6 (seed 3) |
| joint holdout, flat seed 1 / 2 / 3 | 8 / 10 / 11 | 51 / 48 / 51 | **7 / 8 / 11** | — |

### q panel (434 q tokens, 73 k twins); the recogniser HAS a q symbol
| system | q: marked by the probe | q: decoded q | q: decoded k | q: decoded p | **marked AND decoded q** | twin k decoded k / ɡ |
|---|---|---|---|---|---|---|
| real recordings (q tokens of the two emphatic panels, 54) | 53 of 53 | 33 | 2 | 1 | **32 of 54** | 34 / 1 of 53 |
| hybrid parent 1 | 39 | 0 | 369 | 8 | 0 | 60 / 0 |
| seen arm (q among the donor rows) | 338 | 27 | 113 | 121 | **27 of 434** | 26 / 26 |
| held-out arm | 20 | 0 | 376 | 5 | 0 | 52 / 1 |

### What this changes (failed predictions recorded explicitly)
1. **The seed replication of section 22 holds for MARKING, not for the joint reading on zˤ.** By "marked AND z"
   the hybrid's three seeds are 80, 25, 65 of 150 against flat 7, 26, 17: in seed 2 the hybrid is at the flat
   arm's level (25 against 26) because the base is no longer decoded as z in 109 of 150 tokens (v, ɔ, deleted, ð).
   The verdict REPLICATED of section 22 stands as written (its pre-written rule was on marking and is not edited);
   **read jointly, zˤ composition is NOT replicated across acquisition seeds (2 of 3)**. On sˤ the joint counts are
   18 / 21 / 24 against 7 / 8 / 11: same direction in the three seeds, at less than two thirds of the real
   recordings' 39, with an f decoding appearing in seeds 2 and 3.
2. **The gain of relational parent 2 (+0.37 marking, section 21) is not a zˤ**: 91 tokens marked, 15 marked and
   decoded as z — BELOW its own parent's 32. Marking was bought by losing the base. Relational parent 1: 45 against
   36. With identity, the parent-level picture is: hybrid parent 1 78, hybrid parent 2 90, relational 45 and 15.
   The parent-level verdict stays INCONCLUSIVE; what the joint reading adds is that only the two hybrid parents show
   a held-out zˤ with its base, and that one of three acquisition seeds of parent 1 does not.
3. **Held-out q is realised as k** (376 of 434 decoded k, as in the parent: 369): substitution by the nearest
   segment the model has, not deletion and not an intermediate. This answers the first question of stage 3 of
   `docs/NEXT_CYCLE.md`.
4. **New negative on the SEEN q arm**: the probe marks 338 of 433 q tokens, but the recogniser decodes q in 27,
   p in 121 and k in 113 (real recordings: 33 of 54 decoded q), and the arm's plain k twins are decoded ɡ as often
   as k (26 / 26; parent 60 / 0). The 0.78 of section 23 is therefore **marking by the probe, not an established
   q**: either the probe's q|k direction accepts a non-uvular realisation (evaluator weakness: a calibration case
   for STIT) or the arm produces a stop the recogniser places elsewhere. Not resolved here; the q capability of the
   seen arm is UNVERIFIED until a listening check and a place measurement decide, and the held-out comparison of
   section 23 is against an unverified reference.
Limits: one recogniser, exploratory decode, no intervals; the real-recording ceiling is itself 0.81 (zˤ), 0.68 (sˤ)
and 0.59 (q) for the joint count, so absolute joint rates are compared with those, not with 1.

## 25. Evaluator calibration on real speech, matched real recordings of the q panel, and what they change (12 December, about 12:35-12:45 UTC; CPU)

Sections 23 and 24 are kept as written. This section adds measurements and CORRECTS two of section 24's readings
where a calibrated rule disagrees with the greedy decode; both readings are reported.

### 25.1 Recogniser on REAL Kabyle (greedy decode at the token; q panel recordings decoded today, 407 files)
| expected | n | decoded as (top) |
|---|---|---|
| q | 434 | q 262, deleted 79, k 19, a 14, p 8, t 8 |
| k | 73 | k 47, deleted 14, ɡ 2 |
| z / zˤ | 76 / 29 | z 73 / z 27 |
| s / sˤ | 363 / 19 | s 322 (ʃ 8, z 4) / s 17 |
| t / tˤ | 73 / 38 | t 62 / t 35 |
| ð / ðˤ | 426 / 68 | ð 204, deleted 75, d 60 / ð 43, v 7 |
| ħ | 72 | ħ 24, h 17, deleted 16 |
| h | 31 | h 22, deleted 5 |
| ʁ | 209 | ʁ 43, q 42, deleted 37, a 23, r 17 |
| χ | 32 | x 17, deleted 8 |
| ʕ | 95 | deleted 27, aː 18, ʕ 14 |
The greedy decode is reliable for the sibilants and the coronal stops (0.85-0.96), usable for q (0.60, almost never
p or k: 0.02 / 0.04) and unreliable for ħ, ʁ, χ, ʕ, ð.

### 25.2 Calibrated two-class rules (`experiments/r9/next/identity_calib.py`; `reviews/20261212_nc1/calib/`)
Feature: log posterior ratio of the two symbols in the token's window; threshold chosen on one half of the SPEAKERS
(fixed hash), rates read on the other half; gate AUC ≥ 0.90 and balanced accuracy ≥ 0.85, per pair.
| rule | tokens (fit / report) | AUC | balanced accuracy | status |
|---|---|---|---|---|
| q against k | 234 + 55 / 200 + 51 | 0.985 | 0.926 (q judged q 0.95, k judged q 0.10) | **validated** |
| z against s (z, zˤ / s, sˤ) | 126 + 268 / 122 + 255 | 0.998 | 0.982; z\|s 0.989, zˤ\|sˤ 0.987 | **validated** |
| ð against t | 371 + 81 / 320 + 53 | 0.965 | 0.904; ðˤ\|tˤ not tested (14 tˤ) | validated for ð\|t only |
| ħ against h | 54 + 24 / 51 + 14 | — | — | **not tested** (fewer than 20 h in a half) |
Limits: real recordings only (no codec condition); two classes — a rule says "q rather than k", "z rather than s",
not "nothing else"; context-disjoint calibration was not done (the panels' sentences are unique, speakers are split).

### 25.3 q: evaluator failure, wrong realisation, or both? BOTH, in measured parts
| system (q panel: 434 q, 73 k) | q judged q by the calibrated rule | probe-marked AND judged q | greedy decode of q: q / p / k | k judged q |
|---|---|---|---|---|
| real recordings | 419 (0.97) | 416 | 262 / 8 / 19 | 6 of 73 |
| parent | 28 (0.06) | 10 | 0 / 8 / 369 | 3 |
| **seen arm** | **302 (0.70)** | **276** | 27 / 121 / 113 | 13 |
| q held out | 24 (0.06) | 9 | 0 / 5 / 376 | 4 |
Token by token on the same sentences: of the 262 q tokens the recogniser decodes q in the REAL recording, the seen
arm's are decoded q in 22, p in 78, k in 72, deleted in 17.
Reading: (a) the seen arm does move q away from k — 0.70 by a validated speaker-disjoint rule against 0.06 for the
parent: the acquisition is real relative to k; (b) it is not the q of real speech — the greedy decode calls it p or k
where it calls the real one q, so the realisation is a back / labial-like stop short of a uvular; (c) the pair probe is
more permissive than the calibrated rule (338 marked, 276 also judged q) and neither sees a p-like error, because both
are two-class against k. **Section 24's "not an established q" stands; its implication that the arm produced no q-like
contrast is corrected: there is one, measured against k only.** The held-out arm's q is k by every reading. A
q-against-p calibration is not possible from the exports (p is not a probed segment); an acoustic place measurement
is the missing independent evidence. The seen arm also shifts plain k (judged q 13 of 73 against 6 real; greedy ɡ 26).

### 25.4 Held-out zˤ with the calibrated z-against-s rule (150 tokens): marked AND judged z
| system | judged z | marked AND judged z | (greedy "marked AND z", section 24) |
|---|---|---|---|
| real recordings | 145 | 135 | 121 |
| parent | 122 | 32 | 31 |
| seen arm, seeds 1 / 2 / 3 | 133 / 134 / 140 | 128 / 115 / 130 | 112 / 100 / 118 |
| zˤ held out, hybrid seeds 1 / 2 / 3 | 129 / 111 / 85 | 93 / 80 / 72 | 78 / — / — |
| zˤ and sˤ held out, hybrid seeds 1 / 2 / 3 | 134 / 78 / 88 | **94 / 59 / 74** | 80 / 25 / 65 |
| zˤ and sˤ held out, flat seeds 1 / 2 / 3 | 141 / 146 / 140 | **8 / 31 / 18** | 7 / 26 / 17 |
| second hybrid parent, zˤ held out | 128 | 100 | 90 |
| relational parents 1 / 2, zˤ held out | 145 / 53 | 49 / 27 | 45 / 15 |
| zˤ and ðˤ held out (hybrid) | 9 | 3 | — |
Reading: with the calibrated rule the hybrid is above the flat arm in all three seeds (94 / 59 / 74 against 8 / 31 /
18); with the greedy decode seed 2 was at the flat level (25 against 26). The two readings differ on the tokens whose
top decode is v, a vowel, ð or nothing but whose z posterior still exceeds s. **Correction of section 24, point 1**:
"not replicated" holds for the strict reading (z is the decoded consonant) and not for the calibrated two-class one;
what both show is that the base is degraded in seeds 2 and 3 (judged z 0.52 and 0.59 against 0.89 in seed 1 and
0.97 in real speech) while the plain twin z stays intact (21-24 of 24). The seen arm keeps the base (0.89-0.93).

### 25.5 Is the marking probe responding to something else?
- On REAL zˤ the probe marks 18 of the 20 tokens the recogniser does not decode as z: the probe detects the modifier
  whatever the base is — by construction it cannot certify the consonant. Marked tokens of seed 2 of the joint
  holdout: 108, of which 59 are also judged z; marking without a sibilant base is what the probe counts there.
- q|k: 62 of the seen arm's 338 marked tokens are not judged q by the calibrated rule (real: 10 of 426).
- New observation, recorded (not explained): in the seen arm plain h is decoded h in 0 of 31 tokens (parent 17,
  real 22) while ħ is decoded h in 50 of 72 — the ħ|h probe reports a clean contrast (66 of 72, false alarms 3 of
  31) on audio where the recogniser finds ħ realised like h and h weakened. ħ identity is unverified and has no
  calibrated rule (too few h tokens).

## 26. Recogniser-independent spectral audit, the independent review, and corrections (12 December, 12:45-12:55 UTC; CPU)

### 26.1 Spectral audit at the token position (`experiments/r9/next/acoustic_audit.py`)
Position from the recogniser's window, label not used. **Every acoustic rule FAILED its speaker-disjoint calibration
on real speech and is NOT used as a rule** (sibilant against dental by high-frequency share: AUC 0.865, balanced
accuracy 0.78; by centre of gravity 0.835 / 0.78; q against k by grave / acute ratio 0.67 / 0.65, by centre of gravity
0.70 / 0.70; ħ against h not testable). The MEDIANS below are therefore descriptive only (exploratory, no intervals).
| system (zˤ panel) | zˤ: energy at 4-8 kHz, dB | zˤ: centre of gravity, Hz | plain z: 4-8 kHz, dB | plain ð |
|---|---|---|---|---|
| real recordings | −5.1 | 4,573 | −5.5 | −24.4 |
| parent | −3.6 | 5,146 | −2.6 | −21.8 |
| seen arm, seeds 1 / 2 | −12.3 / −6.3 | 2,347 / 4,204 | −9.5 / −8.4 | −28.0 / −30.3 |
| zˤ and sˤ held out, hybrid seeds 1 / 2 / 3 | −6.2 / **−28.6** / −8.6 | 4,373 / **880** / 3,408 | −4.8 / −9.1 / −6.2 | −24.7 / −27.4 / −26.2 |
| same, flat seed 2 | −3.5 | 4,896 | −6.8 | −26.7 |
| relational parent 2, zˤ held out | **−31.7** | **878** | −6.3 | −23.9 |
| zˤ and ðˤ held out | −2.2 | 4,605 | −7.7 | −28.8 |
Reading: in seed 2 of the joint holdout (and in relational parent 2) the held-out zˤ has LOST its high-frequency
frication — its spectrum is that of a non-sibilant (plain ð: −24 to −30 dB) — while plain z in the same audio keeps
it. The loss of the base in those arms is an acoustic fact, not a recogniser artefact. In the {zˤ, ðˤ} holdout the
frication is kept (the base there is decoded s: voicing, not sibilance, is what changed).
| system (q panel) | q: grave / acute, dB | q: centre of gravity, Hz | k: grave / acute | k: centre of gravity |
|---|---|---|---|---|
| real recordings | 14.0 | 1,306 | 6.3 | 2,508 |
| parent | 13.8 | 1,637 | 14.1 | 1,550 |
| seen arm | 19.9 | 988 | 14.8 | 1,751 |
| q held out | 10.6 | 2,156 | 11.1 | 1,929 |
Reading: the seen arm creates a spectral difference between q and k in the direction of real speech (graver q); the
parent and the held-out arm have none. Generated k is graver than real k in every system, so absolute values are not
comparable across real and generated audio. Consistent with 25.3: a q-like contrast against k exists in the seen arm.

### 26.2 Independent review (Neon, high effort; `reviews/20261212_nc1/review/`) — read against the evidence
| point | disposition |
|---|---|
| "Every acquisition removes the twin false alarms" is false (seen seed 1: 8 of 24 on z; ðˤ\|ð false alarms RISE in the three seen seeds) | **ACCEPTED: the sentence in FINDINGS is corrected.** |
| Held-out q recorded as NEGATIVE against an unverified reference | **ACCEPTED in part**: the held-out arm is k by every reading and does not reproduce the seen arm's contrast (stands); "composition of a true q failed" is INCONCLUSIVE because the seen arm's q is itself only q-like against k (25.3). |
| ħ\|h "identity unverified" understates it: plain h is destroyed while ħ becomes h (push-pull on the twins, also k → ɡ with q) | **ACCEPTED as a hypothesis with evidence**: the twin-margin term may be satisfied by moving the PLAIN twin. Cycle NC1's capability B is read with this in mind; plain h and plain k are reported in every arm. |
| The voicing-matched hypothesis of section 16 is contradicted; simpler: the modifier absorbs the average non-modifier features of the emphatics it was trained on (without {zˤ, ðˤ}: voiceless ones → zˤ → s; without {zˤ, sˤ}: a non-sibilant one → zˤ → v / ð, sˤ → f) | **ACCEPTED as the working hypothesis** (replaces the earlier one; both joint holdouts and 26.1 fit it; not yet tested by an intervention). |
| The marking probe probably responds to vowel backing next to the consonant | Consistent with 25.5; not measured directly (no formant measurement was made). |
| NC1 confounds: A and B share pharyngeal vowel backing; no replay-only control; exclusion skews length and speakers; raw against EMA; one seed with an under-estimated noise band; machines | Row skew MEASURED and small (median duration 3.35 s against 3.42 s; 143 of 144 speakers). Readouts and second stages both use raw weights. The others stand as limits; a replay-only arm is added if the trainer allows a donor share of zero (smoke first). |
| "decoded z 3 of 150" against "0.07" for the {zˤ, ðˤ} holdout | **ACCEPTED: a mislabel.** Decoded z is 10 of 150 (0.07); 3 is "marked AND z". FINDINGS corrected. |
| Proposed: scale / interaction interventions inside seed 2; encoder / backbone swap with a plain-segment control; encoder-protected second stage; small rehearsal | Swap queued before the review (seeds 2 and 3, plain twins in the same panel). Encoder-protected second stage: added to the cycle (learning rate of the encoder set to zero in stage B, no code change). |

## 27. CORRECTION of sections 25.3 and 25.4: a defect in the calibrated rule (found by the independent deep review; 13:10 UTC)

The two-class rule of section 25.2 had two defects (`reviews/20261212_nc1/review/NEON_DEEP_A.md`, section 5; both
confirmed in the code and the numbers): (1) a token whose positive AND negative symbols were both below the
extraction floor got the value 0 and PASSED any threshold below zero — the q rule's threshold was −2.57, so deleted
and third-sound tokens counted as "q"; (2) a two-class rule cannot see a third sound (a q realised as p passes "q
rather than k"; a zˤ realised as a voiced non-sibilant passes "z rather than s"). Corrected tool: a token whose
positive symbol is below the floor is never positive, and a ONE-AGAINST-THE-REST rule (the positive symbol against
the best of every other symbol in the window) is calibrated the same way. Both validate on real speech,
speaker-disjoint (q: AUC 0.981, balanced accuracy 0.93; z: 0.995 / 0.97; `reviews/20261212_nc1/calib2/`).
Sections 25.3 and 25.4 are kept as written; these numbers replace their readings.
| q panel (434 q, 73 k) | judged q, section 25.3 (defective) | two-class, corrected | **one against the rest** | probe-marked AND judged q (one against the rest) |
|---|---|---|---|---|
| real recordings | 419 | 419 | **419 (0.97)** | 417 |
| parent | 28 | 14 | 13 (0.03) | 7 |
| **seen arm** | 302 (0.70) | 213 (0.49) | **151 (0.35)** | 144 |
| q held out | 24 | 9 | 13 (0.03) | 5 |
| zˤ panel (150): marked AND judged z | two-class (section 25.4) | **one against the rest** | greedy (section 24) |
|---|---|---|---|
| real recordings | 135 | **132** | 121 |
| seen arm, seeds 1 / 2 / 3 | 128 / 115 / 130 | **125 / 113 / 130** | 112 / 100 / 118 |
| zˤ and sˤ held out, hybrid seeds 1 / 2 / 3 | 94 / 59 / 74 | **94 / 30 / 67** | 80 / 25 / 65 |
| zˤ and sˤ held out, flat seeds 1 / 2 / 3 | 8 / 31 / 18 | **8 / 31 / 18** | 7 / 26 / 17 |
| second hybrid parent / relational parent 2, zˤ held out | 100 / 27 | **98 / 16** | 90 / 15 |
Readings that change:
- **q in the seen arm**: judged q in 0.35 of the tokens (not 0.70) by the validated one-against-the-rest rule, against
  0.97 for real speech and 0.03 for the parent and the held-out arm. A partial acquisition: about a third of the
  tokens are q to the recogniser's posteriors, most of the rest are another sound (greedy p, k, vowels, deletion).
  Whether the codec limits a generated q is not known (a copy-synthesis control of real q is the missing condition).
- **Seed replication of the joint holdout**: section 25.4 said the hybrid stays above the flat arm in three seeds.
  With the rule that can see a third sound, seed 2 is at the flat arm's level (30 against 31), as the greedy decode of
  section 24 said (25 against 26) and as the spectral audit shows (no sibilant frication). **Section 24's reading
  stands: read with the base, held-out zˤ is NOT replicated in one of three seeds.** Section 25.4's "correction" was
  itself wrong and is withdrawn.
Also accepted from the same review, recorded for the next cycle (not acted on today):
- the twin-margin term of the objective lets the gradient RAISE the plain twin's error (neither branch is detached;
  no anchor on the Kabyle plain twin): a code-level cause for k → ɡ and for the weakened h, and for a contrast the
  pair probe accepts without the target being produced. A corrected term is a new trainer revision (smoke, review,
  its own stage) — proposed as the first experiment of the next session, not launched;
- equal norms of the modifier across seeds do not rule out a different DIRECTION of the modifier, of the core or of
  the language conditioning: the amendment's sentence "a norm overshoot ... is ruled out" stands, "what remains is the
  context layers or the backbone" was too strong; the swap is re-queued on seeds 1 and 2 (the largest contrast);
- relational parent 2 with the base required (16 of 150 against its parent's 30) is evidence that a held-out base is
  not kept when the cores are deranged, stronger than "inconclusive on marking" says.

## 28. Cycle NC1, first part: one seed of every arm, the continuation controls, the swap and the strength diagnostics (12 December, 12:31-15:57 UTC)
Rules and predictions: `docs/NEXT_CYCLE.md` ("Cycle NC1" and its amendments, all written before the readouts they
judge). Tables: `reviews/20261212_nc1/tables/` (c1, c2). Every new arm has ONE acquisition seed here; the second
seed, A→J, the frozen-encoder arm, the merge and the preservation panels are in section 29. Generation uses the raw
weights of each arm, guidance 2, seed 11, as every readout of the cycle. "joint zˤ" = probe-marked AND greedy-decoded
z, of 150 (the rule's count); "calibrated" = marked AND judged z by the one-against-the-rest rule.

### 28.1 The arms
| arm | second stage | joint zˤ | calibrated | marked | plain z ok / 24 | sˤ joint / 57 | q judged q / 110 | plain h decoded h / 31 | ħ recall − h false alarm |
|---|---|---|---|---|---|---|---|---|---|
| real speech | — | 121 | 132 | 139 | 24 | 39 | 108 | 22 | 0.97 |
| parent | — | 31 | 30 | 38 | 18 | 8 | 2 | 17 | 0.21 |
| joint, twin term (seen arm, seed 1) | — | 112 | 125 | 142 | 23 | 29 | 40 | **0** | 0.82 |
| A-only | — | 110 | 129 | 135 | 21 | 26 | 30 | 20 | **0.70** |
| B-only | — | 5 | 5 | 5 | 22 | 7 | 46 | **0** | 0.97 |
| C_A (A-only + 1,000 steps of the same) | A's rows | 130 | 141 | 148 | 22 | 32 | 44 | 20 | 0.59 |
| C_B (B-only + 1,000 steps of the same) | B's rows | 1 | 2 | 2 | 22 | 8 | 64 | 1 | 0.91 |
| **A→B** | B's rows | **89** | 105 | 112 | 20 | 20 | 48 | 13 | 0.81 |
| **B→A** | A's rows | **116** | 132 | 136 | 24 | 31 | 63 | 14 | 0.65 |
| A→replay only | no Kabyle | 107 | 124 | 133 | 21 | 32 | 19 | 20 | 0.42 |
Generations at the frame cap: 0-2 of 146 / 58 / 100 in every arm above.

### 28.2 Verdicts by the pre-registered rules
1. **Rule 1 — A acquired by A-only: MET** (110 ≥ 100).
2. **Rule 2 — B absent without its rows: FAILED.** A-only, which never saw ħ or ʕ, reaches a ħ|h margin of 0.70
   (ceiling for "absent": 0.40), while its ħ is decoded f in 42 of 72 tokens. The probe margin does not separate
   "has ħ" from "has not": **capability B has no valid evaluator**, and every B statement of the cycle is
   UNSUPPORTED (the rule's other half — B-only 0.97 ≥ 0.60 — is therefore not a finding either). Real ħ itself is
   decoded ħ by the recogniser in 24 of 72 only.
3. **Rule 3 — A absent without its rows: A is absent in B-only** (5; the rule's wording expected "within 18 of the
   parent's 31", B-only is 26 BELOW it: training without the emphatics' rows removes even the parent's spurious
   marking). The never-saw-A level used by rule 4 is 5.
4. **Rule 4 — retention of A after B: PARTIAL** (89: under 100, far above 5). Against C_A (130) the second stage
   cost 41 of the count; against A-only (110), 21. The loss is in the MARKING (135 → 112 marked), not in the base
   (decoded z 122 → 123).
5. **Rule 5 — retention of B after A**: nominally RETAINED (0.65 ≥ 0.60), C_B 0.91 — UNSUPPORTED (rule 2).
6. **Rule 6 — order**: on A, B→A (116) is at the level of the single joint acquisition (112) and of A-only (110);
   A→B (89) is not. One seed each: section 29 has the replication.
7. **Amendment — A→replay only: RETAINED** (107). With A→B PARTIAL and the replay-only continuation RETAINED, the
   partial loss is **interference by the second stage's Kabyle training, not drift by continuation**.
Predictions recorded before the readouts: (i) A→B loses A at least partly — HELD; (ii) C_A stays ≥ 100 — HELD
(130); (iii) B→A keeps the ħ contrast less than C_B — nominally held (0.65 against 0.91) on an evaluator that
failed its control: NOT COUNTED.

### 28.3 What else the table shows (observations, not pre-registered)
- **The plain twin is damaged exactly where its pair is in the twin term.** Plain h decoded h: parent 17 of 31;
  arms whose last stage trained the pair ħ:h — seen 0, B-only 0, C_B 1; arms that never trained it — A-only 20,
  C_A 20, A→replay 20; arms that trained it in one of two stages — A→B 13, B→A 14 (h comes back when a later stage
  has no ħ:h pair and real h rows). Six arms on each side of the pair: this is the outcome the code reading of
  ledger D12-16 predicted, and the control for the revision-6 pilot.
- **q grows with exposure.** Judged q of 110 on the sub-panel: 1,000 steps with q rows — A-only 30, B-only 46,
  seen 40; 2,000 steps — C_A 44, A→B 48, B→A 63, C_B 64; A→replay (no further q rows) falls to 19. The seen arm's
  "partial q" is at least partly under-training, not only a matter of the objective.
- More steps on the same rows also raise A (C_A 130 against 110, calibrated 141 of 150: above real speech's own 132
  on this panel).

### 28.4 Encoder / backbone swap in the joint holdout {zˤ, sˤ} (diagnostic files, zˤ panel)
Control (plain z decoded z ≥ 20 of 24): met by three swaps (22, 22, 21), **not** by backbone 2 + encoder 3 (19):
that one is UNINTERPRETABLE by the rule and is listed only. The swapped files stop badly (29-33 of 146 generations at
the cap in three of four; 2 in the fourth): the two halves are co-adapted, a second caveat.
| file | decoded z / 150 | judged z (calibrated) | marked | joint |
|---|---|---|---|---|
| seed 2 as trained | 41 | 0.52 | — | 25 |
| seed 3 as trained | 76 | 0.59 | — | — |
| backbone 3 + **encoder 2** | 32 | 0.24 | 120 | 25 |
| backbone 1 + **encoder 2** | 37 | 0.32 | 115 | 25 |
| backbone 2 + encoder 3 (control failed) | 70 | 0.55 | 111 | 53 |
| **backbone 2** + encoder 1 | 117 | 0.87 | 104 | 79 |
By the rule (the half whose origin in seed 2 gives judged z ≤ 0.65 carries the loss): **the encoder of seed 2
carries the loss of the base** — with either other backbone it gives seed 2's low count (32, 37 against 41), while
seed 2's backbone with the encoder of seed 1 gives 117 decoded z. With the front end measured equal across seeds
(section 26), what differs is in the encoder's context layers and projection. This CORRECTS the sentence of
section 27 that left "context layers or the backbone" open, and the earlier "ruled out for the encoder front" stays
true for the lookup only.

### 28.5 Modifier strength in seed 2 (the pharyngeal vector scaled in a diagnostic copy)
| strength | marked | decoded z | joint (rule: ≥ 60 at either strength) | calibrated joint |
|---|---|---|---|---|
| 1.00 (as trained) | — | 41 | 25 | 30 |
| 0.80 | 88 | 108 | **61** | 72 |
| 0.65 | 48 | 128 | 41 | 45 |
**An operating point exists** by the rule (61 at 0.80): lowering the modifier's strength by a fifth restores the
base (108 decoded z) while 88 of 150 stay marked. So in seed 2 the modifier, as its encoder uses it in context,
overshoots: the held-out zˤ is produced past z. Limits: one seed, one strength above the threshold by one token,
27-30 of 146 generations at the cap in both copies (the seed-2 arm's own stopping is not better), no calibration
of the strength on real speech. It is a diagnosis, not a recipe.

## 29. Cycle NC1, second part: second seed, rehearsal, frozen encoder, diagnostic merge, preservation; `K0` (12 December, 15:57-17:50 UTC)
Tables: `reviews/20261212_nc1/tables/` (c3, c4, `preserve_pv2.txt`). Rules: `docs/NEXT_CYCLE.md` (amendments of
14:22 and 15:10 UTC), `docs/SUPERVISED_TRACK.md` section 9. The analysis scripts were corrected after an independent
code review on 13 December (`reviews/20261213_code_review/`); a re-run of an analysed arm gives the same numbers.

### 29.1 Second seed (20261210) and the order effect
| arm | joint zˤ seed 1 | seed 2 | calibrated seed 2 | plain h decoded h, seed 2 |
|---|---|---|---|---|
| A-only | 110 | 111 | 121 | 21 |
| B-only | 5 | 13 | 14 | 0 |
| A→B | 89 | 85 | 99 | 13 |
| B→A | 116 | 111 | 126 | 21 |
By the rule written before these arms: **the order effect is REPLICATED** (B→A exceeds A→B by 26 in the second
seed; threshold 18; first seed 27). Rule 1 (A acquired alone): met again. Rule 3 (A absent without its rows): met.
Rule 4 (retention of A after B): **PARTIAL in both seeds** (89, 85). Two seeds in one direction make it a supported
observation, not an estimate of its size.

### 29.2 What retains A through a second stage
| second stage from A-only | joint zˤ | verdict (rule 4) | plain h decoded h |
|---|---|---|---|
| B's rows (A→B) | 89 | PARTIAL | 13 |
| B's rows, encoder frozen (`ABE0`) | 98 | PARTIAL, two tokens under the threshold | 22 |
| all rows, A's included (`A→J`) | 121 | **RETAINED** | 22 |
| A's rows again (C_A) | 130 | RETAINED | 20 |
| no Kabyle (A→replay) | 107 | RETAINED | 20 |
- **Rehearsal works**: with A's rows in the second stage A is kept and improved (121; calibrated 139).
- **Frozen encoder**: 98 against A→B's 89 — nine tokens, inside the spread of the seeds. By the amendment's rule the
  arm is not RETAINED, so the loss is not carried by the encoder alone; it is not shown to be carried by the
  backbone alone either. INCONCLUSIVE at one seed.
- **CORRECTION of section 28.3.** "The plain twin is damaged exactly where its pair is in the twin term" was too
  strong. Two arms train the pair ħ:h in their last stage and keep plain h (22 of 31): `A→J`, whose margin is
  already met on average when the stage starts (mean gap 0.15 at the first step, three times the margin; no row active at the last logged step), and `ABE0`, whose encoder
  does not move. What the eleven arms support: plain h is destroyed (0, 0, 1, 0 of 31) when the pair is trained
  from a model in which the margin is NOT yet met AND the encoder is trained; it is kept when either condition is
  absent. The damage goes through the encoder, as the revision-5 recipe trains it at twenty times the backbone's
  rate.

### 29.3 Diagnostic weight merge of A-only and B-only (not a consolidation method)
Weights: the two arms' changes from the parent are weakly aligned — cosine 0.25-0.38 per group, 0.27 overall
(encoder 0.25, transformer layers 0.28-0.38, flow head 0.33); norms about equal (7.4 and 7.6).
| file | joint zˤ | q judged q / 110 | plain h decoded h / 31 | plain k decoded k / 16 | at the cap (three panels) | parent languages |
|---|---|---|---|---|---|---|
| P + (A−P) + (B−P) | **105** (rule: present) | **91** | 0 | 0 | 0 | DEGRADED: en 0.272 against 0.214; cs, it, sw worse by 0.03-0.04 |
| P + ½ of the sum | 76 (PARTIAL) | 26 | 5 | 4 | 1 | as the parent |
Reading: the full sum keeps A and pushes q far above either arm (0.83; A-only 0.27, B-only 0.42) but destroys both
plain twins and degrades the parent languages; the half sum damages less and holds neither capability. **No outcome
is a dual-capability consolidation** (B has no valid evaluator, and the plain twins are gone where A and q are
high). Predictions: (i) cosine above 0.5 — FAILED; (ii) the full sum stops worse than either arm — FAILED (no
generation at the cap); (iii) the half sum holds A partially — HELD.

### 29.4 Parent languages and stopping after an acquisition (preservation panel, 188 generations)
| arm | cs | en | it | sw | at the cap: total (worst language) |
|---|---|---|---|---|---|
| real floor | 0.211 | 0.239 | 0.178 | 0.298 | — |
| parent (campaign readout) | 0.217 | 0.214 | 0.180 | 0.298 | 0 |
| joint with the twin term (campaign readout) | 0.238 | 0.222 | 0.194 | 0.310 | 9 (yo 9) |
| A-only | 0.213 | 0.221 | 0.184 | 0.259 | 17 (yo 10) |
| A→B | 0.220 | 0.190 | 0.183 | 0.277 | 11 (yo 6) |
| B→A | 0.221 | 0.217 | 0.190 | 0.286 | 6 (yo 5) |
| `K0` (no twin term) | 0.209 | 0.204 | 0.175 | 0.271 | 22 (en 4, sw 6, rw 6) |
No calibrated parent language is degraded by any trained arm (all within 0.03 of the parent; 24 utterances per
language: a coarse bar). **Stopping regresses in every arm** (6-22 of 188 against 0), with or without the twin
term. hi, xh, yo, rw are uncalibrated on this recogniser and decide nothing.

### 29.5 `K0`: Kabyle by plain supervised training, no twin term (first run of Track S; one seed, the second is being read)
| | joint zˤ | calibrated | marked | decoded z | q judged q | plain h decoded h | plain z | at the cap, zˤ / sˤ / ħ panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | **85** | 103 | 105 | 120 | 25 (0.23) | 21 | 21 | 33 / 4 / 15 |
| joint with the twin term (seed 1) | 112 | 125 | 142 | 117 | 40 (0.36) | 0 | 23 | 0-2 in the arms of this cycle |
By the rules of `docs/SUPERVISED_TRACK.md` section 9: (1) emphatics without the twin term — **PARTIAL** (85; not
100, far above 49): the base is as good as with the term (decoded z 120 against 117), the MARKING is lower (105
against 142); (2) plain twins — **PRESERVED** (h 21 of 31, z 21 of 24), where the twin-term arm has h at 0;
(3) q — 0.23, between the two thresholds: lower than with the term, far above the parent's 0.02; (4) parent
languages — not degraded; stopping — REGRESSED, and on the Kabyle panels far more than in the twin-term arms of this
cycle (33 of 146 at the cap). Predictions: (i) emphatics ACQUIRED without the term — FAILED (PARTIAL);
(ii) plain twins preserved — HELD; (iii) q lower — HELD; (iv) stopping regresses — HELD.
What it means for Track S: plain supervised training acquires the BASE of the new sounds and keeps the plain twins,
but in 1,000 steps it separates the marked from the plain segment less than the twin term does, and it stops worse
on the new language. The twin term buys marking at the price of the plain twin. Whether the corrected objective
(revision 6) keeps both, and whether the stabilised recipe (`K0s`) repairs stopping, are the two runs in progress.

## 30. Revision-6 pilot, stage 1 (`B6d`, `B6`), and the second seed of `K0` (`K0b`) (collection c5, 18:45 UTC; read and committed 21:09 UTC after a coordinator outage)
Tables: `reviews/20261212_nc1/tables/c5_*`. Rules: `docs/OBJECTIVE_R6.md` section 5 (stage 1),
`docs/SUPERVISED_TRACK.md` section 9 (`K0`). One seed per pilot arm. The collection ran on worker 1 without the
development machine; the numbers below are read from its tables, unchanged.

### 30.1 Stage 1 of the pilot (full q panel: 434 q tokens, 73 plain k; ħ sub-panel: 31 plain h)
| | plain h decoded h (of 31) | plain k decoded k / ɡ (of 73) | q judged q, full panel | q judged q, sub-panel (110) | plain k judged q (of 73) | at the cap zˤ / ħ / q panels |
|---|---|---|---|---|---|---|
| real speech | 22 | 47 / 2 | 0.965 | 0.982 | 4 | — |
| parent | 17 | 60 / 0 | 0.030 | 0.018 | 3 | — |
| B-only, revision 5 | 0 | 17 / 25 | 0.415 | 0.418 | 2 | 0 / 0 / 0 |
| `B6d` (twin detached, local frames) | **20** | **39** / 0 | **0.724** | 0.700 | **29** | 0 / 0 / 0 |
| `B6` (`B6d` + twin anchor) | **23** | **58** / 0 | **0.316** | 0.309 | 7 | 0 / 0 / 2 |
By the rules written before the run:
1. Plain h preserved (≥ 12): **`B6d` PRESERVED (20), `B6` PRESERVED (23)**; revision 5 had 0.
2. Plain k preserved (k ≥ 45, ɡ ≤ 8): `B6d` **NOT met** (k 39; ɡ 0 — the loss is not the old k→ɡ shift: 5 of the
   73 decode as q, 5 as t, 12 deleted); `B6` **PRESERVED** (58 / 0).
3. Acquisition not lost (q judged q ≥ 0.32): `B6d` **MET, 0.724** — above B-only (0.415); `B6` **NOT met, 0.316**
   (137 of 434; the bar is 139) and above the 0.15 floor: lower acquisition, not none.
4. Twin false alarm (plain k judged q ≤ 4): **FAILED in both arms** — `B6d` 29 of 73, `B6` 7 of 73 (real speech
   itself reads 4, the parent 3: the bar sits at the real-speech level and is kept as written).
5. `B6` against `B6d`: the anchor restores plain k (58 against 39) and removes most of the false alarm (7 against
   29), and costs more than half of the acquisition (0.316 against 0.724).
Predictions: (i) `B6d` already preserves plain h and k — HELD for h, FAILED for k; (ii) q lower than B-only in both
arms but above 0.15 — FAILED for `B6d` (higher), HELD for `B6`; (iii) `B6` preserves at least as much and acquires
no better — HELD.
Reading (one seed; MEASURED for the counts, HYPOTHESIS for the mechanism): removing the repulsive gradient ends the
collapse of the plain twin (h 0 → 20) and does not cost acquisition; without any repulsion the new segment
generalises onto its plain twin instead (k judged q 29 of 73), the mirror image of the revision-5 defect. The local
anchor trades that leak against acquisition. Neither arm meets all four rules.
The pre-registered fallback (teacher-capped contrast) has its trigger written for "twin preserved but q lost":
that is `B6`'s case by 2 tokens, and not `B6d`'s. It is NOT started tonight: it needs a trainer change, tests and a
focused independent review first (`PLAN.md`, R3).

### 30.2 Stage 2 is released, on the `B6d` recipe (decision recorded before the run)
Condition written in section 5: stage 1 meets rules 1 and 3 in at least one arm — met by `B6d` only. "The better
stage-1 recipe" is therefore `B6d`'s (`--twin-detach --twin-frame-frac 0.25`, no anchor): it is the only arm in
which the second stage demonstrably happens (the stage-2 verdict needs q ≥ 0.32 and plain h ≥ 12 in the same arm,
and `B6`'s recipe sits under that bar alone). Stated cost of the choice: `B6d` fails rules 2 and 4, so stage 2
measures retention of A under a recipe whose own acquisition leaks onto plain k; the leak is read again in both
stage-2 arms (full q panel) and decides nothing about retention.
Arms (from A-only seed 1, B's rows, 1,000 steps, seed 20261209, stage `R6P`): `AB6n` (no retention term), `AB6`
(`--retain-pairs z:zˤ,s:sˤ --retain-weight 1`). Rules unchanged: `docs/OBJECTIVE_R6.md` section 5, stage 2.

### 30.3 `K0b`: second seed of plain supervised Kabyle (seed 20261210)
| | joint zˤ | calibrated | marked | decoded z | q judged q (sub-panel) | plain h decoded h | plain z | at the cap zˤ / sˤ / ħ / q panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | 85 | 103 | 105 | 120 | 25 (0.227) | 21 | 21 | 33 / 4 / 15 / — |
| `K0b` | 72 | 87 | 89 | 129 | 29 (0.264) | 20 | 24 | 3 / 0 / 0 / 6 |
By section 9: (1) emphatics without the twin term — **PARTIAL in both seeds** (85, 72; the seen arm 112 / 100 /
118): REPLICATED as partial, the base is good (decoded z 120, 129) and the marking is what is short; (2) plain
twins — **PRESERVED in both seeds**; (3) q — 0.227 and 0.264 (one seed each side of the 0.26 bar; on the full panel
`K0b` reads 0.297): above the parent by an order of magnitude, about at the twin-term arm's level in one seed;
(4) stopping — the first seed's heavy regression on the Kabyle panels (33 of 146) is NOT replicated (3 of 146): it
is seed-dependent, not a property of plain supervision. sˤ is short in both seeds (joint 14 and 16 of 57; the seen
arm 29, real speech 39). Parent-language preservation of `K0b`: generated, not yet scored.

### 30.4 CORRECTIONS to sections 30.1-30.3 after an independent scientific review (12 December; committed 21:41 UTC)
Review: `reviews/20261213_r6_tradeoff/` (prompt with the objective document, the objective's code and sections
28-30; answer `NEON.md`). The counts of 30.1-30.3 stand; the following READINGS were stronger than the evidence or
wrong, and are withdrawn or restated. The reviewer's figures below were recomputed from the tables.
1. **"B6d acquires q more than revision 5" is WITHDRAWN.** Recall alone is not capability (`AGENTS.md`, rule 2).
   Read jointly with the false alarm on plain k (d' = z(q judged q) − z(k judged q); difference J):
   | | q judged q | plain k judged q | J | d' |
   |---|---|---|---|---|
   | real speech | 0.965 | 0.055 | 0.911 | 3.42 |
   | B-only, revision 5 | 0.415 | 0.027 | 0.387 | 1.71 |
   | `B6d` | 0.724 | 0.397 | 0.326 | 0.85 |
   | `B6` | 0.316 | 0.096 | 0.220 | 0.83 |
   `B6d` separates q from k LESS than revision 5 did (which separated them partly by turning k into ɡ), and `B6d`
   and `B6` have the same discriminability at two operating points: the anchor moved the criterion, not the
   separation. "The local anchor trades leak against acquisition" is one seed and two points: a HYPOTHESIS.
2. **"Removing the repulsive gradient ends the collapse of the plain twin"**: (a) `B6d` differs from B-only in the
   detached twin AND the local frames together (stated in the pre-registration, dropped in 30.1); (b) it holds for
   plain h only — plain k is damaged in `B6d` (decoded k 60 → 39 of 73).
3. **Predictions are conjunctions**: (i) "`B6d` preserves plain h and k" — FAILED; (ii) "q lower than B-only in both
   arms but above 0.15" — FAILED; (iii) HELD.
4. **The leak is not "the absence of repulsion"**: plain supervision has none and keeps its twins. What `B6d` adds is
   a positive-only contrast on a quarter of the frames with nothing holding k. Plain k of `K0` / `K0b` on the full
   panel: `K0b` decoded k 43 of 72, judged q 4 of 72 (parent 60 and 3 of 73); `K0` was not generated on that panel.
5. **`K0b`, rule 3 — an error of 30.3**: "about at the twin-term arm's level" is WRONG. The twin-term arm reads
   0.364 on the sub-panel (40 of 110); `K0b` 0.264, `K0` 0.227. The 0.26 bar was set 0.10 UNDER that arm. By the
   rule: `K0b` meets "q did not need the twin term" (≥ 0.26), `K0` is between the bars; both are about 0.10-0.14
   under the twin-term arm.
6. **`K0b`, stopping — overstated**: one seed of two at 33 of 146 is not "seed-dependent, not a property of plain
   supervision"; it is "not replicated in the second seed", and `K0b`'s preservation panel was not scored when 30.3
   was written. Prediction (iv) of section 9 (stopping regresses) FAILED on `K0b`'s Kabyle panels; (i) FAILED
   again (PARTIAL), (ii) HELD, (iii) HELD.
7. **Stage 2 and the written gate**: the release condition ("rules 1 and 3 in at least one arm") was written before
   rules 2 and 4 were added and was not updated; taken literally it released stage 2 on an arm that fails both
   plain-k rules. The choice of `B6d` therefore stands as a test of the retention term under strong interference
   (`AB6` against `AB6n`: one factor, no anchor confound) and NOT as a candidate recipe: whatever stage 2 shows,
   no checkpoint trained with the `B6d` recipe is a consolidation result, and its acquisition gate (q ≥ 0.32)
   can be met by unselective k → q drift — the stage-2 readout must report plain k judged q beside it.
8. **Stage-1 readouts required by the pre-registration and NOT yet read**: the trainer's replay-dev losses per
   parent language, the per-step twin telemetry, the norm of the new language's FiLM row. (zˤ panel, joint of 150:
   `B6d` 9, `B6` 8, B-only 5 — the first capability is absent in all three, as it must be.) These are CPU
   readouts of existing files and come before any new objective arm.
Next objective arm, by the review's ranking of information per GPU-hour (none is queued; `K0L` is read first):
plain supervision with targeted oversampling of the new segments and their twins (no contrast term); then a
two-sided detached local margin; then the pre-registered teacher-capped contrast.

## 31. `K0s` and `K0L`: the stabilised bundle and plain supervision at 2,000 steps (collection c6, 21:23 UTC; one seed each)
Tables: `reviews/20261212_nc1/tables/c6_*`. Rules: `docs/SUPERVISED_TRACK.md` sections 12 and 13. Preservation
panels of both arms: generated, scoring in progress (the rules that need them are marked PENDING).
| | joint zˤ (150) | calibrated | marked | decoded z | plain z (24) | plain h decoded h (31) | q judged q (110) | plain k judged q (16) | joint sˤ (57) | at the cap zˤ / sˤ / ħ panels |
|---|---|---|---|---|---|---|---|---|---|---|
| real speech | 121 | 132 | 139 | 130 | 24 | 22 | 108 (0.982) | 0 | 39 | — |
| parent | 31 | 30 | 38 | 116 | 18 | 17 | 2 (0.018) | 0 | 8 | — |
| twin-term arm, seed 1 | 112 | 125 | 142 | 117 | 23 | 0 | 40 (0.364) | 1 | 29 | 0-2 |
| `K0` (1,000 steps) | 85 | 103 | 105 | 120 | 21 | 21 | 25 (0.227) | 0 | 14 | 33 / 4 / 15 |
| `K0b` (1,000 steps, seed 2) | 72 | 87 | 89 | 129 | 24 | 20 | 29 (0.264) | 2 | 16 | 3 / 0 / 0 |
| `K0s` (stabilised bundle) | **40** | 45 | 47 | 130 | 24 | 22 | 6 (0.055) | 2 | 12 | 10 / 3 / 2 |
| **`K0L` (2,000 steps)** | **108** | 117 | 121 | 134 | 23 | 21 | **58 (0.527)** | 0 | 23 | **0 / 0 / 0** |

### 31.1 `K0L` by the rules of section 13
1. Joint zˤ ≥ 100 at 2,000 steps: **MET (108)** — in this seed plain supervision ACQUIRES the emphatics given the
   exposure; the gap of `K0` to the twin-term arm was exposure. sˤ follows (joint 23 of 57 against 14; the
   twin-term arm 29, real speech 39): still under the twin-term arm.
2. Plain twins: **PRESERVED** (h 21 of 31, z 23 of 24).
3. q judged q: **0.527** of 110 (`K0` 0.227; the twin-term arm 0.364) with plain k judged q 0 of 16 — q is
   exposure-limited too. The 16-token twin count is too small to decide a false alarm: the full q panel (73 plain
   k) was not generated for `K0L` and is queued.
4. Stopping on the Kabyle panels: **0 of 304** (`K0` 52) — the opposite of the prediction. Preservation panel: PENDING.
Predictions: (i) joint zˤ reaches 100 — HELD; (ii) twins preserved — HELD; (iii) q above 0.30 — HELD;
(iv) stopping worse than `K0`'s — FAILED on the Kabyle panels (better), PENDING on the preservation panel.
One seed. By section 13 the default recipe of Track S is then plain supervision; that statement waits for the
second seed (`K0Lb`, pre-registered in section 13.1) and for the preservation panel.

### 31.2 `K0s` by the rules of section 12
1. Stopping (preservation panel): PENDING. On the Kabyle panels 15 of 304 at the cap (`K0` 52, `K0b` 3, `K0L` 0).
2. Acquisition kept (joint zˤ ≥ 100): **NOT met (40; the parent reads 31)** — but the rule's premise ("as `K0` must
   show first") did not hold either (`K0` 85). The bundle loses even the partial acquisition of `K0` and q
   entirely (0.055): at 1,000 steps it is too conservative. Which of its three parts does it (the lower encoder
   rate is the first suspect) is NOT separated.
3. Parent languages: PENDING.
Predictions: (i) stopping improves against `K0` — on the Kabyle panels yes against `K0`, no against `K0b` / `K0L`,
which stop better without the bundle; (ii) emphatics acquired with a lower joint count — FAILED (not acquired);
(iii) PENDING.
Reading: the stopping regression that motivated the bundle is not reproduced by the two later plain arms, and the
bundle's cost is the acquisition itself. No ablation of the bundle is funded until a plain arm shows a stopping
problem again.

### 31.3 Notes on the records of sections 30-31 (after the independent review of the recovery, `reviews/20261213_coordinator_outage/`)
- **Times.** Three headings of sections 30, 30.4 and of the pre-registration 13.1 carried times estimated by hand
  that were LATER than their own commits (by 8 to 19 minutes). They now carry the commit times (UTC): section 30
  21:09:35, section 30.4 21:41:13, section 31 and the rules of `K0Lb` 21:42:22. Stage 2's first entry started
  at 21:10:13; `K0Lb`'s training at 21:51. Both decisions were committed before their runs and PUSHED after them
  (21:22 and 22:00): a record, not a tamper-evident one (`reviews/20261212_nc1/specs/README.md`).
- **Specifications.** The three chains queued in the recovery were specified on the workers; their specifications
  and queue entries are now in `reviews/20261212_nc1/specs/`.
- **Counts at the frame cap** in 30.1, 30.3 and 31 come from the collection logs on worker 1 (`collect_c5.log`,
  `collect_c6.log`: one line per arm and panel with items and items at the cap), NOT from a committed table: the
  analysis prints them and stores no JSON. They are MEASURED but not yet reproducible from the repository alone.
- **Not reported for these arms** (`AGENTS.md`, rule 2): alignment coverage, paired common-sample results and
  missing-sample bounds. The tables hold `target_read` / `target_scored` per cell (e.g. 434 read, 433 scored).
- **Provenance of the probe scorer.** `standalone/run_score.sh` records the hash of the repository's copy of
  `kab_probe.py`, while the scorer imports the copy under the staging tree. The two files are identical on both
  workers (sha256 `e121f233…`), so no score is affected; the provenance line named the wrong file (ledger D13-11).

### 31.4 CORRECTIONS to sections 31.1-31.2 after a second independent scientific review (`reviews/20261213_track_allocation/`; committed after 22:05 UTC: see the commit)
The counts of section 31 stand. These READINGS are withdrawn or restated; the owner's instruction is explicit that
exposure must not be claimed as the explanation before the comparisons exist.
1. **WITHDRAWN: "the gap of `K0` to the twin-term arm was exposure" and "q is exposure-limited too".** What is
   measured: one seed of plain supervision at 2,000 steps meets the joint zˤ bar (108 of 150; 95 % interval about
   97-118). What is NOT shown: (a) the twin-term arm was never run at 2,000 steps on these panels; (b) `K0L` is
   still BEHIND the twin-term arm on marking (121 against 142 of 150) and reaches the joint bar through a better
   base (decoded z 134 against 117); (c) with the twin term on, the trainer also draws a contrast batch of rows
   that contain the target segments at every step (`upbn/acquire3.py`: `contrast_rows`, `contrast_batch`), so the
   twin-term arm at 1,000 steps had more exposure to the target rows than `K0` — steps, passes over the same rows,
   targeted draws and the repulsive gradient are confounded; (d) all of it is raw weights at a constant learning
   rate. "Exposure" is a HYPOTHESIS with three matched comparisons that would test it (the review's M1: the
   twin-term arm at 2,000 steps; M2: plain supervision with the same targeted draws at 1,000 steps; M3: 4,000
   steps on the same rows, and all Kabyle rows at 2,000 steps). None is queued.
2. **`K0L` "ACQUIRED" is the verdict of rule 1 only.** sˤ (joint 23 of 57 against 39 for real speech) and q (0.527
   against 0.982) stay far under real speech; plain k judged q 0 of 16 has a 95 % interval of 0 to 0.19 and cannot
   exclude a leak of the size seen in `B6d`: the 73-token panel decides.
3. **WITHDRAWN: "the stopping regression is not reproduced by the two later plain arms" and "no ablation of the
   bundle is funded".** (a) The regression was measured on the PARENT-LANGUAGE panel (6-22 of 188) also in arms
   with 0-2 at the cap on the Kabyle panels; the parent-language panels of `K0b`, `K0s`, `K0L` were not scored
   when 31.2 was written. (b) Every arm of this cycle is read on RAW weights at a constant learning rate; the
   anchor's own raw weights stop far worse than its EMA, and the EMA of no arm of this cycle has been read. (c) The
   "0 of 188" of the parent in section 29.4 comes from a campaign readout, while `docs/MODEL_CAPABILITY.md` gives
   the anchor 10 of 188 on the same panel through another path: the size of the regression is UNKNOWN until the
   anchor is generated through the same step as the arms. (d) `K0s` lowered the encoder's rate AND cooled it down
   (together about a seventh of `K0`'s encoder learning-rate integral, by the review's computation — not
   re-derived here) and added an anchor: its failure says the bundle was too conservative, not that stabilisation
   costs acquisition. Whether a single factor helps is open and is tested only if the EMA readout shows a problem.
4. **Rule 2 of section 13.1 sits at the level of real speech.** Real Kabyle speech reads plain k decoded k 47 of
   73 and judged q 4 of 73; the bars are 45 and 4. By the review's binomial computation a system identical to real
   speech would fail the first about one time in four and the second about one time in three. `K0b` (43 of 72)
   already fails the first as written. The rule is NOT changed (it was written before the runs); its verdicts on
   `K0L` / `K0Lb` are reported as written AND beside real speech with intervals, and a failure within the interval
   of real speech is read as "not distinguishable from real speech on this panel", not as damage.
5. **Not reported and owed** (`AGENTS.md`, rule 2): alignment coverage and common-sample comparisons. `K0` had 33
   of 146 utterances at the frame cap on the zˤ panel against 0 for `K0L`: part of `K0L` − `K0` may be tokens that
   `K0`'s capped utterances lost. To be recomputed on the common non-capped utterances.
6. **`K0Lb` passing is not a licence for a consolidated generation.** Section 13.1 ended with "the next step is the
   G2 design": before any such run the anchor and the plain arms are read on EMA weights through the same path,
   and the unmeasured promotion gates (speaker similarity, stopping beyond the frame cap, the uncalibrated
   languages) are addressed (`PLAN.md`, proposal of 12 December).

## 32. French round 1, first seed, and the preservation panels of the plain Kabyle arms (worker-side readout c7a; RAW weights)
Tables: `reviews/20261212_nc1/tables/c7a_french_r1_and_preserve_pv3.txt` (the readout's own output). Rules:
`docs/SUPERVISED_TRACK.md` section 11 (French), 9 / 12 / 13 (Kabyle arms). Everything here is on raw weights at a
constant learning rate (31.4 item 3); the "parent" row is a campaign readout made through another path, so the
size of a stopping change against the anchor is not established — comparisons between ARMS are.
### 32.1 French panel (100 held-out sentences × 2 seeds; phone error rate; real-speech floor 0.178)
| arm | 500 steps | 1,000 steps | at the cap of 200, 500 / 1,000 |
|---|---|---|---|
| `FS0` (replay only, no French speech) | 0.373 | 0.367 | 2 / 1 |
| `FR1` (1 h random) | 0.135 | 0.177 | 3 / 1 |
| `FP1` (1 h coverage-selected) | 0.135 | 0.157 | 1 / 0 |
| `FR3` (3 h random) | 0.105 | 0.101 | 0 / 8 |
| `FR1b` (1 h random, seed 2) | — (pending) | 0.195 | — / 1 |
Rule 1 (calibration): floor 0.178 ≤ 0.30 — French is CALIBRATED on this recogniser. Rule 2 (acquired: within 0.05
of the floor AND better than `FS0` by 0.05): **MET by `FR1`, `FP1`, `FR3`, at 500 steps already**, and by `FR1b`
at 1,000 (0.195). Several arms read BELOW the real-speech floor: the recogniser finds the generated speech easier
than the recordings, so "at the floor" here means "intelligible to this recogniser", not "as good as speech".
Rule 4 (selection): `FP1` − `FR1` = 0.000 at 500 steps, −0.020 at 1,000; the paired bootstrap over sentences and
the second seed of both arms are NOT computed yet (`fr_r2`): no verdict. Rule 5: an arm that passes at 500 steps
sends the next arm to a SMALLER dose or a more distant language, not to more French.
Not predicted: the 1-hour random arm is worse at 1,000 steps than at 500 (0.135 → 0.177; the selected hour
0.135 → 0.157; three hours flat) — about 17 passes over one hour against 5.5 over three. One seed, raw weights:
recorded as an observation (over-passing a small subset), not a finding.
Predictions: (i) `FS0` far above the floor — HELD (+0.19); (ii) `FR1` meets rule 2 at 1,000 — HELD; (iii) `FP1` not
worse than `FR1`, difference under the margin — HELD so far (−0.020 is AT the 0.02 margin; the interval is owed);
(iv) stopping worse in `FR1` / `FP1` than in `FS0` — see 32.2.
### 32.2 Parent languages after each arm (188 generations; calibrated: cs, en, it, sw)
| arm | cs | en | it | sw | at the cap: total (by language where above 1) |
|---|---|---|---|---|---|
| real floor | 0.211 | 0.239 | 0.178 | 0.298 | — |
| parent (campaign readout) | 0.217 | 0.214 | 0.180 | 0.298 | 0 |
| `K0` | 0.209 | 0.204 | 0.175 | 0.271 | 22 (en 4, it 2, rw 6, sw 6) |
| `K0b` | 0.233 | 0.210 | 0.180 | 0.277 | 6 (yo 4) |
| `K0s` | 0.204 | 0.211 | 0.175 | 0.250 | 14 (en 4, yo 8) |
| `K0L` | 0.217 | 0.203 | 0.186 | 0.322 | 9 (yo 7) |
| `FS0` | 0.246 | 0.213 | 0.167 | 0.306 | 4 (sw 2) |
| `FR1` | 0.231 | 0.216 | 0.204 | 0.315 | 13 (en 2, rw 3, xh 2, yo 5) |
| `FP1` | 0.220 | 0.190 | 0.191 | 0.291 | 5 (en 2) |
| `FR3` | 0.211 | 0.225 | 0.190 | 0.282 | **32 (cs 2, en 9, rw 4, sw 9, yo 7)** |
- **Error rates**: no calibrated parent language is worse than the parent row by more than 0.05 in any arm (largest:
  cs +0.029 in `FS0`, sw +0.024 in `K0L`, it +0.024 in `FR1`). 24 utterances per language: a coarse bar.
- **French, rule 3 (at the cap per calibrated language not more than 2 above `FS0`)**: `FR1` and `FP1` MEET it;
  **`FR3` FAILS it** (en 9 against 1, sw 9 against 2) and has 8 of 200 French generations at the cap at 1,000 steps:
  the arm that reads French best stops worst. Prediction (iv) HELD for `FR1` (13 against 4) and `FR3`, not for `FP1` (5).
- **Kabyle plain arms**: `K0L` 9 of 188 (7 of them in yo, uncalibrated) and `K0b` 6: under `K0`'s 22, above the
  parent row's 0. The stabilised bundle `K0s` (14) does not stop better than the plain arms on this panel either.
  Section 13's rule 4 for `K0L`: no calibrated language DEGRADED; calibrated languages at the cap: it 1 — within 2.
- What this does NOT establish: whether any of these arms regresses stopping on EMA weights, and by how much
  against the anchor read through the same path.

## 33. The modifier and the front normalisation in TRAINED checkpoints (CPU probe; hypothesis N-1 of the adversarial review)
Tool `experiments/r9/next/front_norm_probe.py`; table `reviews/20261212_nc1/tables/front_norm_probe_all.json`
(eleven checkpoints, raw and EMA weights, six base / pharyngealised pairs, null language, one segment). Scope:
encoder GEOMETRY. Nothing here is acoustic, and nothing is causal.
| checkpoint | modifier norm / core norm (z) | gate | scale | cos(marked, base) before = after the front normalisation | share of the base direction kept | cos after the whole encoder |
|---|---|---|---|---|---|---|
| initialised encoder (parent at step 0) | 2.13 | 0.88 | 1.00 | 0.33 | 0.33 | 0.38 |
| anchor W2-HYBRID, 8,000 steps | 1.70 | 0.88 | 0.79 | 0.50 | 0.50 | 0.75 |
| second parent | 1.77 | 0.88 | 0.77 | 0.50 | 0.50 | 0.79 |
| seen arm (twin term) | 1.82 | 0.90 | 0.78 | 0.45 | 0.45 | 0.54 |
| held-out zˤ, seed 1 / 2 / 3 | 1.75 / 1.82 / 1.77 | 0.89 / 0.89 / 0.90 | 0.78 | 0.46 / 0.45 / 0.47 | 0.46 / 0.45 / 0.47 | 0.60 / 0.57 / 0.55 |
| joint holdout {zˤ, sˤ} | 1.77 | 0.90 | 0.78 | 0.46 | 0.46 | 0.59 |
| A-only (cycle NC1) | 1.89 | 0.91 | 0.78 | 0.42 | 0.42 | 0.48 |
| `K0` (plain, 1,000) / `K0Lb` (plain, 2,000) | 1.76 / 1.74 | 0.89 / 0.88 | 0.78 | 0.47 / 0.46 | 0.47 / 0.46 | 0.69 / 0.65 |
Raw and EMA weights agree to the second decimal in every checkpoint. Scaling the trained modifier term by
0.5 / 0.75 / 1 / 1.25 / 1.5 / 2 leaves the base 0.74 / 0.58 / 0.46 / 0.37 / 0.31 / 0.22 of its direction (seed 1).
**What the trained checkpoints support (MEASURED):** the structural fact. After training the modifier term is still
about 1.75 times the core's norm (training brought it down from 2.1 mostly through one learned scale, 1.00 → 0.78;
the gate did not close), so a pharyngealised segment shares less than half of its direction with its plain base
when it enters the context blocks, and that share falls steadily with modifier strength — the direction of the
strength trade-off measured on audio (base identity lost above the trained strength, restored below it).
**What they do NOT support:** (a) the front normalisation as the operative step — the cosine is the same before and
after it; the share is fixed by the ADDITION of a large modifier, the normalisation only removes the absolute
amplitude that could have told the base apart; (b) a seed- or parent-specific mechanism — the seed whose held-out
zˤ lost its base (seed 2) is not distinguishable here from the two that kept it (ratio 1.82 against 1.75 / 1.77,
share 0.45 against 0.46 / 0.47, output cosine 0.57 between 0.60 and 0.55); (c) a correlation with base identity
across arms — A-only has the SMALLEST base share (0.42) and one of the best decoded bases; the plain arms, which
mark less, have the largest output cosine (0.65-0.69). What separates the arms is downstream of the front.
**Status of N-1:** the geometry is CONFIRMED on trained weights; "it explains the base loss of seed 2" is NOT
supported by this probe; acoustic causality is UNTESTED. An architecture variant that fixes the core's amplitude
and adds the modifier as a bounded residual is a legitimate experiment on the strength trade-off; it is
pre-registered in `docs/NEXT_CYCLE.md` ("Variant V1") with these expectations, not as the repair of a known cause.

### 33.1 CORRECTIONS to section 33 after an independent review (`reviews/20261213_trackc/NEON.md`, 13 December; the table stands)
1. **WITHDRAWN: "(a) the front normalisation is not the operative step — the cosine is the same before and after
   it".** A cosine is blind to exactly what a normalisation changes. Before the normalisation the marked
   segment's projection on its base is about 0.9 of the base (the modifier is nearly orthogonal to the core:
   adding it leaves the core's amplitude almost untouched, and a linear readout orthogonal to the modifier would
   recover the base at any strength); after it, both vectors have the same norm, so the projection falls to the
   cosine (0.46 at the trained strength, 0.31 at 1.5). The normalisation DOES attenuate the core's amplitude. It
   is not the only place: each context block, the output normalisation and the final projection to a fixed radius
   re-impose it. That the cosine is equal before and after is an empirical fact about these weights (small mean,
   gains near one), not an identity.
2. **"Share of the base direction kept" is not a measure of what the model can recover.** One modifier shifts
   every base by the same vector: the differences BETWEEN bases are untouched in the complement of that vector,
   so base identity stays linearly separable whatever the ratio; and on a sphere stronger marking lowers the
   cosine by construction, also under perfect separation — which is why the arm with the smallest share (A-only)
   decodes its bases well. The right measurement, on CPU with the same checkpoints: linear decodability of the
   base for marked against plain tokens, layer by layer, on the panel's real sentences, with the language set.
3. **Two blind spots of the probe**: it ran with the null language (the language-specific modulation, re-learned
   in every acquisition run, is switched off there) and on one-segment sequences (the context blocks' neighbours
   are empty). "Seed 2 is not distinguishable" holds for the FRONT only; the layers after it were not probed in
   the conditions where seeds can differ.
4. **Variant V1 as sketched changes little of what reaches the backbone** (the blocks and normalisations after
   the front restore a fixed radius), reads the modifier bits also through the interaction term (which could
   absorb the marking of seen combinations and destroy the held-out one), and changes two things at once. It is
   NOT pursued as written; whether any encoder change is warranted waits for the measurement of item 2 and for
   the inference-time tests the review lists (the modifier swept at the encoder OUTPUT; the encoder of one seed
   on the backbone of another). The review's ranking puts the backbone's conditioning first and the front
   geometry third as the place of the threshold.
**Status of N-1 after the correction:** the modifier is about 1.75 times the core in every trained checkpoint
(MEASURED); the normalisation attenuates the core's amplitude (TRUE, restated); that this causes the loss of the
base in one seed, or the strength trade-off on audio, is UNTESTED — and the probe as built could not test it.

### 32.3 French, second seeds (readout c7b; raw weights)
| arm | French error at 500 / 1,000 steps | parent languages at the cap (of 188) |
|---|---|---|
| `FR1` / `FR1b` (1 h random, seeds 1 / 2) | 0.135 / 0.177 · 0.146 / 0.195 | 13 · 4 |
| `FP1` / `FP1b` (1 h selected) | 0.135 / 0.157 · 0.135 / 0.196 | 5 · 9 |
- **Rule 4 (selection)**: `FP1` − `FR1` at 1,000 steps is −0.020 in the first seed and +0.001 in the second (at 500
  steps 0.000 and −0.011). The paired bootstrap over sentences is still OWED (it needs the per-sentence errors on
  worker 1), but two seeds with opposite signs cannot meet "the interval excludes zero AND at least 0.02 in both":
  **no advantage of coverage selection shown at one hour** — which is not "no effect" (the rule's words), and says
  nothing about the rare phones the selection was aimed at (not measured: no calibrated rule per sound).
- **The 1-hour arms are worse at 1,000 steps than at 500 in all four** (0.135 → 0.177, 0.135 → 0.157,
  0.146 → 0.195, 0.135 → 0.196; the 3-hour arm 0.105 → 0.101). Two seeds, two selections, raw weights: a supported
  observation that about 17 passes over one hour over-fit it for this recogniser; whether EMA weights show it is open.
- Parent languages: no calibrated language worse than the parent row by more than 0.05 (largest cs +0.029 in
  `FP1b`); at the cap 4 to 13 of 188 with no pattern by selection (13 / 5 in the first seed, 4 / 9 in the second).

## 34. `K0Lb` and the full q panel of `K0L`: plain supervision at 2,000 steps, second seed (collection c8; RAW weights; read by hand)
Tables: `reviews/20261212_nc1/tables/c8_*`, `c7b_c7c_c8_readout_output.txt`. Rules: `docs/SUPERVISED_TRACK.md`
section 13.1 WITH its amendment (verdicts as written and beside real speech; raw weights; no claim about exposure).
No automatic verdict was used. Intervals: Wilson 95 %.
| | joint zˤ (150) | marked | decoded z | plain z (24) | plain h (31) | joint sˤ (57) | q judged q, full panel | plain k judged q | plain k decoded k | d' q against k | parent languages at the cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| real speech | 121 | 139 | 130 | 24 | 22 | 39 | 419 / 434 = 0.965 | 4 / 73 | 47 / 73 | 3.42 | — |
| parent | 31 | 38 | 116 | 18 | 17 | 8 | 0.030 | 3 / 73 | 60 / 73 | — | 0 (other path) |
| twin-term arm (1,000 steps) | 112 | 142 | 117 | 23 | **0** | 29 | 0.348 | 2 / 73 | **26 / 73** | 1.53 | — |
| `K0` / `K0b` (plain, 1,000) | 85 / 72 | 105 / 89 | 120 / 129 | 21 / 24 | 21 / 20 | 14 / 16 | — / 0.297 | — / 4 of 72 | — / 43 of 72 | — / 1.06 | 22 / 6 |
| **`K0L`** (plain, 2,000, seed 1) | **108** [0.64, 0.79] | 121 | 134 | 23 | 21 | 23 | 213 / 433 = **0.492** | **2 / 72** | **51 / 72** | 1.89 | 9 |
| **`K0Lb`** (plain, 2,000, seed 2) | **92** [0.53, 0.69] | 111 | 128 | 22 | 21 | 22 | 208 / 434 = **0.479** | **3 / 73** | **44 / 73** | 1.69 | 6 |
By the rules of section 13.1:
1. **Replication of joint zˤ ≥ 100: NOT met — 92.** By the rule's own middle case (86-99) the emphatics are PARTIAL
   in one seed of two and the statement of section 31 stays "one seed". What both seeds DO show: the same seed goes
   from 85 to 108 and from 72 to 92 with twice the steps (+23, +20), with the base as good as real speech (decoded
   z 134, 128 against 130) and the MARKING still short (121, 111 against 139 for real speech, 142 for the
   twin-term arm). Prediction (i) FAILED.
2. **Twins**: plain h 21 and 21 of 31, plain z 23 and 22 of 24 — MET in both. On the full q panel plain k judged q
   2 of 72 and 3 of 73 (bar 4; real speech 4) — MET in both; plain k decoded k 51 of 72 — MET — and **44 of 73 in
   `K0Lb` — NOT met as written (bar 45)**, one token under a bar that real speech itself passes by two (47 of 73):
   by the amendment, not distinguishable from real speech on this panel, and reported as a miss of the rule as
   written. Prediction (ii) "preserved on every panel": FAILED by that one token.
3. **q on the full panel with its false alarm**: 0.492 and 0.479 with 2 and 3 false alarms — the bar of 0.32 MET in
   both seeds with the twin rules of the contrast arms (4 false alarms at most) met too: **plain supervision at
   2,000 steps separates q from plain k better than any contrast arm trained from the anchor** (d' 1.89 and 1.69
   against 1.53 for the twin-term arm, 1.71 for revision-5 B-only, 0.85 and 0.83 for the two revision-6 stage-1
   arms), and it does so WITHOUT the damage to plain h (0 of 31) and plain k (26 of 73 decoded k) of the twin-term
   arm. Prediction (iii) HELD. It remains half of real speech's recall (0.97) — acquisition is partial.
4. **Parent languages and stopping (raw weights)**: no calibrated language worse than the parent row by more than
   0.05 in either (largest sw +0.024 / +0.022); at the cap 9 and 6 of 188, of which 7 and 4 in yo (uncalibrated),
   calibrated languages 1 each — within 2 of the parent row; on the Kabyle panels 0 and 0 of 304 (zˤ, sˤ, ħ), 5 and
   0 of 407 on the q panel. Under `K0`'s 22 of 188 in both seeds: prediction (iv) HELD in the direction stated.
**What is established (two seeds, raw weights):** twice the steps raise the emphatics' joint count by about twenty
tokens in each seed and bring q to about 0.48 with real-speech-level false alarms, the plain twins kept, the parent
languages' error rates unchanged. **What is not:** the joint bar of 100 in two seeds (108, 92); that exposure is
the explanation of the gap to the twin term (31.4: the twin-term arm at 2,000 steps was never run and still marks
more); anything on EMA weights; stopping against the anchor through one path. The provisional default of Track S
(plain supervision with replay) stands on this as a PRACTICAL baseline — better q separation than every contrast
arm, no twin damage — not as a demonstration that the emphatics are fully acquired.

## 35. Revision-6 pilot, stage 2: retention of A through B with the detached twin (`AB6n`) and with the retention term (`AB6`) (collection c7; one seed; RAW weights; read by hand)
Tables: `reviews/20261212_nc1/tables/c7_*`. Rules: `docs/OBJECTIVE_R6.md` section 5, stage 2, read as readout 30.4
item 7 requires: a retention DIAGNOSTIC under the `B6d` recipe, not a candidate recipe; plain k judged q and d'
beside q; no automatic joint verdict.
| | joint zˤ (150) | marked | decoded z | plain z (24) | plain h (31) | joint sˤ (57) | q judged q, full panel | plain k judged q (73) | plain k decoded k / ɡ | d' | parent languages at the cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-only (start of stage 2) | 110 | 135 | 122 | 21 | 20 | 26 | sub-panel 30 / 110 | sub-panel 3 / 16 | — | — | 17 |
| A→B, revision 5 | 89 | 112 | 123 | 20 | 13 | 20 | sub-panel 48 / 110 | sub-panel 2 / 16 | — | — | 11 |
| B-only, revision 5 (from the anchor) | 5 | 5 | 121 | 22 | 0 | 7 | 0.415 | 2 | 17 / 25 | 1.71 | — |
| `B6d` (stage 1, from the anchor) | 9 | 11 | 119 | 22 | 20 | — | 0.724 | **29** | 39 / 0 | 0.85 | — |
| **`AB6n`** (B6d recipe from A-only) | **104** [0.62, 0.76] | 135 | 118 | 23 | 17 | 29 | 313 / 434 = **0.721** | **1** | 51 / 0 | **2.79** | 8 (yo 8) |
| **`AB6`** (`AB6n` + retention term) | **122** [0.74, 0.87] | 141 | 130 | 21 | 21 | 25 | 178 / 434 = **0.410** | **1** | 49 / 6 | 1.98 | 8 (yo 6) |
By the rules:
- **The second stage happened in both arms** (the condition for a verdict to count): q judged q 0.721 and 0.410
  (≥ 0.32), plain h 17 and 21 (≥ 12).
- **Retention of A (joint zˤ ≥ 100 RETAINED; ≤ 23 FORGOTTEN)**: `AB6n` **104 — RETAINED**; `AB6` **122 — RETAINED**.
  Against 89 for the same sequence under revision 5 (PARTIAL in two seeds).
- **`AB6` against `AB6n`**: +18 joint tokens, exactly the difference under which the rule says nothing can be
  decided at one seed: AT the threshold, not beyond it. The intervals overlap (0.62-0.76, 0.74-0.87). The
  retention term's arm has the higher count on every zˤ column (marked 141, decoded z 130 — real speech 139, 130)
  and the LOWER q (0.410 against 0.721): it holds A better and acquires B less. One seed.
- **Plain twins**: plain k judged q 1 of 73 in both; decoded k 51 and 49 of 73 (real speech 47); plain z 23, 21 of
  24; plain h 17, 21 of 31. **The leak of stage 1 is NOT there**: the same recipe that judged 29 of 73 plain k as q
  when trained from the anchor judges 1 of 73 when trained from A-only.
- Parent languages: no calibrated language worse than the parent row by more than 0.05; at the cap 8 of 188 in
  both, all or nearly all in yo (uncalibrated).
**Reading — what the diagnostic says and what it does not (one seed, raw weights):**
1. In this seed the loss of A through B under revision 5 (110 → 89) does not occur without the repulsive twin
   gradient (110 → 104 with the detached twin on local frames; the two changes are not separated). That is
   consistent with the old twin term having caused part of the forgetting. It is NOT a retention result for a
   usable recipe: the same recipe fails the plain-k rules when it starts from the anchor (stage 1).
2. The plain-k leak depends on the starting model: absent from A-only, which had already trained Kabyle rows and
   the language's conditioning for 1,000 steps (and already read q at 0.27). HYPOTHESIS: the leak of `B6d` belongs
   to the first exposure to the language, when nothing yet separates q from k. One seed each; untested.
3. `AB6n`'s q against k (0.721 with 1 false alarm of 73; d' 2.79) is the best separation read in this campaign
   and must not be read as "B acquired in stage 2": A-only already had q in its rows.
4. The retention term adds retention at the threshold of what one seed can show and costs acquisition of B.
**Consequence for the allocation**: nothing here changes Track S (plain supervision; no contrast term). For Track
R it is a reason to test PLAIN sequential retention next (A then B without any twin term, 2,000 steps each) before
any further work on the revision-6 terms: if plain A→B retains A, the terms are not needed; if it does not, `AB6n`
and `AB6` say which of the two ideas to pursue. No further GPU time goes to revision 6 before that comparison is
pre-registered and reviewed.

## 36. Probe P2: the base of a pharyngealised segment inside the encoder, on real sentences (CPU; 13 December; expectations in `docs/NEXT_CYCLE.md` written before the run)
Tool `experiments/r9/next/encoder_context_probe.py`; tables `reviews/20261213_trackc/tables/p2_context_probe_w*.json`
(204 sentences of the zˤ and sˤ panels, Kabyle language set, raw weights, ten checkpoints on the two workers). A
linear reader of the base with equal class priors, trained on PLAIN tokens (29 bases; cross-validated accuracy on
plain tokens 1.00 at every layer, also for plain z with 32 tokens), applied to the pharyngealised tokens.
**A first run is NOT used**: its least-squares reader carried the class frequencies and never read a rare base —
also at strength 0, where the token IS its plain base. Found by that check, replaced, and a test added.
| checkpoint | held-out? | zˤ read as z at the output: as it is / with the shared modifier direction removed | shift of zˤ against the other pharyngealised segments: cosine, error | sˤ: as it is / direction removed | zˤ read as z at strength 0, 0.5, 0.75, 1 |
|---|---|---|---|---|---|
| anchor (never trained on Kabyle; null language) | — | 0.00 / 1.00 | 0.91, 0.44 | 1.00 / 1.00 | 0.99, 0.86, 0.02, 0.00 |
| seen arm (twin term) | no | 0.00 / 1.00 | 0.95, 0.34 | 1.00 / 1.00 | 1.00, 0.99, 0.05, 0.00 |
| single holdout zˤ, seeds 1 / 2 | zˤ | 0.00 / 1.00 · 0.00 / 1.00 | 0.95, 0.33 · 0.93, 0.39 | 1.00 / 1.00 both | 1.00, 0.86, 0.00, 0.00 (both) |
| joint holdout {zˤ, sˤ}, seed 1 | both | 0.00 / 1.00 | 0.95, 0.32 | 0.95 / 1.00 | 1.00, 0.75, 0.00, 0.00 |
| joint holdout, **seed 2 (lost the base on audio)** | both | 0.00 / 1.00 | 0.94, 0.37 | 1.00 / 1.00 | 1.00, 1.00, 0.51, 0.00 |
| joint holdout, seed 3 | both | 0.00 / 1.00 | 0.94, 0.35 | 0.31 / 1.00 | 1.00, 1.00, 0.00, 0.00 |
| A-only (cycle NC1) | no | 0.00 / 1.00 | 0.94, 0.38 | 0.00 / 1.00 | 1.00, 0.10, 0.00, 0.00 |
| `K0L` / `K0Lb` (plain, 2,000 steps) | no | 0.00 / 1.00 both | 0.93, 0.41 · 0.93, 0.39 | 0.09 / 1.00 · 0.27 / 1.00 | 1.00, 0.10, 0.00, 0.00 · 1.00, 0.84, 0.00, 0.00 |

What this shows, and only this (encoder, linear reader, nothing acoustic):
- **The base is fully present at the encoder's output in every checkpoint — in the complement of the modifier
  direction.** With the shared pharyngealisation direction removed (estimated from the OTHER pharyngealised
  segments, never from the segment read), every pharyngealised token is read as its base, 1.00, held-out or
  seen, twin-trained or plain, the anchor that never heard Kabyle included.
- **The seed that lost the base on audio (joint holdout, seed 2: decoded z 41 of 150 against 117 and 76) is not
  different in the encoder.** Same projected reading, same shift (cosine 0.94, error 0.37, between seeds 1 and 3).
  With the language set and real neighbours — the two conditions the first probe lacked (33.1 item 3).
- **A held-out segment is shifted like a seen one.** The shift of the never-trained zˤ has cosine 0.93-0.95 with
  the mean shift of the other pharyngealised segments in the holdout arms, as in the seen arm and in the anchor
  (0.91): inside the encoder the modifier is close to one vector added to any base — composition by construction,
  before and after training.
- **Read as it is, by a reader that knows only plain tokens, zˤ is never z at the trained strength, in any
  checkpoint — the seen arm and the plain arms, whose audio decodes z well, included.** So this reading does not
  predict the base on audio either. Along the strength sweep it flips between 0.5 and 0.75 in most checkpoints:
  the token crosses the reader's z boundary there. The audio response had its step in the same interval (readout
  13), but a boundary crossing of a linear reader along an added direction is expected geometry, not evidence
  that the encoder causes the step.
**By the expectations written before the run:** (a) HELD (the encoder delivers the base in all three seeds; the
loss in seed 2 is downstream); (b) NOT found (no seed-2 signal at the language modulation or in the context
blocks); (c) NOT found (held-out as seen); (d) a step in the reader exists in every checkpoint, the anchor
included — recorded, not assigned. **Consequence**: nothing in the encoder distinguishes the cases that differ
on audio. The base loss of seed 2 and the strength trade-off are to be looked for in how the BACKBONE uses the
conditioning — the tests the review lists (the encoder of one seed on the backbone of another: four such arms
already exist, `CHIM-bb*-enc*`, readout 26; the modifier swept at the encoder output). No encoder variant is
motivated by these phenomena as things stand. Limits: one linear reader, about 200 sentences, mean shifts; an
upper bound on linear recoverability, not what the backbone uses; raw weights.

### 36.1 CORRECTION of section 36's "Consequence", written an hour later (the table and the four observations stand)
Section 36 concluded that the loss of the base "is to be looked for in the backbone" and cited swap arms as tests
still to be read. That is WRONG on both counts: those swaps were read in **section 28.4**, and they say the
opposite. The encoder of seed 2 on the backbone of seed 1 or 3 reproduces seed 2's loss (decoded z 37 and 32 of
150, against 41 as trained), and seed 2's backbone with the encoder of seed 1 gives 117; and at strength 0.8 seed
2's base comes back (108; section 28.5). **The loss is carried by seed 2's ENCODER — a causal result that stands.**
What section 36 adds is narrower than it claimed: the linear measures of probe P2 — recoverability of the base
with the shared modifier direction removed, and the mean shift of the held-out segment — do NOT see what makes
seed 2's encoder different. They are equal across seeds; the difference that matters on audio is in something
they do not capture. Candidates, none tested: how far the marked token sits along the modifier direction in the
units the backbone responds to (the strength result of 28.5 points there; the reader's own crossing point is NOT
that quantity — seed 2 crosses it later, not earlier), token-to-token variation hidden by means, or a non-linear
use of the conditioning. The independent review of Track C (`reviews/20261213_trackc/NEON.md`) ranked the backbone
first as the place of the base loss; it was not given section 28.4, and on that point it is REJECTED WITH
EVIDENCE (its other points — the wrong quantity of the first probe, the weakness of variant V1, the plain holdout
as the next experiment — do not depend on it). Expectation (a) of the probe is therefore re-read: "the encoder
delivers the base to a linear reader" HELD; "so the loss is downstream of the encoder" does NOT follow and is
withdrawn. **What stands for the track:** seed 2's encoder causes the loss; a linear probe cannot tell why; the
next informative measurement on existing files is on the OUTPUT vectors themselves across seeds (norms and the
component along the modifier direction per token, against the strength at which each seed's base returns), not
another encoder architecture.
**Exploratory, the same afternoon (three joint-holdout encoders on the same 5,156 tokens, output vectors; a
scratch computation, no table kept):** the three encoders agree on plain tokens (token-wise cosine 0.97-0.98) and
less on the pharyngealised ones (0.93-0.95, held-out and seen alike); the output gain (0.575-0.580) and the
modifier scale (0.779-0.782) are equal; the held-out zˤ's shift has the same size (0.51-0.53), the same share
along the seen segments' direction (0.47-0.49) and a residual pointing towards the same plain bases (ð first) in
all three. Between any two seeds the pharyngealised tokens differ by a CONSISTENT vector of about 0.15-0.19
(consistency 0.9; a third of the radius 0.58) — each run learns its own modifier vector — and seed 2 is not
further from the others than they are from each other. So the swap result (28.4) is not explained by any mean or
linear property measured here: the backbone's response to these three nearby vectors differs sharply. That is a
statement about sensitivity, not yet about cause.
