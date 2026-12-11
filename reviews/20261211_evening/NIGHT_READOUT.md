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
