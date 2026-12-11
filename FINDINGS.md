# UPB findings (consolidated; the dated log with every detail is `docs/history/FINDINGS_LOG.md`)

Classes: MEASURED (with its scope), NEGATIVE (for the tested form), INCONCLUSIVE, HYPOTHESIS, WITHDRAWN.
A number is cited with where it comes from; nothing here was verified by listening unless it says so.

## MEASURED (within the stated scope)
| finding | scope and evidence |
|---|---|
| Acquisition of SEEN Kabyle q and of the zˤ marked rate in a 1,000-step continuation, as recall gained over matched replay-only controls (q +0.53 [0.41, 0.65] and +0.57 [0.43, 0.71]; zˤ +0.42, +0.58; twin false alarms fall; intervals for zˤ, false alarms and coverage in the report) | corrected trainer; three flat seeds, hybrid, shuffled (the shuffled arm is a valid control for q only: NDR-01); `reviews/20261211_morning/report` |
| The shuffled-feature encoder acquires seen q (q\|k) too | so acquisition alone is not evidence of structure; holds as written for q\|k only (ledger NDR-01) |
| The tested encoder arms have similar seen-language phone error (.250-.254) | no advantage detected on seen languages; equivalence not formally bounded; `docs/history/FINDINGS_LOG.md` |
| The hybrid encoder places an emphatic at plain + shared offset by construction (also untrained) | architecture, not learning: `reviews/20261210_neon_training_review/RECLASSIFICATION.md` |
| Prompt level and target trailing silence cause most frame caps of the parents | causal, paired; same file |
| The corrected trainer resumes bit-exactly on CPU | a GPU-only restoration defect is not excluded (ledger OWN-14) |

## MEASURED and replicated over acquisition seeds; the interpretation is a HYPOTHESIS
- **Held-out zˤ marked rate (candidate composition)**: with zˤ absent from acquisition, over three acquisition seeds
  of ONE parent, hybrid recall 0.73 / 0.71 / 0.81 with twin false alarm 0.04 / 0.00 / 0.08 (150 marked and 24 plain
  tokens, all scored); flat 0.20 / 0.09 / 0.18; atomic `<unk>` row 0.42, analogical row 0.27 (one seed). Paired
  hybrid − flat on recall − false alarm: +0.53 [0.39, 0.67], +0.62 [0.54, 0.70], +0.59 [0.47, 0.69]. The shuffled
  arm reaches 0.22 / 0.45 / 0.50: its emphatics keep true vectors (NDR-01), so it is not a no-structure control and
  its seed spread is as large as its distance from flat. `reviews/20261211_evening/READOUT.md`.
- **Held-out sˤ (one seed)**: hybrid 0.51 [0.37, 0.65], false alarm 0.04 (57 marked, 45 plain tokens) against a
  parent at 0.14; flat 0.46 and shuffled 0.47 reach about the same rate (hybrid − flat on recall − false alarm
  +0.10 [−0.06, 0.27]: neither a difference nor an equivalence). **The hybrid advantage is therefore measured for
  zˤ only.** Hypothesis, untested: flat interpolates sˤ from the trained zˤ (131 tokens, same place and manner).
- Not shown by either: consonant identity, mechanism, parent-to-parent variance, absence of exposure in the base
  model, necessity of true features.

## Limits that qualify every statement above
- **Modifier detection, not identity**: the pair probe says "judged marked at the expected position"; it aligns zˤ as
  the recogniser's z and cannot tell which consonant was produced (ledger NDR-02, NFR-14). Identity code exists,
  uncalibrated.
- **Shuffled control defective**: its map left 28 of 67 Kabyle segment types (12.1 % of tokens, every emphatic) with
  TRUE vectors. hybrid − shuffled on the held-out panel (+0.51) stands as measured with no single-factor reading
  (`reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md`). Corrected controls are prepared, not run.
- **Cross-voice access looks partial** in every arm, hybrid included (q marked recall 0.61-0.79 under
  donor-language voices, 0.26-0.47 under host voices; hybrid held-out arm 0.63 and 0.42): INCONCLUSIVE, probe validity under voice shift is not bounded on real speech.
- **Stopping** regresses after every tested continuation (up to 114 of 551 items at the frame cap), mostly complete content
  plus a non-speech tail. Head refit is a hypothesis, prepared, not run.
  A stop threshold of −3 removes about two thirds of the caps of the hybrid held-out arm (preservation set 51 → 16
  of 188, no item cut, phone error unchanged); emphatic cells are too small (9-19 tokens) to exclude a recall cost.
- **Survivorship**: tokens of files the scorer cannot align are in no rate (ledger OWN-32); coverage and
  missing-token bounds are reported beside every rate.
- **GPU-dependent code of 2026-12-11 is unverified**: read by three review rounds, never executed on a worker.

## Negative, for the tested form only
- Symmetric twin margin (q recall −0.33 [−0.47, −0.22] against the one-way margin): the tested utterance-level hinge; not frame-local contrast.
- Head-only and body-only scopes: worse than joint FOR q; not measured for the emphatics on the corrected trainer.
- Cross-voice invariance term A3 / A4: for that implementation (gradient into the encoder, donor audio after a host
  prompt); the principle is open.
- Weight interpolation parent → acquired: one path, one seed, one coefficient for encoder and backbone.

## INCONCLUSIVE: no difference shown (underpowered; not evidence of absence)
Function-space anchor, history noise, consistency term, voice dropouts, 2,000 steps; preservation deltas
−0.02 … +0.03 with intervals mostly containing zero.

## Withdrawn
"The hybrid arm acquires less q" (revision-2 trainer defect); "features give no advantage" (measured where any code
suffices); every statement resting on a logged loss of the revision-2 trainers (drifting learned weight).

## Open questions and what decides each
`PLAN.md` (P1-P3) and `docs/objectives.md`.
