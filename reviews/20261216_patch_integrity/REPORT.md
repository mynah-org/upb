# MP2/MP3 patch integrity — acoustic integrity of patched generations (Neon Q4 criterion 3)

Status: MEASURED (CPU recogniser scoring on dgx2). NO verdict on the causal-site
question itself: this report only tests whether the probe-score movement in
`~/upb-runtime/readout-input-r0r5/mp23_analysis.json` could be explained by acoustic
degradation (shortening / clipped segments / alignment loss) of the patched outputs.

## Question

Activation patching (host<->mod, layers 6/18 both directions, α=1) on 15 Kabyle
`z`/`zˤ` pairs gave, in the probe-score readout: mod→host (MH) creation median
retained 0.92–0.98 across layers, host→mod (HM) abolition median retained 0.095 at L18.
Open confound (Neon Q4 criterion 3, `reviews/20261216_eos28/NEON_RAW_20261216.txt`):
patched outputs shorten (49→44 frames on the single pair) — is the score movement
explained by acoustic degradation/clipped segments rather than trait switching?

Criterion 3 as written by Neon: "Non-target phoneme PER stays near clean baseline,
medial target-segment alignment coverage holds (≥95%), and duration shift does not
explain the score shift (no clipped medial segment)."

## Method

- Population: the 60 (pair × layer × direction) cells probe-scored in
  `mp23_analysis.json` (15 pairs × L6/L18 × MH/HM). Per cell exactly one wave is valid:
  52 MP2 + 8 MP3 directories COMPLETE with an `applied` patch item and
  `evaluator/results.patched.json`; the other 8 MP2 directories are FAILED
  (donor-frame refusal, no patched result) and were superseded by bounded-frame MP3
  retries. All 68 directories are inventoried in `results.json`.
- Clean counterparts: `D3-CAPTURE-K0L-ALL/evaluator/results.json` records
  `<pair>__base` (host text, plain `z`) and `<pair>__replace` (mod text, `zˤ`).
  MH patched (`__base` generation) is compared with clean-host; HM patched
  (`__replace` generation) with clean-mod — paired by pair.
- Recogniser: the preserve-scoring path unchanged
  (`experiments/nc1/preserve_score.sh`): `prepare_recognition_input.py` +
  `score_recognition.py` (wav2vec2-xlsr-53-espeak CTC), `--device cpu`,
  `--max-real-per 0.40`, single complete CTC snapshot discovered by the same rule.
  Prepared inputs (clean capture + 60 patched) were merged into one scorer input with
  per-cell conditions so the CTC model loads once; the scorer code is unmodified.
  Hashes of prep/score/CTC and the scorer real-speech floor are in `results.json`.
- Reference neutralisation: generation-text IPA with the emphatic glyph U+02E4
  stripped (the scorer's `phone_string` also drops diacritics), so `z` and `zˤ` share
  the same base-phone reference. PER therefore measures recoverability of the whole
  requested phone sequence, with the target trait itself neutralised — a non-target
  integrity measure (the target phone contributes at most one deletion/substitution).
- Metrics per patched wav and its clean counterpart:
  - frames ratio = patched frames (`patch_run.json` applied item, cross-checked with
    `results.patched.json`) / clean same-text frames; capped items flagged
    (`hit_max_frames` at 240).
  - PER = scorer edits/ref_len; ΔPER = patched − clean (paired).
  - alignment coverage = (ref_len − deletions)/ref_len from the Levenshtein
    alignment of scorer ref/hyp (score_recognition emits no per-file status; coverage
    is derived from its ref/hyp items, decomposition subs/dels/ins reported alongside).
  - target alignment: the target phone index in recogniser space is located per pair
    via the single inserted U+02E4 between host/mod raw IPA (asserted in the script;
    detail per pair in `results.json`); reported as fraction aligned (not deleted)
    and fraction recognised as `z`.
- Run: CPU only on dgx2 via `standalone/env.sh` + `$UPB_STAGE/cpu.sh`, with
  `PYTHONPATH=$HOME/upb-runtime/stit/8b9631f/src:$HOME/upb`. No GPU job, no queue change.
  Script: `measure_patch_integrity.py` (this directory); raw per-file results:
  `results.json`.

## Results

All 60 mp23 cells were selected and scored (60/60, no missing cells; frames in
`patch_run.json`, `results.patched.json` and mp23 agree on every cell). The scorer's
own kab real-speech floor over the 30 references is PER 0.455 (> the 0.40 gate), so
the scorer returns `INVALID_EVALUATOR` for kab: absolute PER values are recogniser-bound
and the paired deltas below are provisional under the preserve rules. Clean-counterpart
PER itself is 0.39–0.70 per item — this recogniser is weak on Kabyle generations.

Per-cell medians (n=15 pairs each; ΔPER paired by pair; corpus PER = total edits /
total ref phones):

| cell | waves | frames ratio med [min] | frac ratio<0.9 | PER corpus pat | PER corpus clean | ΔPER med | ΔPER mean | frac ΔPER>0.10 | coverage med pat | coverage med clean | target aligned pat/clean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L6MH | MP2 13, MP3 2 | 0.950 [0.45] | 0.20 | 0.609 | 0.551 | +0.061 | +0.056 | 0.47 | 1.000 | 0.944 | 15/15, 15/15 |
| L6HM | MP2 13, MP3 2 | 0.974 [0.48] | 0.20 | 0.723 | 0.487 | +0.167 | +0.280 | 0.67 | 0.949 | 0.941 | 15/15, 15/15 |
| L18MH | MP2 13, MP3 2 | 1.000 [0.42] | 0.20 | 0.571 | 0.551 | +0.037 | +0.009 | 0.40 | 0.944 | 0.944 | 15/15, 15/15 |
| L18HM | MP2 13, MP3 2 | 0.971 [0.63] | 0.27 | 0.606 | 0.487 | +0.067 | +0.131 | 0.47 | 0.941 | 0.941 | 15/15, 15/15 |

Overall (60 cells): frames-ratio median 0.971 (IQR 0.924–1.000; 21.7% of cells
<0.9, 6.7% <0.8 — all four <0.8 cells are the single pair `26615421`);
ΔPER median +0.100, mean +0.119 (50% of cells >+0.10);
coverage median patched 0.949 vs clean 0.943 (median paired Δcoverage 0.000;
median Δcoverage per cell also 0.000 in all four cells).

Clean-subset sensitivity (excluding the capped pair `19845984`, 240/240 frames both
sides, and the drastic-shortening pair `26615421`; n=13/cell): ΔPER medians
L6MH +0.100, L6HM +0.167, L18MH +0.045, L18HM +0.067 — the picture is unchanged
without the two degenerate pairs.

Decomposition (median rates per ref phone, patched vs clean): the ΔPER is
substitution-driven (L6MH sub rate 0.471 vs 0.353; L6HM 0.526 vs 0.385;
L18MH 0.455 vs 0.353; L18HM 0.421 vs 0.385), while deletions are essentially
unchanged (0.000–0.059 vs 0.056–0.059) and insertions rise only at L6HM
(0.105 vs 0.020). Hypothesis length/ref ≈ 1.0 in both. Target phone recognised
as `z`: patched 12–13/15 per cell vs clean 14/15.

Correlations (Spearman, all 60 cells): frames ratio vs ΔPER ρ = −0.03
(per direction MH −0.08, HM +0.03); ΔPER vs probe retained ρ = −0.15 (MH) /
+0.20 (HM); frames ratio vs probe retained ρ = +0.41 (MH) / −0.11 (HM), dropping
to +0.21 / −0.19 when the two degenerate pairs are excluded. No tracked quantity
shows shortening or PER degradation scaling with the probe-score movement.

Outliers: pair `26615421` shortens drastically in all four cells (132→55–83 frames,
ratio 0.42–0.63) yet ΔPER ≈ 0.00–0.04 (clean PER already 0.70–0.74; its clean
probe contrast is near-zero, so its retained values are meaningless). Pair
`19845984` is frame-capped (240) clean and patched in all cells, with ΔPER from
−0.47 to +1.53 — capped-trajectory recogniser output, excluded in the clean subset.
The n=1 pair behind the original confound (`24280028`, 49→44 frames) sits at ratio
0.90 in all four cells here, with ΔPER +0.12…+0.40.

## Verdict (Neon Q4 criterion 3)

**INCONCLUSIVE as a gate — criterion 3 is not certified, but the specific
seam-shortening/clipping explanation of the score movement is rejected by these
numbers.**

Per clause:

1. *Duration / no clipped medial segment:* **holds.** Median frames ratio 0.95–1.00
   per cell (0.971 overall); the target segment is aligned in 60/60 patched items;
   deletions do not increase (coverage patched ≈ clean). Shortening does not track
   ΔPER (ρ ≈ 0) and the one drastic-shortening pair shows ΔPER ≈ 0.
2. *Alignment coverage ≥95%:* **holds on this instrument.** Target-aligned fraction
   60/60 patched and clean; whole-utterance coverage median 0.949 patched vs 0.943
   clean. (Recognizer-alignment coverage, not forced alignment.)
3. *Non-target PER near clean baseline:* **not demonstrated.** ΔPER is positive in
   every cell (medians +0.037…+0.167; corpus PER up to 0.723 vs 0.487 clean at L6HM),
   substitution-driven. It does not scale with probe movement (ρ ≈ 0), i.e. it reads
   as a roughly uniform patch cost (worst at L6HM) rather than the mechanism of the
   trait switching — but "near baseline" is numerically false on this instrument.
   Compounding this, the recogniser fails its own kab real-speech gate
   (floor PER 0.455 > 0.40, `INVALID_EVALUATOR`), so under preserve rules these PER
   values are provisional: clause 3 can neither be certified as passing nor used as
   a clean falsification.

So: "integrity holds" is not claimable (clause 3), and "seam degradation explains
the score movement" is not supported either (clauses 1–2 pass; degradation is
substitution-type, uniform, and untracked by shortening or by retained score).
Criterion 3 remains open pending a kab-valid recogniser (real-speech floor ≤0.40)
for the PER clause; the duration/alignment half of the criterion is satisfied by
these measurements.

## Per-pair table

PER vs the same-text clean counterpart (MH vs clean-host `__base`, HM vs clean-mod
`__replace`); `tgt_al` = target phone aligned (not deleted) in the patched decode.

| pair | cell | wave | frames pat/clean | ratio | PER pat | PER clean | ΔPER | cov pat | cov clean | tgt_al pat |
|---|---|---|---|---|---|---|---|---|---|---|
| 17403676 | L18HM | MP2 | 68/68 | 1.00 | 0.44 | 0.41 | +0.03 | 0.92 | 0.90 | 1 |
| 17403676 | L18MH | MP3 | 72/68 | 1.06 | 0.53 | 0.42 | +0.10 | 0.92 | 0.93 | 1 |
| 17403676 | L6HM | MP3 | 69/68 | 1.01 | 0.54 | 0.41 | +0.14 | 0.95 | 0.90 | 1 |
| 17403676 | L6MH | MP3 | 69/68 | 1.01 | 0.53 | 0.42 | +0.10 | 0.95 | 0.93 | 1 |
| 17456799 | L18HM | MP3 | 42/41 | 1.02 | 0.41 | 0.50 | -0.09 | 0.95 | 0.91 | 1 |
| 17456799 | L18MH | MP3 | 42/41 | 1.02 | 0.50 | 0.45 | +0.05 | 1.00 | 0.91 | 1 |
| 17456799 | L6HM | MP3 | 42/41 | 1.02 | 0.68 | 0.50 | +0.18 | 1.00 | 0.91 | 1 |
| 17456799 | L6MH | MP3 | 42/41 | 1.02 | 0.45 | 0.45 | +0.00 | 0.95 | 0.91 | 1 |
| 17622469 | L18HM | MP2 | 63/68 | 0.93 | 0.49 | 0.43 | +0.06 | 0.90 | 0.86 | 1 |
| 17622469 | L18MH | MP2 | 68/68 | 1.00 | 0.41 | 0.43 | -0.02 | 0.88 | 0.92 | 1 |
| 17622469 | L6HM | MP2 | 65/68 | 0.96 | 0.47 | 0.43 | +0.04 | 0.92 | 0.86 | 1 |
| 17622469 | L6MH | MP2 | 62/68 | 0.91 | 0.49 | 0.43 | +0.06 | 0.92 | 0.92 | 1 |
| 18078657 | L18HM | MP2 | 33/34 | 0.97 | 0.67 | 0.60 | +0.07 | 0.87 | 1.00 | 1 |
| 18078657 | L18MH | MP2 | 33/34 | 0.97 | 0.60 | 0.67 | -0.07 | 1.00 | 1.00 | 1 |
| 18078657 | L6HM | MP2 | 34/34 | 1.00 | 0.87 | 0.60 | +0.27 | 1.00 | 1.00 | 1 |
| 18078657 | L6MH | MP2 | 33/34 | 0.97 | 0.87 | 0.67 | +0.20 | 1.00 | 1.00 | 1 |
| 18089499 | L18HM | MP2 | 47/47 | 1.00 | 0.39 | 0.50 | -0.11 | 0.94 | 0.94 | 1 |
| 18089499 | L18MH | MP2 | 44/47 | 0.94 | 0.50 | 0.56 | -0.06 | 0.94 | 0.94 | 1 |
| 18089499 | L6HM | MP2 | 47/47 | 1.00 | 0.67 | 0.50 | +0.17 | 0.94 | 0.94 | 1 |
| 18089499 | L6MH | MP2 | 43/47 | 0.91 | 0.56 | 0.56 | +0.00 | 1.00 | 0.94 | 1 |
| 18358262 | L18HM | MP2 | 41/43 | 0.95 | 0.63 | 0.47 | +0.16 | 0.79 | 0.84 | 1 |
| 18358262 | L18MH | MP2 | 43/43 | 1.00 | 0.42 | 0.68 | -0.26 | 0.84 | 0.84 | 1 |
| 18358262 | L6HM | MP2 | 41/43 | 0.95 | 0.74 | 0.47 | +0.26 | 0.89 | 0.84 | 1 |
| 18358262 | L6MH | MP2 | 40/43 | 0.93 | 0.58 | 0.68 | -0.11 | 0.84 | 0.84 | 1 |
| 18754002 | L18HM | MP2 | 38/38 | 1.00 | 0.76 | 0.35 | +0.41 | 0.94 | 0.94 | 1 |
| 18754002 | L18MH | MP2 | 38/38 | 1.00 | 0.29 | 0.47 | -0.18 | 0.88 | 0.88 | 1 |
| 18754002 | L6HM | MP2 | 37/38 | 0.97 | 0.71 | 0.35 | +0.35 | 0.94 | 0.94 | 1 |
| 18754002 | L6MH | MP2 | 38/38 | 1.00 | 0.65 | 0.47 | +0.18 | 0.94 | 0.88 | 1 |
| 18802870 | L18HM | MP2 | 40/46 | 0.87 | 0.74 | 0.48 | +0.26 | 1.00 | 1.00 | 1 |
| 18802870 | L18MH | MP2 | 38/46 | 0.83 | 0.61 | 0.48 | +0.13 | 1.00 | 0.91 | 1 |
| 18802870 | L6HM | MP2 | 40/46 | 0.87 | 0.61 | 0.48 | +0.13 | 0.96 | 1.00 | 1 |
| 18802870 | L6MH | MP2 | 40/46 | 0.87 | 0.70 | 0.48 | +0.22 | 1.00 | 0.91 | 1 |
| 19373027 | L18HM | MP2 | 38/38 | 1.00 | 0.62 | 0.46 | +0.15 | 0.77 | 1.00 | 1 |
| 19373027 | L18MH | MP2 | 38/38 | 1.00 | 0.62 | 0.38 | +0.23 | 1.00 | 1.00 | 1 |
| 19373027 | L6HM | MP2 | 38/38 | 1.00 | 1.00 | 0.46 | +0.54 | 1.00 | 1.00 | 1 |
| 19373027 | L6MH | MP2 | 38/38 | 1.00 | 0.77 | 0.38 | +0.38 | 1.00 | 1.00 | 1 |
| 19845984 | L18HM | MP2 | 240/240 | 1.00 | 1.29 | 0.53 | +0.76 | 1.00 | 1.00 | 1 |
| 19845984 | L18MH | MP2 | 240/240 | 1.00 | 1.12 | 1.41 | -0.29 | 1.00 | 1.00 | 1 |
| 19845984 | L6HM | MP2 | 240/240 | 1.00 | 2.06 | 0.53 | +1.53 | 1.00 | 1.00 | 1 |
| 19845984 | L6MH | MP2 | 240/240 | 1.00 | 0.94 | 1.41 | -0.47 | 1.00 | 1.00 | 1 |
| 20150477 | L18HM | MP2 | 38/40 | 0.95 | 0.45 | 0.55 | -0.09 | 1.00 | 0.91 | 1 |
| 20150477 | L18MH | MP2 | 38/40 | 0.95 | 0.55 | 0.55 | +0.00 | 0.91 | 1.00 | 1 |
| 20150477 | L6HM | MP2 | 38/40 | 0.95 | 0.55 | 0.55 | +0.00 | 1.00 | 0.91 | 1 |
| 20150477 | L6MH | MP2 | 38/40 | 0.95 | 0.55 | 0.55 | +0.00 | 1.00 | 1.00 | 1 |
| 21577464 | L18HM | MP2 | 43/49 | 0.88 | 0.67 | 0.50 | +0.17 | 0.89 | 0.89 | 1 |
| 21577464 | L18MH | MP2 | 49/49 | 1.00 | 0.61 | 0.44 | +0.17 | 0.83 | 0.94 | 1 |
| 21577464 | L6HM | MP2 | 49/49 | 1.00 | 0.56 | 0.50 | +0.06 | 0.83 | 0.89 | 1 |
| 21577464 | L6MH | MP2 | 46/49 | 0.94 | 0.50 | 0.44 | +0.06 | 0.89 | 0.94 | 1 |
| 23011875 | L18HM | MP3 | 38/29 | 1.31 | 0.50 | 0.60 | -0.10 | 1.00 | 1.00 | 1 |
| 23011875 | L18MH | MP2 | 29/29 | 1.00 | 0.80 | 0.70 | +0.10 | 1.00 | 1.00 | 1 |
| 23011875 | L6HM | MP2 | 28/29 | 0.97 | 0.70 | 0.60 | +0.10 | 0.80 | 1.00 | 1 |
| 23011875 | L6MH | MP2 | 28/29 | 0.97 | 0.80 | 0.70 | +0.10 | 1.00 | 1.00 | 1 |
| 24280028 | L18HM | MP2 | 44/49 | 0.90 | 0.72 | 0.44 | +0.28 | 1.00 | 0.96 | 1 |
| 24280028 | L18MH | MP2 | 44/49 | 0.90 | 0.68 | 0.48 | +0.20 | 1.00 | 0.96 | 1 |
| 24280028 | L6HM | MP2 | 44/49 | 0.90 | 0.84 | 0.44 | +0.40 | 1.00 | 0.96 | 1 |
| 24280028 | L6MH | MP2 | 44/49 | 0.90 | 0.60 | 0.48 | +0.12 | 1.00 | 0.96 | 1 |
| 26615421 | L18HM | MP2 | 83/132 | 0.63 | 0.74 | 0.74 | +0.00 | 0.81 | 0.81 | 1 |
| 26615421 | L18MH | MP2 | 55/132 | 0.42 | 0.74 | 0.70 | +0.04 | 0.93 | 0.81 | 1 |
| 26615421 | L6HM | MP2 | 64/132 | 0.48 | 0.78 | 0.74 | +0.04 | 0.78 | 0.81 | 1 |
| 26615421 | L6MH | MP2 | 59/132 | 0.45 | 0.70 | 0.70 | +0.00 | 0.85 | 0.81 | 1 |

## Limits

- The recogniser is weak on Kabyle generations (clean PER is high); ΔPER is a paired
  comparison under the same recogniser, but absolute PER values are recogniser-bound.
- Whole-utterance PER includes the (neutralised) target phone; no separate
  non-target-only PER excluding the target index was computed. The subs/dels/ins
  decomposition and target-aligned fractions bound its contribution (≤1 phone/pair).
- One generation seed (11); frames/PER differences are trajectory-level, not
  weight-level claims.
- Coverage is recogniser-alignment coverage, not a forced-alignment segment measure.
