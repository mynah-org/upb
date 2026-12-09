# PREREG P-DOSE — single-position `pharyngealized` dose on the held-out encoder (co-review P-DOSE) — 2026-12-04

Written before any P-DOSE generation at full length. The only outputs so far are pipeline smokes (CPU, 3 items,
MAX_FRAMES = 40, `pdose/smoke/`): their audio is truncated and was not read for any value. Code: `v0_gen.py --design
pdose` (calls `pdose_design.py`), scorer `kab_acq/kab_probe_score.py --tokens-out` (added flag; the default output is
byte-identical, checked on 8 V0 files), readout `pdose_an.py`, job `pdose_job.sh` (worker A lane 2, after VI-B).

## Why
V0 showed that toggling the `pharyngealized` column on EVERY qualifying position moves the probe response. It did not show
that the edit is local, graded, or specific, and its rule used separated marginal intervals (cross-review correction 1).

## System (identical to V0)
Mixed23 + K1 delta step 4000 (in memory) + the U3-ho encoder (KR2 recipe with every ðˤ row removed). Same voice prompt
(same-speaker, `assign_prompts` seed 20261201), null language, seed 11, same sampling settings and shared noise across
conditions (the seed is reset before every generation).

## Items
KR4 access items (plan `run/kab1b` roles eval_seen_word / eval_novel_word / eval_twin, all items, cap 1000 per role)
whose segmentation has ≥ 2 plain ð and at least one plain ð in word-medial or word-final position. Expected ≈ 271 items,
≈ 183 speakers, ≈ 122 with a neighbour in a validated position. The segmenter is the encoder's own.
- **Target** = the first plain ð in medial / final position.
- **Neighbour** = the other plain ð nearest to the target, preferring medial / final (the validated ðˤ|ð probe cells).

## Conditions
Generated in this priority order under a generation budget of 3,300 s from job start. A cut drops whole later
conditions, and they are listed in `not_generated`.
- `d1.00`, `d0.00`: the dose of the bit at the target only. `d0.00` is the no-edit condition.
- `sham`: matched-position sham, bit = 1 at a seeded random consonant with the target's word-position class.
- `irr`: norm-matched irrelevant feature at the target. It is the candidate feature whose first-layer weight column norm
  is closest to `pharyngealized`, from aspirated, breathy, creaky, nasalized, ejective, palatalized, labialized,
  prenasalized, lateral_release, unreleased and devoiced. Its value is scaled so the first-layer input change has the
  same L2 norm as a dose-1 edit. The smoke selected `devoiced` at 1.014.
- `d0.50`.
- `other`: bit = 1 at the neighbour; the target is untouched.
- `vowel`: bit = 1 at the vowel adjacent to the target.
- `literal`: the text has ðˤ at the target. It runs on the first 40 items as a determinism check.
- `far`: bit = 1 at the consonant farthest from the target.
- `d0.25`, `d0.75`.
- `d1.25`: an EXTRAPOLATIVE stress test, descriptive only.
- `d0.00` and `d1.00` again at seed 12, as a replicate.

The feature-pack check runs per item and before generation. It compares the literal ðˤ pack with the toggled ð pack:
features, mask, lang ids, seg ids (unused by the contextual_factorized arm) and encoder output. In the smoke, all three
items had equal features, encoder outputs identical (max |diff| 0), seg ids different, and literal waveforms identical to
dose 1.

## Export
- Per output: edit spec, frames, duration, hit_max_frames, wav sha1.
- Per audio file (scorer): status, duration, and the stit.ctc_tail tail verdict on the neutral id sequence (p_complete,
  k_hat vs L = last phone reached). It is uncalibrated, so it is used ONLY as a paired change between conditions.
- Per token: phone index, position, centre frame, score and judged for every probe pair, or the reason it was not
  scored.
- Pairing: item, plus the ordinal of the ð-family phone. An item whose ð-family count differs between segmenter and
  scorer is excluded and counted.

## Readout
Statistics:
- judged = Kabyle L12 probe ðˤ|ð score > 0 (unchanged instrument); validated cells are ðˤ|ð medial / final.
- Paired per-item changes against `d0.00` of the same seed.
- Intervals: two-stage cluster bootstrap (speakers, then items within speaker), 2,000 resamples, seed 0.
- Secondary: an exact sign test over speakers (stit.paired).

Rules:
- **R1 DOSE-RESPONSE**: the target judged-marked change at dose 1 is ≥ .15 with lower 95 % > 0, AND the mean per-item OLS
  slope of judged over the available doses in [0, 1] has lower 95 % > 0. The monotone ladder is read descriptively.
- **R2 LOCAL**: all three lower 95 % bounds are > 0:
  - selectivity = target change − neighbour change at dose 1, on items whose neighbour is in a validated position;
  - (d1 − d0) − (sham − d0) at the target;
  - (d1 − d0) − (irr − d0) at the target.
- **R3 CONFINED**: at dose 1 the 95 % interval lies inside [−.15, +.15] for:
  - the validated-neighbour change;
  - every off-target cell with ≥ 20 items: q hit, k false alarm, zˤ hit, z false alarm (paired tokens of the same
    files, validated positions), and the other ð-family tokens of the carrier.

  A cell outside the band is named as SPILLOVER. A cell with < 20 items is INCONCLUSIVE.
- **R4 CONTEXT SPREAD** (descriptive): the target change under `other`, `vowel` and `far`. Strata: target medial vs final;
  neighbour within vs beyond 3 segments (the ConvNeXt receptive field of the encoder is ±3 segments).
- **R5 LITERAL**: if every pack is equal, literal and dose-1 waveforms must be identical. If they are not, that is a
  determinism FAIL of the harness, not a model result. If the packs differ, the paired literal − d1 change is reported.
- **R6 DURATION / EOS / LAST PHONE**: the paired change in duration, frames, hit_max_frames, tail p_complete and last
  phone reached, d1 vs d0. A mean duration change > .2 s with an interval excluding 0, or more hit_max_frames, is flagged.
- **Overall reading**:
  - R1 + R2 + R3 = "SELECTIVE GRADED COMPOSITION (probe level)";
  - R1 without R2 = "DOSE-RESPONSIVE, NOT SHOWN LOCAL";
  - no R1 = "NO DOSE-RESPONSE SHOWN".

  Missing-as-not-marked rates are printed next to the complete-case rates. All missing / unlocated / unscored counts are
  reported.
- **V0 paired table** (cross-review correction 1). The V0 audio still exists, and the same scorer re-scored it with the
  token export (`pdose/v0_recovery`, CPU, started 2026-12-04). The readout gives per-token transition tables kab+HO →
  TOG-ON (plain ð), → TOG-OFF (ðˤ), → SHUF, per validated position, with the same cluster bootstrap. It also gives a
  reproduction check: the re-scored cells equal the original VI_V0_probes cells.

## Limits
- This is a probe response only: no listening, no native judgement, no acoustic claim.
- One backbone and one encoder checkpoint. Two seeds only for d0 / d1.
- The neighbour in an initial position (often the one-segment word "ð") is not a validated probe cell, so the primary
  selectivity uses validated-position neighbours only. The all-neighbour version is printed.
- The literal condition changes the scorer's label flags (a modified IPA has no manifest flags). Its paired change is
  descriptive.

## Budget
≤ 1 GPU-h: preflight ≈ 1 min, generation ≤ 3,300 s, then CPU scoring (≈ 30–40 min) and readout.

## Amendment A1 (2026-12-04, owner follow-up; before any full-length P-DOSE generation; the queue entry had not started)
Added to the readout. The rules R1–R6 above are unchanged.
- **Response shape** (`pdose_an.py`, judged and continuous score separately). Gains g(d) are paired target changes vs d0
  at d = .25 / .5 / .75 / 1; G = g(1).
  - FLAT: the lower 95 % of g(1) ≤ 0, or G ≤ 0.
  - THRESHOLDED: one step between adjacent doses carries ≥ 75 % of G, and the steps before it carry < 25 %.
  - MONOTONIC GRADED: no step falls by more than .05, and .25 G ≤ g(.5) ≤ .75 G.
  - MONOTONIC (saturating early / late): no step falls by more than .05, but g(.5) is outside that band.
  - IRREGULAR: otherwise.
  - Fewer than 4 doses measured: SHAPE UNRESOLVED.
  - d1.25 is printed as extrapolative.
- **Context dependence**: the medial − final gain difference at dose 1 (cluster bootstrap), and the gain by
  adjacent-vowel class (front / back / central-open / none).
- **Selectivity**, as already registered:
  - target gain vs the untreated neighbour (R2);
  - vs the wrong-position edits: matched-position sham (the shuffled-position edit), far consonant, other ð, vowel;
  - neighbouring-phone preservation: neighbour, other ð-family tokens, q/k/zˤ/z cells (R3), plus the acoustic
    estimates below.
- **R7 acoustic (CPU, after generation; `pdose_acoustic.py`)**:
  - Spans: the scorer's `--tokens-out` gains a "spans" line per aligned file (first / last frame of every expected
    phone, label-independent neutral timing).
  - Measures:
    - spectral centroid above 1 kHz (stit.dsp_features.balance_tracks);
    - median LPC F2 over reliable frames (stit.dsp_features.formant_tracks).
  - Where: the target ð, its adjacent vowel, the phones before / after it, the untreated neighbour ð and its vowel.
  - Paired change vs the same-seed no-edit twin, with the same cluster bootstrap.
  - Prediction for emphasis: lowering, i.e. upper 95 % < 0 for F2 / centroid at the target and its vowel, with the
    neighbour's values stable.
  - These are ESTIMATES (no calibrated cell for generated Kabyle), so the measure is descriptive. It is reported next to
    the probe result and never replaces a listening or native check.
- If P-DOSE shows a selective dose response (R1 + R2, with R3 not SPILLOVER), the replication plan
  `PLAN_PDOSE_REPLICATION.md` may be queued. Otherwise it stays unqueued.
