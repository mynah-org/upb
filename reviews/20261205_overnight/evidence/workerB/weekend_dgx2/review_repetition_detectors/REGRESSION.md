# Paired regression: B11 (stock / six-frame floor F) vs base, alpha pack + full source runs (CPU, 2026-12-04)

Inputs: replay outputs of `ER-F-ta-eval-20261204T123737Z` (base, lora4000f = B11+F) and `PX-ta-eval-20261204T105611Z`
(lora4000 = stock B11), 230 replay files x seeds 11, 12 = 460 matched pairs per candidate; the 60-item alpha pack.
No generation, no GPU. Scripts: `scripts/regress_runs.py` (measures), `scripts/regress_report.py` (tables);
raw rows `regress_runs.jsonl`, pairs `regress_pairs.jsonl`, summary `regress_summary.json`.

## Flag definitions and confidence (read before the numbers)

| flag | definition (candidate vs base, same file + seed) | instrument | confidence |
|---|---|---|---|
| per_rise_ge_0.20 | PER(candidate) - PER(base) >= .20 | wav2vec2-XLSR-53 espeak phone recogniser, the run's own `per.json` | PER is a valid absolute measure only where real-speech PER <= .40 (`valid_languages`: not am ha hi ko pl ru ta tr yo). A paired delta in an invalid language is still a within-item comparison, but noisier; read pl / yo / ta deltas as indicative |
| new_repetition | candidate shows a repetition cue and base does not: phone vowel run excess >= 4, phone 4-gram re-occurrence excess >= 3, acoustic loop score >= .75, or stationarity share >= .30 | `examples/experimental/repetition_check.py` (candidate, **UNCALIBRATED**; see `AGGREGATE.md` calibration) | the 4-gram and loop cues also fire on base clips (raw rates base 21/460 vs B11 32-33/460): treat single-cue hits as listening candidates, not defects |
| item1_type | candidate vowel run excess >= 4 OR (stationarity >= .30 AND loop >= .75), base without, AND speech duration ratio > 1.30 | same | strict and specific: on the pack it fires only on item 1; 0 of 120 real / codec references |
| new_empty | candidate <= 3 frames, no speech found, or no recognised phone; base not | frames + `stit.speech_bounds` (986d853, vendored) | deterministic |
| new_cut_ending | last requested phone deleted in the candidate's alignment, kept in base | `stit.recognition.compare` on the run's tokens | recogniser-dependent; base itself misses the last phone in 45/460 |
| dur_ratio_long / short | effective speech (speech_bounds start..end) ratio candidate / base > 1.30 or < .70 | energy estimate | relative to base, not to the text: on Tamil base is the over-long one (base_F mean 7.4 s vs 3.4 s for B11 on ta_ordinary), so "short" there is mostly a repair, not a regression |
| catastrophic | any of new_repetition, new_empty, new_cut_ending, duration ratio outside [.70, 1.30], per_rise_ge_0.20 | union | an upper bound for listening triage, not a defect rate |
| d spk_cos | WavLM-base-plus-SV cosine to the voice prompt (prompt re-derived with the generators' `assign_prompts`) | `labs/phoneme_tts/spk_sim.py` Encoder | validated only for MLS de es fr it (AUC .988-.999); elsewhere descriptive |

Confidence intervals: mean dPER uses a 2,000-resample item bootstrap; per-flag Wilson intervals are in
`regress_summary.json`. Per language n = 6-20 pairs (two seeds of the same file are not independent), so a per-language
count of 1-2 is not distinguishable from noise; only Polish stands out.

## Findings

1. **Pooled gates hide a concentrated replay regression.** Mean dPER is slightly negative (B11 better on average:
   -.016 stock, -.019 F) because 32-34 pairs improve by >= .20 (mostly Tamil replay, where B11 removes base's
   over-length). Yet 11 pairs per candidate (2.4 %) rise by >= .20, and 7 of them (1.5 %) combine the PER rise with a
   duration ratio > 1.30: **Polish 5 (3 files), French 2 (2 files), identical under stock and F**. The recognised phone
   sequences (NOT VERIFIED by listening) show continuation past the end of the text and re-reading of the last phrase (phone 4-gram re-occurrence 5-17 on
   fr__11954_7727_000042, pl__7014_6254_000414, pl__3492_2857_000038).
2. **Item-1-type damage (held / repeated final vowel) is rare: 1/460 pairs (0.2 %, Wilson [.0004, .012]) for both
   stock and F, Polish only** (pl__3492_2857_000019 seed 11; seed 12 of the same file does not loop). The broader
   continuation / re-reading class is 7/460 (1.5 %).
3. **Polish is the language at risk**: 8/20 pairs catastrophic by the union, 5 PER rises >= .20, 8 duration ratios >
   1.30, mean dPER +.123 (the only language above +.06). French is second (mean +.052, 2 rises, 4 new repetition cues).
4. **The floor F does not change replay** (identical counts except one nl pair), and it removes the 3 empties of stock
   B11. In the pack, stock B11 has 14 new empties (the ta_short14 stratum, by construction), F has 0.
5. Speaker similarity does not move on replay (mean delta +.001).
## Full source runs: 460 replay pairs per candidate (candidate - base, matched file + seed)

Raw (non-paired) cue rates per system: base: repetition cue 21/460, empty 1, last phone missing 45, cap 13; lora4000: repetition cue 32/460, empty 3, last phone missing 40, cap 1; lora4000f: repetition cue 33/460, empty 0, last phone missing 37, cap 1

| candidate | n pairs | mean dPER [95% CI] | dPER<=-.20 | new_repetition | new_empty | new_cut_ending | dur_ratio_long | dur_ratio_short | per_rise_ge_0.20 | item1_type | catastrophic | mean d spk_cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lora4000 | 460 | -0.016 [-0.029, -0.004] | 32 | 23 (5.0%) | 3 (0.7%) | 19 (4.1%) | 22 (4.8%) | 26 (5.7%) | 11 (2.4%) | 1 (0.2%) | 84 (18.3%) | +0.0013 |
| lora4000f | 460 | -0.019 [-0.035, -0.006] | 34 | 24 (5.2%) | 0 (0.0%) | 16 (3.5%) | 23 (5.0%) | 29 (6.3%) | 11 (2.4%) | 1 (0.2%) | 85 (18.5%) | +0.0015 |

### Per language (stock B11 = lora4000 | B11+F = lora4000f); counts of pairs

| lang | n | PER valid lang | mean dPER stock / F | PER rise>=.20 | new repetition | dur ratio >1.30 | dur ratio <.70 | cut ending | empty | item-1-type | catastrophic (any) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| am | 20 | False | -0.020 / -0.020 | 0 / 0 | 1 / 1 | 2 / 2 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 0 | 5 / 5 |
| cs | 14 | True | +0.039 / +0.036 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| de | 20 | True | +0.031 / +0.031 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 |
| en | 20 | True | +0.016 / +0.016 | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 |
| es | 20 | True | +0.009 / +0.005 | 0 / 0 | 1 / 1 | 2 / 2 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 4 / 4 |
| et | 18 | True | -0.001 / -0.003 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |
| fr | 20 | True | +0.052 / +0.053 | 2 / 2 | 4 / 4 | 3 / 3 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 5 |
| ha | 20 | False | -0.027 / -0.028 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| hi | 20 | False | +0.006 / +0.006 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 0 | 4 / 4 |
| it | 20 | True | +0.005 / +0.008 | 0 / 0 | 1 / 1 | 1 / 1 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 3 / 3 |
| ko | 16 | False | -0.005 / -0.005 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |
| lg | 10 | True | +0.010 / +0.010 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| nl | 18 | True | +0.000 / +0.009 | 0 / 0 | 1 / 2 | 0 / 1 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 0 | 3 / 4 |
| pl | 20 | False | +0.123 / +0.123 | 5 / 5 | 4 / 4 | 8 / 8 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 8 / 8 |
| pt | 20 | True | +0.024 / +0.021 | 0 / 0 | 2 / 2 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 3 |
| ru | 14 | False | -0.023 / -0.023 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 1 / 1 |
| rw | 6 | True | +0.024 / +0.024 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| sn | 20 | True | +0.031 / +0.031 | 0 / 0 | 2 / 2 | 0 / 0 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 | 3 / 3 |
| sw | 16 | True | -0.038 / -0.038 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| ta | 56 | False | -0.213 / -0.243 | 0 / 0 | 1 / 1 | 0 / 0 | 20 / 23 | 5 / 2 | 3 / 0 | 0 / 0 | 25 / 25 |
| tr | 14 | False | -0.013 / -0.013 | 0 / 0 | 1 / 1 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 |
| xh | 20 | True | -0.014 / -0.014 | 2 / 2 | 0 / 0 | 0 / 0 | 2 / 2 | 3 / 3 | 0 / 0 | 0 / 0 | 7 / 7 |
| yo | 20 | False | +0.039 / +0.039 | 2 / 2 | 3 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| zu | 18 | True | -0.022 / -0.024 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 1 / 1 |

### Item-1-type cases (candidate vowel run / held-vowel loop absent in base, duration ratio > 1.30)

- lora4000 pl pl__3492_2857_000019 s11: dPER +0.33, dur ratio 1.44, vowel run 'ɑɑɔɔɔɔɔɔ', loop 0.8451, stationary 0.38
- lora4000f pl pl__3492_2857_000019 s11: dPER +0.33, dur ratio 1.455, vowel run 'ɑɑɔɔɔɑɑɔ', loop 0.9171, stationary 0.4

### Pairs with PER rise >= .20 and a duration ratio > 1.30 (continuation / re-reading candidates)

- lora4000 pl pl__3492_2857_000012 s11: dPER +0.61, dur ratio 2.337, frames 28->60, gram4 0
- lora4000f pl pl__3492_2857_000012 s11: dPER +0.61, dur ratio 2.337, frames 28->60, gram4 0
- lora4000 pl pl__3492_2857_000012 s12: dPER +0.50, dur ratio 1.958, frames 34->59, gram4 0
- lora4000f pl pl__3492_2857_000012 s12: dPER +0.50, dur ratio 1.958, frames 34->59, gram4 0
- lora4000 fr fr__11954_7727_000042 s11: dPER +0.41, dur ratio 1.649, frames 70->111, gram4 17
- lora4000f fr fr__11954_7727_000042 s11: dPER +0.41, dur ratio 1.649, frames 70->111, gram4 17
- lora4000 pl pl__3492_2857_000019 s11: dPER +0.33, dur ratio 1.44, frames 67->98, gram4 2
- lora4000f pl pl__3492_2857_000019 s11: dPER +0.33, dur ratio 1.455, frames 67->99, gram4 0
- lora4000f fr fr__10065_10039_000443 s12: dPER +0.32, dur ratio 4.416, frames 56->232, gram4 5
- lora4000 fr fr__10065_10039_000443 s12: dPER +0.29, dur ratio 4.416, frames 56->232, gram4 5
- lora4000 pl pl__7014_6254_000414 s12: dPER +0.27, dur ratio 3.434, frames 79->262, gram4 8
- lora4000f pl pl__7014_6254_000414 s12: dPER +0.27, dur ratio 3.434, frames 79->262, gram4 8
- lora4000 pl pl__3492_2857_000038 s11: dPER +0.24, dur ratio 1.895, frames 43->83, gram4 7
- lora4000f pl pl__3492_2857_000038 s11: dPER +0.24, dur ratio 1.895, frames 43->83, gram4 7

## Pack items: paired candidate - base per item

| candidate vs base | n items | mean dPER | mean dCER | mean d spk_cos | new_repetition | new_empty | new_cut_ending | dur_ratio_long | dur_ratio_short | per_rise_ge_0.20 | item1_type |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b11_stock - base_F | 50 | -0.052 (n=50) | -0.305 (n=50) | +0.018 (n=36) | 2 | 14 | 15 | 1 | 7 | 5 | 1 |
| b11_F - base_F | 50 | -0.192 (n=50) | -0.391 (n=50) | +0.013 (n=50) | 3 | 0 | 7 | 2 | 15 | 1 | 1 |
| upb23_s1 - mixed23 | 10 | -0.023 (n=10) | -0.040 (n=10) | +0.013 (n=10) | 0 | 0 | 2 | 0 | 0 | 0 | 0 |

Items per flag (pack display numbers):
- b11_stock-base_F: new_repetition [1, 44]; new_empty [4, 10, 14, 17, 19, 21, 23, 25, 36, 38, 40, 46, 49, 57]; new_cut_ending [4, 14, 15, 17, 19, 21, 23, 25, 36, 38, 39, 40, 46, 49, 57]; dur_ratio_long [1]; dur_ratio_short [2, 7, 33, 37, 39, 52, 56]; per_rise_ge_0.20 [1, 10, 14, 19, 57]; item1_type [1]
- b11_F-base_F: new_repetition [1, 20, 44]; new_cut_ending [15, 17, 21, 23, 39, 40, 46]; dur_ratio_long [1, 20]; dur_ratio_short [2, 4, 7, 14, 17, 25, 33, 37, 38, 39, 40, 46, 49, 52, 56]; per_rise_ge_0.20 [1]; item1_type [1]
- upb23_s1-mixed23: new_cut_ending [30, 59]
