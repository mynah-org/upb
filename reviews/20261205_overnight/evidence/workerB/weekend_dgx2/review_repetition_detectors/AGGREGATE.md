# Automated triage of the alpha listening pack (CPU only, 2026-12-04)

170 generated clips + 60 real references + 60 Mimi codec reconstructions + 60 synthetic loop positives = 350 clips,
plus the 60 voice prompts. No generation, no GPU, no queue change; nothing here was checked by listening (every
"defect" below is NOT VERIFIED until a human listens). Per-clip values: `per_clip.jsonl`; one line per clip:
`per_item.tsv`; detector calibration: `calib.json`; item 1: `ITEM1.md`; paired regression: `REGRESSION.md`.

## Evaluators run (all existing, except the marked candidate)

| # | evaluator | tool (unchanged unless noted) | scope / calibration status |
|---|---|---|---|
| 1 | orthographic ASR, WER / CER vs the item text (text for all 60 items: Tamil manifest 33, training `transcript_orig` 27) and vs the ASR of the real recording | STIT `examples/runners/omni_asr_runner.py`, **OmniASR CTC v2 3B bf16 on CPU** (primary, ~2.5 h for 410 files) and **1B** (the model the ASR calibration cells were made with) | cells (1B only) exist for am ha lg rw sn sw ta xh yo zu; `tail_repeat` rejected in every language; no European cell. 3B and 1B CER differ by >= .3 on 44 clips, mostly Tamil (including real Tamil recordings): **Tamil ASR CER is not usable** (real Tamil CER .55) |
| 2 | phone recognition + PER (ins / del / sub), last requested phone present, content_missing, extra_material, prompt leak | STIT `phone_recognizer_runner.py` (wav2vec2-XLSR-53 espeak) + `stit.recognition.compare / observe` | content_missing validated only cs de en es fr it; PER valid only where real PER <= .40 (not am ha hi ko pl ru ta tr yo) |
| 3 | repetition / loop: phone vowel-run excess, phone n-gram runs, phone 4-gram re-occurrence, ASR word runs, `stit.content.tail_repeat`, acoustic periodic-loop score (100-350 ms lags, log-mel self-similarity), acoustic stationarity share (1.5 s windows), duration vs text (phones x language seconds/phone from 616 real eval recordings) | **candidate** `~/stit-integration/examples/experimental/repetition_check.py` (new, outside `src/stit` so the deployed fingerprint is unchanged) | **UNCALIBRATED** (see the calibration table) |
| 4 | truncation / EOS: speech start / end / trail (energy and content-aware hybrid), empty, internal pause, frames, cap | `stit.genaudio` flags, `stit.speech_bounds` (986d853, vendored as `scripts/speech_bounds_986d853.py`; not deployed on any worker), Silero VAD runner | energy estimates; VAD a cross-check |
| 5 | speaker similarity to the prompt (cosine, margin over other prompts of the language) | `labs/phoneme_tts/spk_sim.py` Encoder (WavLM-base-plus-SV) | validated for MLS de es fr it only; margin undefined where the pack has one prompt per language |
| 6 | Tamil retroflex probes on the 33 Tamil items | `regression/ssl_probe_score.py` + `ta_acq/ssl_probe_v2` (unchanged, `FILTER_FILES`, `PROBE_TOKENS_OUT`) | ɖ\|d and ɻ\|r validated (pooled); ʈ\|t, ɭ\|l per context only, ɳ\|n rejected; per-clip accuracy uses ɖ\|d and ɻ\|r only |
| 7 | real reference and Mimi codec reconstruction of every item, scored with everything above | `scripts/codec.py` (Pocket `tts.mimi` encode -> decode, CPU, same call as `calibrate_ctc_quantity_margin.py`) | the codec reconstruction of the quiet Amharic and one Xhosa reference is badly degraded (CER 1.07 / .58, speaker cosine .54 / .68): the codec control is invalid for very quiet references |

## Main findings

1. **Item 1 (pl) is a real, localised loop, and only the candidate checks see it**: 3.3-6.3 s held / repeated "o"
   vowels and a 6.9-7.8 s breathy "ha" tail in both B11 clips; ASR CER is .026 for all three clips (the loop is
   invisible to orthographic ASR), PER is invalid in Polish, the STIT content flags fire on the real recording too.
   The item's text ends in a lone "o" cut from "o gołębiem" (the real recording continues). Details: `ITEM1.md`.
2. **The same pattern elsewhere is rare**: item-1-type damage is 1/460 replay pairs for stock B11 and for B11+F
   (Polish). The broader B11-only continuation / re-reading failure is 7/460 (pl 5, fr 2). `REGRESSION.md`.
3. **Tamil: B11 is better than base on every instrument that works in Tamil**: validated probes (ɖ p = .94 vs .67;
   d false retroflex .014 vs .107; real speech .97 / .013), duration closer to the text (ratio .83 vs 1.20) and no long
   trails (.17 s vs 2.24 s); base_F has two runaway outputs (item 18: 30 s cap, 27.7 s trailing; item 19: 26 s, 24 s
   trailing). Stock B11 is empty on all 14 ta_short14 items (by construction); B11+F produces speech on all 14 (PER .50
   vs base_F 1.0; last requested phone present 9/14; probe accuracy 1.0 on the 5 that carry probed tokens).
4. **Replay preservation (non-Tamil)**: B11 and base are close on the 17 non-Tamil 3-clip items; the owner-language
   items with a measurable B11 loss are item 42 (es, stock B11 CER .13 vs .03) and item 44 (pt, stationarity .30 on
   both B11 clips). Item 5 (it) is clean for all systems.
5. **Mixed23 vs UPB-23 (10 items)**: UPB-23 CER .039 vs .079 and trail .14 vs .49 s; voice cosine .923 vs .909.
   Small n; the worst Mixed23 clips are items 59 (cs, "nemásáko vinu"), 53 (lg) and 29 (zu).
6. **Evaluator floors**: real-speech PER is .42 on average and > .5 in pl ko hi am; codec reconstruction adds +.10 PER
   on average but is near-transparent for cs it ru tr (CER 0); ASR CER on real speech is <= .09 outside Tamil and pl
   (pl .21 because the real recording speaks the untranscribed words).

## Disagreements between evaluators (the informative ones)

- **Loop vs ASR**: item 1 A / C (loop, stationarity, vowel run all fire; ASR CER .026). ASR cannot see sub-lexical
  repetitions in any language; `tail_repeat` needs >= 2 repeated words.
- **Acoustic loop on base, not on B11**: item 54 (pt, base_F loop .82, ASR / PER fine), item 24 (am, base_F loop .77 +
  ASR garbage), items 33 / 56 (ta, base_F loop .755). These are listening candidates for base, not B11 defects.
- **Phone vs ASR in Tamil**: item 3 (B11 PER .50, probe 1.0, CER 1.07), item 16 (CER .79 3B vs .04 1B), item 31
  (base PER .51 < B11 .54 but CER 1.0 vs .02). Tamil ASR disagreement between 3B and 1B makes CER unusable there.
- **3B vs 1B ASR outside Tamil**: item 24 (am, B11 CER .43 3B vs 1.0 1B), item 41 (xh, .14 vs .58).
- **Speaker**: item 24 (am) has cosine ~.5 for every generated clip and the codec, .89 for the real recording: the
  prompt is a poor match for this target (or the quiet reference breaks the codec), so voice similarity there is
  uninformative.
## Per system and stratum (generated clips; means, n)

| stratum | system | n | per | cer | cer_vs_realasr | duration_ratio | sb_trail_s | spk_cos | spk_margin | loop_score | stationary_share | last phone present | tail_ins>=5 | vowel_run_excess>=4 | gram4>=3 | probe acc (ta, valid pairs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rel_m23_upb | mixed23 | 10 | 0.45 | 0.079 | 0.086 | 0.834 | 0.488 | 0.909 | 0.216 | 0.41 | 0.081 | 9/10 | 0/10 | 0/10 | 0/10 | - (n=0) |
| rel_m23_upb | upb23_s1 | 10 | 0.426 | 0.039 | 0.046 | 0.813 | 0.138 | 0.923 | 0.278 | 0.391 | 0.063 | 7/10 | 0/10 | 0/10 | 0/10 | - (n=0) |
| replay_other | b11_F | 10 | 0.504 | 0.076 | 0.084 | 0.778 | 0.63 | 0.874 | 0.244 | 0.396 | 0.077 | 9/10 | 0/10 | 1/10 | 0/10 | - (n=0) |
| replay_other | b11_stock | 10 | 0.504 | 0.076 | 0.084 | 0.778 | 0.63 | 0.874 | 0.244 | 0.396 | 0.077 | 9/10 | 0/10 | 1/10 | 0/10 | - (n=0) |
| replay_other | base_F | 10 | 0.525 | 0.143 | 0.143 | 0.822 | 0.974 | 0.865 | 0.257 | 0.448 | 0.099 | 10/10 | 0/10 | 0/10 | 0/10 | - (n=0) |
| ta_div7 | b11_F | 7 | 0.412 | 0.051 | 0.092 | 1.307 | 0.126 | 0.952 | - | 0.633 | 0.224 | 7/7 | 1/7 | 1/7 | 1/7 | - (n=0) |
| ta_div7 | b11_stock | 7 | 0.404 | 0.043 | 0.084 | 1.261 | 0.111 | 0.953 | - | 0.608 | 0.221 | 7/7 | 0/7 | 1/7 | 0/7 | - (n=0) |
| ta_div7 | base_F | 7 | 0.302 | 0.024 | 0.074 | 1.144 | 0.077 | 0.949 | - | 0.559 | 0.155 | 7/7 | 0/7 | 0/7 | 0/7 | - (n=0) |
| ta_ordinary | b11_F | 19 | 0.532 | 0.245 | 0.278 | 0.83 | 0.168 | 0.943 | 0.189 | 0.395 | 0.083 | 18/19 | 0/19 | 0/19 | 0/19 | 0.962 (n=18) |
| ta_ordinary | b11_stock | 19 | 0.532 | 0.246 | 0.279 | 0.83 | 0.168 | 0.943 | 0.189 | 0.395 | 0.084 | 18/19 | 0/19 | 0/19 | 0/19 | 0.962 (n=18) |
| ta_ordinary | base_F | 19 | 0.698 | 0.942 | 0.905 | 1.197 | 2.238 | 0.915 | 0.175 | 0.498 | 0.095 | 18/19 | 0/19 | 0/19 | 1/19 | 0.771 (n=18) |
| ta_short14 | b11_F | 14 | 0.496 | 0.691 | 0.558 | 1.002 | 0.153 | 0.878 | 0.168 | 0.148 | 0.02 | 9/14 | 0/14 | 0/14 | 0/14 | 1.0 (n=5) |
| ta_short14 | b11_stock | 14 | 1.0 | 1.0 | 1.0 | - | 0.126 | - | - | - | - | 0/14 | 0/14 | 0/14 | 0/14 | - (n=0) |
| ta_short14 | base_F | 14 | 0.999 | 1.105 | 1.348 | 1.639 | 2.1 | 0.878 | 0.165 | 0.178 | 0.029 | 13/14 | 0/14 | 0/14 | 0/14 | 1.0 (n=5) |

## References: real recording and its Mimi codec reconstruction (noise floor / controls)

| kind | n | per | cer | duration_ratio | spk_cos | spk_margin | loop_score | stationary_share |
|---|---|---|---|---|---|---|---|---|
| real | 60 | 0.418 | 0.317 | 1.076 | 0.953 | 0.217 | 0.405 | 0.084 |
| codec | 60 | 0.524 | 0.283 | 1.05 | 0.922 | 0.199 | 0.43 | 0.095 |
| synth_loop | 60 | 0.656 | 0.465 | 1.361 | 0.939 | 0.207 | 0.872 | 0.093 |

## Per-language floor (real vs codec PER / CER, mean over the pack's items)

| lang | n items | real PER | codec PER | real CER | codec CER | recogniser content cell | PER valid (real PER <= .4) |
|---|---|---|---|---|---|---|---|
| am | 1 | 0.707 | 0.787 | 0.048 | 1.071 | rejected | False |
| cs | 2 | 0.082 | 0.137 | 0.0 | 0.013 | validated | True |
| es | 1 | 0.242 | 0.303 | 0.045 | 0.075 | validated | True |
| et | 1 | 0.5 | 0.688 | 0.0 | 0.03 | rejected | True |
| hi | 1 | 0.6 | 0.533 | 0.0 | 0.032 | rejected | False |
| it | 1 | 0.129 | 0.129 | 0.0 | 0.0 | validated | True |
| ko | 2 | 0.688 | 0.743 | 0.0 | 0.17 | rejected | False |
| lg | 2 | 0.299 | 0.386 | 0.053 | 0.0 | rejected | True |
| nl | 2 | 0.277 | 0.431 | 0.038 | 0.076 | rejected | True |
| pl | 1 | 0.781 | 0.812 | 0.21 | 0.263 | rejected | False |
| pt | 2 | 0.518 | 0.602 | 0.088 | 0.079 | not_tested | True |
| ru | 2 | 0.47 | 0.495 | 0.0 | 0.0 | rejected | False |
| rw | 2 | 0.315 | 0.355 | 0.0 | 0.0 | rejected | True |
| sw | 2 | 0.264 | 0.361 | 0.021 | 0.069 | rejected | True |
| ta | 33 | 0.448 | 0.555 | 0.552 | 0.417 | no cell | False |
| tr | 1 | 0.056 | 0.222 | 0.0 | 0.0 | rejected | False |
| xh | 2 | 0.395 | 0.646 | 0.0 | 0.309 | rejected | True |
| zu | 2 | 0.321 | 0.688 | 0.041 | 0.159 | rejected | True |

## Repetition detector calibration (UNCALIBRATED candidate; hits / n)

| cue | synthetic loops | item 1 A/C | real (FA) | codec (FA) | b11_stock | b11_F | base_F | mixed23 | upb23_s1 |
|---|---|---|---|---|---|---|---|---|---|
| loop_score>=0.75 | 51/60 | 2/2 | 0/60 | 0/60 | 1/50 | 1/50 | 4/50 | 0/10 | 0/10 |
| stationary_share>=0.30 | 0/60 | 2/2 | 0/60 | 0/60 | 2/50 | 2/50 | 0/50 | 0/10 | 0/10 |
| vowel_run_excess>=4 | 0/60 | 2/2 | 0/60 | 1/60 | 2/50 | 2/50 | 0/50 | 0/10 | 0/10 |
| ngram_run_excess>=2 | 4/60 | 1/2 | 0/60 | 0/60 | 1/50 | 0/50 | 0/50 | 0/10 | 0/10 |
| gram4_excess>=3 | 20/60 | 0/2 | 0/60 | 0/60 | 0/50 | 1/50 | 1/50 | 0/10 | 0/10 |
| word_run_excess>=1 | 9/60 | 0/2 | 0/60 | 0/60 | 0/50 | 0/50 | 0/50 | 0/10 | 0/10 |
| asr_tail_repeat | 0/60 | 0/2 | 0/60 | 0/60 | 0/50 | 0/50 | 0/50 | 0/10 | 0/10 |
| duration_ratio>=1.6 | 18/60 | 2/2 | 3/60 | 1/60 | 1/50 | 1/50 | 9/50 | 0/10 | 0/10 |

loop_score quantiles p50/p90/p99/max: {"real": [0.438, 0.583, 0.725, 0.725], "codec": [0.46, 0.63, 0.726, 0.726], "synth_loop": [0.972, 0.996, 0.999, 0.999], "gen": [0.404, 0.582, 0.83, 0.917]}
stationary_share quantiles p50/p90/p99/max: {"real": [0.077, 0.173, 0.213, 0.213], "codec": [0.09, 0.187, 0.222, 0.253], "synth_loop": [0.083, 0.18, 0.227, 0.227], "gen": [0.073, 0.183, 0.34, 0.4]}

## Automatic flag-count ranking (dominated by the 14 known stock-B11 empties; see the hand ranking below)

| rank | item n | lang | label | system | flags on | content vs repetition disagree |
|---|---|---|---|---|---|---|
| 1 | 4 | ta | A | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 2 | 10 | ta | A | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 3 | 14 | ta | A | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 4 | 17 | ta | B | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 5 | 19 | ta | A | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 6 | 21 | ta | C | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 7 | 23 | ta | B | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 8 | 25 | ta | C | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 9 | 36 | ta | A | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 10 | 38 | ta | B | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 11 | 40 | ta | B | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 12 | 46 | ta | B | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 13 | 49 | ta | B | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 14 | 57 | ta | A | b11_stock | PER>floor+.3, CER>.5, last_phone_missing, empty | yes |
| 15 | 1 | pl | A | b11_stock | PER>floor+.3, loop, stationary, vowel_run, long |  |
| 16 | 1 | pl | C | b11_F | PER>floor+.3, loop, stationary, vowel_run, long |  |
| 17 | 2 | ta | B | base_F | PER>floor+.3, CER>.5, last_phone_missing | yes |
| 18 | 17 | ta | C | b11_F | PER>floor+.3, CER>.5, last_phone_missing | yes |
| 19 | 18 | ta | B | base_F | PER>floor+.3, CER>.5, trail>0.5 | yes |
| 20 | 21 | ta | A | base_F | PER>floor+.3, CER>.5, trail>0.5 | yes |
| 21 | 36 | ta | B | base_F | PER>floor+.3, CER>.5, trail>0.5 | yes |
| 22 | 44 | pt | B | b11_F | stationary | yes |
| 23 | 44 | pt | C | b11_stock | stationary | yes |
| 24 | 54 | pt | A | base_F | loop | yes |
| 25 | 3 | ta | C | base_F | CER>.5, trail>0.5 | yes |
| 26 | 7 | ta | C | base_F | PER>floor+.3, CER>.5 | yes |
| 27 | 8 | ta | C | base_F | CER>.5, trail>0.5 | yes |
| 28 | 10 | ta | C | base_F | CER>.5, last_phone_missing | yes |
| 29 | 14 | ta | C | base_F | PER>floor+.3, CER>.5 | yes |
| 30 | 16 | ta | A | base_F | CER>.5, trail>0.5 | yes |

## Ranked items for human listening (most information per minute)

Ranking rule: owner-understood languages first (it en es fr de pt), then evaluator disagreements, then confirmed
automatic defects that need a perceptual verdict. The automatic table above ranks by flag count and is dominated by
the 14 known stock-B11 empties; this hand ranking replaces it.

| rank | item | lang | what to listen for | why it is informative |
|---|---|---|---|---|
| 1 | 42 | es | B (stock B11) vs C (base): "el perdón de Enrique" | owner language; stock B11 CER .13 / PER .36 vs base .03 / .18, F in between: the only owner-language content loss |
| 2 | 44 | pt | B, C (B11) vs A (base): held / stretched sounds 1.3-2.8 s | owner language; stationarity .30 on both B11 clips (cue at its threshold), ASR fine: repetition cue vs ASR disagree |
| 3 | 54 | pt | A (base) 4.3-4.8 s | same text as 44, other seed: the acoustic loop fires on BASE (.82), not on B11 |
| 4 | 1 | pl | A / C 3.3-7.8 s vs B | the confirmed loop; the calibration anchor for every repetition cue |
| 5 | 5 | it | all three | owner language negative control: every evaluator says clean |
| 6 | 20 | nl | B (B11+F) 8.1-8.7 s | phone 4-gram re-occurrence (re-reading?) + "oor" -> "hoor"; duration ratio 1.41 vs base 1.05 |
| 7 | 18 / 19 | ta | base_F clip | 30 s cap / 26 s with ~25 s trailing: is the tail silence, noise or babble? |
| 8 | 3, 16, 31 | ta | B11 vs base | phone recogniser, probes and the two ASR models disagree; ask only about defects and naturalness |
| 9 | 24 | am | all | base_F ASR garbage + loop .77; voice cosine ~.5 for every clip: is the voice wrong? |
| 10 | 59, 53 | cs, lg | mixed23 vs upb23_s1 | the largest Mixed23 vs UPB-23 CER gaps (cs is a validated recogniser language) |

## Proposed compact listening pack (spec only, not built)

10 comparisons, ~12 minutes. Same blind A/B(/C) format and rating fields as the alpha pack; for languages the owner
does not speak, the form shows only: perceptible defect (none / repetition or loop / extra speech after the end / cut
ending / noise or babble / long silence), voice similarity to the prompt (1-5), naturalness (1-5).

| # | comparison | source | question focus |
|---|---|---|---|
| 1 | item 1 pl: stock B11 vs base (seed 11) | pack | anchor: loop audible? where does it start? |
| 2 | fr__11954_7727_000042 s11: B11 vs base | ER / PX replay (not in the pack) | re-reading of the last phrase (4-gram excess 17); owner language |
| 3 | fr__10065_10039_000443 s12: B11 vs base | replay | 56 -> 232 frames: continuation or re-reading; owner language |
| 4 | pl__7014_6254_000414 s12: B11 vs base | replay | 79 -> 262 frames, phrase repeat (excess 8) |
| 5 | item 42 es: stock B11 vs base | pack | content: is "perdón de Enrique" damaged? |
| 6 | item 44 / 54 pt: B11 vs base | pack | held sounds; does base also loop (item 54)? |
| 7 | item 5 it: B11+F vs base | pack | negative control (expected: no difference) |
| 8 | item 20 nl: B11+F vs base | pack | 8.1-8.7 s re-reading? defects only |
| 9 | ta_short14, two items: B11+F vs base_F | pack | F's short Tamil outputs: complete word? natural? |
| 10 | Mixed23 vs UPB-23, item 59 cs | pack | content and naturalness of the released model |

Optional 11-12: one of the 32-34 replay pairs where B11 improves PER by >= .20 (positive control for "B11 better"),
and item 18 ta base_F (runaway tail).
