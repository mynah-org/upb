# Night-2 floor & late-stop — DEFS0-S23 score, ES/DE late stops, Tamil real-speech floor

Date: 2026-12-17. CPU-only subagent, 0 GPU-h, no queue edits, no generation.
Worker writes only under `~/upb-runtime/readout-input-r0r5/night2/`; local writes only
under `reviews/20261217_floor_late/`. All worker Python via
`cd ~/upb && . standalone/env.sh && $UPB_STAGE/cpu.sh`. STIT pin `8b9631f`
(`8b9631f3df872982909d914f60b2b949442844ff`, both workers, measured).
Pinned recogniser: `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, snapshot
`2c733782da5604684829819a5eb744c193fe9398` (dgx and dgx2, via `preserve_score.sh`'s
exactly-one-snapshot check and the explicit `--ctc-model-dir` for Tamil).

Instrument rule: every trail/gap/effective number in §2 is a pinned STIT
**`speech_bounds` energy estimate** (`stit.speech_bounds` at `8b9631f`, config
sha `4ae605d5…a17c5` in every quantify output) — never VAD ground truth; internal
gap runs are `quantify_gen.py` glue over `speech_bounds` frame levels. PER values
are from `score_recognition.py` (CTC greedy decode, `phone_string` base phones,
stress/punctuation dropped, length kept; corpus PER = total edits / total ref
phones).

---

## 1. Task 1 — DEFS0-S23 score (manual `preserve_score.sh`, no regeneration)

Generation `~/upb-runtime/exp/nc1/DEFS0-S23E500-EMA/gen_de500` on dgx was
COMPLETE (100 records) with the queue SCORE entry blocked (pattern of
`reviews/20261216_night/RECEIPT.md`). To keep worker writes inside the authorised
`night2/` tree, the generation dir was symlinked to
`~/upb-runtime/readout-input-r0r5/night2/DEFS0-S23E500-EMA/gen_de500` and scored
with the `NAME@GEN_DIR` form, so `preserve_score.sh` wrote its output to
`night2/DEFS0-S23E500-EMA/DEFS0-S23E500-EMA_preserve/` (not into `exp/nc1/`).
`prepare_recognition_input.py` resolves the wavs through the symlink
(`(src.parent / wav_file).resolve()`); no wav, manifest or results file was changed.

| Arm | Panel | PER (de) | Caps (`hit_max_frames`) | Real-speech floor (de, same panel) | Floor valid (≤0.40) |
|---|---|---:|---:|---:|---|
| DEFS0-S23E500-EMA | de eval100, `upb_true_cfg2`, gen seed 11 | **0.191** | **10/100** | **0.109** (100 utts) | yes |

Recognition JSON status `COMPLETE`, `valid_languages = {de: True}`,
`by_condition_language["upb_true_cfg2|de"].per = 0.191139…`, CI95 (utterance)
`[0.179, 0.206]`, floor per `0.109163…` CI95 `[0.100, 0.200]`.
Completion marker records `condition=upb_true_cfg2`, `max_real_per=0.40`,
input sha `b3c4f0e1…`, results sha `5e513891…` (full values in §5).

Reading (MEASURED, context DOCUMENTED from `reviews/20261216_night/RECEIPT.md`):
DEFS0-S23 (replay-only control, 500 steps) at 0.191 lies between DEFS0-S11
(0.205, caps 9) and DE-ZS2-W2 zero-shot (0.226, caps 12), and far above the
donor arm DEACQ-S23@500 (0.082). The replay-only control therefore does not
reproduce the acquisition gain; the missing DEFS0-S23 number in the night
receipt is now filled. No promotion decision is taken here.

## 2. Task 2 — Late-stop quantification on ES/DE generations

Method: `reviews/20261216_prosody_audit/quantify_gen.py` **unchanged**
(sha256 `d586e86744e046af2f504a6b1534146c3ba8ea0bc91871876f9241641af42865`;
worker copies in `night2/` verified byte-identical by sha256 on dgx and dgx2),
STIT src `~/upb-runtime/stit/8b9631f/src`, run via `cpu.sh` on the worker owning
each generation. Classes (identical to `reviews/20261216_night_prosody/REPORT.md` §1):
cap = `hit_max_frames`; late_stop = non-cap & `speech_bounds` trail > 5 s;
trail2_5 = non-cap & 2 < trail ≤ 5 s; normal = non-cap & trail ≤ 2 s.
Medians below are `quantify_gen.py`'s own (`summary.overall`), matching the
W2/B3 reference table's definitions. Summariser: `summarize_quantify.py`
(pure JSON, this directory) → `late_stop_summary.json`.

Counts were verified from each `results.json` (quantify reads its `records`;
`n` below = records, errors = `wav_missing` rows = 0 in every set):
PV sets 188 = 94 items × gen seeds {11, 29}; target/ZS sets 100 = gen seed 11 only.

| Set | Generation dir (worker) | n | cap | late-stop >5s (non-cap) | trail 2–5s | normal | trail median (all) | internal max-gap median | gaps ≥0.3 s /item |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DE-S11 PV500 | dgx `exp/nc1/DEACQ-S11PV500-EMA/gen_pv` | 188 | 8 | 14 | 36 | 130 | 1.12 s | 0.08 s | 0.181 |
| DE-S23 PV500 | dgx `exp/nc1/DEACQ-S23PV500-EMA/gen_pv` | 188 | 12 | 10 | 27 | 139 | 1.10 s | 0.08 s | 0.186 |
| DE-S11 target500 | dgx `exp/nc1/DEACQ-S11E500-EMA/gen_de500` | 100 | 3 | 1 | 4 | 92 | 0.60 s | 0.38 s | 1.280 |
| DE-S23 target500 | dgx `exp/nc1/DEACQ-S23E500-EMA/gen_de500` | 100 | 3 | 0 | 7 | 90 | 0.66 s | 0.42 s | 1.200 |
| DE-ZS2 (W2) | dgx `exp/nc1/DEZS2-W2-EMA/gen_de_w2zs2` | 100 | 12 | 2 | 15 | 71 | 1.06 s | 0.38 s | 1.100 |
| ES-S11 PV500 | dgx2 `exp/nc1/ESACQ-S11PV500-EMA/gen_pv` | 188 | 13 | 10 | 29 | 136 | 1.12 s | 0.08 s | 0.207 |
| ES-S23 PV500 | dgx2 `exp/nc1/ESACQ-S23PV500-EMA/gen_pv` | 188 | 16 | 17 | 27 | 128 | 1.06 s | 0.08 s | 0.160 |
| ES-S11 target500 | dgx2 `exp/nc1/ESACQ-S11E500-EMA/gen_es500` | 100 | 1 | 5 | 4 | 90 | 0.64 s | 0.40 s | 1.120 |
| ES-S23 target500 | dgx2 `exp/nc1/ESACQ-S23E500-EMA/gen_es500` | 100 | 1 | 4 | 4 | 91 | 0.56 s | 0.38 s | 1.130 |
| ES-ZS2 (W2) | dgx2 `exp/nc1/ESZS2-W2-EMA/gen_es_w2zs2` | 100 | 0 | 5 | 9 | 86 | 0.70 s | 0.36 s | 0.930 |
| DEFS0-S23 target500 (extra, Task-1 arm) | dgx `exp/nc1/DEFS0-S23E500-EMA/gen_de500` | 100 | 10 | 2 | 17 | 71 | 1.14 s | 0.32 s | 0.930 |

Reference rows (DOCUMENTED, `reviews/20261216_night_prosody/REPORT.md` §1, same
instrument/definitions, PV panel n=188): W2 cap 10 / late 8 / trail2–5 43 /
normal 127, trail median 1.14 s, max-gap median 0.08 s, gaps≥0.3/item 0.160;
B3@500 cap 24 / late 5 / 24 / 135, trail median 1.12 s, max-gap 0.08 s, 0.112.

Total trail >5 s incl. caps: DE PV500 22/22, DE targets 4/3, DE-ZS2 14,
ES PV500 23/33, ES targets 6/5, ES-ZS2 5, DEFS0-S23 12.
By generation seed (PV only; targets/ZS are seed 11 only) — late/cap concentrate
at seed 11 for late stops in DE/ES-S11 (DE-S11: 9 late @11 vs 5 @29, caps 2 vs 6;
ES-S11: 9 late @11 vs 1 @29, caps 0 vs 13; ES-S23: 10 vs 7 late, 2 vs 14 caps;
DE-S23: 4 vs 6 late, 1 vs 11 caps): caps remain gen-seed-29 dominated as in the
W2/B3 reference, late stops are not.

Findings (MEASURED; all values `speech_bounds` estimates):

1. **PV retention gens behave like the W2/B3 reference class, not like a new
   defect.** DE/ES PV500 late-stop counts (10–17/188) sit between W2 (8) and
   ANCHORXL2K@500 (17) in the reference table; caps (8–16) are below B3@500 (24)
   and near W2 (10). Trail medians 1.06–1.12 s ≈ W2 1.14 / B3 1.12. Acquisition
   training has not shifted PV stopping outside the parent-baseline range,
   consistent with the night receipt's retention reading (macro Δ small).
2. **Target-language gens stop much better than their ZS2 parent in DE, and no
   worse in ES.** DE acquired @500: caps 3/100 both seeds (ZS2: 12), late 1/0
   (ZS2: 2 non-cap but 14 trail>5 incl. caps), trail2–5 4/7 (ZS2: 15), trail
   median 0.60/0.66 s (ZS2: 1.06 s). The DEFS0-S23 replay-only control on the
   same panel is indistinguishable from ZS2 (caps 10, late 2, trail2–5 17,
   median 1.14 s) — the stopping improvement tracks donor speech, not 500
   replay steps. ES acquired @500 caps 1/100 both seeds (ZS2: 0, already floor),
   late 5/4 (ZS2: 5), so ES was never a stopping problem at zero-shot.
3. **Internal pausing splits by panel, not by recipe.** Every PV500 set has
   max-gap median 0.08 s and 0.16–0.21 gaps ≥0.3 s/item (≈ W2 0.08/0.160 and
   B3 0.08/0.112); every target/ZS set — acquired, zero-shot and DEFS0 alike —
   has max-gap median 0.32–0.42 s and 0.93–1.28 gaps ≥0.3 s/item. The ES/DE
   eval100 references are long MLS utterances (~10.5 s effective median) vs the
   PV panel's short items, so part of this contrast is panel/reference-driven;
   within the target panel, acquisition does not reduce internal gaps vs ZS2
   (DE 0.38–0.42 vs 0.38 s; ES 0.38–0.40 vs 0.36 s). No pause-quality claim is
   made: `speech_bounds` energy gaps are not word-boundary pauses (§i of the
   night-prosody report).
4. Paired effective-speech ratio gen/ref medians: PV 0.84–0.85 (n=186/188,
   2 reference refusals), DE targets 0.81/0.83, ES targets 0.80/0.81,
   DE-ZS2 0.86, ES-ZS2 0.83 (target n=100 DE / 95 ES) — generations run at
   ≈0.8–0.85× reference effective speech in all sets, as in the W2/B3 reference
   (0.83–0.87).

## 3. Task 3 — Tamil real-speech floor: NOT calibrated (floor fails, coverage passes)

**Question:** is the pinned recogniser (`wav2vec2-xlsr-53-espeak-cv-ft`
`2c733782…9398`, the same snapshot `preserve_score.sh` enforces) calibrated on
real Tamil speech, i.e. does it clear the scorer's own gate
(`score_recognition.py --max-real-per 0.40`, `valid = floor_per ≤ 0.40`) with
coverage ≥ 0.95?

**Panels found (dgx2, `$UPB_STAGE/run/`, per night_acq §1.3 — re-measured here,
`ta_inventory.py` → `ta_inventory.json`):**

| Manifest (dgx2) | Rows | Language(s) | Speakers | Hours (Σ `duration`) | Audio present |
|---|---:|---|---:|---:|---:|
| `run/ta2/ta_eval.jsonl` sha `9035dc36…ac` | 257 | ta 257 | 11 | 0.386 | 257/257 |
| `run/ta3/eval.jsonl` sha `88a64781…13` | 459 | ta 257 + 202 replay-split non-ta | 179 | 0.706 | 459/459 |
| `run/ta3/train.jsonl` sha `1c78b6e3…68` (re-verified) | 4,854 (ta subset 3,447) | 24 langs (ta subset above) | 1,274 (ta subset 39) | 8.394 (ta subset 5.772) | 4,854/4,854 (ta 3,447/3,447) |

The ta3 eval panel is exactly the ta2 panel (same 257 filenames/audio, measured
0 audio diffs) plus the 202 non-Tamil replay rows; its `ipa` differs from ta2 on
49 rows (ʈ→t normalisation; ta3 `ipa_g2p` == ta2 `ipa` on 256/257). The primary
floor is therefore scored on the clean ta2 panel (257 ta rows, 11 speakers);
the ta3-`ipa` variant is computed exactly below as a sensitivity. ta3 train
inventory re-verified: sha `1c78b6e350785e9df404994f5d2dd4fb3c94b1d1f7d60a7b4b9343876d50b468`
(matches night_acq §1.3 prefix `1c78b6e35078…`), 4,854 rows / 8.394 h / 1,274
speaker-field ids overall; ta subset 3,447 rows / 5.772 h / 39 speakers, all audio present.

**Scorer path (from the scripts' own code).** `preserve_score.sh` prepares each
generation with `prepare_recognition_input.py` (references =
`filename/language/speaker/ipa/audio` from the generation's `eval_manifest.jsonl`;
records = generation rows with resolved `file`) and scores with
`score_recognition.py --device cpu --max-real-per 0.40 --reference-condition
upb_true_cfg2`, which computes `real_speech_floor` by transcribing every
reference audio and comparing `phone_string(ipa)` to the greedy CTC hyp
(corpus PER = edits / ref phones). Raw ta manifest rows alone are not a scorer
input: the scorer requires `run["references"]` (language/ipa/audio) and
`run["records"]` (condition/filename/language/seed/ipa/file). Minimal glue
(`build_ta_recognition_input.py`, this directory) therefore adds exactly
`condition="real_tamil_ta2"`, `seed=0`, `file=<audio absolute path>`,
`hit_max_frames=False` to copies of the manifest rows and emits the preparer's
reference shape; **no ipa/audio/language/speaker/filename value is changed**
(text/duration are dropped, unread by the scorer). The scorer then transcribes
each real file twice (floor pass + record pass); the two PERs came out identical
(`0.479136…` both), confirming determinism. Scorer exit code 3 =
`INVALID_EVALUATOR` by its own code (expected here, not a crash).

**Result (MEASURED, dgx2 CPU):**

| Panel | n utts | speakers | Floor PER (corpus) | Mean-utt PER [CI95] | Coverage (hyp non-empty) | Verdict |
|---|---:|---:|---:|---|---:|---|
| ta2 eval (257 real ta) | 257 | 11 | **0.479** | 0.466 [0.455, 0.476] | **257/257 = 1.000** | **INVALID: floor > 0.40** |

Edits 6,545 / ref phones 13,660. Per-speaker corpus PERs (n=13–25/speaker) range
0.411–0.536 — **every one of the 11 speakers is above 0.40** (lowest
`ta-taf06796` 0.411) — so this is not a single bad speaker/channel. Utterance PERs:
median 0.474, min 0.154, max 0.667; 209/257 utterances above 0.40, none empty,
none exact-match free of error at the phone level (0 with PER 0).

**Why (diagnostics on cached hyps, `ta_floor_analysis.py` → `ta_floor_analysis.json`):**

- The recogniser **never emits a retroflex phone**: ref counts ʈ 274, ɖ 352,
  ʂ 10, ɻ 54, ɭ 249, ɳ 142 (1,081 = 7.9% of ref phones) vs hyp counts 0 for all
  six, although all six exist in the CTC vocab. Tamil's retroflex contrasts are
  outside the recogniser's effective output behaviour on this audio.
- Collapsing ref retroflexes to alveolar counterparts (ʈ→t, ɖ→d, ʂ→s, ɻ→r,
  ɭ→l, ɳ→n; diagnostic only, **not** a scorer floor) still gives PER 0.428 —
  the excess over 0.40 is broader than the retroflex inventory alone.
- ta3-`ipa` sensitivity (exact, cached hyps; `transcribe()` is ref-independent):
  PER 0.476 with 54 changed ref tokens in 49 files (max possible shift 0.004).
  The ta2-vs-ta3 IPA choice cannot change the verdict.

**Coverage / unknown rate.** Coverage as non-empty hyp: 257/257 = 1.000 (passes
≥0.95); empty-hyp ("unknown utterance") rate 0. The scorer drops `<unk>`/special
tokens inside `transcribe()` before building hyps, so that rate is not
recoverable from `recognition.json` — measured separately by the diagnostic
replicate decode `ta_unk_probe.py` (identical greedy CTC code path, counting the
dropped collapsed events; not a scorer output): **0 `<unk>` events and 0 other
special events in 11,137 non-blank collapsed events over 69,341 frames, 0 files
with any `<unk>` event** (257 files, 2m58s wall on dgx2 CPU). Coverage therefore
passes under both the non-empty-hyp and the raw-unknown definitions, and the
INVALID verdict rests on the floor alone.

**Verdict: NOT VALID.** Floor 0.479 > 0.40 (scorer status `INVALID_EVALUATOR`,
`valid_languages = {ta: false}`) while coverage = 1.000 (non-empty hyp 257/257;
raw `<unk>` rate 0.0 by the diagnostic replicate). The pinned
recogniser is **not calibrated on Tamil real speech** under the programme's own
floor gate: no ta PER readout from this recogniser can be gated PER-wise until
the recogniser (or its Tamil phone inventory/decode) changes and the floor is
re-measured. This matches the night_acq §1.3/§5 position (Tamil needs a W2
baseline + floor; recogniser floor invalid as a blocker) — now measured rather
than asserted. Contrast-cell instruments for ta are a separate question and were
not tested here.

## 4. Reproduction

```bash
# Task 1 (dgx)
ssh dgx 'mkdir -p ~/upb-runtime/readout-input-r0r5/night2/DEFS0-S23E500-EMA && \
  ln -sfn ~/upb-runtime/exp/nc1/DEFS0-S23E500-EMA/gen_de500 \
  ~/upb-runtime/readout-input-r0r5/night2/DEFS0-S23E500-EMA/gen_de500 && \
  cd ~/upb && . standalone/env.sh && bash experiments/nc1/preserve_score.sh \
  DEFS0-S23E500-EMA@$HOME/upb-runtime/readout-input-r0r5/night2/DEFS0-S23E500-EMA/gen_de500'

# Task 2 (dgx for DE sets, dgx2 for ES sets)
$UPB_STAGE/cpu.sh ~/upb-runtime/readout-input-r0r5/night2/quantify_gen.py \
  --gen-dir ~/upb-runtime/exp/nc1/<ARM>/<GEN> \
  --stit-src ~/upb-runtime/stit/8b9631f/src \
  --out ~/upb-runtime/readout-input-r0r5/night2/quantify/<OUT>.json
python3 reviews/20261217_floor_late/summarize_quantify.py \
  reviews/20261217_floor_late/late_stop_summary.json LABEL=quantify/<set>.json ...

# Task 3 (dgx2)
$UPB_STAGE/cpu.sh ~/upb-runtime/readout-input-r0r5/night2/ta_inventory.py $UPB_STAGE
$UPB_STAGE/cpu.sh ~/upb-runtime/readout-input-r0r5/night2/build_ta_recognition_input.py \
  $UPB_STAGE/run/ta2/ta_eval.jsonl \
  ~/upb-runtime/readout-input-r0r5/night2/ta_floor/recognition_input_ta2.json
CTC=$HOME/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398
$UPB_STAGE/cpu.sh $UPB_STAGE/fable-experiments/bin/score_recognition.py \
  --results ~/upb-runtime/readout-input-r0r5/night2/ta_floor/recognition_input_ta2.json \
  --ctc-model-dir $CTC \
  --out ~/upb-runtime/readout-input-r0r5/night2/ta_floor/recognition_ta2.json \
  --device cpu --max-real-per 0.40 --reference-condition real_tamil_ta2   # exit 3 = INVALID_EVALUATOR
$UPB_STAGE/cpu.sh ~/upb-runtime/readout-input-r0r5/night2/ta_floor_analysis.py $UPB_STAGE \
  ~/upb-runtime/readout-input-r0r5/night2/ta_floor/recognition_ta2.json \
  ~/upb-runtime/readout-input-r0r5/night2/ta_floor/ta_analysis.json
$UPB_STAGE/cpu.sh ~/upb-runtime/readout-input-r0r5/night2/ta_unk_probe.py $CTC \
  $UPB_STAGE/run/ta2/ta_eval.jsonl \
  ~/upb-runtime/readout-input-r0r5/night2/ta_floor/ta_unk_probe.json   # diagnostic replicate
```

## 5. Raw outputs & hashes

Worker raw copies live under `~/upb-runtime/readout-input-r0r5/night2/` on each
worker; local copies beside this report:

| File (this directory unless noted) | sha256 |
|---|---|
| `defs0_s23/recognition.json` | `5e513891cf1720f9116ae3a3f67fb78c38429760a52a682692154702a78b3699` |
| `defs0_s23/recognition_input.json` | `b3c4f0e1830c949fd6e55b6fbb01d5815d8e168d5d8d04302032301027d342a4` |
| `defs0_s23/preserve_score.log` | `9272ab0c7a752e69acda8486bb9c56967dc926770cc99ff57e9bc0267d856f72` |
| `quantify/de_s11_pv500.json` | `a8ce41e561af5b49e8dca90856e6641704d618291bba667c5402557892e47641` |
| `quantify/de_s23_pv500.json` | `f133f619555f52e5560c42bba0aad5f7215a95cc540bfdec40b17acc` |
| `quantify/de_s11_de500.json` | `6ef9c87aa36274c1181664598e9cf7c0c2dbac199288b3fdf29ba2f0567cd498` |
| `quantify/de_s23_de500.json` | `20ba659bc56d3dac29c912ad5f7d59aa3ed7c301b5405cace04c6e5f07fe3ed9` |
| `quantify/de_zs2.json` | `2a503097850112325f1343dfd70b8b9e989a9d3ce0af832a0925e818b95fa1ab` |
| `quantify/defs0_s23_de500.json` | `c525ad3098af5d182422ee68401a63938273dc3433bb0a4b4d4ce8ff4e86595b` |
| `quantify/es_s11_pv500.json` | `ef14edac6cc6afd1a70018fc5b7f089c4d5f201226e4e2ec295c8f3fb2b2ec4d` |
| `quantify/es_s23_pv500.json` | `350ed59555df66d3b959dc1457d437d384a7d811f4da7a5ad9de084ae2542a75` |
| `quantify/es_s11_de500.json` | `860a61bf1a34b23593034c21d796d13150d5138a2544865b66940c01af5d3255` |
| `quantify/es_s23_de500.json` | `14f3701bea6452dcfa44b9e1b28946393318ac00a780991bf57f34d6bdcda644` |
| `quantify/es_zs2.json` | `5ca33cf1ead3827641139cba3126e798fe8a3a4baee76731cd0f8cb364aa6e5a` |
| `late_stop_summary.json` | `cb468840365937adabb22f8f1676ca283bbdafc4ab95f3c6d664c6b7281ac71a` |
| `ta_inventory.json` | `0b045ed37602d621155d67e51f87590444bb77be29beb8bcc61477f91159333d` |
| `ta_floor_recognition.json` (dgx2 night2 sha) | `b459e7e4823de7b9e647a27a0e0d71b8476e7189b3e56ad1ff1bf3e6d16995ce` |
| `ta_floor_recognition_input.json` (dgx2 night2 sha) | `bafb838839d2c44ec66cc2bc976b059c594141599a2e9321e8c20d3b1a289928` |
| `ta_floor_analysis.json` | `bf6c2b32fa9cefdd12b65f3ad3bb015694695407f1037066f81a696f7a7bb985` |
| `ta_unk_probe.json` | `17e50563abbfe572ebcafd53bc2d69c30092d2ea5a47b25e52fdd9be1b3ff737` |
| `quantify_gen.py` (used unchanged, from `reviews/20261216_prosody_audit/`) | `d586e86744e046af2f504a6b1534146c3ba8ea0bc91871876f9241641af42865` |
| `preserve_score.sh` on dgx (`~/upb/experiments/nc1/`) | `d23ad76b42d34103a0726f25768272e6e76aca769c6816283f253ef243bc7606` |
| `prepare_recognition_input.py` on dgx2 (stage) | `96287c1bba5083ff54880dbfbad9ce9881dfa00309b8840dde6ff6d44382a539` |
| `score_recognition.py` on dgx2 (stage) | `8fdce3ab1ca2dbd2b12e389e3908e3d9100faa17e70630f34f0ccdf80544f84f` |
| manifests (dgx2): ta2 eval | `9035dc3663fe9db2d0400d5a92cedc3028aa9d6c36b4c6deb786ed53143ee1ac` |
| manifests (dgx2): ta3 eval | `88a647811e1bc2f88e73bafa44bba55f88e5a9acbc7da8e63a2b68c306ba7913` |
| manifests (dgx2): ta3 train | `1c78b6e350785e9df404994f5d2dd4fb3c94b1d1f7d60a7b4b9343876d50b468` |

Local copies are byte-identical to the worker files fetched by scp (quantify and
ta_floor_recognition hashes above were verified equal on both sides where quoted).

## NOT verified

- No listening; no new generation; no GPU job; no queue entry. All §2 numbers are
  energy estimates from the pinned `speech_bounds`: class boundaries, trail
  medians and gap statistics would move under a calibrated VAD. Quote the instrument.
- §2 classes use `quantify_gen.py`'s `hit_max_frames` flag directly (pooled over
  generation seeds where the panel has two); calibrated-cell cap counts from
  earlier records are a different observable and are not mixed in.
- DEFS0-S23 §1 PER is one panel/seed read by the pinned recogniser; the
  `ç|x` contrast cell for DE was not calibrated here, so no phoneme-level claim.
- Task 3 primary floor covers the ta2 eval panel (257 utts / 11 speakers). The
  ta3-`ipa` variant was computed exactly on cached hyps (PER 0.476, §3); a full
  second CTC scoring pass on ta3 references was not run (hyps are ref-independent
  and floor PER == record PER in the scorer output, so the recomputation is exact).
- `ta_floor_analysis.py`, `ta_unk_probe.py`, `build_ta_recognition_input.py` and
  `summarize_quantify.py` are this session's glue, not independently reviewed;
  results are PROVISIONAL under `docs/REVIEW_POLICY.md` until a second reviewer
  checks them. The retroflex-collapse number is a labelled diagnostic, not a
  scorer floor, and must not be quoted as a floor PER.
- Tamil audio quality (clipping/noise/SNR, recording conditions per speaker) was
  not audited; the floor failure is a recogniser-on-real-speech measurement, and
  part of the excess PER could in principle be recording-condition driven — the
  per-speaker spread (all >0.40) and the zero retroflex emissions argue against
  a single-channel explanation, but that attribution was NOT verified by listening.
