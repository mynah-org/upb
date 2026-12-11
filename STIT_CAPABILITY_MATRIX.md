# STIT capability matrix (UPB measurement inventory)

Inventory date 2026-12-04, CPU only (no model, GPU or audio run). Maintained under the "Permanent STIT-first
measurement policy" in `AGENTS.md`. Every number below is copied from the cited file; nothing was re-measured.

Legend
- **Type**: PROBE = linear probe on wav2vec2-espeak CTC hidden states (L12, centre +-1 frame); REC = CTC phone
  recogniser symbols; ACOU = DSP acoustic cue; BOUND = timing / boundary; SPK = speaker embedding.
- **STIT**: IN_STIT (code + registry/case in `mynah-stit` integration/2026-12), PARTIAL_STIT (generic machinery in STIT,
  the cell / scorer lives in the lab), LAB_ONLY, MISSING.
- **State**: VALIDATED (real speech, held-out speakers, negative controls passed, STIT-format cell) / PARTIAL (real-speech
  evidence but a control missing or below the bar) / EXISTS_UNCALIBRATED (tool exists, no valid two-sided real-speech
  cell) / UNAVAILABLE (nothing exists, or tried and rejected with no alternative).
- Paths: `W:` = worker runtime `~/fable-upb-staging/regression/`; `EV:` = text mirror
  `reviews/20261204_independent/evidence/worker{A,B}/regression/`; `ART:` = `research/upb/artifacts/`;
  `STIT:` = `~/source/personal/mynah-stit-wt-integration/`; `PHON:` = branch `phon-v2` of this repository.

## 1. Segmental contrasts with a validated instrument

| contrast × lang | type | code | STIT | calibration evidence | state | known limits | fixtures / cases |
|---|---|---|---|---|---|---|---|
| Kabyle q\|k | PROBE | `W:kab_acq/kab_probe.py`, `kab_probe_score.py` | PARTIAL_STIT (cells via `stit contrast-validate`; scorer lab) | CV17 kab, held-out speakers+sentences: AUC 1.0 pooled, medial 1.0, final .995; null p99 .57; unseen word .983, unseen group .979 (`EV:workerA/regression/kab_acq/probe_L12_neutral/validate/report_q_k.txt`, `kab_calibration_summary.json`) | VALIDATED | initial not tested; generated-audio FA on host voices high-variance (U7S: only 9 plain k) | registry JSON per pair under `probe_L12_neutral/validate/`; no STIT `case:` entry |
| Kabyle ħ\|h, ħ\|χ, ʕ\|ħ | PROBE | same | PARTIAL_STIT | held-out AUC .974 / 1.0 / .998; medial .982 / 1.0 / .998 (same file) | VALIDATED (medial, some initial) | final < 20 tokens; ħ\|h FA high on host voices (DONOR_ATLAS §4) | same |
| Kabyle ʕ\|ʁ, ðˤ\|ð | PROBE | same | PARTIAL_STIT | pooled REJECTED (position confound); per-context validated: ʕ\|ʁ initial .99 / medial .995; ðˤ\|ð medial .952 / final .952 | VALIDATED per context only | pooled cell must not be used | same |
| Kabyle zˤ\|z, sˤ\|s | PROBE | same | PARTIAL_STIT | zˤ .976 (initial .978, medial .975); sˤ .928 (medial .931; only 57 marked eval tokens) | VALIDATED (sˤ count-limited) | sˤ recogniser hit .737 on Arabic CV17 | same |
| Kabyle tˤ\|t | PROBE | same | PARTIAL_STIT | REJECTED (all cells) | UNAVAILABLE | — | registry_tˤ_t.json |
| Arabic (U6) q\|k, ħ\|h, ħ\|χ, ʕ\|ħ, ʕ\|ʁ, ðˤ\|ð with the Kabyle probes | PROBE (cross-language transfer) | `W:ar_donor/ar_u6_cells.py`, `ar_probe_score.py` | LAB_ONLY (no stit.calibration/0 cells) | CV17-ar held-out, 51–175 speakers: hit/FA q .913/.010, ħ\|h .985/.121, ħ\|χ .982/.041, ʕ\|ħ .977/.012, ʕ\|ʁ .86/.013, ðˤ .841/.028 → USABLE; sˤ .737/.066 not; FLEURS-eg one speaker: speakers NOT VERIFIED (`EV:workerA/regression/ar_donor/u6/prereg_cells.json`) | VALIDATED (lab rule hit ≥ .80, FA ok), not in STIT format | own-label hit/FA rule, no AUC / permutation null; zˤ no marked tokens | none |
| Kabyle probes on 10 European languages (H1 false-alarm cells) | PROBE (FA only) | `W:reuse_h1/h1_realcal.py`, `h1_score.py` (+ recogniser PER, voice_cos) | LAB_ONLY | 470 real rows; usable (medial FA ≤ .15, ≥ 20 tokens): q\|k in cs de en es fr it nl pl pt ru; zˤ\|z de fr it nl; ʕ\|ʁ fr; 12 cells not usable (`W:reuse_h1/realcal.json`, records probe sha256) | VALIDATED (FA-only negative control) | measures false alarms on plain phones only, not acquisition | none |
| Tamil ɖ\|d, ɻ\|r (retroflexion) | PROBE | `W:ssl_probe_calib.py` (worker B), `ssl_probe_score.py`, probes `W:ta_acq/ssl_probe_v2/` | IN_STIT (`case:tamil-retroflex-probe`, runner `examples/runners/hidden_state_probe_runner.py`; registry cells in `W:stit_integration/calibration_cases_registry.json`, worker B) | 11 held-out speakers: ɖ\|d L12 AUC .999 (min speaker .991), ɻ\|r .999 (6 speakers scored); STIT cells pooled + medial validated | VALIDATED | final / initial not tested | case + registry |
| Tamil ʈ\|t, ɭ\|l | PROBE | same | IN_STIT | ʈ\|t medial validated (pooled REJECTED); ɭ\|l pooled .938 / final validated, medial REJECTED | VALIDATED per context only | — | same |
| Tamil ɳ\|n | PROBE | same | IN_STIT | REJECTED (pooled and medial) | UNAVAILABLE | — | same |
| Czech ř\|r | REC + ACOU | STIT `docs/research/phonetic-roundtrip.md` §6; cue = centroid > 1 kHz (`stit.dsp_features.balance_tracks`); lab `PHON:labs/phoneme_tts/contrast_bench.py`, `rp_ana.py` | PARTIAL_STIT (extractor in STIT; cells only in the doc) | recogniser recall/FA .71/.00 (233 tok); centroid AUC .96 class-blind, per vowel .90–.98, shuffled .51 | PARTIAL | speakers unknown (unseen-speaker NOT VERIFIED); acceptance rule changed after seeing tokens (`.work/research-register/REGISTER.md` EVAL-17/18); /o/ not measured | no registry cell, no case |
| Affricates (cs de en it), German front rounded, French nasal vowels | REC | `stit.phonetics` + `stit.recognition` | PARTIAL_STIT | recall/FA .80–.89/≤ .01; .75/.00; .90/.01 (phonetic-roundtrip §6) | PARTIAL | unseen-speaker NOT VERIFIED; doc-only cells | none |
| Yoruba tone H vs L | ACOU (late-vowel F0) | phonetic-roundtrip §6 | PARTIAL_STIT | AUC .78, held-out .76, shuffled .50; M vs L .59 not usable | PARTIAL | group-level only | none |

## 2. The four features called "no calibrated instrument" (re-check)

| feature | what exists (forgotten / uncalibrated) | type | code | STIT | evidence | state | verdict on the claim |
|---|---|---|---|---|---|---|---|
| **Voicing** t\|d (Beja, natural) | C17 fixed 24-ms centre-window stop-voicing evaluator (log energy, periodicity, low-frequency ratio) | ACOU | `scripts/audit_stop_voicing_endpoint.py`, `run_generated_stop_voicing_endpoint.py`; `ART:campaign_20261130/stop_voicing_endpoint_audit.json` | LAB_ONLY | DoReCo Beja, 1,030 annotated spans, speaker-disjoint (2 speakers) AUC .875 / .948 real, .883 / .955 Mimi codec, no failures | PARTIAL | **Claim false as "unavailable".** Real-speech calibrated, but only 2 speakers, label-placed spans, and C18 shows the strongest feature (energy) is not stop-specific (/a/, /n/ windows higher); ɡ\|k generated control weak (+.117) |
| Voicing on stops, timestamp-free | C21 frame localizer `voicing_on_stop` head | ACOU | `scripts/calibrate_stop_frame_localizer.py`; `ART:campaign_20261130/stop_frame_localizer.json` | LAB_ONLY | speaker-disjoint frame AUC .858 / .927 real (742 / 761 voiced frames) | PARTIAL | same two-speaker limit |
| Voicing t→d (es it pt), P5c / P5C3 | positional realised-phone rate with text-rewrite ceiling and random / wrong-position / other-relation controls | REC | `fable-experiments/bin/score_recognition.py` (`real_speech_contrast`, P8 map `fable-experiments/p8_measurement/README.md`) | PARTIAL_STIT (`stit observe-recognition` / `align-phones` do the same, no feature cell) | t→d base .00, rewrite .45–.57, controls ≤ .07 (NEXT.md §P5c, P5C3) | EXISTS_UNCALIBRATED | one-sided real-speech gate (marked recall only); no FA on real plain t; `stit.phonetics.FEATURES` has no `voicing` predicate |
| Voiced proportion of a prompt window | autocorrelation > .45 frame share | ACOU | `W:reuse_u2/vnat_prompts.py:voiced_prop` | LAB_ONLY | none (matching covariate) | EXISTS_UNCALIBRATED | **not** a voicing-contrast instrument; it is the "inline voicing estimator" of NEXT.md |
| **Aspiration** | recogniser: hi 0/45, zu 0/46 kept (`stit.phonetics` feature `aspiration`); U5 design of a VOT extractor (burst + autocorr ≥ .45 onset) | REC / ACOU (design) | STIT `phonetics.py`; `W:shared_symbol_u5/DESIGN_U5_20261204.md` (worker A) | REC IN_STIT (rejected); VOT MISSING | recogniser UNRELIABLE measured; VOT design only, not built | UNAVAILABLE | **Claim true.** Only a design exists; recogniser vocabulary has `ʰ` but does not emit it on real speech |
| **Labialization** zʷ\|z (Shona) | centroid ≥ 1 kHz on class-blind spans | ACOU | `PHON:labs/phoneme_tts/contrast_bench.py`; spec `PHON:labs/phoneme_tts/profiles/dose_contrasts_xhsn_v1.json` | LAB_ONLY | pooled AUC .815; .86 before a / i only; sʷ / t͡sʷ cue rejected (.57–.73) | EXISTS_UNCALIBRATED (development) | **Claim imprecise**: a development cue exists, never re-verified, no held-out-speaker or permutation control; no kʷ\|k anywhere (no labels) |
| **Vowel length** Czech | recogniser length feature | REC | `stit.phonetics` (`length`) | PARTIAL_STIT | recall/FA .73/.01, 920 tokens (phonetic-roundtrip §6) | PARTIAL | **Claim false for Czech**: a two-sided real-speech cell passes the bar; unseen-speaker NOT VERIFIED; doc-only cell; UNRELIABLE in it .10, lg .09, yo, hi .16, ha, et, nl .38, de .64, en .66 |
| Vowel length Beja a\|aː | C13 CTC long-minus-short posterior margin | REC (posterior) | `scripts/calibrate_ctc_quantity_margin.py`; `ART:campaign_20261130/ctc_quantity_real_codec_calibration.json` | LAB_ONLY | 1,497 annotated spans; AUC .718 pooled, speaker-disjoint .725 / .720; codec .681 / .680 / .710 | PARTIAL (below the STIT .75 bar) | classifies the token, does not localise duration; generated spans one frame (C11/C12) |
| Vowel length Beja, localizer | C14 temporal CTC-frame localizer | REC frames | `scripts/calibrate_ctc_frame_localizer.py`; `ART:…/ctc_frame_localizer*.json` | LAB_ONLY | speaker-disjoint frame AUC .780 / .816 real, .765 / .806 codec | PARTIAL | does not transfer to generated target identity (C16 inconclusive) |
| Vowel length Beja, waveform | C01–C04 window features / ratio normalisation | ACOU | `scripts/relative_acoustic_evaluator.py`, `measure_quantity_real.py` | LAB_ONLY | speaker-disjoint .52–.59 (C01/C03) | UNAVAILABLE (tried, weak) | — |
| Vowel length Beja, Allosaurus (B09, worker B queue) | recogniser segment durations | REC | `scripts/calibrate_allosaurus_quantity.py`; `ART:dgx2/allosaurus_quantity_calibration/results.json` | LAB_ONLY | 123 valid of 169; duration AUC .523 | UNAVAILABLE (tried, at chance) | recogniser segments fixed ~45 ms |
| Consonant length / gemination (it, lg, kab) | Stage V gap cue (own labels); B08 Italian CTC spans | ACOU / REC | `PHON:labs/phoneme_tts/contrast_validate.py`, `contrast_bench.py`; `scripts/align_microcorpus_ctc.py` | LAB_ONLY | lg own labels .90 but class-blind .57, label-free .61–.69; B08: all 6 Italian spans one frame | UNAVAILABLE (label-induced) | Kabyle has 972–1,399 labelled geminates on many speakers: the cheapest real-speech calibration set |
| Vowel length English i:\|ɪ | DoReCo duration d′ .60 | ACOU | legacy phase 5 (FINDINGS.md) | LAB_ONLY | confounded by vowel quality | UNAVAILABLE as a length measure | — |

## 3. Other recogniser, boundary and speaker capabilities

| capability | type | code | STIT | calibration evidence | state | limits |
|---|---|---|---|---|---|---|
| Phone-content gates (content_missing, extra_material, first_phone_bad, gross_content, prompt_leak) | REC | `stit calibrate-recognition` / `observe-recognition`; runner `examples/runners/phone_recognizer_runner.py` | IN_STIT | worker B `W:stit_integration/calib/recogniser_registry_real23.json`: 47 validated / 64 rejected cells; content_missing validated only cs de en es fr it; extra_material 22 langs; first_phone_bad de en es fr ha it | VALIDATED per cell | 25 sentences per language; pt not tested |
| Clicks ǃ ǀ ǁ, ɬ (xh zu) by recogniser | REC | `case:unemittable-phones` | IN_STIT | registry: rejected | UNAVAILABLE | vocabulary blind |
| Click presence (xh zu) | ACOU | `PHON:contrast_bench.py` | LAB_ONLY | AUC .84 zu / .89 xh (development; sn gives same rate) | EXISTS_UNCALIBRATED | type .53–.70 |
| Stage U / V contrast bench (lg gem, it gem, lg / cs length, yo tone, it e/ɛ, ru stress, tr F2, cs ř) | ACOU | `PHON:labs/phoneme_tts/contrast_bench.py`, `contrast_validate.py`, `native_gate.py` + `profiles/native_gates_v1.json`; record `.work/PLAN-v3-2026-11-24.md` (Stage U / V) | LAB_ONLY | Stage V "validated" lg gem .90, cs ř .79, tr F2 .74 were pooled and label-aligned (REGISTER EVAL-18: no within-context null) | EXISTS_UNCALIBRATED | route through `stit contrast-validate`; ha / tr / cs ř / it affricate had no bench item |
| Spanish r\|ɾ (B07) | REC frames | `scripts/calibrate_rhotic_ctc.py` | LAB_ONLY | exact-frame AUC .75, local window .639; 83 % one-frame spans | PARTIAL / not usable for generated speech | forced-alignment labels |
| Italian quantity audit (B08), Italian listening v1 | REC / listening | `scripts/align_microcorpus_ctc.py`; `ART:campaign_20261130/italian_listening_v1` | LAB_ONLY | all quantity spans one frame | UNAVAILABLE as localizer | — |
| Speech start / end, effective duration | BOUND | `stit.speech_bounds` (02e3605, 986d853, local unpushed) | IN_STIT (Mac only; on no worker) | cases `quiet-output-counted-as-silence`, `trailing-silence-is-not-length` (synthetic) | EXISTS_UNCALIBRATED | needs per-domain validation vs recogniser end times; E-ANN is the human reference |
| Energy lead / trail / silence | ACOU | `stit.acoustic`, `vad_runner.py` | IN_STIT | energy estimates, NOT VERIFIED vs VAD | EXISTS_UNCALIBRATED | level-dependent (fixed by speech_bounds) |
| CTC tail / last-phone check | REC | `stit.ctc_tail` (used by `kab_probe_score.py --tokens-out`) | IN_STIT | frozen confirmation on read speech | development-calibrated | — |
| EOS calibration dimension | REC + BOUND | `stit regress --adaptation` (`cases/adaptation/eos_calibration.suite.json`) | IN_STIT | deterministic gate | VALIDATED (as accounting) | short stratum mandatory |
| Speaker similarity | SPK | `PHON:labs/phoneme_tts/spk_sim.py`; STIT `direct_runner.py`, `calibration.pair_cell` | PARTIAL_STIT | MLS de es fr it AUC .988–.999, EER .010–.042 (PLAN-v3 Stage U) | VALIDATED (narrow EU scope) | not a ranking metric among close candidates |
| Twin confusion after acquisition | PROBE | `regress` `contrast_preservation` (`case:twin-confusion-after-acquisition`) | IN_STIT | uses the probe cells above | VALIDATED (gate logic) | — |
| Paired / cluster intervals | stats | `stit.paired` (sign test, t interval); lab: `W:voice_inv/pdose_an.py:stat` (two-stage speaker→item), `u7_readout.py:boot` / `s2` (stratified, paired resample), `kab_probe_score.py:boot` (item), `ar_u6_cells.py:boot` | PARTIAL_STIT (four lab bootstraps, none in STIT) | `stit.paired` NOT CALIBRATED on checkpoint pairs | EXISTS_UNCALIBRATED | four inconsistent implementations |
| Acoustic centroid / F2 on probe spans (P-DOSE A1) | ACOU | `W:voice_inv/pdose_acoustic.py` (worker A) via `stit.dsp_features` | PARTIAL_STIT | none for Kabyle emphatics (descriptive, declared ESTIMATE) | EXISTS_UNCALIBRATED | LPC on generated speech uncalibrated |
| Repetition / loop / continuation cues (loop score, stationarity, vowel-run excess, phone 4-gram excess; item1_type, continuation) | ACOU + REC | `~/stit-integration/examples/experimental/repetition_check.py` (candidate, outside `src/stit`); used as per-clip triage by worker B `W:weekend_dgx2/wk_triage.py` (2026-12-05); review copy `W:weekend_dgx2/review_repetition_detectors/` | LAB_ONLY (experimental) | alpha pack (`auto_eval/calib.json`, AGGREGATE.md): loop >= .75 51/60 synthetic loops, 2/2 item 1, 0/120 real + codec FP; stationarity >= .30 2/2, 0/120; vowel-run excess >= 4 2/2, 1/120 | EXISTS_UNCALIBRATED | small n, one positive file; PER not valid for Polish; OmniASR CER misses the loop; triage signal only, never a verdict |
| Per-clip route-integrity triage (empty, <= 3 frames, cap, missing ending, extra repeats, duration ratio, calibrated PER rise; symmetric candidate-only vs reference-only net harm with item-cluster bootstrap) | REC + BOUND | worker B `W:weekend_dgx2/wk_triage.py` (2026-12-05, energy active-speech estimate, not `stit.speech_bounds`) | LAB_ONLY | ER-F smoke: Polish item-1 detected, 6 of 7 continuation pairs flagged; no real-speech negative-control calibration | EXISTS_UNCALIBRATED | candidate to move into `stit regress` (per-clip section); thresholds from the spec, not calibrated |
| Per-token probe export | PROBE | `kab_probe_score.py --tokens-out` (two incompatible versions: worker A file/token/spans lines for P-DOSE/V-NAT; worker B flat token lines for C-MERGE); `ssl_probe_score.py` env `PROBE_TOKENS_OUT` (worker B only) | LAB_ONLY (STIT has `stit.tokens/0` and the probe runner's tokens JSONL) | — | EXISTS (forked) | schema divergence; Tamil export missing on worker A |

## 4. Worker STIT versions (fingerprint = sha256 of the concatenated `src/stit/*.py`, C locale; matched against git)

| worker | copy | content matches commit | label on disk | used by |
|---|---|---|---|---|
| A | `~/stit-integration/src` | **ff68d3d** (exact) | none (no SOURCE_COMMIT, no `stit_cli.py`, no cases/docs) | `pdose_acoustic.py`, `kab_probe_score.py` (sys.path), `kab_validate.sh` calls the missing `stit_cli.py` |
| A | `W:ar_donor/stit_06ba2d8/src` | **06ba2d8** (exact) | directory name | `u7_common.py`, `stit_arms.sh`, `ar_split.py` |
| A | `W:voice_inv/stit_06ba2d8/src` | 06ba2d8 + macOS `._*` resource files (no code diff) | directory name | P-DOSE / V0 tooling |
| A, B | `~/stit-sandbox` | old pre-integration package (Nov 26) | none | nothing found in current jobs |
| B | `~/stit-integration/src` | **440efd3** (exact) | SOURCE_COMMIT says **b48ea48** (wrong) | `jobs/stit_preflight.sh`, `jobs/stit_regress.sh`, `cpu.sh … stit_cli.py`, most regression scripts |
| Mac | integration worktree | 986d853 (adds speech_bounds; unpushed, deployed nowhere) | git | — |

Provenance: 0 of 452 (worker A) and 0 of 243 (worker B) `provenance.json` files mention STIT; registry cells from the
Kabyle validation carry `weights_sha256: null`. The H1 real calibration records probe sha256 values.
dgx c9eca6c9de04938e  kab_acq/kab_probe_score.py
dgx 0fc7d71a4bc87f32  ssl_probe_score.py
dgx 95ff5a3c75979c5d  u7_redundancy/u7_readout.py
dgx2 51e2df008762e3b1  kab_acq/kab_probe_score.py
dgx2 091b7283e91d4ce9  ssl_probe_score.py
dgx2 9aaea93f8c5d1a22  u7_redundancy/u7_readout.py

## 2026-12-10 — training-objective and reporting checks (integration worktree f55997f, local, deployed nowhere)

| Capability | Measures | Calibration / tests | Limits | STIT status |
|---|---|---|---|---|
| `stit.loss_audit.trainable_objective_weights` (`case:trainable-loss-weight`) | trainable parameters that belong to the objective | synthetic test; real instance: the learned loss weight of the revision-2 trainers | name- and prefix-based: a weight with an unusual name inside the model prefix is missed | in STIT (integration branch) |
| `stit.loss_audit.common_linear_drift` (`case:common-loss-drift`) | logged loss series moving linearly with one slope | synthetic test with negative controls (bending, diverging, short series); not yet run on the real W2 telemetry | statistical WARNING only; thresholds not calibrated on real runs | in STIT (integration branch) |
| `stit.loss_audit.missing_report_keys` (`case:report-missing-key`) | report fields absent from the scorer's records | synthetic test; real instance: reuse table deletion column | caller must list the keys it aggregates | in STIT (integration branch) |

Data-contract defects of the review already had STIT coverage: prompt cut from the target's recording
(`stit training-contract`, relation class `continuation`, `case:replay-self-prompt`) and EOS-target trailing
silence (`validate --profile pocket_tts_phonemic`). Twin false alarms after acquisition: `case:twin-confusion-after-acquisition`.
The trainer-level defects (dropout synchronisation, voice dropout in the contrast pass, scope, anchor) are tested
in this repository (`tests/test_objective3.py`): they are specific to this trainer, not reusable measurements.

## 2026-12-11 — measurement code written in the UPB tree (lab-only; NONE run on a worker, none calibrated)

Candidates for STIT once validated on real speech (policy: nothing here is a deciding gate before that). All under
`experiments/r9/next/`; pure tests in `tests/`, mutation runs in `reviews/20261211_gap_cycle/` and `reviews/20261211_afternoon/`.

| Capability | Measures | Calibration / tests | Limits | STIT status |
|---|---|---|---|---|
| Base-consonant identity next to the modifier (`identity.py`, `identity_extract.py`) | whether the realised token is the expected base class, independently of the pair probe (inter-spike window + unconstrained decode alignment; four cells) | synthetic tests and mutations; **no real-speech calibration** (needs real + copy-synthesised tokens, required distractor classes, as-if-target alignment, a held-out split) | recogniser spans are emission spikes, not acoustic boundaries; unread tokens counted apart | lab-only; EXISTS_UNCALIBRATED |
| Exposure audit, second version (`exposure_audit2.py`) | occurrences of a held-out segment by encoder segment, in every phone field, under equivalent spellings and in declared orthography; manifest hashes | synthetic tests and mutations; real manifests tonight | cannot see the base model's pretraining data (stated in every gate result); orthographic equivalents must be declared | lab-only; candidate for `stit validate` (data-side, model-agnostic) |
| Holdout readiness gate (`holdouts.py`) | READY / INCONCLUSIVE from probe validity, token and speaker counts, exposure, feature-level exposure, identity, minimum detectable difference | pure tests and mutations | a gate over declared evidence, not a measurement | lab-only |
| Cross-voice accessibility verdict (`access_gate.py`) | verdict over donor and host cells net of twin false alarm; refuses without probe drift on real speech and a speaker-similarity readout | pure tests and mutations | the two prerequisite measurements do not exist for the Kabyle contrasts | lab-only; `spk_sim.py` (validated on MLS) is the instrument to reuse |
| EOS stop-rule replay and screen (`eos_replay.py`), dump (`eos_dump.py`), adapter to the D1 fit tool (`eos_fit_adapter.py`) | exact replay of the served stop rule with censoring and rounding ambiguity; D1 labels; fit-split selection, replay-split reading | pure tests and mutations; the fit itself is the existing D1 tool, unchanged | an offline replay is a screen, not a result | lab-only; overlaps `stit regress --adaptation` (EOS calibration dimension): to be merged there after a first real run |
| Shuffled-control audit (`shuffle_audit.py`) and control maps (`relational_shuffle.py`, `unshared_modifier.py`) | what a segment map really does to the feature vectors: true vectors kept, modifier lane retained, pair relations, collisions, spread of pair bases | pure tests and mutations on the real schema; real inventories tonight | describes the encoder's input, not what the model learnt | lab-only (encoder-specific; not a STIT candidate) |
| Modifier path sizes (`validation/mod_norms.py`), atomic `<unk>` drift (`unk_drift.py`) | size of the lane and interaction paths of one modifier on a real checkpoint; move of the unknown row towards the marked class | arithmetic tested on small vectors; never run on a checkpoint | reading aids, not gates | lab-only |
| Listening laboratory, human references | — | second retrieval pass recorded this morning: 8 cached, 25 link-only, 8 without, of 41 cases | no human reference is cited as evidence; licences and attribution per file | tool `tools/listening_lab`; unchanged this afternoon |
