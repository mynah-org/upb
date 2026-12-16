# Prosody audit — boundary representation (Task A) and the AnchorXL2K English long generation (Task B)

Date: 2026-12-16. Ownership: this directory only. CPU/inference-only audit; no training, no GPU job, no queue entry, no code change outside this directory.
Scripts and raw outputs live beside this report (`boundary_trace.py/.json`, `ipa_inventory.py`, `ipa_inv_dgx*.json`, `quantify_gen.py`, `pv500.json`, `fr500.json`, `ref_gaps.py`, `refgaps_*.json`, `case_probe.py`, `case_probe_pv.json`, `recog_join.py`, `recog_pv500.json`).
Worker measurements were run through `$UPB_STAGE/cpu.sh` on dgx/dgx2 after sourcing `standalone/env.sh` (STIT pin `8b9631f` at `~/upb-runtime/stit/8b9631f/src`); nothing was run on a GPU and no worker tree was modified (scripts executed from `/tmp/prosody_audit/`).

Evidence classes: MEASURED = executed on real code/audio in this audit; DOCUMENTED = read in a cited repo record; INCONCLUSIVE/HYPOTHESIS where the audit cannot decide. **No listening was performed by the author.** Energy estimates are labelled `_est` throughout and are never called VAD ground truth (the rule in `docs/PROSODY_AND_DURATION.md:16`).

---

## Headline answers

**Task B (the English item).** The gallery item is `en__14449439516409895989`, seed 29, in `ANCHORXL2KPV500-EMA/gen_pv` and Pack B (`reviews/20261216_gallery/packB_QC_REPORT.json`, row `XL2KPV-en__14449439516409895989`): reference 4.462 s, generation 16.56 s (207 frames, **not** a frame cap). Re-measured here with pinned STIT `speech_bounds`: effective speech 3.94 s (reference 3.58 s), trailing silence estimate 12.62 s. Per-second RMS falls from ≈ −35 dBFS (seconds 0–3) to −56…−59 dBFS sustained for 13 s: the tail is silence, not babble. The recogniser hypothesis (existing calibrated preserve readout, PER 0.1897) contains the full requested content including the tail ("…by their family names or by job titles"). **Classification: linguistic completion YES, acoustic completion YES, stopping failure (late stop, not cap, not repetition, not trailing speech).** This is a class, not an anecdote: in the full 188-item PV500 set, 17 items (9.0%) are non-cap late stops with trailing estimate > 5 s and 10 (5.3%) are caps; the class median PER (0.20) is better than the normal-stop class (0.26). The same item at seed 11 stops after 3.02 s of trailing estimate (effective 3.62 s): the defect is seed/trajectory-dependent stopping, with identical content.

**Task A.** In every deployed none-mode contract audited here (G1/W2, A0, ANCHORXL2K), orthographic punctuation never reaches the model: frontends strip it before IPA (0/11,412 G1 pool rows, 0/4,085 MIT-sidecar rows, 0/101 Pack-A `used_ipa` rows contain any punctuation character — measured), and even if punctuation were supplied, schema v2 and schema v3 `boundary_mode="none"` map comma, period, question, semicolon and exclamation to **bit-identical** feature streams (executed collision check, `boundary_trace.json`). Word boundaries survive only as `word_initial`/`word_final` bits; spaces themselves are collapsed at segmentation. A typed lane (`minor/major/question/exclamation` + `boundary_known`, on the word-final token) exists in schema v3 and is trained only in the A1 receipt-backed recipe, which requires an orthography-derived sidecar; the earlier A1 causal suite found the channel causally active but **not** relocatable (NEGATIVE-for-tested-form). **Therefore the boundary representation cannot explain the Task-B case**: its input contains no boundary symbol in any mode, and the same input stops normally at another seed.

---

## A1. Boundary trace: orthography → IPA frontend → tokenization → encoder → backbone prefix

| # | Stage | What happens to spaces / boundaries | Evidence (file:line) |
|---|---|---|---|
| 1 | Orthography (historical source) | `data_N` stores `transcript_orig` (orthography) beside `transcript` (IPA). Punctuation exists here and only here; the G1 sidecar later re-derives typed events from it fail-closed (ambiguous token → whole row `unannotated`). | `experiments/prosody/build_g1_sidecar.py:27-37` (`,`/`;`/`:`→minor, `.`/`…`/`।`→major, `?`→question, `!`→exclamation), `:139-169`, `:248-265`; `reviews/20261214_prosody/G1_IPA_PROVENANCE.md:13-17` |
| 2 | Historical G1 frontend | Frontend-2 arm receipt (espeak-ng 1.51; yo `rules`; sw/xh eSpeak) is **arm-level, not per-row** evidence. Word preparation strips edge punctuation before phonemization (traced reproduction in the comparison tool); the IPA cleaner removes intra-word spaces/hyphens. Net measured effect: **stored IPA contains no punctuation at all** (target and full, all 11,412 rows). | `reviews/20261214_prosody/G1_IPA_PROVENANCE.md:19-54`; `experiments/prosody/compare_g1_ipa_frontends.py:153-170,230-262`; measured `ipa_inv_dgx.json` (g1pool: punct_rows 0/11,412) |
| 3 | Candidate MIT frontend (sw/xh/yo only; cs/en/hi/it have no recovered MIT table) | Same word preparation; pure-punctuation tokens are dropped in the traced normalization. Measured on the dgx2 sidecar (11,412 rows, `mit_ipa` present for 4,085): **0 punctuation rows**, and the MIT route additionally emits **no stress and no length marks** (sw stress 2,000→0 rows vs historical; length 0). Status `CANDIDATE_RULE_EXECUTION_CLEAN` proves execution/contract only, not lineage or authority. | `experiments/prosody/compare_g1_ipa_frontends.py:173-193,196-210`; `docs/IPA_FRONTEND.md:56-71`; measured `ipa_inv_dgx2_mit.json` |
| 4 | Serving input contract | Release inference takes an **IPA string**, not orthography. There is no text→IPA code path in `inference/upb_tts.py`; the caller supplies IPA. G1.1 MIT tables are an HF-side evaluated route, "not redistributed or presented as a verified MIT release frontend". | `inference/upb_tts.py:11-15,95-99`; `releases/v0.2.0-preview.2/README.md:105-110` |
| 5 | `normalize_ipa` | NFC + ASCII `g`→`ɡ` only. Nothing boundary-related is added or removed. | `upbn/phonetics_v2.py:214-218` |
| 6 | `segment_utterance` / `segment_word` | `norm.split()` **collapses all whitespace** (double space ≡ single; missing space merges words). Word identity survives only as `word_initial`/`word_final` flags on edge segments. Stress attaches to the following segment (`ˈo`), length `ː` attaches as a modifier; punctuation (set at `phonetics_v2.py:25`) becomes its **own segment** when `keep_punctuation=True`, or is dropped when False. | `upbn/phonetics_v2.py:25,225-277`; executed `boundary_trace.json` segment_cases |
| 7 | Encoder token policy | Historical policy: a trailing punctuation segment **steals `word_final`** from the last phone (executed: `ʊ`=final=False, `,`=final=True). The opt-in `phonetic_word_boundaries` policy (default False) restores flags to first/last *phonetic* segments but keeps the punctuation token in the sequence. | `upbn/encoder.py:49-82,103-105`; executed comparison in `boundary_trace.json` |
| 8 | Featurization | v2: one `is_punctuation` bit for every punctuation char (`phonetics_v2.py:156,344-345`). v3-none: same single bit (`schema_v3.py:39,220-221`), lanes core/modifier/tone/state. Atomic arm: only 4 prosody bits (word_initial, word_final, stress×2). Typed mode (hybrid_v3 only) appends `boundary_minor/major/question/exclamation` + `boundary_known`, attached **only to the word-final token** of each word; it refuses to run without complete sidecar lists matching the whitespace word count. | `upbn/encoder.py:33,327-430` (flags at `:383-396`, contract at `:347-358`); `upbn/schema_v3.py:83-92,298-302`; executed `boundary_trace.json` |
| 9 | Encoder forward | Per-segment vectors → front → language FiLM → two depthwise ConvNeXt blocks (k=3,5) → norm-matched projection. **No positional embedding inside the encoder** and no separator/word-index embedding; order enters through the convolutions and later through backbone prefix positions. | `upbn/encoder.py:454-461` |
| 10 | Backbone prefix | Layout `[bos_before_voice, voice, text, bos, audio]` (training `assemble`, caller-injected into objective3; identical layout at inference). Text positions are the segment vectors in order; text dropout can zero the whole text span in training. The CFG unconditional row is `bos_before_voice` alone. **Utterance end has no symbol**: the prefix simply ends; stopping is the audio-side EOS head. | `upbn/train.py:204-228` (used at `upbn/acquire3.py:282,758,791`); `upbn/objective3.py:102,140-141`; `inference/upb_tts.py:141-148` |
| 11 | EOS supervision / stopping | One terminal EOS slot after the last audio frame; per-frame `out_eos` BCE (shifted). At inference the loop stops when the guided logit crosses −1.0 (countdown 1). There is no duration, pause or boundary term in the objective. | `upbn/train.py:183,249-253`; `inference/upb_tts.py:156-182` |

### Executed collision facts (`boundary_trace.py`, all from the repo's own code)

- `"hɛlˈoʊ, wˈɜːld"` ≡ `"hɛlˈoʊ. wˈɜːld"` ≡ `"hɛlˈoʊ? wˈɜːld"` ≡ `"hɛlˈoʊ; wˈɜːld"` — **identical feature streams in both v2 and v3-none**. Presence of *a* punctuation token differs from no punctuation; its *type* does not exist in the representation.
- Final `.` ≡ final `?` ≡ final `!` (same streams).
- Attached `,` ≠ standalone `,` — not because of type, but because the historical flag policy assigns `word_initial/word_final` differently (standalone punctuation is its own "word"). Under the phonetic policy the punctuation token carries neither flag.
- `"hɛlˈoʊ,wˈɜːld"` (no space) is one whitespace-word: `w` loses `word_initial`. Word-boundary information is exactly the two flag bits; there is no boundary token to recover it from.
- `keep_punctuation=False` drops punctuation tokens cleanly (flags return to the edge phones) — at segmentation level. No training/serving contract audited here uses it (encoder default True, `encoder.py:101`; stored IPA has no punctuation to drop).
- Stress: `attach` (default) folds `ˈ` into the next segment (`ˈo`, `ˈɜː`); `separate` emits a stress-only token. Length `ː` attaches as a `long` modifier on its segment (v3 `mod_long`). A lone stress mark is a token with both word flags under the historical policy, neither under the phonetic policy.
- Typed-mode contract errors are fail-closed and executed: event without `boundary_known`, any typed field in `none` mode, and `boundary_known` in `none` mode all raise.

### What IPA punctuation/boundary symbols exist in real rows?

None. Measured character inventories (`ipa_inventory.py`, worker CPU):

| Corpus | rows | punct rows | stress rows | length rows | tone rows |
|---|---|---|---|---|---|
| G1 pool `r9pool7s/train.jsonl` (target `ipa`) | 11,412 | **0** | 9,325 (81.7%) | 6,730 (59.0%) | 1,441 (12.6%) |
| G1 pool `split.ipa_full` | 11,012 | **0** | 8,925 | 6,730 | 1,445 |
| MIT sidecar `mit_ipa` (sw/xh/yo) | 4,085 | **0** | **0** | **0** | 1,440 (yo) |
| MIT sidecar `historical_ipa` (same rows) | 11,412 | **0** | 9,325 | 6,730 | 1,441 |
| PV500 eval manifest | 94 | **0** | 60 | 46 | 11 |
| FR donor `R3.jsonl` | 722 | **0** | 722 (100%) | 130 (18.0%) | 0 |
| FR500 eval manifest | 100 | **0** | 100 | 13 | 0 |
| Pack B gallery pool rows are the same manifests; Pack A `used_ipa` (101 rows, historical-retained + MIT) | 101 | **0** chars | — | — | — |

Per-language G1 detail (target IPA): cs 1,991 rows stress 1,991/length 1,878; en 1,816 / 1,816 / 1,718; hi 1,518 / 1,518 / 1,517; it 2,000 / 2,000 / 1,617; sw 2,000 / 2,000 / **0**; xh 348 / **0** / **0**; yo 1,739 / **0** stress, 0 length, 1,441 tone. The zero-punctuation result is identical for target and full-utterance IPA, so it is a frontend property, not a slicing artifact. Full counters: `ipa_inv_dgx.json`, `ipa_inv_dgx2_mit.json`.

### Does the model distinguish word boundary / comma / clause end / sentence end / utterance end?

- **Word boundary**: only as two bits on edge segments (plus local conv context). No separator token, no word index.
- **Comma vs clause end vs sentence end vs question**: **no** in every none-mode contract (bit-identical, executed above). **Yes, as a 4-way one-hot**, only in `hybrid_v3` + `boundary_mode="typed"` + complete sidecar (A1 recipe; also the A1 release variant, which fails closed without sidecars at `inference/upb_tts.py:110-118`). ANCHORXL2K inherits the W2 encoder config (`boundary_mode="none"` default at `upbn/train.py:95`; `acquire3` featurizes without boundary events at `upbn/acquire3.py:576`), so **XL2K cannot see boundary type at all**.
- **Utterance end**: no input symbol in any mode; the prefix ends and the backbone must learn to stop from audio-terminal supervision. A typed `major` on the final word is the closest available marker (A1 only).

Prior causal evidence on A1 (DOCUMENTED, `reviews/20261214_prosody/CAUSAL_EMA_RESULTS_20261215.md:24-46`): the typed channel is causally active (identity controls bit-exact; removing internal events drops the uncalibrated RMS boundary-hit rate 0.639→0.139 on 18 rows), but position shifting does **not** relocate pauses (interaction −0.0584, shifted arm farther from target: NEGATIVE-for-tested-form) and type-swap is unidentifiable. Seed variation dominates aggregate timing (seeds 29/47: 18 cap hits vs 0 at seed 11).

---

## A2. Temporal/structural information present in source data but lost before the loss

| Information | In source? | Where it survives | Where it is lost |
|---|---|---|---|
| Word timings | Yes — `data_N` `words[]` with start/end per IPA word; the sidecar builder *validates* their count/identity for every row. | Pool split fields (`prompt_s`, `target_start_s`, `pause_s`) used to cut prompt/target audio. | Not exported by the sidecar (no timing fields emitted) and never read by the trainer/encoder: `collate` consumes latents + packs only. Internal word gaps therefore exist only inside the audio waveform. `experiments/prosody/build_g1_sidecar.py:211-217,354-376`; `upbn/train.py:180-201` |
| Orthographic punctuation / clause boundaries | Yes — `transcript_orig`. | Only in the later sidecar derivation (typed events, fail-closed to `unannotated`). | Dropped by the historical/MIT frontends before IPA (A1 above). In none-mode contracts it is unrecoverable from the input string. |
| Pauses > x ms (internal silences) | Yes — in the recording; split records even name the cut pause (`pause_s`). | Inside target audio latents (implicit); nothing else. | No label, no duration, no position. `UPB_TRIM_SILENCE` (edge-only) is an unpersisted env setting in the historical recipe; the current trainer refuses it only for receipt-backed prosody runs (`upbn/train.py:344-346`; cf. `docs/PROSODY_AND_DURATION.md:57-59`). |
| Stress (ˈ ˌ) | Frontend-dependent: present in cs/en/hi/it/sw historical IPA and 100% of FR donor rows; absent for xh, yo, and the whole MIT sw/xh/yo route (measured). | Attached segment flags (`stress_primary/secondary`) where emitted; v3 state lane distinguishes known/unknown/inapplicable per language profile. | Absent labels are indistinguishable from "no stress" in v2; v3 mitigates with the state lane (`schema_v3.py:266-283`). Stress *realisation* (duration/F0/energy) has no target. |
| Vowel/consonant length, gemination | Lexical `ː`/`ˑ` in cs/en/hi/it historical IPA and FR (18% of donor rows); absent in sw/xh/yo both routes. | `long`/`half_long` modifier on the single segment (`tː` is one token). Doubled letters (`tt`) are two segments — a different representation of quantity. | No duration values; quantity is a binary flag. Pre-boundary lengthening has **no symbol at all** — it can only be learned implicitly from audio at word-final positions where labels happen to correlate. |
| Phrase-final lengthening, F0/energy/rhythm contours, speaking rate | In the audio and in the voice prompt (implicitly). | Prompt latents condition speaker/rate weakly (continuation training: 96.5% of G1 rows are `self_prompt`, prompt = the same recording's first words). | No F0, energy, rate or contour input or objective anywhere in encoder/objective (`docs/PROSODY_AND_DURATION.md:48-50`). |
| Utterance completeness | Targets are usually **suffix fragments** of a longer recording (self-split at a word boundary after a pause). | EOS label = "stop at this fragment's end". | Serving asks for complete sentences; the supervision never saw a sentence-type distinction between fragment-end and utterance-end. PV500 panel: 164/188 items are `self_split` continuations (measured from `pv500.json` manifest joins). |

A2 summary: **every temporal quantity in the source (word times, pause durations, rate, F0) is either discarded at manifest/IPA construction or survives only implicitly inside the waveform latents.** The input side labels segment identity well (including stress/length/tone where the frontend emits them) and timing not at all.

---

## A3. STIT/UPB prosody measurer inventory at the pin (`8b9631f`)

Pin verified: `~/upb-runtime/stit/8b9631f/src` on both workers (`docs/PINS.md:14`); local `mynah-stit` HEAD is newer and was **not** used for measurements. Statuses below are the pin's own capability-registry statuses (`stit/capabilities.py` at `8b9631f`).

| Quantity needed | Instrument at pin | Status | Limits |
|---|---|---|---|
| Speech vs total duration; lead/trail silence | `stit.speech_bounds` (level-independent, 20 ms frames) | EXPERIMENTAL proxy | Energy estimate; registry: "validate per use domain … before a gate uses it". Fails/refuses on very low-dynamic clips (see B: 0.4 s span found in a 5.65 s quiet reference; 2/94 PV references `speech_found=False`). `measure_hybrid` anchors on a recogniser content span when available. |
| Same, absolute-level variant | `stit.acoustic` (+ gallery `stit.audio`) | EXPERIMENTAL proxy | Absolute −55 dBFS floor: quiet speech counts as silence. On the Task-B item it reports trail 0.06 s where `speech_bounds` reports 12.62 s (its last "active" frame sits in the −57 dBFS tail noise). Instrument choice changes the class — always name the instrument. |
| Articulation rate | — | **Missing as a packaged measure** | `stit.genaudio` computes `sec_per_phone` (active_est ÷ requested phones) with uncalibrated thresholds set on short-utterance material. Phones-per-active-second can be composed from `speech_bounds` + `stit.phonetics.segment`, but no tool does it. |
| Internal pause distribution | `stit.acoustic` totals only (`max_internal_pause_s_est`, `internal_silence_s_est`) | Proxy (totals) | No distribution, no pause list. The gap lists in this audit are script glue over pinned `speech_bounds.frame_levels` (`quantify_gen.py`), labelled as such. |
| Pauses vs linguistic boundaries | — | **Missing** | Needs word alignment × boundary sidecar join. `stit.alignment` only validates existing `words[]` timings; neither STIT nor UPB ships a boundary-aligned pause measurer. The A1 causal readout used an uncalibrated RMS envelope (`calibrated_vad=false, word_alignment=false`). |
| Phone/syllable duration distributions | Recogniser runner `times` field + `stit.phonetics` alignment; `stit.nuclei` for label-side vowel/stress positions | Proxy (runner-dependent) | No packaged duration-distribution evaluator at the pin. **`audiomeasures.py` does not exist at `8b9631f`** (it appears in the later local STIT HEAD `b9ec772`); do not cite it for pin-based readouts. |
| Pre-boundary lengthening | — | **Missing** | Requires forced alignment + boundary labels + rate normalisation. No tool, no fixture. |
| Premature / missing termination | `stit.ctc_tail` (prefix-end posterior); `stit.recognition` content measures (`last_phone_missing`, tail measures); `stit.asrtext`/`stit.content` (`tail_missing`, `tail_repeat`) | `ctc_tail` DEVCAL in registry but its own docstring: "Thresholds are NOT calibrated here", RESEARCH PROTOTYPE. Content measures believed only where the recogniser is calibrated on real speech of that language. | `eos_margin` is RESEARCH and requires a **verified** speech end — "Never pass a single energy estimate as verified" (`eos_margin.py` docstring). This audit therefore reports EOS-trace facts against the energy end as diagnostics, not `eos_margin` verdicts. |
| Repetitions / trailing speech | `stit.content.tail_repeat` (ASR text), `stit.recognition` `extra_material`; `ctc_tail` posterior in principle | Proxy | Text-level only; needs a calibrated recogniser per language. No acoustic repetition detector at the pin. |
| F0 / energy / rhythm contours with speaker/language controls | Energy: `stit.dsp_features` (energy, band balance, LPC formants), `stit.audio.frame_db`. F0: only `examples/runners/direct_runner.py` (pyworld Harvest, exact-DTW MCD/F0 vs a reference; RESEARCH prototype, VERSA env) | Energy = EXPERIMENTAL extractors; F0 = runner-only, not a `stit.*` module; rhythm metrics **missing** | No packaged F0 contour evaluator, no nPVI-type rhythm measure, and no speaker/language control framework for prosody at the pin. `prompt_quality` measures prompt level/activity only (no verdict). `stit.scan` = cached `acoustic` over training manifests (triage, drops nothing). |

Bottom line: at the pin the *calibrated* path for completion is recogniser-based (`stit.recognition` calibration, `ctc_tail` with frozen thresholds per domain). Everything pause/timing-shaped is an uncalibrated energy proxy or missing. The 20-row human-labelled completion fixture proposed in `docs/PROSODY_AND_DURATION.md:85-86` does not yet exist in the repo (no such fixture found).

---

## B. Case quantification — `en__14449439516409895989` (seed 29) and its class

### Identification and alignment verification (no gallery-bug ambiguity)

- The item is in Pack B as a **main** row (`XL2KPV-en__14449439516409895989`, seed 29): reference 4.462 s, generated 16.56 s (`reviews/20261216_gallery/packB_QC_REPORT.json`). Its sibling `en__18190151322333920420` (reference 6.051 s, generation 16.56 s, trailing estimate 13.68 s) is the same class; the owner's "~4 s reference" matches the former.
- Content alignment is structural and verified here from the generation manifest itself (`pv500.json` row joins): manifest `ipa` == record `ipa`; `split.ipa_full` suffix after `words_prompt=5` == target IPA (13 words); manifest `duration` 4.462 s == reference wav duration; `prompt_policy=self_split`. The gallery content gate also records PASS (13 reference tokens = 13 target tokens). **The reference contains no extra clause** — this is not the Pack-A full-vs-target defect class (`reviews/20261216_gallery/REPORT.md:11-45`).
- Recognised content (existing preserve readout, en calibrated cell): PER 0.1897 (seed 29), hypothesis ends "…baɪ dʒɑːb tˈaɪɾəlz" = the requested tail. Linguistic completion: yes.

### Numbers (pinned STIT `speech_bounds`, re-measured in this audit)

| Item | total | effective speech_est | lead_est | trail_est | frames | cap | EOS first cross (frame) |
|---|---|---|---|---|---|---|---|
| Reference (target wav) | 4.462 s | 3.58 s | 0.00 | 0.88 s | — | — | — |
| Gen seed 11 | 6.64 s | 3.62 s | 0.00 | 3.02 s | 83 | no | 83 (of 84 logits) |
| **Gen seed 29 (owner item)** | **16.56 s** | **3.94 s** | **0.00** | **12.62 s** | **207** | **no** | **207 (of 208 logits)** |

- Internal gaps ≥0.20 s inside the speech span: none ≥0.3 s except one 0.44 s gap at 3.44 s (the energy end region); max gap 0.44 s. The pronounced content is normally paced (effective ratio gen/ref = 3.94/3.58 = 1.10).
- Trail character: per-second RMS −56.5…−58.6 dBFS for seconds 4–16 vs −33.8…−40.0 during speech (`case_probe_pv.json`). Sustained codec-noise floor, not trailing speech/babble.
- EOS trace after the energy speech end (159 logits): plateau ≈ −6.7, only 1.9% of frames above −4.0, then a final +2.77 crossing that stops generation at frame 207. I.e. the stop head stayed far below threshold through 12.6 s of silence and fired abruptly at the trajectory end. (Diagnostic fact against an *energy* end; not an `eos_margin` verdict, which requires a verified end.)
- Instrument disagreement (reported, not hidden): `stit.acoustic` on the same file gives trail_est 0.06 s / internal_silence 12.32 s / max_internal_pause 3.82 s — its absolute floor keeps sporadic tail frames "active". The per-second RMS profile arbitrates: silence. Class counts below are `speech_bounds`-defined and must be quoted with the instrument.

### Class comparison — all 188 PV500 items (`pv500.json`, `recog_pv500.json`)

| Class (speech_bounds trail_est) | n | share | trail median | effective median | PER median (existing readout) |
|---|---|---|---|---|---|
| Cap (`hit_max_frames`) | 10 | 5.3% | 16.13 s | 3.03 s | 0.46 |
| Late stop, trail > 5 s (non-cap) | 17 | 9.0% | 7.58 s | 3.52 s | **0.20** |
| Trail 2–5 s | 32 | 17.0% | 2.56 s | 3.30 s | 0.31 |
| Trail ≤ 2 s ("normal") | 129 | 68.6% | 0.92 s | 3.14 s | 0.26 |

- Overall: gen total median 5.36 s / p90 11.84 s; trail median 1.16 s, p90 7.40 s, max 17.02 s; 59/188 trail > 2 s, 27/188 > 5 s (incl. caps). Paired effective-speech ratio gen/ref: median 0.84 (n=186 after 2 reference refusals; the max 10.6 is one quiet reference — `en__16971641335479052495`, where `speech_bounds` finds 0.40 s in a 5.65 s reference: instrument artifact, excluded from interpretation).
- Late stops by language (non-cap, >5 s): en 5/24, sw 3, it 2, rw 2, xh 2, yo 2, cs 1. Caps: yo 8/24, en 1, rw 1. English is the worst late-stop language in this set but the class is multilingual.
- Seed dependence is the rule, not the exception: e.g. `en__1819…` trails 7.28 s (s11) → 13.68 s (s29); `en__1469…` 2.56 → 6.88 s; `en__1697…` 1.34 → 7.76 s — with effective speech nearly unchanged (±0.3 s). Content duration is stable; stopping is a lottery. This matches the A1 causal suite's seed anomaly (seeds 29/47: 18 caps vs 0 at seed 11; DOCUMENTED above) and must not be conflated with the PV500 cap phenomenon in §26/§28 (XL2K@500 calibrated caps = 1 vs W2 2 — **late stops with normal PER are a different observable from caps**, and any readout that pools them will mislead).

**Classification of the owner item: EOS failure of the late-stop kind** (acoustic completion achieved, linguistic completion achieved, stop fired ~12.6 s after speech end). Not repetition (recognised hyp length 53 vs 58 ref phones, no duplicated tail), not trailing speech (tail RMS = floor), not a cap (207 < 240 frames, EOS crossed), not content stretch (effective ratio 1.10).

### French items (ANCHORXL2KFR500, 100 items, seed 11) — with confounds stated

Measured (`fr500.json`, `refgaps_fr.json`): gen lead median 0.56 s (refs 0.48 s — generations mirror the MLS reference leading silence); trail median 0.80 s, p90 1.70 s; trail > 5 s only for the 3 caps (then 8.9–9.5 s). Internal gaps: gen median max-gap 0.46 s, mean 1.86 gaps ≥0.3 s/item; **references: median max-gap 0.72 s, mean 2.72 gaps ≥0.3 s/item**. Paired effective ratio median 0.77.

Reading (bounded): French generations *do* pause internally — roughly two-thirds of the reference pause scale — unlike PV generations (median max-gap 0.06 s vs PV refs 0.18 s; mean gaps ≥0.3 s/item 0.14 vs ref 0.54). **But this is not a language effect**: every FR eval item uses an `explicit_independent` prompt and complete long utterances (ref effective median 11.66 s), whereas 164/188 PV items are `self_split` continuation fragments (ref effective median 3.88 s) whose targets were cut from mid-utterance. Length, prompt policy and donor training (full-utterance FR rows) are fully confounded with language here. What survives the confound: in *both* panels generations under-pause relative to their own references (PV max-gap 0.06 vs 0.18 s; FR 0.46 vs 0.72 s), and FR-style long items do not show the PV late-stop tail (max non-cap trail 3.36 s). INCONCLUSIVE as to why.

---

## Ranked minimal inference-only discriminants (no training proposals)

1. **Reuse the saved outputs first (0 GPU-h, CPU only).** Run `quantify_gen.py` unchanged on the existing generation sets of W2, CTRL@2k, B3@500 and XL2K seed-23 (all already on the workers with `results.json`/`eos_traces.jsonl`). This separates "late-stop prevalence follows the recipe/seed" from "XL2K-specific" without generating anything, and directly tests whether the §28 seed-11 phenomenon has a late-stop counterpart.
2. **EOS-trace threshold analysis on existing traces (CPU only).** For the 17 late-stop + 10 cap PV500 traces, compute the would-be stop frame at thresholds −2/−4/−6 against the energy speech end. The case item's post-speech plateau (≈−6.7) predicts threshold-insensitivity in [−4,−1] but sensitivity near −6 — a cheap discriminator between "threshold too high" and "trajectory never approaches stopping", before anyone proposes a serving-threshold change (which §28 already rejected as a cap fix).
3. **Punctuation perturbation panel — scoped by the collision proof.** On a none-mode checkpoint, type perturbation (`,`→`.`→`?`) is *provably vacuous* (identical streams); only presence-vs-absence and attached-vs-standalone are testable, and both are off-manifold for a model whose training IPA never contained punctuation — expect UNK/garbage, interpret as channel probes, not prosody. On the typed A1 checkpoint the boundary_events ablation already ran; the remaining discriminant is the one already recommended in `CAUSAL_EMA_RESULTS_20261215.md:85-87`: separated early/late internal boundaries × seeds 11/29/47 with continuous inter-word gap measurement at both sites, read with forced alignment instead of the RMS envelope.
4. **Seed × item grid on the late-stop items only (small inference).** Re-generate the 17 late-stop PV items at seeds {11, 23, 29, 47} fixed everything else: if trail follows seed (as the two-seed evidence suggests), stopping is trajectory-lottery; if it follows item, it is content-length/prompt driven. This also sizes the seed variance that the A1 suite flagged.
5. **Prompt-rate swap on the case item class (consented prompts).** Same IPA/seed, slower vs faster consented prompt (and the CC0 cross-lingual controls): discriminates prompt-rate continuation bias (H2 in `docs/PROSODY_AND_DURATION.md:67-68`) from a stable fast/late mode. Reuse `build_prompt_variants.py` patterns; energy bounds only until a calibrated VAD exists.
6. **Human-labelled completion fixture before any pause claim (CPU + listening).** 20-row length-stratified fixture with deliberate cut/wrong-final/babble-tail negatives (`docs/PROSODY_AND_DURATION.md:85-86`); calibrate `speech_bounds`/`ctc_tail` against it. Until then every pause/de-tection number above stays exploratory.

Hypothesis ranking for coordinator/Neon (not conclusions): (i) free-running stopping-trajectory lottery (seed-stable content, seed-varying trail; EOS plateau far below threshold) — best supported by B; (ii) prompt/continuation bias shaping lead and pause scale (FR-vs-PV confound pattern) — untested; (iii) missing boundary representation causing under-pausing — plausible for *internal* pauses (A1 channel active) but **falsified as the cause of the Task-B tail** (no boundary input exists to miss, and the same input stops at seed 11).

## What NOT to conclude

- Not that punctuation erasure explains the 16.56 s item: its input has no punctuation in any contract, it stops at seed 11, and its PER is normal. Boundary absence remains a candidate cause for *internal under-pausing* (A1 evidence is mixed: channel active, relocation negative).
- Not that French "has rhythm" and English does not: prompt policy, item length and training-target completeness are confounded with language (see B-FR).
- Not that trailing-estimate classes are ground truth: they are `speech_bounds` energy estimates; `stit.acoustic` classifies the case item differently (trail 0.06 s). Quote the instrument with every number.
- Not that late stop = cap: XL2K@500 has 1 calibrated cap and 17 late stops >5 s in the same set; §26/§28 cap conclusions do not transfer to the late-stop tail (its PER is intact).
- Not that stress/length marks in IPA imply realised stress/length: presence in labels was measured, realisation was not (no calibrated duration/F0 measurer at the pin).
- Not that the MIT route is prosodically equivalent: it strips stress entirely for sw (measured) — a segmental-identical-looking relabel that changes the suprasegmental input; any MIT-vs-historical generation comparison must carry that confound (already noted in `docs/IPA_FRONTEND.md:68-69`).

## Reproduction

```bash
# local, pure (dev machine)
python3 reviews/20261216_prosody_audit/boundary_trace.py        # -> boundary_trace.json

# dgx (worker 1), CPU only
cd ~/upb && . standalone/env.sh
$UPB_STAGE/cpu.sh /tmp/prosody_audit/quantify_gen.py \
  --gen-dir $HOME/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/gen_pv \
  --stit-src $HOME/upb-runtime/stit/8b9631f/src --out pv500.json \
  --recognition $HOME/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/ANCHORXL2KPV500-EMA_preserve/recognition.json
$UPB_STAGE/cpu.sh /tmp/prosody_audit/quantify_gen.py \
  --gen-dir $HOME/upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/gen_fr500e \
  --stit-src $HOME/upb-runtime/stit/8b9631f/src --out fr500.json
$UPB_STAGE/cpu.sh /tmp/prosody_audit/ipa_inventory.py --out ipa_inv.json \
  g1pool=$HOME/fable-upb-staging/data/r9pool7s/train.jsonl \
  fr_donor_R3=$HOME/upb-runtime/exp/s1/fr_dose/R3.jsonl
$UPB_STAGE/cpu.sh /tmp/prosody_audit/recog_join.py <recognition.json> pv500.json recog_pv500.json
```

## Not verified

- No listening by the author; no new generation was run (all B numbers are from saved generations, manifests, traces and the existing preserve recognition readout).
- `upbn.encoder._segment_tokens` policy comparison in `boundary_trace.py` is a labelled line-for-line replication (importing `upbn.encoder` needs torch, unavailable on the dev machine by policy); the v2/v3 segmenter/schema paths are executed directly.
- The historical frontend's per-row behaviour is arm-level receipt + traced reproduction, not per-row execution receipts (unchanged limitation from `G1_IPA_PROVENANCE.md`).
- FR internal-pause reading is confounded (prompt policy/length/donor completeness); no language claim is made.
- EOS-trace reading uses the energy speech end as reference, not a verified end; `stit.eos_margin` verdicts would require verified ends.
- Worker script copies lived in `/tmp/prosody_audit/`; the canonical copies are the ones in this directory. The one-line `split`-type fix applied to `quantify_gen.py` during the audit is in the canonical copy (FR manifests carry `split` as a string).
