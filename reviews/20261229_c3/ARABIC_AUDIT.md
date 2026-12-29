# Arabic / temporal audit — Dec27 packs, C2 pool bias, expressive timing (2026-12-29, Mac-local)

Scope and constraints honoured: Mac-only, read-only with respect to all audio
packs (nothing modified or deleted), no SSH, no network, no GPU. The listening
zip was listed only (`unzip -l`, 566 entries); nothing was extracted. The only
file created or edited by this audit is this file. All counts below are exact
outputs of local Python (`json`/`collections`/`statistics`, `wave` headers,
`scipy.io.wavfile` reads) unless marked as taken from a receipt.

Local assets read:

- `~/Downloads/UPB_diagnostics_internal_20261227/` (`manifest.json` 132,929 B,
  `QC_REPORT.json`, `audio/` 64 files, `index.html`, `SHA256SUMS`,
  `ATTRIBUTION.md`)
- `~/Downloads/UPB_listening_20261227.zip` (98,618,808 B; listing only)
- `reviews/20261227_gallery_lan/evidence/` (`diag_base78.jsonl` 78 rows,
  `scores_base78.jsonl` 78 rows, `selection.json`, `expressive_meta.json`,
  `assemble_audit.json` 78 rows)
- `reviews/20261229_night/arabic/ARABIC_EVAL_RECEIPT.md`
- `reviews/20261229_night/stage0/C2POOL_RECEIPT.md`, `c2_battery.json`,
  `TRACKA_RECEIPT.md`, `C2_ARMS_RECEIPT.md`, `C2_READOUT_RECEIPT.md`

## 1. Inventory — Dec27 diagnostic pack

### 1.1 Rows, languages, items

`manifest.json` schema `upb-listening-gallery/1`, identity: checkpoint
`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`
(sha256 `ee831b2b9434078de1de587ae74e11d959a6a435c8120b9cd12cef1d8e069ed1`),
EMA weights, generation config cfg 2.0, temperature 0.3, n_steps 1,
eos_threshold −1.0, eos_countdown 1, max_frames 375, seed 11, voice_sec 5.0.

The diagnostic manifest contains **12 rows only**:

| language | rows | unique target texts | demo groups |
|---|---:|---:|---|
| ar | 10 | 6 | 6 (`25190608`×3, `24052986`×3, `19532641`, `28272318`, `32907365`, `24039826`) |
| it | 2 | 1 (same text, `pvLo`/`pvHi` prompt variants) | 1 expressive group |

So the Arabic "10 rows" are **6 unique texts**, two of them triplicated as
base + `_altA` + `_altB` prompt-voice variants. Every deduplication-sensitive
Arabic rate below is therefore reported both per-row (n=10) and per-unique-text
(n=6); per-row rates are inflated by the triplicates.

### 1.2 Audio on disk (diagnostic pack, stat/listing only)

- `audio/`: 64 files — `norm__` 28, `raw__` 36; by role `generated.wav` 22,
  `reference.wav` 20, `prompt.wav` 18, `prompt.flac` 2, `reference.flac` 2.
- All 12 manifest rows × 3 roles (prompt/reference/generated) have player
  files on disk: 36 distinct player paths, 0 missing; counting player+raw+
  normalised references with duplication, 100/100 referenced paths exist.
- Generated wavs are 24 kHz mono PCM16; Arabic prompt/reference norm wavs are
  32 kHz (header check). Normalised generated copies are loudness-normalised
  (target RMS −20 dBFS in `QC_REPORT.json`; verified locally: the three
  `25190608` generated norm wavs read exactly −20.00 dBFS RMS), raw copies
  retained alongside.

### 1.3 Listening zip (listed only, not extracted)

`unzip -l` → 566 entries, 136,436,763 B uncompressed, 561 audio files + 5
non-audio (`manifest.json` 902,674 B, `index.html`, `QC_REPORT.json`,
`SHA256SUMS`, `ATTRIBUTION.md`). The zip manifest (902,674 B) is **not** the
diagnostic manifest (132,929 B); the zip is the full 12-language listening
gallery. Its internal row count was not verified (listing only, per brief).

Audio entries by language (norm + raw):

| lang | norm | raw | total | lang | norm | raw | total |
|---|---:|---:|---:|---|---:|---:|---:|
| ar | 22 | 30 | 52 | hi | 21 | 21 | 42 |
| cs | 21 | 21 | 42 | it | 30 | 30 | 60 |
| de | 30 | 30 | 60 | pt | 21 | 21 | 42 |
| en | 29 | 30 | 59 | sw | 18 | 18 | 36 |
| es | 29 | 30 | 59 | xh | 17 | 17 | 34 |
| fr | 18 | 21 | 39 | yo | 18 | 18 | 36 |

Roles in zip: `generated.wav` 190, `prompt.wav` 185, `reference.wav` 142,
`reference.flac` 44, `prompt.flac` 0. (Reference `.flac` originals are kept
for some languages while prompts appear wav-converted; this asymmetry is an
observation from the listing, not explained locally.)

### 1.4 Available fields in the diagnostic manifest

Per row (non-null counts over the 12 rows): `text`/`target_text`,
`used_ipa`, `prompt_text`, `prompt_audio_sha256`, `prompt_policy`,
`prompt_rights`, `reference_transcript`, `reference_source`, `seed`,
`speaker`, `language`, `category`, `capability`, `demo_group`, `demo_title`,
`disposition`, `selected_reason`, `selection_note`, `voice_label`,
`variant_label`, `generation_era` — 12/12. `prompt_ipa` — 12/12 superficially,
but the two Italian rows carry the literal string `"None"` (§2.4).
`recognised_ipa`, `recognised_per`, `recognised_source`, `asr_transcript` —
12/12. Structurally empty for all 12 rows: `frontend_id`, `ipa_route`,
`ipa_route_status`, `expected_ipa`, `checkpoint_label`, `contrast_pair`,
`hit_cap`, `reference_crop`, `disposition_reasons`, `source_failure_reasons`
(0/12 each). `held_out` 2/12, `prompt_speaker` 4/12.

Measures are rich but fallback-grade: `QC_REPORT.json` states STIT
`available: false`, calibration `FALLBACK_UNCALIBRATED (internal energy
measures, NOT STIT)`. `summary.by_role_verdict` over 12 rows:
`tts_completion:INCONCLUSIVE` 10 (all Arabic), `tts_completion:WARN` 2 (both
Italian), audio/prompt/reference QC PASS except 1 prompt WARN.
`measures.diagnostics_internal` carries, per role (generated / reference /
prompt_5s): duration, speech span, lead, trail, pause count (≥120 ms),
pause total/max, words-per-second rate, span RMS, F0 median, F0 range
(p10–p90 semitones), voiced frames — plus F0/energy contour correlations and
a generation record (duration_ratio, frames, hit_max_frames).

### 1.5 Exactly what local analysis is possible on this Mac

Verified by actual execution in this audit:

- ✔ Full manifest/JSONL arithmetic: row/language counts, field-presence and
  null audits, IPA character/token inventories, text-diacritic counts,
  cross-field consistency (prompt_text vs prompt_ipa vs audio hashes/durations).
- ✔ WAV header inspection (`wave` module) and waveform reads with
  `scipy.io.wavfile` + numpy: sample rate, duration, RMS/peak (demonstrated
  on Arabic generated wavs). `soundfile` 0.13.1 imports, so `.flac` (Italian
  prompt/reference) is readable in principle.
- ✔ Precomputed-measure analysis: every duration/F0/pause/rate statistic in
  §4 is recomputed from `diag_base78.jsonl` / manifest measures.
- ✔ `import torch` works (2.7.1, CPU only: `cuda.is_available() == False`);
  numpy 2.2.6, scipy 1.15.3, librosa 0.11.0 and `stit` (site-packages) all
  import. Import-only status: torch/librosa/stit functions were **not**
  exercised on audio here, and the local `stit` build is not verified against
  the pinned worker STIT revision — local STIT numbers would not be
  pin-equivalent evidence.
- ✘ Not possible / not attempted: any generation or training (GPU/worker
  only); reading the zip's internal manifest (listing-only constraint);
  worker-side pool files (`pool_receipt.json`, donor/replay JSONLs); human
  listening judgments; any recogniser scoring — and see §2.5: no locally
  available recogniser may serve as emphatic ground truth regardless.
  Energy-span/F0 re-measurement from waveforms is feasible locally with
  numpy (framing) but only RMS/duration were actually recomputed here; the
  rest is labelled import-feasible, not exercised.

## 2. Arabic audit (10 diagnostic rows = 6 unique texts)

### 2.1 IPA inventory in `used_ipa` (the IPA actually sent for generation)

Distinct characters across Arabic `used_ipa`: 28
(`a b d f h i j k l m n q r s t u w z ð ħ ʃ ʒ ʔ ʕ ː ˤ` + space + tie bar `͡`).

Per unique target text (row counts in brackets include `_altA/B` duplicates):

| unique text (demo group) | rows | emphatic tokens ˤ | ħ | ʕ | q | ː |
|---|---:|---|---:|---:|---:|---:|
| `common_voice_ar_25190608` | 3 | 0 | 1 | 0 | 1 | 5 |
| `common_voice_ar_19532641` | 1 | 0 | 1 | 0 | 1 | 2 |
| `common_voice_ar_24052986` | 3 | sˤ ×1 | 1 | 1 | 3 | 12 |
| `common_voice_ar_28272318` | 1 | tˤ ×1 | 0 | 1 | 2 | 9 |
| `common_voice_ar_32907365` | 1 | 0 | 0 | 1 | 1 | 3 |
| `common_voice_ar_24039826` | 1 | sˤ ×2 | 0 | 3 | 2 | 10 |
| **unique-text total (n=6)** | — | **4 tokens, 3/6 texts** | 3 tok, 3/6 | 6 tok, 4/6 | 10 tok, 6/6 | 41 tok |
| row total (n=10) | 10 | 6 tok, 5/10 rows | 7 tok, 7/10 rows | 8 tok, 6/10 rows | 18 tok, 10/10 | 75 tok, 10/10 |

Findings:

- **Emphatics are sparse and narrow**: only `sˤ` (ص, 3 unique-text tokens)
  and `tˤ` (ط, 1 token) ever occur. `dˤ` (ض) and `ðˤ` (ظ) occur **0 times**
  — and the source letters ض / ظ are absent from all 6 target texts
  (0/6), as is غ / `ɣ` (0/6). This is a coverage gap in the item set, not
  evidence about ض/ظ/غ realisation in either direction. ق (`q`) is in 6/6
  texts; ع (`ʕ`) in 4/6; ح (`ħ`) in 3/6; ص in 2/6; ط in 1/6.
- **No stress marks**: `ˈ`/`ˌ` count = 0 in all 10 Arabic `used_ipa` strings
  (contrast Italian: 9 primary-stress marks per row). Arabic stress is
  therefore entirely implicit in whatever produced these strings.
- **Vowel length / geminate `ː` is heavily used** (41 unique-text tokens;
  it conflates long vowels and geminates, e.g. `dːjaːr`, `ʔanːa`, `sˤːaː`).
  Whether each `ː` is correct is unverifiable locally (§2.3).
- `prompt_ipa` (10 rows, 6 unique strings): ˤ in 2 unique strings
  (`naʃiːtˤ`, `naħarasˤ`); `ɣ` occurs 0 times there too (prompt inventory
  uses `ʁ`, `χ` instead in two prompts).

### 2.2 Arabic-script diacritics in `target_text`

Counting combining marks U+064B–U+065F / U+0670 per unique text:
`24052986` is fully vocalised (30 diacritic characters: fatḥa, shadda,
kasra, sukūn…); `25190608` carries 1 kasra (…واستزِد), `19532641` 1 tanwīn
(حقاً); **`28272318`, `32907365`, `24039826` carry 0** — half the unique
texts are undiacritised. For those, every short vowel, geminate and
emphatic-vs-plain reading in `used_ipa` was guessed by an unrecorded
frontend (§2.3). Prompt texts are similarly mostly undiacritised
(only `24052986_altB` prompt, 10 marks, and `25190608_altA` prompt, 1 mark,
are vocalised). `reference_transcript == target_text` for 10/10 rows
(string equality of manifest fields; this does not audit the audio against
the text — `asr_transcript` differs from both, as expected for ASR output).

### 2.3 Frontend provenance: 0/10 complete — the "10 known rows" are all of them

Defining *complete frontend metadata* as non-null `frontend_id` +
`ipa_route` + `ipa_route_status` + `expected_ipa` (the binding provenance
fields in `AGENTS.md`):

- Arabic rows complete: **0/10 (0%)**; unique texts **0/6**. Pack-wide 0/12.
  The 10 diagnostic Arabic rows known to lack frontend metadata are not a
  subset — they are the entire Arabic diagnostic set. `used_ipa` strings
  exist for 10/10 rows, but with no frontend identity, version, route,
  table/rewrite hash or fallback status recorded, **no Arabic IPA string in
  this pack is auditable, reproducible or attributable** to a named frontend.
  The pack-level `identity.frontend_id` is prose ("true IPA per row
  (results.json ipa; sent IPA on each card)"), not a per-row route record.

### 2.4 Prompt pairing defect (quantified)

`prompt_ipa` is shared across rows whose `prompt_text` and prompt audio all
differ:

- `25190608` trio: one `prompt_ipa`
  (`ʔasaʔat faʔaħasan biː d͡ʒahadah`) paired with 3 distinct prompt texts
  (أسأت فأحسن بي جهده / تُصنع الجبنة من الحليب. / محمد وعيسى رسولا الله.)
  and 3 distinct prompt audios (durations 3.888 s / 4.344 s / 4.716 s).
- `24052986` trio: one `prompt_ipa` (`huː rad͡ʒal naʃiːtˤ`) paired with 3
  distinct prompt texts (هو رجل نشيط. / بشكل عام… / أَنْتَ رَجُلٌ طَيِّبٌ.)
  and distinct audios (3.420 s / 5.000 s / 3.348 s).

At most one row per trio can have a `prompt_ipa` matching its prompt text:
**at least 4/10 Arabic rows (`_altA`/`_altB` of both trios) have a
prompt_text/prompt_ipa/prompt-audio triple that is internally inconsistent**,
and the base rows' correctness is itself unverifiable (§2.3). Any
voice-clone comparison within these trios is confounded until the stale
field is identified (IPA vs text) from generation records on a worker.
Adjacent pack-wide symptom: both Italian rows carry `prompt_ipa` = the
literal string `"None"` — a stringified null passing presence checks — and
identical `prompt_text` for `pvLo`/`pvHi` (§4.2).

### 2.5 Recogniser constraint — no emphatic ground truth exists locally

Binding constraint (from `ARABIC_EVAL_RECEIPT.md` and verified in-pack):
**no recogniser that cannot emit emphatic units may be used as ground truth
for emphatic realisation.** Concretely, in this pack:

- `recognised_ipa` (zipa-small-crctc-500k, the pack's scorer) contains
  **zero** `ˤ`, `ħ`, `ʕ`, `q` tokens across all 10 Arabic rows; its distinct
  inventory is 26 plain symbols. PER-vs-`used_ipa` therefore mechanically
  penalises every emphatic/pharyngeal/uvular token in the target.
- The worker XLSR floor (`wav2vec2-xlsr-53-espeak-cv-ft`) likewise has no
  ˤ-bearing units (receipt: "S74-23 already established the XLSR/zipa floors
  are unevaluable for emphatics"); ZIPA-cr checkpoints on HF Hub ship no
  vocab/tokenizer/inference code, and emphatic coverage in their state
  dictionaries is unverified. Per the receipt, **human listening (owner
  ARZH-powered pack) remains the emphatic / emphasis-spread gate**, with
  XLSR-floor classes that *are* representable (ħ/ʕ, q, ː presence per
  S74-23) admissible only as a calibrated adjunct — note this pack's
  zipa-small output inventoriably lacks even ħ/ʕ/q, so pack zipa PER must
  not be substituted for that XLSR adjunct either.
- `ar_axes_from_zipa` in `diag_base78.jsonl` inherits the same floor:
  emphasis axis = 4 ref tokens / 4 errors deduplicated (6/6 per-row) —
  a recogniser-vocabulary artifact, **not** evidence that emphatics were
  misrealised. Long-vowel axis 19/36 errors and geminate 2/6 deduplicated
  are likewise under an uncalibrated recogniser; the pack itself labels all
  10 Arabic `tts_completion` verdicts `INCONCLUSIVE`
  (`uncalibrated_language_or_condition`, PER range 0.404–0.625).
- **Emphasis spread** (phonetic spreading of emphasis to neighbouring
  segments) has no field, measure or token anywhere in the pack manifests:
  not locally measurable from metadata; requires human gate (§5).

### 2.6 Arabic duration/measure availability

`measures` are complete (10/10) for duration, span, lead, trail, pauses,
rate, RMS, F0 median/range and contour correlations, per role. Generation
duration ratios (generated/reference) for the 10 rows:
0.692, 0.671, 0.776, 0.547, 0.709, 0.625, 0.709, 0.668, 1.111, 0.698 —
median ≈ 0.69, **9/10 generations shorter than reference** (only
`32907365` exceeds 1.0); `hit_max_frames` false 10/10. Caveat: top-level
`per`/`cer_vs_target`/`wer_vs_target` inside `diagnostics_internal` are null
0/10 non-null; usable ASR/PER numbers live in `gallery27_scores` alongside.
These are the same fallback (non-STIT) instruments as §1.4.

## 3. C2 coverage / supervision bias

### 3.1 Pool algebra (from `C2POOL_RECEIPT.md`, exact)

| pool | attempted | kept | kept % | rejected total |
|---|---:|---:|---:|---:|
| donor (Arabic, seed-23 subset 4000/10074 of `ar_donor/R1.jsonl`) | 4000 | 2541 | 63.5% | 1459 |
| replay (`replay_pvdeespt_trim.jsonl`, full) | 3021 | 2782 | 92.1% | 239 |
| total | 7021 | 5323 | 75.8% | 1698 = 1666 unmapped + 31 no_speech + 1 viterbi + 0 len_mismatch |

The receipt gives reject reasons only in aggregate. Per-pool unmapped counts
are nevertheless tightly bounded by arithmetic: donor unmapped ∈
[1666−239, 1459] = **[1427, 1459]**, i.e. **35.7–36.5% of all donor attempts**
and ≥97.8% of donor rejects; replay unmapped ∈ [207, 239] (6.9–7.9% of replay
attempts). The receipt's statement that "Arabic inventory gaps dominate
donor" is consistent with, and sharpened by, this bound. The kept donor pool
is therefore an **inventory-filtered subset**: every Arabic row whose IPA
contained a unit outside the label inventory was dropped fail-closed
(never repaired), so progress/ending supervision for exactly those units is
zero. *Which* units they were is **not enumerated in any local receipt**
(the worker-side `pool_receipt.json` / reject tally was not available on
this Mac) — naming specific dropped phones from local evidence would be
invention. Closing this requires the worker pool receipt or a reject-by-unit
tally before any C2 successor (§5).

### 3.2 Donor/replay asymmetry in supervision

- Kept-pool composition: donor 2541/5323 = 47.7%, replay 52.3%.
- Shootout sampling (receipt): 500 steps × batch 8 = 4000 draws/arm split
  **1000 donor : 3000 replay (25:75)** against a ~48:52 pool — each kept
  replay row is drawn ≈1.08 times per arm run vs ≈0.39 for donor rows
  (≈2.7× sampling intensity). Progress/ending supervision is thus
  replay-dominated (~75% of draws) even though the donor language is the
  acquisition target. (Draw counts are the receipt's; the per-row rates are
  arithmetic from them.)
- Ending-lane positives are thin in both pools (`acoustic_done`):
  donor mean 1.59/row, median 2.0, 94.1% of rows ≥1 → ≈150 kept donor rows
  (≈5.9%) carry **zero** ending positives; replay mean 1.69, median 2.0,
  96.4% ≥1 → ≈100 rows (≈3.6%) zero-positive. (Counts derived from the
  receipt's rounded percentages; approximate.) The preregistered degenerate
  rule (median < 2) was not triggered, but the lane is thin by the receipt's
  own wording.
- Replay per-language composition is **not stated in any local document**
  found (only the filename `replay_pvdeespt_trim.jsonl`); per-language replay
  supervision therefore cannot be quantified from Mac assets. This is a
  named LAN-side gap, not a detail to guess.

### 3.3 Battery evaluation coverage (`c2_battery.json`, arms A0/A1 @ 500 steps)

94 items × seeds {11, 29} = 188 generations/arm. Languages present:
cs, en, hi, it, rw, sw, xh, yo (12 items each except rw 10). **Arabic — the
donor language whose labels dominate the pool question — is absent from the
battery**, as are de/es/fr/pt. Trail>2 s rate and capped-trace rate per
language (counts from the JSON rows):

| lang | n/arm | A0 trail>2s | A0 capped | A1 trail>2s | A1 capped | A0 median dur_ratio |
|---|---:|---:|---:|---:|---:|---:|
| cs | 24 | 0.0% | 0 | 4.2% | 0 | 0.799 |
| en | 24 | 25.0% | 0 | 20.8% | 0 | 0.884 |
| hi | 24 | 4.2% | 0 | 4.2% | 0 | 0.895 |
| it | 24 | 0.0% | 0 | 0.0% | 0 | 0.853 |
| rw | 20 | 0.0% | 0 | 5.0% | 0 | 0.771 |
| sw | 24 | 25.0% | 0 | 25.0% | 0 | 0.819 |
| xh | 24 | 8.3% | 0 | 8.3% | 0 | 0.838 |
| yo | 24 | 50.0% | 4/24 (16.7%) | 37.5% | 3/24 (12.5%) | 1.018 |
| all | 188 | 27/188 (14.4%) | 4/188 | 25/188 (13.3%) | 3/188 | — |

All capped traces in both arms are Yoruba items. The rollout readout
(`C2_READOUT_RECEIPT.md`) already adjudicates A1−A0: trail>2s −1.06pp
CI95 [−4.26, +1.60] includes 0 → kill criterion (ii) fired, verdict NEGATIVE
for the tested form. The bias point is orthogonal and survives that verdict:
even a positive C2 result on this battery would have said nothing about
Arabic progress supervision, because (a) the donor language has no battery
items, (b) the kept Arabic pool is inventory-filtered (§3.1), and (c) the
replay languages supplying ~75% of draws are not enumerated locally (§3.2).
Any successor mechanism (M1 v2 per the readout) needs a battery that
includes the donor language and inventory-gap languages, plus a
reject-by-unit tally for the label builder.

## 4. Expressive timing (Italian) — what is measurable where

### 4.1 Evidence base

`expressive_meta.json`: target `it__13092_11418_000025`; slow prompt
`it__13092_11418_000011` ("10 words / 5 s" ⇒ 2.0 w/s); fast prompt
`it__13092_11418_000000` ("16 words / 5 s" ⇒ 3.2 w/s); panel
`gal27_expressive.jsonl` (2 rows). `diag_base78.jsonl` carries 10 Italian
rows (6 unique texts: 3863…, 7444… ×3 prompt variants, 8828… ×3,
13092…, 5014…, 1558…) with full per-role duration/span/pause/lead/trail/rate/F0/RMS.

Aggregates over the 10 Italian rows (min / median / max):

| measure | generated | reference | prompt_5s |
|---|---|---|---|
| duration_s | 7.60 / 8.76 / 10.24 | 10.00 / 10.05 / 10.10 | 5.0 (fixed) |
| span_s | 6.42 / 8.32 / 9.57 | 8.41 / 9.40 / 9.46 | 4.05 / 4.52 / 5.00 |
| pause_total_s | 0.12 / 0.74 / 1.30 | 0.44 / 1.09 / 1.49 | 0.00 / 0.27 / 0.60 |
| n_pauses ≥120 ms | 1 / 2 / 6 | 1 / 4 / 5 | 0 / 1 / 2 |
| rate_words_per_s | 2.31 / 2.83 / 3.81 | 1.98 / 2.44 / 3.38 | 3.80 / 5.11 / 7.09 |
| F0 range (st, p10–p90) | 2.49 / 4.67 / 15.75 | 5.87 / 8.81 / 11.26 | 2.85 / 8.27 / 15.82 |

Per-row generated/reference **total-duration ratios**: 0.998, 0.838, 0.822,
0.966, 0.760 (the expressive target), 0.950, 1.014, 0.879, 0.837, 0.858 —
9/10 below 1.0. The expressive target row in `diag_base78` (base prompt):
generated 7.60 s / span 6.415 s vs reference 10.0 s / 9.085 s (ratios 0.760
total, 0.706 span); pause total 0.92 s in 5 pauses (max 0.37) vs reference
1.22 s in 4 (max 0.53); rate 2.806 vs 1.981 w/s; F0 median near-identical
(160.0 vs 158.4 Hz) but F0 range narrower (6.71 vs 9.59 st).

Confounder to state plainly: all 10 Italian reference durations sit in
10.00–10.10 s, i.e. the reference side appears duration-capped/selected at
≈10 s while generated spans vary freely; duration ratios against a capped
reference are biased downward and must not be read as pure speaking-rate
effects without the reference-selection record (not in local evidence).

### 4.2 The diagnostic `pvLo`/`pvHi` pair does not encode the slow/fast manipulation

In the diagnostic manifest the two expressive rows
(`it__it__13092_11418_000025_pvLo/_pvHi`) have: identical `prompt_text`,
`prompt_ipa` = literal `"None"`, identical `generation_record`
(frames 95, duration_ratio 0.76 — the same record as the `diag_base78` base
row, although generated durations differ: 6.64 s vs 6.32 s vs reference
10.0 s; spans 5.495/5.555 vs 9.085 s; pause totals 0.40/0.60 vs 1.22 s;
rates 3.276/3.243 vs 1.981 w/s). Their manifest prompt rates (3.81 vs
3.875 w/s) also match neither each other as a slow/fast contrast nor the
`expressive_meta` 2.0/3.2 w/s characterisation. Whatever distinguishes
`pvLo` from `pvHi` lives in the prompt audio files / generation records
outside these manifest fields; **the slow/fast expressive manipulation is
not auditable from the diagnostic manifest** and the two rows must not be
cited as a verified rate-condition contrast. Likewise the identity block's
owner-listening note ("generated speech 6.16 s vs reference 9.06 s",
tenser/more aggressive impression) matches neither total durations
(6.32–6.64 / 10.0) nor spans (5.50–5.56 / 9.085) exactly; the identity block
itself labels it an unvalidated qualitative screen — treat as hypothesis,
not measurement.

### 4.3 Locally measurable vs LAN/human-only

Locally measurable (precomputed JSONL + WAV headers/RMS, all exercised
except waveform-level F0/pause re-derivation): duration/span ratios,
lead/trail, pause counts/totals/maxima, words-per-second rates, F0
median/range, RMS, energy/F0 contour correlations, and cross-instrument
consistency checks of exactly the kind in §4.2. LAN/human-only: generating
the slow/fast prompt conditions with verified prompt word-rates (prompt
transcript + alignment), calibrated STIT re-measurement under the pinned
worker revision, any new seeds/prompts, and all perceptual judgments
(tension, aggressiveness, expressiveness) — owner listening in the pack
identity is explicitly "qualitative and unvalidated — not MOS". The
temporal numbers above support a *rate/pause compression* description of
the tested generations; they do not by themselves establish an expressive
intent effect, a prompt-rate causal effect, or a defect (faster can be
correct for a faster prompt — which is precisely what §4.2 shows cannot be
verified from the manifest).

## 5. LAN-ready A/B design (text-level only — nothing executed here)

Question: how much of the Arabic emphatic/pharyngeal realisation gap is
frontend IPA error vs model/prompt limitation, and do explicit stress/length
marks move segmental identity or only timing? All thresholds below are
**proposed** values for the owner/coordinator to freeze in a preregistration
*before* any generation; they are not adopted gates.

### 5.1 Arms (same texts, same checkpoint, only the sent IPA string varies)

| arm | sent IPA | purpose |
|---|---|---|
| A — current | Archived `used_ipa` strings verbatim (e.g. the 6 unique strings in §2.1) | baseline reproduction |
| B — verified | Independently produced IPA (second frontend implementation *and* human-verified transcription of the vocalised text), adjudicated disagreements logged; per-row `frontend_id`, version/revision, route, table/rewrite hashes recorded | isolates frontend error |
| C — verified + explicit marks | B's segment string plus explicit primary-stress `ˈ` on every polysyllabic word and audited `ː` (length vs geminate distinguished in the record, same surface symbol only if the encoder requires it) | isolates stress/length marking effect |

Matched factors (identical across arms, hash-recorded): checkpoint file +
sha256 (one named shared checkpoint — do not reuse the unverifiable pack
provenance silently; record whatever checkpoint is chosen), prompt audio
file + sha256 per prompt, target text, reference audio, seed(s) (two seeds,
e.g. 11 and 29 as in prior batteries), cfg/temperature/n_steps/max_frames/
voice_sec (diagnostic values cfg 2.0, temp 0.3, steps 1, max 375, voice 5 s,
unless the preregistration changes them for all arms equally), generation
code revision deployed symmetrically with SHA-256 verification on both
workers. Prompt IPA is regenerated per prompt audio (fail-closed: literal
`"None"`, empty, or reused-across-prompts `prompt_ipa` rejects the row —
regression test for §2.4).

### 5.2 Panel (freeze item list + hashes before generation)

- Carry over the 6 unique diagnostic Arabic texts (deduplicated; triplicates
  become prompt variants, not independent items).
- **Add coverage the current set lacks** (selected by phonetic capacity, not
  volume): items containing ض `dˤ`, ظ `ðˤ`, غ `ɣ` (all 0/6 today, §2.1);
  matched emphatic/plain minimal frames for sˤ~s, tˤ~t, dˤ~d, ðˤ~ð in the
  same carrier contexts; long-vowel vs short-vowel and geminate vs singleton
  probes; at least one fully vocalised and one undiacritised version of the
  same items (diacritic sensitivity is a §2.2 confound in 3/6 current texts).
- Non-Arabic controls measured identically (timing endpoints: trail>2 s,
  capped rate, duration ratio) to detect global degradation; include Arabic
  itself in the temporal battery (absent from `c2_battery`, §3.3).
- Italian expressive sub-panel (separate preregistered question): the
  `13092_11418_000025` target × verified slow (2.0 w/s) / fast (3.2 w/s)
  prompts, with prompt word-rate verified from prompt transcript+alignment
  (not manifest prose), fixing §4.2.

### 5.3 Gates and success/failure criteria (proposed, to freeze)

1. **Provenance gate (fail-closed, pre-generation):** 100% rows carry
   frontend_id + route + route_status + hashes for target and prompt IPA;
   prompt_text/prompt_ipa/prompt-audio triples consistent (the §2.4 check
   automated); any failure blocks the arm, no silent fallback.
2. **Human emphatic gate (primary):** blinded, randomised-order listening by
   Arabic-competent listeners (owner ARZH-powered pack per
   `ARABIC_EVAL_RECEIPT.md`); forced-choice emphatic identification per
   target token (sˤ/tˤ/dˤ/ðˤ vs plain counterpart) plus a separate
   emphasis-spread judgment (spread present/absent per token context).
   Report target-token recall **and** twin false-alarm (plain tokens called
   emphatic), inter-rater agreement, paired by item across arms. Proposed
   success: B−A emphatic-token accuracy ≥ +10 pp with paired 95% CI excluding
   0, false-alarm not worse by >2 pp. **No recogniser score may substitute
   for this gate** (§2.5): zipa-small and XLSR-floor PER are inadmissible
   for ˤ classes; XLSR ħ/ʕ/q/ː presence may be reported only as a labelled
   acoustic adjunct, never merged into the emphatic verdict.
3. **Non-degradation gate:** non-emphatic control tokens, completeness
   (`hit_max_frames`, trail>2 s, capped rate) and duration-ratio distribution
   in B and C not worse than A beyond preregistered margins (proposed:
   trail>2s Δ ≤ +2 pp, caps Δ ≤ +1 pp, each with CI reported; interval
   containing 0 is inconclusive, not equivalence).
4. **Timing/stress gate (arm C):** primary endpoints span ratio, pause
   total/count, rate, F0 range on the Italian sub-panel and Arabic items;
   proposed success for a *timing* claim: C moves span/pause in the intended
   direction with paired CI excluding 0 **without** degrading gate 2/3. A
   C-only timing move with unchanged emphatic accuracy is a timing result,
   not a segmental-identity result — report as such.
5. **Failure interpretation (written in advance):** B≈A on gate 2 ⇒
   frontend IPA string differences of the tested kind are not the binding
   constraint for this checkpoint/prompts (not a universal "IPA doesn't
   matter" claim); B>A ⇒ archive `used_ipa` provenance (§2.3) was costing
   realisation, and all pack PER/emphasis numbers stay quarantined; human
   gate un-runnable (no qualified listeners) ⇒ emphatic question stays
   INCONCLUSIVE by design — fall back to ħ/ʕ/q/ː adjunct classes only and
   say so. Any arm with provenance-gate failure is excluded from scoring,
   not repaired post hoc.

Execution plumbing (per `AGENTS.md`, stated here so the design is LAN-ready):
entries via the queue + clone guard with substitution assertions, one-entry
smoke first, hash-verified symmetric deployment, readout on a worker,
listening pack via the canonical gallery generator. Budget: items × prompts
× arms × seeds generations + listener hours, costed in the preregistration
against the remaining GPU-hour envelope; no budget change is proposed here.

## 6. Top risks and NOT-verified items

Top risks, in order:

1. **Arabic IPA in the Dec27 pack is unattributable** (0/10 complete frontend
   metadata, §2.3) and **≥4/10 prompt pairings are internally inconsistent**
   (§2.4). Any conclusion drawn from pack Arabic rows about frontend quality,
   voice cloning (`_altA/B` trios), or PER is confounded until resolved.
2. **Emphatic claims currently have no valid instrument**: pack zipa PER and
   `ar_axes` emphasis (4/4 "errors" deduped) are vocabulary artifacts (§2.5);
   ض/ظ/غ are absent from the item set entirely (§2.1). Human gate or nothing.
3. **C2/M1 supervision bias is structural, not incidental**: inventory-filtered
   Arabic donor (63.5% kept, §3.1), 25:75 donor:replay draw asymmetry (§3.2),
   thin ending lane, and a battery with zero Arabic items (§3.3) — successor
   experiments can otherwise "pass" while never testing the donor language.
4. **Expressive slow/fast contrast is not encoded in the manifest** (§4.2) and
   Italian duration ratios are confounded by ≈10 s-capped references (§4.1);
   rate-compression descriptions must not be upgraded to causal/persona claims.
5. **Fallback instruments**: pack QC is explicitly non-STIT FALLBACK (§1.4);
   local `stit` import is not pin-verified (§1.5). Numbers are comparable
   within the pack, not calibrated absolutes.

NOT verified (no local evidence; do not cite this audit for these):

- Zip-internal manifest row counts/fields (listing-only constraint).
- Which specific IPA units drove the 1666 `reject_unmapped` (needs worker
  `pool_receipt.json` / reject-by-unit tally), and replay pool per-language
  composition (filename only).
- Whether base-row `prompt_ipa` (vs `prompt_text`) is the stale field in §2.4,
  or whether prompt audio matches either — needs worker generation records.
- Correctness of any individual `used_ipa` string (no frontend record).
- Waveform-level F0/pause re-measurement, STIT-pin equivalence, GPU behaviour
  of any kind, and all perceptual/expressive judgments (human/LAN only).
- The `pvLo`/`pvHi` manipulation actually applied at generation time
  (prompt audios differ on disk; manifest fields do not record how).

Method note: all counts in §§1–4 were produced by read-only local Python over
the manifests/JSONLs and WAV headers/waveforms; receipts were used only for
worker-side facts (pool sizes, draw counts, battery adjudication) and are
cited as such where used.



