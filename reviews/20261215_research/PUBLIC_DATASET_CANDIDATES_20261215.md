Verification date: 2026-12-15 — all licence, SHA, amount and split facts below come from the primary Hugging Face API / official project pages cited inside this report.

# Licence-clean speech datasets for UPB's phonetic gaps — verified shortlist

**Method / evidence rule.** `websearch` failed (HTTP 402) in this session, so all facts below come from `webfetch` of primary sources: Hugging Face API JSON (`https://huggingface.co/api/datasets/<id>` — licence tag, `sha`, `cardData`, splits, siblings) and official project pages (OpenSLR, HF raw READMEs). Licence strings are quoted exactly as returned. Checked 2026‑12‑15. Amounts are only what the primary page states; where a card states no hours/counts, I say so rather than importing textbook numbers. Several 2026‑dated HF uploads surfaced in search were treated as unverified provenance and mostly rejected (see end).

**Cross-cutting voice/consent caveat (applies to every candidate).** A CC/MIT licence settles copyright, not voice/personality rights. UPB's own rule still binds: corpus recordings are never redistributed as public voice prompts, speakers stay pseudonymous, no re-identification, and gated terms/consent scope must be recorded in the dataset receipt. This matters most for the 1–2‑speaker sets (Halabi, BibleTTS‑Hausa) — usable for phonetic acquisition, never as cloneable voice-prompt material without separate speaker consent.

**Gap key:** 1 pharyngealized/uvular · 2 ejective/implosive/breathy · 3 clicks · 4 tone · 5 retroflex · 6 nasal vowels · 7 front‑rounded vowels · 8 length/gemination

---

## Serious candidates (12 distinct datasets; mega‑dataset configs are distinct acquisitions)

### 1. `google/fleurs` — the breadth acquisition
- **Licence (exact):** `cc-by-4.0` · **sha:** `70bb2e84b976b7e960aa89f1c648e09c59f894dd` · gated: false
- **Verified at:** https://huggingface.co/api/datasets/google/fleurs
- **Languages/configs relevant here** (from the API `lang_id` enumeration): `ar_eg, he_il, am_et, ha_ng, ka_ge, gu_in, zu_za, yo_ng, ig_ng, vi_vn, th_th, cmn_hans_cn, yue_hant_hk, ta_in, ml_in, hi_in, fr_fr, pt_br, de_de, tr_tr, sv_se, da_dk, fi_fi, ja_jp, it_it` (+ ~80 more).
- **Amount/splits:** card states "Training sets have around 10 hours of supervision"; `all` config = train 271,798 / validation 34,452 / test 77,810 examples; per‑config train counts observed in API are ~2,100–3,400 utterances (e.g. `am_et` train 3,163, `ar_eg` 2,104, `cmn_hans_cn` 3,246). Splits per config: train/validation/test.
- **Speakers:** train speakers differ from dev/test speakers (card). No `speaker_id` feature (gender only) — speaker‑disjointness of a custom UPB split cannot be recovered from metadata alone; hold out `validation/test` as eval to avoid contamination.
- **Gaps filled:** 1 (`ar_eg` Egyptian pharyngealized/uvular; `he_il` uvulars /χ ʁ/ — modern Hebrew has largely lost pharyngeals/emphatics, so Hebrew value is uvular, not pharyngealized), 2 (`ka_ge` Georgian ejectives, `am_et`, `ha_ng`, `gu_in`), 3 (`zu_za` Zulu clicks c/q/x series — lexical‑frequency driven, not click‑balanced; count click tokens at receipt before claiming coverage), 4 (yo/ig/vi/th/cmn), 5 (ta/ml), 6 (fr/pt/hi), 7 (de/tr/sv/fi), 8 (fi/ja/it).

### 2. Mozilla Common Voice 22.0 — depth slices, with an access‑route warning
- **Licence (exact, mirror card):** `cc0-1.0` tag; README frontmatter `license: cc0-1.0`, "Licensing Information: Public Domain, CC‑0" · **sha (mirror):** `ae911de250fe9375d08e2daa2105b671d659d446`
- **Verified at:** https://huggingface.co/api/datasets/fsicoli/common_voice_22_0 and its raw README (example: `load_dataset("fsicoli/common_voice_22_0", "pt", split="train")`).
- **Critical caveat:** the *official* HF repos are now empty stubs — `mozilla-foundation/common_voice_17_0` (sha `11dc88355e899d1bf2df74f01b904a8544a17b33`, siblings = README only, usedStorage 0) states: *"Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective."* (https://huggingface.co/api/datasets/mozilla-foundation/common_voice_17_0). The `fsicoli` repo is explicitly an **unofficial** mirror downloaded from commonvoice.mozilla.org. Treat it as a locator: the authoritative acquisition/receipt must come via Mozilla/Data Collective with its terms pinned at download. **CONDITIONAL.**
- **Languages relevant here** (mirror frontmatter): `am, ar, da, de, fi, fr, ha, he, hi, ig, ja, ka, kab, ml, pt, quy` (Quechua Chanka), `ta, th, tr, vi, yo, zh, zgh` (Tamazight), `it`. **Notable absences from the card list: `zu` (Zulu) and `gu` (Gujarati)** — do not plan on CV for clicks or Gujarati; the README text list also mentions Swedish while frontmatter omits `sv` (discrepancy to resolve at receipt).
- **Amount/splits:** per‑language configs; the fetched README states no per‑language hours — validated hours per config must be read from the pinned release at acquisition. Crowdsourced prompted read speech, hashed `client_id`, self‑reported demographics.
- **Gaps filled:** 1 (`ar, kab, zgh, he` multi‑speaker — the only multi‑speaker Kabyle/Tamazight route), 2 (`ka` ejectives, `am, ha`, **`quy` Quechua ejectives/aspirates — no FLEURS config exists**), 4 (yo/ig/vi/th/zh depth beyond FLEURS), 5 (ta/ml), 6 (fr/pt/hi), 7 (de/tr/fi), 8 (fi/ja).

### 3. `ai4bharat/IndicVoices` — retroflex + breathy + nasal, at scale
- **Licence (exact):** `cc-by-4.0` · **sha:** `c96f9088f138cf89d419da7e8e643e1f05c00a87` · **gated: auto** (HF terms acceptance required — record it)
- **Verified at:** https://huggingface.co/api/datasets/ai4bharat/IndicVoices
- **Amount:** card states 23.7K hours total (read 8% / extempore 76% / conversational 15%), 11.2K hours transcribed (Dec‑2025 update), 51K speakers, 22 languages. Relevant configs (train/valid examples): `gujarati` 216,331 / 2,970 · `hindi` 445,160 / 5,530 · `malayalam` 339,508 / 4,524 · `tamil` 422,963 / 5,276.
- **Gaps filled:** 5 (ta/ml retroflex stops/nasals/liquids, huge multi‑speaker spontaneous speech), 2 (`gu` breathy‑voiced series /bʱ dʱ ɟʱ ɡʱ/ and murmured vowels; hi breathy stops), 6 (hi nasalization — contextual, not a phonemic nasal‑vowel inventory). This is the cleanest large source for Gujarati since CV22 lacks `gu`.
- **Caveat:** spontaneous/extempore majority — transcripts are human but registers/noise are far wider than read corpora; QC with STIT instruments at receipt, and expect to filter. Speaker/demographic metadata is present (`speaker_id, gender, age_group, district…`).

### 4. `ai4bharat/indicvoices_r` — cleaned read subset of the above
- **Licence (exact):** `cc-by-4.0` · **sha:** `5f4495c91d500742a58d1be2ab07d77f73c0acf8` · gated: auto
- **Verified at:** https://huggingface.co/api/datasets/ai4bharat/indicvoices_r
- **Amount:** card states 1,704 hours, 10,496 speakers, 22 languages, 48 kHz. Splits train/test. Relevant train examples: `Tamil` 39,292 · `Malayalam` 31,106 · `Hindi` 26,318 · **`Gujarati` only 1,129 train examples** (vs 216k in IndicVoices proper).
- **Use:** only where clean, TTS‑grade read speech is wanted (ta/ml/hi). For Gujarati breathy coverage use #3, not this. Redundant with #3 otherwise — do not acquire both by default.

### 5. `facebook/multilingual_librispeech` (MLS) — depth for gaps 6/7/8
- **Licence (exact):** `cc-by-4.0` · **sha:** `2e83e61823b4c47dcbcb1980bb88601274127609`
- **Verified at:** https://huggingface.co/api/datasets/facebook/multilingual_librispeech
- **Amount/splits** (API `dataset_info`, per language: train/dev/test + 1‑hour/9‑hour sub‑splits): `german` train 469,942 ex · `french` 258,213 · `portuguese` 37,533 · `italian` 59,623 · `dutch` 374,287. LibriVox read audiobooks, `speaker_id/chapter_id` present.
- **Gaps filled:** 7 (`de` /y ø ʏ œ/ at depth), 6 (`fr` phonemic nasal vowels, `pt` nasal vowels/diphthongs), 8 (`it` gemination volume beyond the current anchor). Low priority gaps, but cheapest depth in the list.

### 6. `halabi2016/arabic_speech_corpus` — highest phonetic density for gap 1
- **Licence (exact):** `cc-by-4.0` · **sha:** `a66b1d6ba1c5cc79570bffcd4d83b9ce566db2b4`
- **Verified at:** https://huggingface.co/api/datasets/halabi2016/arabic_speech_corpus (+ raw README)
- **Amount/splits:** train 1,813 / test 100 utterances, 48 kHz, download_size 1,192,302,846 bytes. Hours not stated on card. Features include **`phonetic` and `orthographic` transcriptions** — rare and directly usable for phonetic‑identity work.
- **Speakers/consent (from card):** **one** anonymous voice talent (Damascus/formal Arabic), who "agreed in writing for their voice to be used in speech technologies as long as they stay anonymous"; card instructs not to attempt speaker identification. Corpus was diphone‑greedy‑selected and includes computationally generated non‑sense utterances to cover missing diphones.
- **Gaps filled:** 1 (pharyngealized /sˤ dˤ tˤ ðˤ/, pharyngeals /ʕ ħ/, uvulars /q χ ʁ/ — the only phonetically‑annotated source here), 8 (shadda gemination, visible in the phonetic field). Single speaker caps speaker‑generality; never use this voice as a prompt/clone.

### 7. `snapwre/amharic-speech` — cleanest gap‑2 depth source
- **Licence (exact):** `cc-by-4.0` (README: "Audio: CC BY 4.0. Contributors granted Dataset.ET a perpetual, irrevocable, worldwide, royalty‑free licence to publish…") · **sha:** `4861d6445842ad365e8a3cd29025bb401b7b37e7`
- **Verified at:** https://huggingface.co/api/datasets/snapwre/amharic-speech and raw README
- **Amount/splits:** **51.547 hours · 16,866 clips · 493 speakers · 15,443 prompts**; splits are **speaker‑disjoint and prompt‑disjoint** (train 13,792 clips/42.126 h/360 speakers; validation 1,526/28 spk; test 1,548/105 spk).
- **Speakers/consent:** explicit open‑dataset consent stated; salted speaker IDs, k‑anonymity ≥5 on demographics, PII‑scanned prompts. Stated biases: 68.6% male clips, 78.2% age 18–24, Addis‑Ababa‑heavy, Telegram‑Opus origin, read (not conversational) speech, imperfect peer validation with acoustic screening on top.
- **Gap filled:** 2 (Amharic ejectives /pʼ tʼ tʃʼ kʼ/ with 493 speakers — far beyond the FLEURS `am_et` slice). Exemplary consent/provenance documentation; provenance audit still required at receipt (2026 release).

### 8. `CLEAR-Global/BibleTTS-Hausa` — implosive depth, heavily caveated · CONDITIONAL
- **Licence (exact):** `cc-by-sa-4.0` · **sha:** `8b0c54c3e313437ce786e83979866f85c9025a31`
- **Verified at:** https://huggingface.co/api/datasets/CLEAR-Global/BibleTTS-Hausa
- **Amount/splits:** card states 101.5 hours, 43,405 clips, 24 kHz; configs `read` with train/dev/test/other splits (counts not in API `dataset_info`).
- **Caveats:** **two speakers only**, Bible‑narration domain, ShareAlike encumbrance on redistribution of adapted corpus material (keep quarantined; model‑weight implications need a licence decision before training‑data release). The older mirror `vpetukhov/bible_tts_hausa` (86.6 h, 40,603 verses, same `cc-by-sa-4.0` tag) is superseded by this CLEAR‑Global/Masakhane release — prefer CLEAR if used at all.
- **Gap filled:** 2 (Hausa implosives /ɓ ɗ/ and /kʼ/ in Boko orthography), at a depth no other clean source offers; speaker/domain narrowness limits backbone value.

### 9. OpenSLR SLR86 — Yoruba tone, Google volunteer corpus · CONDITIONAL (SA)
- **Licence (exact, page):** "Attribution‑ShareAlike 4.0 International" (= CC BY‑SA 4.0), © Google 2018–2020
- **Verified at:** https://www.openslr.org/86/
- **Amount:** page lists `yo_ng_female.zip` [462M] + `yo_ng_male.zip` [445M] with `line_index_female/male.tsv`; utterance/speaker counts are **not stated on the OpenSLR page** (a 2026 HF mirror claims 2,804 utterances/30 speakers — unverified secondary claim, do not budget on it). No official splits — build a speaker‑disjoint split at receipt.
- **Gap filled:** 4 (Yoruba lexical tone; volunteer read sentences, manually quality‑checked). ShareAlike quarantine as with #8. Marginal over FLEURS `yo_ng` + CV `yo` unless tone‑marked density is specifically needed.

### 10. `issai/Turkish_Speech_Corpus` — front‑rounded depth
- **Licence (exact):** `mit` · **sha:** `d79ea01392882322e8f46657cb635236af25b6d4`
- **Verified at:** https://huggingface.co/api/datasets/issai/Turkish_Speech_Corpus (+ raw README)
- **Amount/splits:** card states **218.2 hours, 186,171 utterances**, single tarball `ISSAI_TSC_218.tar.gz` (~21 GB usedStorage). **No splits, speaker counts, or consent/speaker metadata stated on the card** — receipt audit must establish speaker‑disjointness before any eval use.
- **Gap filled:** 7 (Turkish /y ø/ in large multi‑speaker ASR speech; complements FLEURS `tr_tr` and CV `tr`).

### 11. `boffire/kabyle-ljspeech-22khz` — tempting Kabyle volume · DOWNGRADED
- **Licence (exact on card):** `cc0-1.0` · **sha:** `f090699d05791ce3f0d9cbd744fc7521fbbd977e`
- **Verified at:** https://huggingface.co/api/datasets/boffire/kabyle-ljspeech-22khz and raw README
- **Amount:** 59,462 utterances, ~38–45 h (card: ~40 h), 22,050 Hz, LJSpeech format, no splits.
- **Why downgraded:** the README itself states sources are Mozilla Common Voice **and Tatoeba**, audio may be "synthetic or cleaned", and licences are only "typically CC0 1.0 or CC‑BY 4.0 — users should verify the specific licenses… for commercial purposes". Card‑level `cc0-1.0` is therefore not a clean provenance claim, and any synthetic subset would pollute a real‑speech backbone. Usable only after per‑utterance source/licence/synthetic audit separates verified real CV speech (which makes it largely redundant with #2 `kab`).
- **Gap filled if cleared:** 1 (Kabyle pharyngealized consonants, uvulars).

### 12. AISHELL‑1 (OpenSLR SLR33) — Mandarin tone depth · DOWNGRADED on licence ambiguity
- **Licence (exact, page):** "Apache License v.2.0" — **but the same page states "The data is free for academic use."**
- **Verified at:** https://www.openslr.org/33/
- **Amount:** page lists `data_aishell.tgz` [15G] + resources; 400 recording participants, 16 kHz; hours not stated on the fetched page. Splits must be taken from corpus resources at download (not stated on page).
- **Disposition:** the Apache label vs academic‑use text is an unresolved commercial‑use ambiguity. Do not acquire for commercial training until the rights holder's terms are clarified in writing; FLEURS `cmn_hans_cn` + CV `zh` (#1/#2) already cover gap 4 cleanly. THCHS‑30 (SLR18, https://www.openslr.org/18/) has the identical pattern ("Apache License v.2.0" vs "totally free to academic users") and is downgraded for the same reason.

---

## Ranked shortlist — top 8 by marginal phonetic value per acquisition effort

Effort = access friction + licence/provenance audit burden + download/QC cost. Value = gap priority × speaker diversity × depth beyond what FLEURS slices already give.

1. **`google/fleurs` slices** (`zu_za, ka_ge, ar_eg, he_il, am/hi/gu/ta/ml/fr/pt/de/tr/sv/fi/ja, yo/ig/vi/th/cmn`) — one clean CC‑BY licence, immediate download, speaker‑disjoint splits, and it is the *only* verified clean route for Zulu clicks (#3) and Georgian ejectives at any depth, plus first coverage of every gap. Hold `test` out as eval.
2. **`ai4bharat/IndicVoices`** — one gated‑auto acceptance buys order‑of‑magnitude depth for gaps 5 + 2 (Gujarati breathy) + 6, multi‑speaker and spontaneous (matches UPB's real‑speech need). Effort is the gated terms + QC filtering, not licence risk.
3. **`snapwre/amharic-speech`** — direct Parquet, exemplary consent record, speaker+prompt‑disjoint splits; 51.5 h/493 speakers of ejectives is the best value/effort ratio of any single‑language set here.
4. **`halabi2016/arabic_speech_corpus`** — tiny, immediate, and uniquely phonetically annotated; highest gap‑1 density per hour in the list despite one speaker. Acquire for phonetic acquisition/probing, not for speaker generality.
5. **Common Voice 22.0 slices via Mozilla/Data Collective** (`ka, quy, kab, zgh, yo, ig, vi, th, zh, fi, ja, de, tr`) — the depth/multi‑speaker layer FLEURS lacks, and the only routes to Quechua ejectives and Tamazight/Kabyle. Ranked below the direct downloads solely because the official HF route was withdrawn (Oct 2025) — budget the Data Collective terms audit; the `fsicoli` mirror is a locator, not the authority.
6. **`facebook/multilingual_librispeech`** (`de, fr, pt, it`) — streaming‑friendly CC‑BY depth for gaps 6/7/8; lower rank only because those gaps are lower priority and partially covered by #1/#5.
7. **`issai/Turkish_Speech_Corpus`** — one 218 h MIT download for gap‑7 depth; ranked here because its card states no splits/speaker metadata — cheap to acquire, moderate receipt‑audit cost.
8. **`CLEAR-Global/BibleTTS-Hausa`** (conditional, SA‑quarantined) — the only deep implosive source; two speakers + Bible domain + ShareAlike cap its marginal value, so it follows the clean multi‑speaker options. Drop entirely if SA‑on‑training‑data is unacceptable; FLEURS `ha_ng` + CV `ha` remain the fallback.

*Not shortlisted:* IndicVoices‑R (subset redundancy; use only for clean ta/ml/hi read speech), SLR86 Yoruba (SA, small, duplicative of #1/#5 tone coverage), Kabyle `boffire` (audit burden > marginal value over CV `kab`), AISHELL‑1/THCHS‑30 (licence ambiguity).

---

## Tempting but rejected / downgraded (rejecting fact given)

- **`facebook/mms_lab` / MMS family (incl. `facebook/mms-1b-all`)** — would cover Kabyle, Quechua, Zulu, Hebrew and most gap languages at once. Rejected: model API states licence `cc-by-nc-4.0` (sha `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`, https://huggingface.co/api/models/facebook/mms-1b-all) and the lab dataset API returned 401 (gated) in this check. Non‑commercial = excluded for commercial training.
- **`Arabic-STT/kejue-common-voice`** — 7,732,647 clips / ~11,920 h, 21 dialect configs, perfect gap‑1 fit on paper. Rejected: licence `other`, gated manual, gated prompt states *"use it for research only"* (https://huggingface.co/api/datasets/Arabic-STT/kejue-common-voice).
- **OpenSLR SLR100 Multilingual TEDx** — fr/pt/de/ar/it at scale. Rejected: licence on page is "Creative Commons Attribution‑NonCommercial‑NoDerivs 4.0 (CC BY‑NC‑ND 4.0)" (https://www.openslr.org/100/).
- **Hebrew scraped sets** (`imvladikon/hebrew_speech_kan`, `…_coursera`, `…_campus` — the latter card: subtitles "scraped from the Campus website… aligned", 152 h) — no licence tag returned by the API and no consent/provenance chain. Rejected as unlicenced scrapes; FLEURS `he_il` is the clean Hebrew route.
- **"Pooled" 2026 repackagings** — `Professor/yoruba-speech-data` (~1,039 h), `Professor/igbo-speech-data` (~930 h), `Professor/hausa-speech-data` (~683 h) all carry licence `other` with no per‑source licence map in the API search record; `michsethowusu/yoruba-speech-text-parallel` claims CC‑BY‑4.0 for 1,647,022 pairs and `suleiman2003/unified-hausa-speech` claims `apache-2.0` over six pooled collections, likewise without a verifiable per‑source chain. Rejected/downgraded: pooled hours inherit the *most restrictive* upstream licence; until a source‑by‑source map is published these are not authoritative, whatever the headline tag says.
- **Japanese length sets (JSUT/JSSS/CSS10/JVS mirrors)** — HF re‑uploads carry inconsistent tags (`apache-2.0` on some CSS10 re‑packs vs `cc-by-nc-nd-4.0` on the combined JSUT/JSSS/CSS10 mirror `vumichien/common_voice_large_jsut_jsss_css10`, sha `fe2b27aeec9a4e74e359082a9a5c2f40ad151d180`… i.e. `fe2b27aeec9a4e74e359082a9a5c2f40ad111180`). No single primary licence verified → do not use; gap 8 for Japanese is covered cleanly by FLEURS `ja_jp` + CV `ja`.
- **`Speech-data/Swedish-Speech-Dataset` (162 h) and `Speech-data/Finnish-Speech-Dataset` (181 h)** — both tagged `cc-by-nc-nd-4.0`. Rejected (NC‑ND).
- **`IbrahimSalah/The_Arabic_News_speech_Corpus_Dataset`** (15 h MSA) — licence `cc-by-nc-4.0` in API record. Rejected (NC).
- **`SilencioNetwork/*-speech-transcribed`** (ha/yo/ig spontaneous sets) — `cc-by-nc-4.0` tags, and tiny (≤0.53 h each). Rejected (NC + negligible volume).
- **`labari-voice/igbo-speech-nigeria`** and **`SpeechDataAI/*-conversational-speech`** (sv/fi) — card‑only HF repos; audio "licensed commercially… isn't hosted on Hugging Face" / "Proprietary… under contract". Not public datasets; procurement routes only, terms/price not public — excluded from a public‑source shortlist.
- **!Xóõ / Naro clicks (gap 3 beyond Zulu)** — no licence‑verifiable public corpus located: HF API search for `naro` returns only unrelated Japanese *Narou* text corpora. This gap remains **open**; closing it needs commissioned/partnership collection with explicit community consent and licensing, not a download.
- **THCHS‑30 (SLR18)** — downgraded with AISHELL‑1: page licence "Apache License v.2.0" contradicted by "totally free to academic users" (https://www.openslr.org/18/).

**Residual unknowns to pin at acquisition (receipt‑blocking):** CV per‑language validated hours and the Data Collective terms replacing the withdrawn HF repos; FLEURS per‑config hours/speaker counts for `zu_za/ka_ge/he_il` (API gives examples, not hours); IndicVoices gated‑terms text; TSC speaker/split metadata; SLR86 utterance counts; BibleTTS‑Hausa per‑split counts. None of these gaps blocks the top‑8 order above, but each must be recorded in the dataset receipt before the data is authoritative.
