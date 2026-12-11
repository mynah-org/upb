# Arabic donor corpus for U6 / U7 (2026-12-04, worker A, CPU only)

Scope: search, download, label and audit an Arabic second donor for q ħ ʕ and the emphatics (next to Kabyle K1), and
run roadmap U6 (do the Kabyle probes work on native non-Kabyle voices?) together with a label-accuracy check.
No training, no queue entries, no GPU. Evidence labels: MEASURED / DOCUMENTED-ONLY / NOT VERIFIED.

Worker A paths: data `~/disk/ft-audio/ar_donor_20261204/`, code and reports `~/fable-upb-staging/regression/ar_donor/`.

## 1. Decision: Common Voice 17 Arabic (CC0) as the donor; FLEURS ar_eg and MASC only as realisation checks

| corpus | licence (evidence) | hours / speakers | dialect, transcript | access | role here |
|---|---|---|---|---|---|
| **Common Voice 17.0 ar** (`fixie-ai/common_voice_17_0`, rev `34f78a4`) | CC0-1.0 (DOCUMENTED-ONLY: Mozilla Common Voice releases are CC0; HF copies tagged cc0-1.0; the mirror card states no licence field). Mozilla's original HF cards add a gate "do not try to identify speakers": we follow it | train 32.3 h / 23 spk, validation 12.8 h / 61 spk, test 12.6 h / 970 spk (MEASURED, after decoding) | read MSA sentences by speakers of unknown dialect (accent field filled on < 2 % of rows: MSA, Egyptian, Saudi, Syrian, North African). 27 % of train rows fully vowelled (tashkeel), 73 % not | ungated mirror, no token used | **donor** (train + held-out) |
| FLEURS ar_eg (`google/fleurs`) | CC-BY-4.0 (HF card licence field, MEASURED via the HF API) | train 4.6 h, dev 0.7 h, test 1.0 h; **no speaker ids** (tsv has gender only) | Egyptian-locale readers of MSA text, unvowelled | ungated, already on disk (AR-A1) | realisation check only (speakers unknown, 16 kHz) |
| MASC (`pain/MASC` @99bfbcb) | CC-BY-4.0 (HF card + IEEE DataPort page: "Creative Commons Attribution"); card gate prompt: do not identify speakers | ~1000 h, 700+ YouTube channels; speaker = video, **not a person**; 3 of 8 train shards + test already on disk (AR-A2, 32 GB) | multi-dialect but the per-channel dialect/country metadata (`*_meta.csv`) is only on IEEE DataPort (login needed: NOT downloaded); HF transcripts normalised (no ة, no hamza) | ungated on HF | exploratory realisation check only (300 test-clean clips) |
| ClArTTS | CC-BY-4.0 on the HF card, project page CC badge, paper "for research purposes" (DOCUMENTED-ONLY) | ~12 h, 1 male speaker, Classical Arabic, LibriVox audio | vowelled | HF, ungated | not downloaded; single-speaker quality anchor only if wanted |
| Arabic Speech Corpus (Halabi) | **conflicting**: site footer CC-BY-4.0, ELRA "CC-BY or VAR", Oxford Text Archive CC-BY-NC-SA 3.0, Wikipedia NC-SA 4.0 | ~4 h, 1 speaker (Levantine-accented MSA), fully vowelled + phonetic | | | not downloaded: licence unclear (flag) |
| SADA (Saudi broadcast) | CC-BY-NC-SA-4.0 on IEEE DataPort; HF mirror card internally inconsistent | ~667 h, Saudi dialects | | Kaggle / DataPort | rejected: non-commercial |
| Casablanca (multi-dialect) | CC-BY-NC-ND-4.0 (HF card) | | 8 dialects | | rejected: NC-ND |
| QASR / MGB-2 (Al Jazeera) | "other", gated on HF; licence agreement with the provider | 2000 h / 1200 h | news, multi-dialect | gated, terms not accepted | rejected: restrictive, gated |

Why CV17-ar: the only CC0 Arabic corpus with many speakers; same source and recording conditions as Kabyle K1
(cv17-train / cv17-test), so the redundancy arms differ by language, not by corpus type. Its dialect cannot be
controlled (read MSA by mostly unlabelled speakers): "two dialects" (roadmap U7) is **not** achievable with
permissive data on hand; see §6.

## 2. What is on worker A (reuse first)

| path | content | status |
|---|---|---|
| `~/ft/data/ar_a0/cv_ar_train_{0..7}.parquet` | CV17-ar train, original mp3 bytes + client_id (AR-A0) | reused read-only (audio re-decoded at native rate) |
| `~/ft/data/ar_a1/cv_ar_test_0.parquet`, `fleurs_ar_eg_{train,dev}.tsv` | CV17-ar test shard 0, FLEURS tsvs | reused read-only |
| `~/disk/ft-audio/ar_a1/{cv,fleurs}` | 16 kHz wavs of AR-A1 (CV train, FLEURS train+dev) | FLEURS train wavs referenced read-only; CV 16 kHz wavs NOT used (band-limited) |
| `~/ft/audio/ar_a2/{masc,eval}` | MASC shards 01-03 + test (16 kHz), FLEURS / CV test eval wavs | MASC test-clean + FLEURS test referenced read-only |
| `~/mynah-s2s/hf-cache/datasets--fsicoli--common_voice_17_0` | et cs ru tr only | **no Arabic** |

Downloaded (2026-12-04, ~0.5 GB, ~6 min, no token): CV17-ar test shards 1-7 and validation shards 0-7 (fixie-ai
mirror, rev `34f78a4`, the AR-A1 revision) → `raw/cv17_ar/`; MASC transcript CSVs + README (rev `99bfbcb`) →
`raw/masc_meta/`. Decoded audio: `wav/cv17/*.wav` (mono PCM16, native 32 / 48 kHz; source is lossy mp3, as for
Kabyle). Total directory 15 GB.

## 3. G2P (`regression/ar_donor/ar_g2p.py`, ours, deterministic; selftest PASS)

- Conventions = Kabyle labels: ق q, ح ħ, ع ʕ, ص sˤ, ض dˤ, ط tˤ, ظ ðˤ, خ χ, غ ʁ, ج d͡ʒ, shadda → ː, sun-letter
  assimilation of the article (al-ʃːams), pausal tanween. Tokenizer (hf_v3, from `kab_acq/tokenizer_coverage.json`):
  ħ ʕ q χ ʁ have own tokens; emphatics = plain + `ˤ` token (untrained in Mixed23); `dˤ` = `▁d` + `ˤ`. No byte fallback.
- The script writes every target and twin consonant, so consonant labels are orthographically certain for an MSA
  reading (MEASURED: STIT inventory finds no unexplained excess; every "more sˤ than ص" etc. finding is a geminate
  counted twice by STIT, 100 % explained, checked word by word).
- Vowels are NOT reliable without tashkeel: unwritten short vowels default to "a" with flag `vowel_guess`; و / ي read as
  long vowels without a preceding damma / kasra get `mater_guess`; also flags `wasl`, `ta_marbuta`, `jim_dialect`.
  Rows carry `vowels: written|guessed`. Only 22.7 % of the donor training rows (10,356 rows, 13.2 h, 159 speakers)
  have every vowel written.
- espeak-ng is not installed on worker A (only legacy `espeak` without Arabic), so no espeak comparison.
- Dialect caveat (DOCUMENTED-ONLY, S1-S3 in `ar_orthography_rules.json`): ق = q in MSA reading but ʔ in urban
  Egyptian / Levantine speech and ɡ in Gulf / Iraqi / Sudanese / Bedouin speech; ج = ɡ (Egypt), ʒ (Levant,
  Maghreb); ض / ظ merge as ðˤ in many Gulf / Iraqi / Bedouin varieties; ث ذ ظ → t d dˤ / s z zˤ in Egyptian and
  Levantine. Labels encode MSA; the realisation is measured in §5, not assumed.
- Segmenter check (MEASURED): `stit.ctc_tail.expected_phones` keeps all 62 labelled phones apart (PASS); the
  campaign's `upb_iface.ipa.phone_string` collapses 8 emphatic contrasts (26,025 tokens: tˤ→t, dˤ→d, sˤ→s, ðˤ→ð)
  = FAIL, the known defect already documented for Kabyle; never score emphatics through it.

## 4. STIT audit (STIT integration 06ba2d8 copied to `regression/ar_donor/stit_06ba2d8/`; lab copy lacks training-contract / coverage-loss)

### 4.1 scan (all built rows, 51,894 files, 64.4 h; `stit/scan_pool/`)

| corpus | rows | h | SNR p50 dB | active level p50 dBFS | speech share p50 | near-silent | clipped | low SNR | silent | quiet | long lead / trail |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cv17-train | 28,365 | 32.3 | 67.7 | −17.4 | .61 | 8 | 0 | 29 | 2 | 343 | 3064 / 1618 |
| cv17-validation | 10,468 | 12.8 | 63.0 | −18.3 | .60 | 51 | 0 | 23 | 2 | 323 | 1461 / 1524 |
| cv17-test | 10,464 | 12.6 | 54.5 | −18.8 | .58 | 14 | 32 | 58 | 4 | 561 | 1320 / 2402 |
| fleurs-ar_eg train / dev / test | 1693 / 250 / 354 | 4.6 / .7 / 1.0 | 34–37 | −27 to −29 | .76–.78 | 170 / 0 / 0 | 0 | 2 / 0 / 0 | 1 / 0 / 0 | 531 / 91 / 114 | |
| masc-test-clean | 300 | .35 | 29.6 | −21.2 | .94 | 0 | 2 | 15 | 0 | 11 | |

Filter = the Kabyle rule (`kab_quality.py`): drop near_silent, clipped, low_snr (+ silent); keep quiet, low speech
share, long lead / trail (trimming can repair them). Removed 203 CV rows.

### 4.2 split, duplicates, speakers (`ar_split.py`, `manifests/split_stats.json`)

- CV splits are speaker-disjoint (MEASURED: 0 shared speakers between train / validation / test).
- Exact duplicate audio (sha1 of mp3 bytes): 0. Same speaker + same text: 24 rows removed.
- Held-out: 200 CV17-test speakers (≥ 3 passing rows, chosen by salted hash). Training rows sharing a sentence with
  the held-out set removed (289). Speakers with a single row removed (186 speakers; no independent prompt).
- coverage-loss (pool → train_full + held-out): 57.75 → 57.00 unique h, 1054 → 857 speakers, no phone / contrast
  lost: PASS.

### 4.3 training-contract (`--policy backbone`, prompt = another same-speaker recording with a different sentence)

All three manifests: relation independent_same_speaker 100 %, speaker PASS, integrity PASS, overlap 0 → **WARNING**
only from the transcript-rate heuristic (train_k1match 875 rows, eval 119, train_full 4442 rows with transcript
units per second far from the median: slow readers or long pauses, or a wrong transcript: NOT VERIFIED, listen to
`export-worst` before training).

### 4.4 inventory / atlas (labels only; acoustic exposure not verified)

Unflagged label tokens per manifest (MEASURED, `stats_*.json`; atlas `stit/atlas_*.json` gives the same phones, all
single-language "ar", acoustic not_verified):

| set | rows | h | spk | q | ħ | ʕ | sˤ | dˤ | tˤ | ðˤ | χ | ʁ | k | h | s | d | t | ð |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar_train_full | 45,695 | 53.5 | 657 | 24,139 | 18,649 | 34,799 | 8,901 | 6,553 | 7,773 | 2,798 | 8,371 | 5,068 | 32,409 | 40,653 | 26,060 | 27,745 | 42,273 | 13,344 |
| ar_train_k1match | 8,421 | 10.0 | 657 | 4,039 | 3,361 | 5,811 | 1,519 | 1,161 | 1,512 | 458 | 1,408 | 888 | 5,615 | 6,339 | 4,350 | 5,099 | 7,848 | 2,121 |
| ar_eval (≤ 8 / spk) | 1,227 | 1.5 | 200 | 580 | 481 | 798 | 214 | 158 | 217 | 67 | 240 | 141 | 819 | 876 | 626 | 729 | 1,055 | 299 |
| ar_heldout_all | 2,900 | 3.5 | 200 | 1,391 | 1,117 | 1,871 | 511 | 368 | 520 | 165 | 504 | 322 | 1,958 | 2,112 | 1,474 | 1,773 | 2,501 | 722 |

train_full is speaker-skewed (max share 5.9 %: the 23 CV-train speakers hold 28k rows); train_k1match is balanced
(max share 0.37 %, ≤ ~31 rows per speaker).

## 5. Realisation / label accuracy and U6 (Kabyle probes on native Arabic voices)

Pre-registered before scoring: `regression/ar_donor/PREREG_U6_label_accuracy.md` (sha256 `8b5ebb42…`). Instrument
unchanged: Kabyle `probe_L12_neutral` (9 probes, sha256 in `u6/prereg/summary.json`), neutral timing, W0, score > 0.
Prereg set `u6/prereg_set.jsonl` (sha `f0888ec4…`): 1,500 utterances from 195 held-out CV-test speakers + 250 FLEURS
ar_eg dev; 13,329 tokens, 0 abstentions. Exploratory (after the prereg run, not pre-registered): FLEURS ar_eg test
(354) and MASC test-clean (300). Only Kabyle-validated position cells (ʕ|ʁ initial+medial, ðˤ|ð medial+final,
others pooled). Script note: `ar_probe_score.py` lumps every non-CV row under one source in its own summary;
`ar_u6_cells.py` re-splits by item name (the table below).

### 5.1 Pre-registered cells (MEASURED)

| source | pair | hit (n, spk) [item CI] [speaker CI] | FA (n, spk) | verdict (prereg rule) |
|---|---|---|---|---|
| CV held-out | q\|k | **.913** (872, 162) [.895,.930] [.862,.959] | .010 (996, 160) | **USABLE** |
| CV held-out | ħ\|h | **.985** (682, 157) [.975,.994] | .121 (1071, 157) | **USABLE** (FA close to the bound) |
| CV held-out | ħ\|χ | **.982** (682, 157) | .041 (269, 111) | **USABLE** |
| CV held-out | ʕ\|ħ | **.977** (1162, 175) | .012 (682, 157) | **USABLE** |
| CV held-out | ʕ\|ʁ | **.860** (1027, 172) [.836,.882] | .013 (153, 75) | **USABLE** |
| CV held-out | ðˤ\|ð (ظ vs ذ) | **.841** (88, 51) [.761,.920] [.735,.929] | .028 (320, 114) | **USABLE** (thin: 88 tokens) |
| CV held-out | sˤ\|s | .737 (327, 117) [.688,.787] | .066 (747, 163) | **INCONCLUSIVE**: recogniser has no sˤ token (92 % of marked tokens read "s"), so the rule cannot attribute the miss; probe non-generalisation or weaker emphasis, not separable |
| CV held-out | zˤ\|z | — (MSA has no zˤ) | .079 (164, 79) | not applicable; plain-side FA fine |
| CV held-out | tˤ\|t | — | — | **INCONCLUSIVE** (Kabyle probe unusable) |
| CV held-out | dˤ (ض) | — | — | **UNSUPPORTED** (no probe; Kabyle has no dˤ) |
| FLEURS ar_eg dev | ħ\|h, ħ\|χ, ʕ\|ħ | .992 / .975 / .993 | .077 / .015 / .017 | USABLE, speakers NOT VERIFIED |
| FLEURS ar_eg dev | ʕ\|ʁ | .767 (566) | .000 (99) | INCONCLUSIVE (recogniser ʕ 29 %, h 20 %, a 16 %: no dialect class) |
| FLEURS ar_eg dev | q\|k | .734 (466) [.675,.788] | .024 (457) | **INCONCLUSIVE** by the rule (marked tokens read q 57 %, k 36 %, ʔ 0 %, ɡ 1 %: < 50 % non-target). Descriptively the probe misses are k-like (108 / 124 misses read "k"), not ʔ or ɡ |
| FLEURS ar_eg dev | ðˤ\|ð (ظ) | .717 (60) | .037 (81) | **LABEL MISMATCH**: 63 % of ظ tokens read "z" (and 48 % of ذ tokens read "z"): the documented Egyptian ظ → zˤ, ذ → z realisation; MSA labels ðˤ / ð are wrong for these readers |
| FLEURS ar_eg dev | sˤ\|s | .503 (167) | .042 (499) | INCONCLUSIVE (recogniser has no sˤ) |

### 5.2 Exploratory (not pre-registered)

| source | q\|k hit / FA | ħ\|h | ʕ\|ħ | ʕ\|ʁ | sˤ\|s | ðˤ\|ð | note |
|---|---|---|---|---|---|---|---|
| FLEURS ar_eg test | .709 / .021 | .996 / .074 | .989 / .010 | .772 / .051 | .462 / .095 | .651 / .020 (ظ read z 61 %) | replicates dev |
| MASC test-clean (57–71 videos) | **.905** / .004 | .994 / **.157** | .982 / .012 | .765 / .000 | .602 / .071 | .792 / .023 (24 tok) | ħ\|h FA is a LABEL artefact: MASC writes final ة as ه, so ه-labelled "h" tokens are often t / vowel (recogniser "t" 66, "a" 63 of 527) |

### 5.3 Reading

- **U6 (MEASURED, pre-registered, CV held-out, ≥ 51 speakers per cell):** the Kabyle L12 probes generalise to native
  Arabic voices for **q|k, ħ|h, ħ|χ, ʕ|ħ, ʕ|ʁ and ðˤ|ð**. H1 host-voice readings for these pairs can therefore be
  decisive (on CV-style read speech). **sˤ|s does not pass** (hit .74) and stays INCONCLUSIVE; **tˤ** and **dˤ** have
  no instrument. Caveat (stated in advance): the recogniser was fine-tuned on Common Voice; alignment quality on CV
  may be optimistic. The probes themselves were never fitted on Arabic.
- **Label accuracy:** for CV readers, ق is realised uvular in ≥ 91 % of tokens judged by a validated probe; ح ع are
  pharyngeal (≥ 98 %); ظ pharyngealised (84 %). For the Egyptian-locale FLEURS readers ظ / ذ are realised z-like
  (label mismatch, a real dialect effect) and ق is less uvular (hit .71–.73, misses k-like; no ʔ). MASC (mixed
  YouTube) keeps ق uvular (.905) in this sample.
- The sˤ result is the main gap: with no sˤ token in the recogniser and a weak Kabyle sˤ probe (129 training tokens,
  AUC .928), it is not possible to say whether Arabic ص is realised weaker or the probe fails to transfer.

## 6. Candidate manifests (worker A, `~/disk/ft-audio/ar_donor_20261204/manifests/`; no training, no queue entries)

| file | rows | h | speakers | use |
|---|---|---|---|---|
| `ar_train_k1match.jsonl` | 8,421 | 10.0 (= Kabyle `kab_train` hours) | 657 (max share .37 %) | **arm (b) Arabic rows**, balanced |
| `ar_train_full.jsonl` | 45,695 | 53.5 | 657 (skewed) | reservoir |
| `ar_eval.jsonl` | 1,227 | 1.5 | 200 held-out | eval rows (≤ 8 / speaker) |
| `ar_heldout_all.jsonl` | 2,900 | 3.5 | 200 held-out | probe / calibration pool |
| `excluded.jsonl`, `split_stats.json` | | | | every exclusion with its reason |

Row format = `run/kab1b/kab_*.jsonl` fields (filename, audio, ipa, language `ar`, speaker `ar-<hash12>`, duration,
text, ipa_g2p, spelling, ipa_flags, sample_rate, source `cv17-{train,validation,test}`) plus `prompt_audio`,
`prompt_filename`, `prompt_text`, `prompt_speaker`, `prompt_relation` (independent same-speaker recording, different
sentence), `split`, `vowels`, `n_vowel_guess`, `gender`, `accent`, `audio_sha1`, `scan_flags`. Speaker-disjoint from
held-out (0 overlap), sentence-disjoint from held-out (0). Sample rates 32 / 48 kHz (CV mp3 source).

**Matching against Kabyle K1** (`run/kab1b/plan.json`, rows actually fed = train_target + train_twin: 6,194 rows,
6.59 h, 144 speakers; tokens q 1,945, ħ 1,707, ʕ 1,703, sˤ 206, tˤ 678, ðˤ 2,065, zˤ 563):
- q, ħ, ʕ, sˤ, tˤ: `ar_train_k1match` holds 2–7× the K1 counts from 657 speakers → equal marked-token arms are
  feasible by subsampling (e.g. ~1,700–1,950 tokens each for q ħ ʕ from ≥ 300 Arabic speakers).
- ðˤ: Kabyle ḍ = ðˤ (2,065 fed) but Arabic ظ is rare (458 in k1match, 2,798 in train_full); the MSA counterpart of
  Kabyle ḍ is ض = **dˤ**, a different label with no probe. Equal-token matching for ðˤ needs train_full (skewed
  speakers) or accepting fewer tokens.
- zˤ: no Arabic source (MSA has no zˤ).

## 7. Open issues

1. **Vowels**: 77 % of donor rows have guessed short vowels (`vowel_guess`). Training on them teaches wrong vowel
   labels. Options: (a) restrict arm (b) to `vowels == "written"` rows (train_full: 10,356 rows, 13.2 h, 159
   speakers; poetry / religious text heavy, mostly from the 23 CV-train speakers), (b) add a permissively licensed
   diacritiser (not evaluated here), (c) accept and mask vowel tokens from the loss (needs a trainer change). Owner
   decision.
2. **Dialect**: no permissive two-dialect source with speaker ids. FLEURS ar_eg (Egyptian readers) has no speaker
   ids and shows the Egyptian ظ / ذ → z effect; MASC dialect metadata is behind an IEEE DataPort login (not
   downloaded, no account created). Common Voice versions newer than 17 are distributed by Mozilla Data Collective
   (login) — not attempted.
3. **sˤ** instrument does not transfer (INCONCLUSIVE); **tˤ, dˤ** have none. An Arabic-fitted probe (train
   speakers only, held-out = these 200 speakers) would give the missing cells; not done (no refit was in scope).
4. Transcript-rate WARNING rows (875 in k1match) unverified: run `stit export-worst` and listen before training.
5. MASC labels inherit its ة→ه normalisation (h false labels); never use MASC h tokens as plain twins.
6. Training-contract boundary check is UNSUPPORTED (no continuation rows by design).

## 8. Recommended next step for U7 (owner GO needed)

Build arm (b) from `ar_train_k1match.jsonl`, subsampled per target to the K1 fed counts (q ħ ʕ sˤ tˤ), choosing
vowels-written rows first, with probe readouts only on the six U6-USABLE pairs (q|k, ħ|h, ħ|χ, ʕ|ħ, ʕ|ʁ, ðˤ|ð) and
INCONCLUSIVE for sˤ tˤ dˤ. Before that: decide the vowel policy (§7.1) and listen to ~20 transcript-WARNING rows.
Arm (c) (Kabyle with more speakers) can reuse the CV17 kab pool; arm (b) should keep Kabyle rows identical to (a).

## Files (worker A)

- code: `regression/ar_donor/{ar_g2p.py, ar_build.py, ar_build_extra.py, ar_split.py, ar_pool_stats.py,
  ar_probe_score.py, ar_u6_cells.py, ar_orthography_rules.json, fetch_cv.sh}`, STIT copy `stit_06ba2d8/`
- STIT reports: `regression/ar_donor/stit/{scan_pool*, inventory_*, atlas_*, contract_*, coverage_loss*, segcheck_*}`
- U6: `regression/ar_donor/PREREG_U6_label_accuracy.md`, `u6/{prereg,exploratory}/{tokens.jsonl,summary.json}`,
  `u6/{prereg,exploratory}_cells.json`
- data: `~/disk/ft-audio/ar_donor_20261204/{raw/, wav/cv17/, pool_all.jsonl, pool_extra.jsonl, pool_scan.jsonl,
  build_stats.json, manifests/}` (15 GB)
- STIT case not yet registered (rule 4 of AGENTS.md): the MASC ة→ه h-label defect and the Egyptian ظ→z label
  mismatch are candidates for `cases/` entries on the integration branch.
