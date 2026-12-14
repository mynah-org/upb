# Data lineage: sources, preparation, labels, manifests, pools

Labels: see `README.md`. Paths are relative to a worker's home; `phon/` = `~/frankenstein-lab/phon/`,
`$STAGE` = `~/fable-upb-staging/`. No dataset, audio or weight exists on the development machine (rule), with
the exception of listening packs the owner asks for.

## 1. Corpora and licences

| corpus | used for | licence as published | note |
|---|---|---|---|
| Multilingual LibriSpeech | it, es, fr, de, nl, pt, pl (reader ids in file names; capped at 15 min per reader) | CC BY 4.0 | text is normalised: lower case, **no punctuation** |
| FLEURS, train split | en, cs, et, hi, ko, ru, tr, extra it / nl / pl; sw, am, zu, yo, ha; later xh, sn | CC BY 4.0 | no speaker ids in our manifests; orthography with punctuation |
| Common Voice 17 | cs, ru, tr, et, lg, rw, extra sw; later Kabyle (donor) | CC0 | no speaker ids in our manifests for the training rows; trailing silence up to 2 s in many rows |
| OpenSLR 65 (Tamil) | Tamil, a language outside the backbone (generation 0 acquisition) | CC BY-SA 4.0 | 39 training / 11 evaluation speakers; share-alike: never mixed into a released model |
| DoReCo (Southern English, Beja) | independently annotated quantity (vowel length) calibration, 29-30 November | per-corpus terms | evaluation and calibration only |
| Arabic donor corpus | searched and prepared on 4 December for emphatics | see `docs/history/NEXT_LOG.md` line 2881 | RECORDED only; not re-checked |

RECORDED in the training record §1.4: no synthetic audio in any manifest of the phoneme line. Licence texts were
not re-downloaded for this file; the G1 release check is `releases/v0.2.0-preview.1/DATA_LICENCES.md`.
A recording licence is not consent to clone a voice: published samples and default voices use consented voices
only (owner's rule since 19 November).

## 2. Preparation pipeline (phoneme line; scripts in the runtime repository, `labs/phoneme_tts/`)

```
prepare_{mls,fleurs,cv}.py   audio + {path, duration, transcript} manifests (train.jsonl, valid.jsonl)
omni_align.py                word timestamps by CTC forced alignment          → train_aligned.jsonl
ipa_words.py (+ rule_g2p.py, g2p/ tables, afr_postclean.py)   IPA per aligned word   → train_ipa.jsonl
        (European stress variant)                                             → train_ipa_stress.jsonl
trainer precompute           Mimi latents, 12.5 frames/s                      → train_ipa_latents.jsonl
combine_manifests.py         join the language manifests, remove sampling duplicates, apply weights
```

Row format of an aligned IPA manifest (VERIFIED 2026-12-14 on `data_a70` and `data_N`): `path` (absolute path of
the recording), `duration`, `transcript` (IPA, space-separated words), `words` (one entry per IPA word: `word`,
`start`, `end`), `transcript_orig` (the corpus's orthographic sentence). Rows added with the Xhosa / Shona pilot
also carry `lang` and `sid`.

Things that bite:
- **One IPA word per aligned word** is the contract; tokens of the orthography that are only punctuation have no
  IPA word (78 rows of the G1 pool show the difference).
- **Sampling weights are applied by repeating or dropping manifest LINES.** A combined manifest therefore
  contains duplicates (take the first occurrence; duplicates are identical) and, for a weight below 1, lacks
  some unique utterances.
- **The legacy trainer re-reads the ORIGINAL audio** for the window after the voice-prompt cut even when
  latents are precomputed. Latents without audio = the row is silently skipped (file 06).
- `train_ipa_stress.jsonl` beside a language's audio is a DIFFERENT labelling revision from the combined
  manifests. Joining the G1 pool against it gave 8,087 false "IPA mismatches" on 14 December.

## 3. Manifests of the Mixed line and where they are

| manifest | content | worker 1 | worker 2 | sha256 (VERIFIED 2026-12-14 unless noted) |
|---|---|---|---|---|
| `phon/recipe_eu/data/<lang>/` | per-language audio and manifests; 14 languages plus `.cv` / `.fleurs` extras | all 14 | partial: no `it`, `es`, `fr`, `de` directories | per-language hashes in `reviews/20261214_prosody/G1_METADATA_RECOVERY.md` (RECORDED) |
| `phon/recipe_africa/data/<lang>/` | am ha lg rw sw sw.cv yo zu | present | present | idem |
| `phon/mls_itv/` (also `mls_esv`, `mls_frv`, `mls_dev`) | reader-corpus extractions of stage s1-s3 with reader ids; `mls_itv/audio` holds 3,551 files | present | `mls_itv` present | not hashed |
| `phon/v3_prep_059/{eu,afr}/` | the frontend-2 re-labelled group manifests that were combined into Mixed21 | both | `afr` only | `afr/train_ipa.jsonl` `0a2fa117…3fc8` (from its `SHA256SUMS`, RECORDED) |
| `phon/v3_060/data_a70/train_ipa.jsonl` | Mixed21, 135,833 lines, European lines scaled ×0.511 (so 32 % of unique European utterances are absent) | present | present | `75cce25c…86ae`, same on both |
| `phon/v3_060/data_b70`, `data_r2def` | B2's manifest (every European line kept); R2's deficit-aware manifest = training lines of R2 and of the pilot arms | present | present | not hashed today |
| `phon/pilot_xhsn/data/{xh,sn}/` | Xhosa and Shona pilot data; raw archives with `SHA256SUMS.raw`, a data card | `xh/train` only | train / dev / test, raw, card | not hashed |
| `phon/pilot_xhsn/data_N/train_ipa.jsonl` | **Mixed23 training manifest**: R2's lines + xh + sn; 469,352 lines | **absent** | present | `cf7192b1…abf2` (= its own `SHA256SUMS`) |
| `$STAGE/regression/g2p_mit_relabel/mixed23_data_N_mit/` | the same 469,352 rows with the nine African languages relabelled from the owner's MIT tables (4 December); previous label kept as `transcript_prev` | not checked | present | not hashed |

`data_N` is the only manifest that contains every row of the G1 pool; it exists on worker 2 only.

## 4. G2P tables and labels: who made what

- European languages, Swahili, Amharic: espeak-ng 1.51 through a phonemiser, then our corrections (frontend 2).
- Zulu, Yoruba, Hausa, Luganda, Kinyarwanda: first an external research-licensed rule package; from 21 November
  the owner's decision was to write our own rule tables so that releases are independent (word agreement of our
  tables with the original training IPA .998-.9999, training record §2.1). On **4 December all nine African
  languages were relabelled from the owner's own MIT tables** (agreement with the old labels: zu 1.000,
  sn 1.000, yo .9989, lg .99994, rw .99993, ha .964 on purpose because `sh` became ʃ); table fixes are on the
  runtime repository's local branch `g2p-tables-relabel`. Running experiments kept their frozen labels; new
  trainings were meant to use the relabelled manifest (`docs/history/NEXT_LOG.md` lines 3223-3262).
- **Which labels G1 carries** (VERIFIED 2026-12-14): the G1 pool's IPA equals the `transcript` of `data_N` for
  11,412 of 11,412 rows — that is, the ORIGINAL Mixed23 labels, not the 4 December relabel.
  **OPEN, for the release record**: whether the Yoruba, Swahili and Xhosa labels inside `data_N` were produced by
  our own tables or by the external package at the time was NOT verified. The agreement figures above bound the
  difference; the provenance statement of a release should say "labels of the Mixed23 manifest" until this is
  checked against the frozen frontend of arm N (`FRONTEND.json` in the arm's directory on worker 2).
- UPB does not tokenise IPA pieces: `upbn/phonetics_v2.py` segments the IPA string into phones and
  `upbn/schema_v3.py` maps each to 129 features. A symbol the segmenter cannot read is counted, not guessed
  (`docs/architecture.md`).

## 5. From the Mixed23 manifest to the UPB pools

```
data_N (Mixed23 manifest, worker 2)
 └─ data/mls23            ~400 rows per language sampled for the 23-language encoder (generation 0)
     │                     builder: reviews/20261204_independent/evidence/workerB/jobs/build_mls23.py
     │                     reader-corpus rows use another recording of the same reader as prompt;
     │                     the other 16 languages used the row's OWN recording as prompt
     └─ data/mls23clean   each self-prompt row split at an inter-word pause (prompt = start..pause, target = rest)
         │                 builder: reviews/…/workerA/regression/enc_cond/build_clean_mls23.py (3 December)
         │                 dev.jsonl = the 464-row file G1's configuration names
         └─ data/r9pool7  + unseen recordings from data_a70, same split rule, cap 2,000 per language (9 December)
             │             REJECTED: 167 rows share a sentence with dev / test
             └─ data/r9pool7s   11,412 rows, 22.255 h, sentence-disjoint, ADMITTED  = THE G1 TRAINING POOL
                 └─ data/r9pool7s_xhbal  each Xhosa row five times (worker 2; a later arm, with DERIVATION.json)
```

Every step, script hash, the reconstructed commands and the row-by-row check are in
`reviews/20261214_prosody/G1_EXACT_SOURCE_JOIN.md`. Other directories under `$STAGE/data/` and what they are
(RECORDED from the logs; listing VERIFIED 2026-12-14):

| directory | what |
|---|---|
| `mls4`, `mls7`, `mls7d` | earlier 4- and 7-language encoder sets of generation 0 (`build_mls7.py`) |
| `mls23split`, `mls23prompt`, `mls23strict`, `mls23strict3`, `mls23qc` | variants made while finding and fixing the prompt contract (prompt = head of target) and strict holdouts |
| `mls23lolo5*`, `mls23nobantu`, `mls23pal`, `mls23palctl` | leave-languages-out and class-holdout experiments of 3-5 December |
| `mls23clean_ovlctl` | overlap control for the clean retrain (E4b) |
| `kab_raw`, `kab_realign*` | Kabyle donor data (Common Voice 17, CC0: 10.0 h / 144 speakers training, 1.5 h / 288 speakers evaluation, no shared speaker) and its realigned versions; `_superseded_v0/v1` are not to be used |
| `ta_raw`, `ta2_realign`, `ta_probe` | Tamil (OpenSLR 65) |
| `eval_clean`, `eval_clean2`, `eval_open`, `ctrl*` | evaluation panels and controls |
| `roll_src_ɲ` | source rows for a rolling-acquisition test on ɲ |
| `r9pool7_invalid_stalepath_20261209` | a failed pool build (every row pointed at one recording): NEVER use |

## 6. Rules that came out of this lineage

1. A pool's own receipt (`pool_audit.json`, field `source`) names its source. Read it before joining anything.
2. Join by full source path. No basename matching, no text matching.
3. A training manifest is immutable once a model was trained on it; additions are side tables in the same order.
4. Before training: every row through the real loader, a finite forward per language, replayed exposure; during
   training: count what the loop consumes (`docs/training.md`; origin in file 06).
5. When data moves between workers, the original audio moves with the latents and the gate is re-run there.
6. Dev and test sentences must be absent from training as SENTENCES, not only as recordings: FLEURS repeats
   sentences across speakers (the reason `r9pool7` was rejected; the historical base corpus has the same
   overlap: en 5 / 30, hi 11 / 30, xh 12 / 30, yo 12 / 30 test sentences also in base training).
7. Speaker disjointness is by recording for FLEURS and Common Voice rows: there is no speaker identity to do better.
