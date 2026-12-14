# G1 pool: exact source join and what the 995 "excluded" rows really are

Date: 2026-12-14. Scope: only the exact recovery of the dataset G1 was trained on. Read-only: no dataset,
manifest, checkpoint, queue or worker checkout was modified; no IPA was regenerated; nothing was trained. The
worker checks ran at lowest CPU and I/O priority and printed to standard output only.

Labels used below: **VERIFIED** = measured today on the workers or read today in the files named;
**RECORDED** = stated by a historical receipt or log that was read today, not re-executed;
**RECALLED** = remembered from the campaign and NOT re-checked today.

## 1. Answer in short

1. **Nothing is missing.** All 11,412 rows of the G1 pool have their target audio, prompt audio and source
   recording on both workers, and their IPA is the pool's own. VERIFIED.
2. **Every row joins exactly, by full source path, to the manifest the pool was really built from**, and that
   manifest carries the original orthographic sentence (`transcript_orig`) for all 11,412 rows. With that source
   the pool IPA equals the source IPA for 11,412 of 11,412 rows, against the 8,087 mismatches of the earlier
   recovery. VERIFIED.
3. **The earlier recovery joined against the wrong manifests** (per-language `train_ipa_stress.jsonl` and
   `train_ipa.jsonl` beside the audio, which are a different labelling revision). It did not confuse Mixed21 /
   Mixed23 pools, dev sets or the G1 pool itself: the pool, the dev file and their hashes are the right ones. The
   error is only in which SOURCE metadata was consulted. VERIFIED from its report and from `build_manifest.py`.
4. **The 995 rows are a labelling-policy exclusion, not a data loss.** 921 are rows whose orthography contains a
   token the punctuation heuristic calls ambiguous; 74 are rows whose orthographic token count differs from the
   IPA word count. Their audio, IPA, split and provenance are intact. No exclusion comes from a licence, a
   quality gate, provenance or preprocessing.
5. **What cannot be recovered without new information**: sentence punctuation for the 1,208 Italian reader-corpus
   rows (their stored orthography is already normalised, without punctuation) and for the Swahili rows whose
   stored orthography has none. That is a property of the source corpora, not of the recovery.

So the dataset used for G1 can be reconstructed at 100 % with IPA, audio, split, order and provenance preserved:
it is the existing `train.jsonl`, byte for byte, plus an exact side table keyed by source path.

## 2. How the G1 pool was built (lineage)

All paths are relative to the staging root `~/fable-upb-staging/` on a worker unless they start with `~/`.

| step | script (repository path) | inputs | output |
|---|---|---|---|
| 0 | Mixed23 combine (historical, `COMBINE.json` beside the file) | per-language aligned corpora | `~/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl` (469,352 lines with sampling repeats) |
| 1 | sampling of about 400 rows per language (RECORDED in `docs/history/NEXT_LOG.md`, entry "23-language encoder") | step 0 | `data/mls23/{train,dev,test}.jsonl` (23 languages) |
| 2 | `reviews/20261204_independent/evidence/workerA/regression/enc_cond/build_clean_mls23.py` | `data/mls23`, `regression/enc_cond/words_mls23.jsonl` | `data/mls23clean/` (prompt / target split at an inter-word pause) |
| 3 | `experiments/r9/v2/build_pool.py` | `data/mls23clean`, `~/frankenstein-lab/phon/v3_060/data_a70/train_ipa.jsonl`, cap 2000 per language | `data/r9pool7/` (11,579 rows; REJECTED: 167 rows share a sentence with dev / test) |
| 4 | `experiments/r9/v2/filter_sentence_disjoint.py` | `data/r9pool7/train.jsonl`, `data/mls23clean` | `data/r9pool7s/` (11,412 rows; the G1 pool) |
| 5 | `experiments/r9/v2/audit_pool.py` | `data/r9pool7s` | `POOL_ADMISSION.json`, status ADMITTED |

Commands, reconstructed from each script's usage line and the arguments its audit file records (no shell
history was found; the argument values are RECORDED, the exact command lines are a reconstruction):

```text
build_clean_mls23.py        data/mls23 data/mls23clean regression/enc_cond/words_mls23.jsonl
build_pool.py               data/mls23clean ~/frankenstein-lab/phon/v3_060/data_a70/train_ipa.jsonl data/r9pool7 2000
filter_sentence_disjoint.py data/r9pool7/train.jsonl data/mls23clean data/r9pool7s
```

Facts that matter for the join, all VERIFIED in the scripts:

- An added row stores `split.source_audio = <source row path>` and `split.ipa_full = <source row transcript>`,
  and its `ipa` is the last `words_target` words of that transcript. A base row stores the same fields from the
  step-1 row. The 400 Italian reader rows of the base have no `split`: their `audio` IS the source recording
  and their prompt is assigned by the trainer from the same reader.
- Row order = base rows in the order of `data/mls23clean/train.jsonl`, then added rows by language and by
  SHA-256 of the source path; step 4 only deletes rows. The order is therefore fixed by the file itself.
- Xhosa is not in the builder's language table: all 348 Xhosa rows are base rows.
- Composition of the 11,412 rows (VERIFIED): 2,454 base rows (no `source_corpus` field) and 8,958 added rows:
  cs 923 + cs.cv 795, en 1,430, hi 1,139, it.fleurs 792 + Italian reader corpus 808, sw.cv 1,371 + sw 333,
  yo 1,367.

The G1 training entry reads `data/r9pool7s/train.jsonl` and refuses to start unless the admission file says
ADMITTED (`standalone/run_train.sh`, VERIFIED in the repository). That the G1 checkpoint configuration names
this file and the 464-row dev file is RECORDED in `G1_METADATA_RECOVERY.md`, not re-checked here.

## 3. Where everything is

| item | worker 1 | worker 2 | development machine |
|---|---|---|---|
| G1 pool `data/r9pool7s/` | present | present | absent (by rule) |
| pool audio `data/r9pool7/wav/`, `data/mls23clean/wav/` | present | present | absent |
| `data_a70/train_ipa.jsonl` (source of the added rows) | present | present | absent |
| `pilot_xhsn/data_N/train_ipa.jsonl` (source of every row) | **absent** | present | absent |
| `regression/enc_cond/words_mls23.jsonl` (word times of the base rows, no orthography) | present | present | absent |
| builder scripts | `regression/upb_native_r9/v2/` | same | this repository and the frozen old checkout, byte-identical |

Hashes (SHA-256, VERIFIED today; where two workers hold the file the values agree):

```text
data/r9pool7s/train.jsonl                       44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09
data/r9pool7/train.jsonl                        57edf52a5f702b91e19a087e71a17c546098d8cdbe851fd3ce7de451f722d1e9
data/mls23clean/train.jsonl                     3e202b72d9aa2baeafc2259fd22bc0f26960e43194c68734e97d3fd7a6cd595d
data/mls23clean/dev.jsonl                       5c1523ee478c9721af1ee6ad229bb93415efece39d25484de32db7715efab38d
data/mls23clean/test.jsonl                      1f8c55637775cc3512b8c93c87c3a3d578e8d5e3f9214b78e715debabc3114d5
data/mls23/train.jsonl                          53ca0e76040b27a21e2c64c5f18c021b5cd33ade1f5172c108eca1da4629a520
data/mls23/dev.jsonl        (worker 2 only)     d2b263bb51f347dea2d58038bbd64e3236e0ad88a0270562296a41b84fa872a1
data/mls23/test.jsonl       (worker 2 only)     41d7d3e2a60e387ef888aa3b0afb79b3b608a79f758314d76edf1385fcb8c115
regression/enc_cond/words_mls23.jsonl           d9c559352a5e01b0019247eb821915e072e11872a14b0865b7cf2d8df4284d27
v3_060/data_a70/train_ipa.jsonl                 75cce25c894db6ee8e134b94479387a3375f6f98464cbaa876d4fd2bbe8b86ae
pilot_xhsn/data_N/train_ipa.jsonl (worker 2)    cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2
experiments/r9/v2/build_pool.py                 6dcd8f393a1c7071c39d84792a1ee4f80fa49890221e7611161bf109941e4a2a
experiments/r9/v2/filter_sentence_disjoint.py   a120edabb30e5bd35cf9b1d78f421b10c09de230524be5fa084fb22c20480b0e
experiments/r9/v2/audit_pool.py                 c003c5026a6e5bc3fd40f75216b8405ef71e087b92d9ff809e44efa5b38e5c85
…/enc_cond/build_clean_mls23.py (repository)    5c71d6be236958fd2a3ad3b3afe097e8e241d30198a9fd68e785fcf958c91121
```

The `data_N` hash equals the one in that directory's own `SHA256SUMS`. The three `experiments/r9/v2/` scripts
have the same hash in this repository, in the frozen old checkout and on worker 2. `build_clean_mls23.py` is no
longer at its original worker path (`regression/enc_cond/`); the repository copy is the evidence copy and its
identity with the executed file is RECORDED, not re-verified.

## 4. Measurements (VERIFIED today, worker 2 unless stated)

Join key for every row: `split.source_audio`, or `audio` for the 400 rows without `split`. No basename
matching, no text matching.

| check | `data_N` | `data_a70` | `words_mls23` |
|---|---:|---:|---:|
| pool rows found by exact path | **11,412** | 10,894 | 2,454 |
| pool `ipa_full` (or `ipa`) == source `transcript` | **11,412** | 10,894 | 2,454 |
| source IPA words joined == pool `ipa_full` | 11,412 | 10,894 | 2,454 |
| `split.source_duration` == source `duration` (11,012 rows with a split) | 11,012 | 10,579 | 2,054 |
| `ipa` == last words of `ipa_full` after `words_prompt` | 11,012 | 10,579 | 2,054 |
| `transcript_orig` present | **11,412** | 10,894 | 0 |
| conflicting duplicate source rows | 0 | 0 | 0 |

- The 518 rows absent from `data_a70` are base rows only: Xhosa 348, Czech 85, Italian 85. `data_N` holds them.
  Where both manifests hold a row they agree with the pool exactly.
- File existence, both workers: target audio 11,412 of 11,412; prompt audio 11,012 of 11,012; source recording
  11,012 of 11,012.
- Orthographic token count against IPA word count in `data_N`: equal for 11,334 rows, different for **78**
  (en 1, hi 8, it 1, xh 4, yo 64). In 76 of the 78 the difference disappears when tokens made only of
  punctuation are removed (a detached comma, a detached bracket, "&", a detached danda); the 2 remaining Yoruba
  rows have another stray token (one inspected: a detached combining mark). The grapheme-to-phoneme step
  dropped those tokens; the sentence itself is the right one, as the exact path, IPA and duration matches show.
- Rows whose `transcript_orig` contains any of `, . ; : ? ! … ।`: cs 1,991 of 1,991; en 1,814 of 1,816;
  hi 1,517 of 1,518; it 792 of 2,000; sw 701 of 2,000; xh 344 of 348; yo 1,738 of 1,739.
- Rows containing a hyphen or dash: cs 22, en 199, hi 189, it 21, sw 14, xh 112, yo 118. Rows containing a
  quote or bracket: cs 168, en 199, hi 168, it 84, sw 40, xh 42, yo 207. No row contains a digit.

## 5. Reading of the earlier recovery

`experiments/prosody/build_manifest.py` (working tree) resolves the source as `train_ipa_stress.jsonl` in the
grandparent directory of the source recording, and `G1_METADATA_RECOVERY.md` lists per-language
`train_ipa_stress.jsonl`, `train_ipa.jsonl`, `train_aligned.jsonl` and `train.jsonl` files as the sources. None
of them is the file named in the pool's own receipt (`data/r9pool7/pool_audit.json`, field `source`). Consequences,
each visible in that report:

- "source-IPA mismatches 8,087": the stress manifests carry another labelling revision. Against the real source
  the count is 0. The proposed remedy (measuring base-phone similarity and split geometry to trust the join) is
  unnecessary: the join is exact.
- "the 400 Italian rows … associated through their existing `audio` path": correct, and it is not a fallback.
  It is how the builder itself defines the source of a row without `split`.
- "sources distributed across the workers, must be staged into one input set": not needed. One file on
  worker 2 covers all rows.
- "word mismatches" (74 in its table): these are the token-count rows of section 4 (78 here; the 4 Xhosa rows
  were counted under another column there).
- "ambiguous tokens" (921): produced by `boundary_of_word`, which rejects a whole row when any token has a
  hyphen or dash, internal punctuation, a digit, an abbreviation, a single letter before a full stop, or other
  punctuation. This is a choice about boundary LABELS. It says nothing about whether the row can be recovered.

What that recovery got right: the pool file, its hash, the admission file, the dev file and the per-language
row and hour counts all match what was measured here.

## 6. What is and is not recoverable

Recoverable exactly, for 11,412 of 11,412 rows: IPA (prompt and target parts), audio, prompt, split times,
word times of the source alignment, row order, source corpus, source path, and the stored orthographic sentence.

Not recoverable from the stored metadata:

- **Punctuation of the Italian reader-corpus rows** (1,208 rows): their `transcript_orig` is lower-case text
  without punctuation (two rows inspected; 792 Italian rows have punctuation and 792 come from the other
  Italian corpus, but the count per corpus was not computed). The punctuated text would have to come from the upstream book texts, which is a new
  alignment problem and not a lookup. Such rows are "no annotation available", not "no boundary".
- **Punctuation of the Swahili rows without any** (1,299 of 2,000): the same status. Whether the upstream
  corpus has it was not checked.
- **Word-level position of a boundary in the 78 token-count rows**: the sentence is known, the token-to-word
  mapping is not one-to-one. For 76 of them the rule "a token made only of punctuation attaches to the previous
  word and is not a word" restores equal counts; that rule matches what the labelling step did, but it is an
  inference from the counts, so those rows should be flagged, not silently merged.
- Speaker identity for the non-reader corpora: never present (RECORDED in the admission file: "per recording").

Licences, quality filters and provenance played no part in the 995: the pool builder's own drops (no alignment,
no pause, too short or long, over the cap, held-out speaker, used in the base) happened BEFORE the pool existed
and are counted in `data/r9pool7/pool_audit.json`; they are not rows of G1.

## 7. Operational indications

1. Treat `data/r9pool7s/train.jsonl` (hash above) as immutable and as the only definition of membership, IPA,
   split and order. Do not rebuild it: the builders refuse to overwrite, and a rebuild would only reproduce what
   is already there.
2. Build the orthography as a SIDE TABLE with one line per pool row in pool order, from
   `pilot_xhsn/data_N/train_ipa.jsonl` on worker 2, keyed by exact source path, first occurrence (duplicates are
   identical for these rows). Hard assertions per row, all of which hold today: found; `transcript` equals
   `ipa_full` (or `ipa` when there is no split); `duration` equals `split.source_duration`; target suffix equals
   `ipa`. Expected result: 11,412 rows, 0 failures. Record the source hash and the pool hash in the receipt.
3. `data_N` exists on worker 2 only. A second copy on worker 1 or in the release pack needs the owner's
   decision (it is a 560 MB manifest of a 23-language corpus; licences per corpus apply).
4. Keep three row states apart in the side table: orthography with punctuation; orthography stored without
   punctuation (Italian reader corpus, part of Swahili); token-count mismatch (78). This is the
   annotated / unannotated distinction the independent review already asked for.
5. The punctuation-ambiguity rule is a separate, later decision. Its exclusions should be counted against
   boundary labels only, never reported as rows the pool lost.
6. Still open, not checked here: the per-corpus split of the Swahili punctuation counts; whether upstream
   texts with punctuation exist for the Italian reader corpus and the Swahili corpus; identity of the executed
   `build_clean_mls23.py` with the repository copy; the dataset revisions and retrieval procedures of the
   original downloads (the manifests record local paths, not upstream revisions).

## 8. What is recalled and not re-verified

- RECALLED: the first pool build of 9 December was discarded because a stale loop variable pointed every row at
  one recording; the directory `data/r9pool7_invalid_stalepath_20261209` is that build and must never be used
  (its existence on both workers was seen today; its content was not opened).
- RECALLED: the Mixed23 release was trained on `data_N`; a later relabelled copy
  (`regression/g2p_mit_relabel/mixed23_data_N_mit/`) has the same row count and different IPA and is NOT the
  lineage of G1. Seen today only as log entries.
- RECALLED and consistent with today's reading of the log: `data/mls23` was sampled from `data_N`, which is why
  the base rows are found there and not all in `data_a70`.

## Appendix: the check that produced section 4

For each pool row take the key of section 4; index `data_N`, `data_a70` and `words_mls23` by `path` keeping only
the keys the pool needs; compare `transcript` with `split.ipa_full` (else `ipa`), the joined `words[].word` with
the same string, `duration` with `split.source_duration`, the words of `ipa_full` after `words_prompt` with
`ipa`; count `transcript_orig` presence, its whitespace token count against the IPA word count, and the
character classes listed. Pure standard-library Python, run with `nice -n 19 ionice -c3`, about one minute per
pass, no file written on the worker.
