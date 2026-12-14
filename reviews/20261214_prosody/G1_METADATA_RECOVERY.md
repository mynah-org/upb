# G1 metadata recovery audit

Status: **historical audit retained; its conservative 10,417-row annotation figure is SUPERSEDED for exact
source-lineage recovery, while its boundary-label cautions remain active**. The receipt-backed result below is
not a GO for A0/A1 training.

Read-only audit performed on 2026-12-14 from the standalone G1 pool, both DGX
workers, the historical UPB pool builder, and the current prosody builder. No
audio, checkpoint, source manifest, or worker checkout was modified.

## Decision summary

### Reconciliation after the exact source join (2026-12-14)

Fable's exact-source report is retained as the detailed lineage audit in
`reviews/20261214_prosody/G1_EXACT_SOURCE_JOIN.md`. I independently re-ran its decisive checks and then ran the
committed builder `experiments/prosody/build_g1_sidecar.py` (commit `b295beb`) on `dgx2`, under the worker CPU
runner, with the pinned pool/source hashes and audio checks enabled:

- `G1-original` remains the unchanged 11,412-row `r9pool7s/train.jsonl`, SHA-256
  `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`.
- The exact `pilot_xhsn/data_N/train_ipa.jsonl` join succeeds for 11,412/11,412 rows: IPA, source word timing
  sequence, target suffix, source duration, source/target audio and transcript provenance all pass. The 400
  no-split Italian rows pass their own duration and word-sequence checks; they are not a fallback or exclusion.
- The historical 464-row dev file also joins 464/464 with zero IPA/word/duration/path failures. It remains the
  historical 23-language dev input; no new split was invented.
- Two clean train builds are byte-identical: sidecar SHA-256 `ffc45c66e1297ca7cd04fba08a8b37121433cd8a9bf038f18f03f83b7eb92153`,
  receipt SHA-256 `003a4a43038f5da72f0756da730574eccd5d36f8dc56eac00dd2bb4649cf0d03`. Two clean dev builds are
  byte-identical as well: sidecar `352147906c3f9a1feae38c048811c9041b3b0090fb8282a70bd189fa324c92d4`, receipt
  `acc44f3b3ce9722d31ca402acd02eed5746b33403411fcccf22b53fdf25e9bff`.
- `G1-recovered` is therefore **VERIFIED for exact row/source recovery and deterministic metadata sidecar
  reconstruction**: 11,412/11,412 rows, with the original pool untouched. The sidecar has 7,536 `annotated`
  and 3,876 `unannotated` train rows. `unannotated` means unknown or unsafe orthographic boundary state, never
  verified absence of a boundary and never a reason to remove the row.
- The previous 995 exclusions are not data loss. They were the result of the wrong source labelling revision
  plus a conservative annotation parser that rejected ambiguous/token-mismatch rows. The old detailed counts
  remain historical evidence of that parser's policy; they are not the membership of `G1-recovered`.
- The secondary copy of `data_N/train_ipa.jsonl` was staged on `dgx` without overwriting an existing file and
  verified against the source hash. The original source remains on `dgx2`; the copy is a recovery safeguard,
  not a new dataset identity.

The result does **not** verify upstream download revisions/licences, the identity of the originally executed
pre-pool conversion script, or the existence of punctuation that was already absent from stored orthography.
Those remain provenance/research questions. `G1-enhanced` is reserved for a future derived pool and is not part
of this recovery.

The original seven-language G1 train pool is present, identical on both DGX
workers, and can be preserved byte-for-byte. The conservative cross-worker
recovery found a verified-looking association for 10,417 of 11,412 rows
(19.839789 of 22.254721 hours), with all seven languages represented. This
number remains **PROVISIONAL**, not VERIFIED, because the diagnostic was not a
single deterministic builder and did not yet distinguish an unannotated row
from an annotated row with no boundary.

Neon High independently reviewed the actual current code and historical
builder and returned **NO_GO** for authoritative A0/A1 training on the current
recovery. The two material blockers are:

1. the typed lane has four boundary-type bits but no `boundary_known` state, so
   “unobserved punctuation” is indistinguishable from “verified no boundary”;
2. duration/split geometry and word-level phonetic correspondence have not yet
   been made part of the one reproducible join receipt for all IPA-mismatch
   rows.

This is a data-contract blocker, not evidence against the prosody hypothesis or
against the G1 backbone.

## Immutable G1 inputs recovered

The two workers agree on the following files:

| item | rows | hours | SHA-256 |
|---|---:|---:|---|
| G1 train `r9pool7s/train.jsonl` | 11,412 | 22.2547203 | `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09` |
| pool admission | — | — | `d1b78799d428cf7796405f1a6b3e8169119bcf16fd346664eafcfb242e32867c` |
| configured dev `mls23clean/dev.jsonl` | 464 | 0.890194 | `5c1523ee478c9721af1ee6ad229bb93415efece39d25484de32db7715efab38d` |

The G1 checkpoint configuration explicitly points to the 464-row MLS23 dev
manifest. After the trainer's language filter, its seven-language slice is
142 rows / about 0.252 hours, not a newly constructed seven-language dev set:

| language | train rows | train hours | configured dev rows | dev hours |
|---|---:|---:|---:|---:|
| cs | 1,991 | 2.745731 | 11 | 0.014779 |
| en | 1,816 | 3.166295 | 24 | 0.032144 |
| hi | 1,518 | 3.066778 | 23 | 0.036864 |
| it | 2,000 | 5.270955 | 23 | 0.070653 |
| sw | 2,000 | 2.494737 | 16 | 0.014598 |
| xh | 348 | 0.574619 | 22 | 0.037564 |
| yo | 1,739 | 4.935606 | 23 | 0.041556 |
| **total** | **11,412** | **22.254720** | **142** | **0.248158** |

The displayed per-language dev durations are retained as the source audit
values; the trainer's filtered dev projection must still be recomputed and
hashed by the future receipt rather than inferred from rounded values in this
report.
The 464-row file has 23 languages and remains the historical dev input. We do
not replace it with a new split.

## Per-language recovery audit

“Recoverable” here means that the pool row can be associated with source
metadata, its source/pool word sequence passes the conservative alignment checks,
and the target boundary labels can be obtained without changing the pool IPA.
Rows with no safely recoverable boundary label were not silently treated as
negative evidence in the scientific interpretation; the current code does not
yet have the state needed to encode that distinction, which is why the total is
not a definitive training count.

| lang | original rows / hours | metadata hits | word-aligned | provisional recoverable rows / hours | rows with ≥1 safe boundary / events | source-IPA mismatches | current exclusions |
|---|---:|---:|---:|---:|---:|---:|---|
| cs | 1,991 / 2.745731 | 1,991 | 1,991 | 1,889 / 2.551452 | 1,889 / 2,782 | 1,360 | 102 ambiguous tokens |
| en | 1,816 / 3.166295 | 1,816 | 1,815 | 1,642 / 2.788316 | 1,638 / 2,624 | 1,557 | 173 ambiguous + 1 word mismatch |
| hi | 1,518 / 3.066778 | 1,518 | 1,510 | 1,158 / 2.206933 | 1,076 / 1,623 | 702 | 352 ambiguous + 8 word mismatches |
| it | 2,000 / 5.270955 | 2,000* | 1,999 | 1,979 / 5.210164 | 773 / 1,326 | 1,976 | 20 ambiguous + 1 word mismatch |
| sw | 2,000 / 2.494737 | 2,000 | 2,000 | 1,983 / 2.450774 | 684 / 993 | 1,983 | 17 ambiguous |
| xh | 348 / 0.574619 | 348 | 348 | 256 / 0.416100 | 248 / 330 | 0 | 92 ambiguous |
| yo | 1,739 / 4.935606 | 1,739 | 1,675 | 1,510 / 4.216050 | 1,508 / 2,604 | 1,509 | 64 word mismatches + 165 ambiguous |
| **total** | **11,412 / 22.254721** | **all 7 present** | — | **10,417 / 19.839789** | **7,816 / 12,882** | **8,087** | **995 rows / ~2.414932 h** |

\* The 400 Italian rows without `split.source_audio` are associated through
their existing `audio` path. They must not be joined by bare basename alone in
the final builder; the receipt must include source revision, speaker or exact
audio identity, and duration/timestamp checks.

The 995 withheld rows are not language or file-organization failures. Every
language remains represented. The large source-IPA mismatch count is also not
automatically an error: G1's pool IPA can come from a different G2P recipe than
the aligned source metadata. It is, however, an unresolved join-risk until
base-phone similarity and split geometry are measured.

## Provenance and worker layout

The pool is on both DGX workers with the same hash. The source manifests are
distributed across the workers and must be staged into one receipt-backed input
set before a deterministic rebuild:

- `dgx`: EU `train_ipa_stress` manifests for `cs`, `cs.cv`, `en`, `hi`, `it`,
  and `it.fleurs`;
- `dgx2`: Africa/Xhosa manifests for `sw`, `sw.cv`, `yo`, and
  `pilot_xhsn/data_N`.

The principal source-manifest hashes observed in the audit are recorded here
to prevent accidental selection of a different revision:

```text
recipe_eu/data/cs/train_ipa_stress.jsonl       98f68e1d85a78a3fa6d69b654b8cf02c221b84578941cb59fe5dc86707e0d9cb
recipe_eu/data/cs.cv/train_ipa_stress.jsonl    e820ac097783fdce640330985546dadf25d8f9237fb85ffec9703e0df68e4180
recipe_eu/data/en/train_ipa_stress.jsonl       81f4e811790c77465112cfa0eae569e80c8b72605c1786da90cb9c2e82b7fc0d
recipe_eu/data/hi/train_ipa_stress.jsonl      32e529a12e1d9cd3d86268afa1a70c1edff7623783b5c035b343ffe7200d06b3
recipe_eu/data/it/train_ipa_stress.jsonl       3145f91463022270c22bb2370767a989c53d207742f024e2cc129c6a1dc87307
recipe_eu/data/it.fleurs/train_ipa_stress.jsonl 71c15a1a7c21c94657306149db0e506775f0427aaf4ef158fe62464875f33679
recipe_africa/data/sw/train_ipa.jsonl         fc6414a433ea4002159f10b2cecd8064a4affa3126b83495d301b381f086566c
recipe_africa/data/sw/train.jsonl             115b2b08e586a002a059a3d832755dec6b44673131bd000db61da911a7ad9860
recipe_africa/data/sw.cv/train_ipa.jsonl      e1711be1f1dbc430c337d36a16b924b67853c0b3917f6c72e3355536f21278ae
recipe_africa/data/sw.cv/train_aligned.jsonl  9e6ac3bfd11e97200fae3f8379599f7eb7335639daee9fdb0055463f6b215dab
recipe_africa/data/sw.cv/train.jsonl          2f5276c27111bd544f63b0935067675dc573403dc750a5aa92b3eea80adb79bd
recipe_africa/data/yo/train_ipa.jsonl         631ed4637ca8c0dee9722b40ae697d9bad2558ccdd24addc10558938f0b5d01a
recipe_africa/data/yo/train_aligned.jsonl     da4b244b6f7a64b5e435f878b498c2f048619ba87e3793cfb80e2841f455ea0a
recipe_africa/data/yo/train.jsonl             5d35e3081d8d9fe80bead333b993f0789a9bfd7614a017813097db156bfd6f4f
pilot_xhsn/data_N/train_ipa.jsonl             cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2
```

Closure manifests such as `pilot_xhsn/data_N/train_ipa.jsonl` contain duplicate
paths also present in language-specific manifests. They are useful provenance
evidence but are not an automatic canonical source: a future builder must
declare a priority and fail on conflicting duplicate records.

The Mac checkout of `../mynah-s2s` contains the historical builder, scripts,
reviews and provenance notes, but not the 11,412-row `r9pool7s` data file or the
source audio corpus. The full pool and source metadata therefore cannot be
reconstructed from the Mac alone; this is precisely the reproducibility gap the
new release pack is intended to close.

## CPU timing diagnostic

The read-only timestamp audit used the existing source word timings and the
pool's `words_prompt` split. It is an exploratory acoustic proxy, not a new
evaluator and not a claim about generated speech. Across the EU rows with safe
orthographic alignment, median inter-word gaps were approximately 0.08 s for
verified no-boundary positions, 0.24 s for minor boundaries, 0.40 s for major
boundaries, and 0.30 s for questions. Africa/Xhosa showed the same qualitative
pattern: Swahili 0.10 s vs 0.42 s (none/minor), Yoruba 0.12 s vs 0.46 s, and
Xhosa 0.10 s vs 0.10 s for the currently small minor-boundary sample. This
supports the hypothesis that useful prosodic supervision is present, while the
Xhosa result is inconclusive and the punctuation mapping still needs a
corpus-aware audit.

## Diagnostic subset versus definitive pool

The preferred definitive design is to preserve all 11,412 rows and all seven
languages. A future typed receipt should encode explicit row-level
`annotated`/`unannotated` state; it must not drop punctuation-free corpora and
must not encode unknown boundaries as all-zero known negatives. The historical
IPA, audio, speaker, split, stress and tone fields remain unchanged.

A smaller typed subset is acceptable only as an `EXPLORATORY` diagnostic. It
must be the same byte-identical manifest for A0 and A1, stratified by
`(language, source_corpus)`, with deterministic hash ordering and explicit
boundary-type counts. Italian MLS and any punctuation-stripped Swahili stratum
must remain represented as unannotated or be reported as a deliberate style
change; silently dropping them would confound a prosody comparison with a data
change.

The existing 23-language dev file remains unchanged. A future receipt may
derive the trainer's seven-language projection from that exact hash, but must
not invent a new dev corpus. Its size makes it a training sanity monitor, not a
prosody decision panel; authoritative decisions need a preregistered held-out
generation panel.

## Required work before a definitive receipt or GPU launch

1. Add and independently review an explicit `boundary_known`/unannotated state
   in the schema, encoder, trainer, evaluator and inference contract; preserve
   the four existing boundary types append-only.
2. Stage all source manifests into one hashed input set and reject conflicting
   duplicate paths. Include dataset revisions, licences and retrieval
   procedures.
3. Audit the punctuation rate by `(language, source_corpus)`, especially all
   Italian MLS and the low-boundary Swahili CV stratum. Inspect the 995
   exclusions by token pattern before deciding whether any can be safely
   recovered.
4. Verify source duration, split timestamps (`pause_s`, `prompt_s`,
   `target_start_s`) and word-level base-phone correspondence for all
   source-IPA mismatches. Do not regenerate the pool IPA.
5. Extend the builder to cover the real EU/Africa/Xhosa layouts and the 400
   Italian audio-fallback rows, then run two clean deterministic builds and
   require byte-identical train/dev manifests, A0/A1 manifests, receipts and
   checksums.
6. Run the worker torch tests and update the prosody source pin and ledger only
   after the final reviewed revision. Neon must review the actual changed code
   before any A0/A1 queue entry is admitted.

No GPU job, training, checkpoint modification, release upload, or new HF upload
was performed by this audit.
