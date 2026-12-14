# UPB IPA frontend contract

This document defines the canonical frontend policy for future UPB datasets. It does not rewrite G1-original.

## Historical G1

G1-original is the immutable 11,412-row pool `data/r9pool7s/train.jsonl`, SHA-256
`44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`, joined exactly to
`pilot_xhsn/data_N/train_ipa.jsonl`, SHA-256
`cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2`. Its historical frontend is joined to the
frontend-2 arm receipt (`6e074bb`, `espeak-ng` 1.51, Yoruba `rules`, Swahili/Xhosa eSpeak routes), but that receipt
is arm-level rather than per-row executable evidence. The MIT relabel is not in G1 genealogy; historical routes for
other languages are not inferred from that receipt.

The model, codec, foundation, dataset/audio and frontend are separate provenance and licence components. In
particular, the GPL licence of a phonemizer is not assumed to propagate automatically to ordinary generated IPA
labels or to a trained model; distribution still requires a component-level rights review, including dictionaries,
tables, source audio and speaker permissions.

## Canonical future route

The candidate MIT rule frontend is the preferred source for any language with a reviewed table and verified
lineage/attribution. A row is authoritative only if its receipt records:

| field | requirement |
|---|---|
| `frontend_id` / version | stable name and exact revision or commit |
| implementation hash | full SHA-256 of the rule engine and tokenizer/normalizer |
| table hashes | full SHA-256 of every language table, pre-rule and rewrite file used |
| `route` | actual per-row route, for example `candidate_rule_tables:yo`; never inferred later |
| input/output hashes | raw and normalized orthography, source IPA, candidate IPA and final hashes |
| status | `CANDIDATE_RULE_EXECUTION_CLEAN`, declared cleanup, `NO_MIT_TABLE`, alignment failure or unsafe fallback |
| rights | software, tables, output labels, source dataset/audio, foundation, codec and weights separately |

`NO_MIT_TABLE` is a valid diagnostic state, not permission to use eSpeak. Any missing or mismatching source IPA,
unmapped character, silent passthrough, unexpected spelling normalization, word-count change or hidden backend
fallback fails closed and keeps the derived row non-authoritative. The candidate-clean status proves execution and
row-contract checks only; it never proves table lineage, licensing or training authority.

## Current G1 CPU comparison

The v7 MIT tool (`MAIN_COMMIT` `c3c7bd7+review-fixes`) was recovered on `dgx2`. Among G1 languages it has tables for
`sw`, `xh` and `yo`; `cs`, `en`, `hi` and `it` have no recovered MIT table and were not assigned another backend.
The corrected comparison uses the deployed UPB `schema_v3` parser, a traced rule-engine route, explicit stress
controls, word-boundary checks and fail-closed handling of unknown/diacritic output. Its current worker derivation
was rebuilt in two fresh directories with byte-identical sidecar, report, checksum and STIT-receipt inputs; no pool,
checkpoint or audio was changed. The full provisional result is in
`reviews/20261214_prosody/G1_MIT_IPA_COMPARISON.md`.

This remains a label-lineage comparison, not a prosody result. Stress, tone, segment identity and duration changes
can couple a frontend relabel to acoustic behaviour, so they are not interpreted as purely non-prosodic effects.
The corrected sidecar is diagnostic and non-authoritative until the missing-language routes, unsafe rows and Neon
review gate are resolved.
