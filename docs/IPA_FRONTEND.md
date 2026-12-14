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

## Historical route clarification for the next matched intervention

The owner's historical intent was not an all-MIT frontend for every G1 language. The owner-authored MIT tables were
developed for languages where an adequate permissive/commercial alternative was missing or unsuitable. For `cs`,
`en`, `hi` and `it`, the historical and Mixed routes normally used eSpeak-ng under their declared frontend receipts.
This is a historical fact about the route, not permission for an undeclared fallback.

Therefore the planned `G1.1` frontend intervention is a **three-route matched derivation**: preserve the four
historical `cs/en/hi/it` routes exactly, and replace only the declared `sw/xh/yo` routes with independently reviewed
owner-authored MIT tables. It must preserve the original 11,412-row membership, audio, prompts, split, order and
evaluation protocol. It is not labelled "all-MIT", and it must not be conflated with the separate prosody derivation.
The four-language MIT frontend workstream remains optional future work and is not a prerequisite for Track B.

## Canonical future route

The candidate MIT rule frontend is the preferred source for a language with a reviewed table and verified
lineage/attribution. A declared historical eSpeak route may be retained only as an explicit matched control or
historical compatibility route; it is never selected silently. A row is authoritative only if its receipt records:

| field | requirement |
|---|---|
| `frontend_id` / version | stable name and exact revision or commit |
| implementation hash | full SHA-256 of the rule engine and tokenizer/normalizer |
| table hashes | full SHA-256 of every language table, pre-rule and rewrite file used |
| `route` | actual per-row route, for example `candidate_rule_tables:yo`; never inferred later |
| input/output hashes | raw and normalized orthography, source IPA, candidate IPA and final hashes |
| status | `CANDIDATE_RULE_EXECUTION_CLEAN`, declared cleanup, `NO_MIT_TABLE`, alignment failure or unsafe fallback |
| rights | software, tables, output labels, source dataset/audio, foundation, codec and weights separately |

`NO_MIT_TABLE` is a valid diagnostic state, not permission to use eSpeak. For the planned three-route intervention,
`cs/en/hi/it` must instead carry an explicit, hashed historical route copied from the G1 receipt; a missing or
ambiguous historical route still fails closed. Any missing or mismatching source IPA, unmapped character, silent
passthrough, unexpected spelling normalization, word-count change or hidden backend fallback fails closed and keeps
the derived row non-authoritative. The candidate-clean status proves execution and row-contract checks only; it
never proves table lineage, licensing or training authority.

## Current G1 CPU comparison

The v7 MIT tool (`MAIN_COMMIT` `c3c7bd7+review-fixes`) was recovered on `dgx2`. Among G1 languages it has candidate
tables for `sw`, `xh` and `yo`; `cs`, `en`, `hi` and `it` have no recovered MIT table because the owner never created
one for them. The missing four languages therefore remain explicit historical eSpeak controls in the planned
three-route comparison, not silent `NO_MIT_TABLE` substitutions.
The corrected comparison uses the deployed UPB `schema_v3` parser, a traced rule-engine route, explicit stress
controls, word-boundary checks and fail-closed handling of unknown/diacritic output. Its current worker derivation
was rebuilt in two fresh directories with byte-identical sidecar, report, checksum and STIT-receipt inputs; no pool,
checkpoint or audio was changed. The full provisional result is in
`reviews/20261214_prosody/G1_MIT_IPA_COMPARISON.md`.

This remains a label-lineage comparison, not a prosody result. Stress, tone, segment identity and duration changes
can couple a frontend relabel to acoustic behaviour, so they are not interpreted as purely non-prosodic effects.
The corrected sidecar is diagnostic and non-authoritative until the missing-language routes, unsafe rows and Neon
review gate are resolved.
