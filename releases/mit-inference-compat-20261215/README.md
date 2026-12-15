# MIT frontend — inference-only compatibility bundle (2026-12-15)

Diagnostic bundle for the candidate MIT IPA frontend tables for `sw`, `xh`
and `yo`, evaluated against the previously published checkpoints. **No model
was retrained for this bundle, and no published release was modified.** The
existing release folders (`v0.2.0-preview.2-rev3`, `v0.2.0-preview.1`,
`v0.1.0`) are unchanged.

## What this bundle is

- A CPU derivation of the candidate MIT IPA sidecar over the 11,412-row G1
  pool, plus strict-IPA serving checks of the admitted panel on the published
  G1, A0 and A1 checkpoints.
- Evidence files only: derivation report, unsafe-row audit, panel receipt and
  per-render records. No audio and no voice prompts are redistributed here;
  generated waveforms contain voices cloned from corpus recordings whose
  redistribution is not a voice-cloning consent record.

## Route counts (current tables, sidecar-v2)

| route status | rows |
|---|---:|
| `CANDIDATE_RULE_EXECUTION_CLEAN` | 3,681 |
| `TRANSFORM_NON_IDENTITY` | 23 |
| `UNSAFE_TRANSFORM` (quarantined) | 381 |
| `WORD_ALIGNMENT_MISMATCH` (quarantined) | 2 |
| `NO_MIT_TABLE` (historical route retained, cs/en/hi/it) | 7,325 |

Unsafe rows by language: `sw` 32, `xh` 119, `yo` 230; the 2 alignment
failures are Yoruba. Unsafe and alignment rows are quarantined: they are
never silently repaired, dropped into a training subset, or routed through a
fallback frontend.

### Count reconciliation (381 vs 612)

An earlier audit of the December-14 `v45a` derivation reported 612 unsafe
rows. That derivation used the previous Yoruba table. The current sidecar
uses the clean-room Yoruba v2 table (`yo.csv` SHA-256
`54611ac83627d3552160f08bded8d9b7bbf1405dcff815a9c28883107d6791bf`), which
moves 217 Yoruba rows from unsafe to clean and 14 to transform-non-identity.
Swahili (32) and Xhosa (119) unsafe counts are identical in both
derivations: their tables did not change. The 612-row audit remains correct
for the derivation it audited; the 381-row table above is the current-table
count and the one to cite.

## Status of the candidate tables — read before citing

- Rows labelled `CANDIDATE_RULE_EXECUTION_CLEAN` passed execution, trace and
  row-contract checks. This is **not** a MIT-verified status: in the
  derivation report, `table_lineage_verified` is `false`. Table lineage,
  licensing closure and acoustic adjudication are still open, so these rows
  are not yet authoritative training labels.
- If the matched acoustic/phonetic adjudication shows the candidate tables
  equivalent to the historical routes, they are the preferred frontend for
  future derivations on independence and maintainability grounds, even
  without a quality gain. Equivalence would not by itself imply retraining:
  where the resulting IPA is identical, existing pools are unaffected.

## Serving results (admitted panel, strict IPA, cfg 2.0, temperature 0.3, seed 11)

Panel: 10 rows — one historical control each for `cs/en/hi/it`, two
candidate-clean MIT rows each for `sw/xh/yo` (`PANEL_RECEIPT.json`).

| model | renders | pass | unknown-symbol rows | cap rows | MIT vs historical frame-count equal |
|---|---:|---:|---:|---:|---:|
| G1 | 16 | 16 | 0 | (in combined summary) | 12/12 pairs with A0 |
| A0 | 16 | 16 | 0 | (in combined summary) | 12/12 pairs with A0 |
| A1 (typed boundary sidecar supplied) | 12 | 12 | 0 | 0 | 4/6 pairs |

Frame-count agreement is a serving-compatibility observation only. It does
not establish IPA equivalence, acoustic superiority or phonetic correctness;
waveforms are not bit-identical and the panel is small.

## Files

| file | content |
|---|---|
| `REPORT_v2.json` | derivation report: route counts, fallback/cleanup event totals, table and schema hashes |
| `MIT_UNSAFE_AUDIT_V2.json` | row-level unsafe stratification of the same sidecar (reason buckets, by language) |
| `SUMMARY_G1_A0.json`, `records_G1_A0.jsonl` | strict-IPA serving records for G1 and A0 (32 renders) |
| `SUMMARY_A1.json`, `records_A1.jsonl` | strict-IPA serving records for A1 (12 renders, boundary sidecar `null/false` per word) |
| `PANEL_RECEIPT.json` | admitted-panel selection receipt and hashes |
| `SHA256SUMS` | SHA-256 of every other file in this bundle, generated last |

Derivation code (public research repository): `experiments/prosody/compare_g1_ipa_frontends.py`
(SHA-256 `95633515f0bff8f8ca81d4106fd3394ea63f8f8d275b2bbf437144374fa65f93`)
and `experiments/prosody/audit_mit_unsafe_rows.py` (SHA-256
`962066dc18048c7b0bc74caf9a9332e4dee5ed560844716799e35410b0b931e1`).
