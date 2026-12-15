# MIT route-count reconciliation — 381 vs 612 unsafe (2026-12-15)

Coordinator takeover verification. Conclusion: **both counts are internally
correct for the derivations they audited; they differ only in the Yoruba
table.** The current-table count to cite is 381 unsafe (sidecar-v2). The
12:41 `G11_MIT_INFERENCE_COMPATIBILITY_20261215_R3.md` statement that the R3
audit supersedes the v2 counts is superseded by this receipt: the R3 audit
receipt (05:51) stratified the older `v45a` derivation, while sidecar-v2 was
derived later (09:31) with the clean-room Yoruba v2 table.

## Evidence

| derivation | sidecar SHA-256 | clean | transform | unsafe | alignment | no-table |
|---|---|---:|---:|---:|---:|---:|
| v45a (2026-12-14, audited by R3 receipt 05:51) | `b9d252b1…a50bd2a8f` (audit-bound) | 3,464 | 9 | 612 | 2 | 7,325 |
| sidecar-v2 (2026-12-15 09:31, clean-room tables) | `cd14ecae…f2af2` | 3,681 | 23 | 381 | 2 | 7,325 |

- Streaming recount of `route_status` in sidecar-v2 on dgx reproduces
  3681/23/381/2/7325 exactly; REPORT.json SHA-256
  `e8495a15e132330f6688257c54c8fed4a39d26d65cdbc558109f7f600e8ab702`.
- R3 audit rerun on sidecar-v2 (dgx2, cpu.sh, script SHA-256
  `962066dc18048c7b0bc74caf9a9332e4dee5ed560844716799e35410b0b931e1`):
  receipt SHA-256 `062219a09f49b1bdfd5f1b4017fd32ae0d9f33304ac55dc56a18ce9b7c4e06bd`,
  same route counts, sidecar-bound to `cd14ecae…`.
- By language, unsafe is identical for sw (32) and xh (119) in both
  derivations. The whole delta is Yoruba: 461 → 230 unsafe, 1276 → 1493
  clean, 0 → 14 transform-non-identity (217 + 14 = 231 = 461 − 230).
- Table identity in sidecar-v2 REPORT: `yo.csv`
  `54611ac83627d3552160f08bded8d9b7bbf1405dcff815a9c28883107d6791bf`;
  `table_lineage_verified: false` (all candidate tables).
- Derivation code unchanged between the two: `compare_g1_ipa_frontends.py`
  SHA-256 `95633515f0bff8f8ca81d4106fd3394ea65f8f8d275b2bbf437144374fa65f93`
  in both the v2 report and the current tree.

## Disposition

- Cite **381 unsafe / 3,681 candidate-clean** for the current tables;
  label rows `CANDIDATE_RULE_EXECUTION_CLEAN`, never MIT-verified, while
  lineage is unverified.
- Keep the 612-row R3 event taxonomy as the audit method; its v45a counts
  are historical for that derivation.
- Owner listening suggests acoustic equivalence of the candidate frontend
  (also on sw/xh/yo) — hypothesis consistent with, but not proven by, the
  serving PASS (G1/A0 32/32, A1 12/12, zero unknown symbols). If matched
  adjudication confirms equivalence, adopt the MIT tables as the default
  frontend for future derivations on independence/maintainability grounds;
  no retraining is implied where the resulting IPA is unchanged.
- Possible phonetic issues to verify on existing audio (owner listening,
  not diagnoses): Swahili initial segment, missing Xhosa clicks (note: the
  CTC recogniser inventory cannot emit clicks, so PER readouts are blind
  there — acoustic inspection required).
