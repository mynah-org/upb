# Neon High reconciliation — final G1 IPA frontend audit

Date: 2026-12-14. This is the reconciliation of Neon High's read-only
review `final3` with the corrected v45/v46 worker rebuild. It is not a claim
that the candidate frontend is MIT-authoritative.

## Independent review and correction status

Neon High reviewed the actual comparison source, pure tests, schema parser,
frontend policy, provenance note and comparison report. Its prior findings
were:

- **Medium, corrected:** stale Swahili candidate-clean prose count. The final
  report now uses 1,959 candidate-clean Swahili rows and 1,959/1,959 tone
  identity, consistent with the final route counts.
- **Medium, corrected:** arbitrary Unicode `P*`/`S*` edge stripping. The
  implementation now has an explicit punctuation allowlist, records removed
  codepoints, and fail-closes apostrophes, hyphens, symbols, unexpected edge
  characters and non-ASCII whitespace. Final worker totals are 5,678 allowed
  edge events, 56 unexpected edge events and 4 non-ASCII-whitespace events.
- **Low, corrected:** `verified_route_only` and execution-verified wording.
  The report and JSON use candidate-clean/execution-clean terminology; table
  lineage remains explicitly unverified.
- **Low, retained:** end-to-end `main()` coverage and a few metric-schema edge
  cases could receive additional synthetic tests. They do not promote an
  unsafe row or alter the current fail-closed classification, but the audit
  remains provisional.

The final exact-rerun attempt was made with the current 78-KB sanitized bundle
and `gemini-4-neon-high`. It returned no review because headless mode tried to
request a command permission and the request was auto-denied. Therefore this
file does not represent a fresh Neon verdict on the last byte revision; it
records Neon `final3` plus the independently verified reconciliation of its
findings.

## Final evidence reconciled

- Source IPA is present and equal to historical `transcript` for 11,412/11,412
  rows; source misses, mismatches and conflicting duplicates are zero.
- Final routes: 3,464 `CANDIDATE_RULE_EXECUTION_CLEAN`, 9
  `TRANSFORM_NON_IDENTITY`, 612 `UNSAFE_TRANSFORM`, 2
  `WORD_ALIGNMENT_MISMATCH`, and 7,325 `NO_MIT_TABLE`.
- v45/v46 sidecars, reports and checksum files are byte-identical. Both STIT
  receipt checks pass with 24 files; receipts are byte-identical and the
  cross-build comparison is `same_build == []`.
- The final comparison tool hash is
  `95633515f0bff8f8ca81d4106fd3394ea63f8f8d275b2bbf437144374fa65f93`.

## Verdict

| Scope | Status |
|---|---|
| Comparison implementation and fail-closed route corrections | **Code-level verified by Neon review plus reconciliation** |
| CPU comparison and deterministic worker rebuild | **CPU_ONLY_PROVISIONAL** |
| Candidate table lineage, attribution and licensing | **INCONCLUSIVE / UNVERIFIED** |
| Acoustic or prosodic superiority over historical `data_N` | **INCONCLUSIVE** |
| Promotion to training-authoritative pool | **NO-GO** |

The hard scientific blockers remain: 7,325 rows have no candidate table,
614 rows are unsafe or misaligned, table provenance/licensing is unresolved,
and no acoustic adjudication or matched training shows that the candidate
labels improve the model. The next discriminating step is zero-GPU acoustic
adjudication on stratified real G1 clips, followed only after lineage and
route gates by a preregistered matched historical/control/candidate training
comparison with an explicit owner GO.

Not verified here: complete upstream licensing of every candidate table and
rewrite, per-row historical frontend provenance, acoustic faithfulness, GPU
training behavior, or any promotion of the relabelled pool.
