# G1 MIT comparison report check

Date: 2026-12-14. This check is a CPU/read-only consistency record; it does
not promote the candidate relabel to a training pool.

- v45 and v46 were run in fresh worker directories through
  `fable-upb-staging/cpu.sh`.
- Sidecar, report and `SHA256SUMS` outputs are byte-identical across the two
  runs. STIT `receipt.check` passes for both receipts with 24 files, and the
  cross-build `same_build` result is empty.
- The report route total is `3464 + 9 + 612 + 2 + 7325 = 11412`.
- Per-language row totals are `1991 + 1816 + 1518 + 2000 + 2000 + 348 +
  1739 = 11412`; candidate-clean rows are `1959 + 229 + 1276 = 3464`.
- The source join reports 11,412 present source IPA values, zero missing,
  zero mismatches, zero source misses and zero conflicting duplicates.
- The local pure regression suite is `12 passed`.

Final artifact hashes are recorded in
`G1_MIT_IPA_COMPARISON.md`; the comparison tool hash is
`95633515f0bff8f8ca81d4106fd3394ea63f8f8d275b2bbf437144374fa65f93`.

Still unverified: upstream table lineage and licensing, per-row historical
frontend execution, acoustic faithfulness, GPU behavior and any scientific
benefit from training on the candidate labels.
