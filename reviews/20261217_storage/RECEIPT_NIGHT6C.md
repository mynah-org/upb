# Storage receipt — tranche A owner-authorised (2026-12-18)

Owner GO in chat 2026-12-18 ("si pulisci"): delete `.pt` payloads of the
December audit-run staging dirs and E1-DERIVED, retaining all JSON,
configs, results and transplant receipts. Queues verified idle and no
process from the trees active immediately before deletion (14:18 UTC).

## dgx (406G → 717G free)
- Audit runs (77 `.pt`, 273.4 GiB, list in
  `dgx_auditruns_pt_list_20261218.txt`): RNG-AUDIT-HYBRID-V3{,-Y},
  W2-ATOMIC, W3R-REPA, W3R-SECONDARY-REPA, W1-REPRO, W1-DROPFBM,
  ROLLING-SMOKE, REPA-SMOKE{,2} under
  `fable-upb-staging/regression/upb_native_r9/runs/`.
- E1-DERIVED (8 `.pt`, sha256 in `dgx_e1_hashes_20261218.txt`):
  SWAP-ENC/FLOW/L017/L1823OTH + B3500-D1REFIT{,2} + DE50-D1REFIT +
  T3C2-D1REFIT checkpoints. All transplant JSONs kept.

## dgx2 (428G → 766G free)
- Audit runs (76 `.pt`, 277.7 GiB, list in
  `dgx2_auditruns_pt_list_20261218.txt`): RNG-AUDIT-FLAT-V2{,-Y},
  W2-SHUF, W2B-FLAT, W3R-ZERO, W3R-SHUF, W3R-SECONDARY-{SELFTEST,SHUF},
  W3R-ZEROCHECK, W1-DROP, W1-R9, ROLLING-SMOKE, REPA-SMOKE2.
- E1-DERIVED (8 `.pt`) + E1-DERIVED-moved-20261217 (5 `.pt`), sha256 in
  `dgx2_e1_hashes_20261218.txt`.

Kept deliberately: W2-HYBRID{,-P2}, W2-FLAT, W2T-FLAT (registry pins /
trimmed-parent baseline), gap_cycle originals, AUDIT-EVIDENCE trees,
v3/v6/v7/v8 staging, all nc1 arm checkpoints.

## Non-UPB heavy inventory (measured 2026-12-18, NOT deleted — owner call)
- `frankenstein-lab/` 530G dgx / 719G dgx2 (phon/ corpora 394G/453G —
  MLS audio also referenced by UPB DE eval; envs/caches/deltas rest).
- `mynah-s2s*` family ≈270G dgx / ≈215G dgx2 (neighbouring project;
  its `.venv-v2` is the interpreter used by UPB `eos_dump` entries).
- `disk/` 153G dgx / 188G dgx2 (`mix` 122G/98G, `ft-audio` 31G/90G —
  provenance unidentified by this inventory).
- `upb-remote-evacuation-20261129/` 593G dgx / 350G dgx2 (canonical
  trees KEEP; dgx peer-mirror subset ~337G needs re-compare — Dec-12
  compare FAILED, see storage2 REPORT §5).
- `itsnap/` 34G each (snap system dirs), `qwen-ft` 16G (dgx),
  `omni*`+venvs ≈25G, `keyra*`, `transplant-lab` 11G (dgx2),
  `acestep-oracle` 5.2G (dgx2).
