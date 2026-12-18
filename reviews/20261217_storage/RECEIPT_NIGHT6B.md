# Storage receipt — night-6 tranche B (2026-12-18 00:04–00:10 UTC)

Plan executed: `reviews/20261217_storage2/REPORT.md` §4, safe classes only.
E1-DERIVED deletions (D1/G2) deliberately NOT executed — derived evidence
checkpoints held for owner decision (inputs+receipts verified present by
the inventory; rebuild cost minutes, but deletion of derived artifacts
stays an owner-visible call).

## dgx (374G → 416G free)
- D2: `runs/PEER-W2-FLAT/train/checkpoint_008000.pt` deleted after
  re-hash equality vs `runs/W2-FLAT/train/checkpoint_008000.pt`
  (both 43d28723…).
- D5: A0-smoke-506c7da checkpoint_000000.pt (f2b8fe88…) +
  checkpoint_000010.pt (b71da9d3…) deleted; hashes in
  `~/upb-runtime/storage-cleanup-20261217b/d5_hashes.txt`; JSONs kept.
- D3: preview.2 staging dirs rc1/rev1/rev2/plain removed after verifying
  identical `model.safetensors` sha256 213c5def… across all five stagings
  (rev3 KEPT); RELEASE.json/README.md preserved under
  `storage-cleanup-20261217b/<dir>/`.
- D4: five stage-src/readout-src export dirs removed (git-archive
  regenerable at pinned commits).
- D6: nc1 copy checkpoints deleted after hash equality vs dgx2 origins:
  FRAR1R-S11@500 09fe810b…, SEQDIST-S11@500 58af13ac…, ESACQ-S11@500
  76c4e9ab… (hash list in `d6_hashes.txt`).

## dgx2 (382G → 443G free)
- G1: FROM-PEER R10 ×7 `.pt` deleted after hash equality vs dgx origins
  (CONS e3b6fc19…, CONS-CTL 437a34e8…, A4K-ANC de8e9e19…, A4K-S2
  3e38e21c…, S-NOSPK 0a14f953…, HYBRID-A4K 924f2dff…, HYBRID-XZ 83692833…;
  list in `g1_hashes_dgx2.txt`). `.json` sidecars retained in place.
  W2-HYBRID/W2-HYBRID-P2 untouched (pinned).
- G3: nc1 copy checkpoints deleted after hash equality vs dgx origins:
  B3DONOR25-11 @1000 3da12200…, @2000 9a154a10…, @4000 e09d1a75…;
  B1CTRL-11@2000 94087b2e…; DEACQ-S11@500 540bfcdb…; DEACQ-S23@500
  657efc17… (hash list in `g3_hashes_dgx2.txt`).

No origin checkpoint, pinned staging tree, intermediate, or evidence
recognition artifact was removed. Remaining owner-tier levers (not
executed): E1-DERIVED ×2 workers (~37G each), peer mirror, ROLLING/REPA
smokes, gen-wav subsets, intermediates — see storage2 REPORT §5.
