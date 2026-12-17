# Storage cleanup receipt — 2026-12-17 (owner-authorised selective cleanup)

Inventory: `reviews/20261217_storage/REPORT.md` (subagent, read-only).
Executor: coordinator. No unique artifact deleted; gate unchanged (375 GB).

## dgx (368 GB → 545 GB free, +177 GB)

1. **E1-DERIVED checkpoints (regenerable)** — deleted 14 `*.pt` (66 GB) in
   `~/upb-runtime/exp/nc1/E1-DERIVED/`; all 14 JSON receipts kept in place.
   Basis: inventory verified every receipt's base+donor inputs exist on dgx
   and `derive_transplant.py` sha matches receipts (`536544bc…`); rebuild
   procedure = the receipted transplant commands (not re-run). Removed-file
   listing: `~/upb-runtime/storage-cleanup-20261217/e1_derived_removed_ls.txt`.
   (5 further derived files were moved to dgx2 on 2026-12-16 night-2,
   hash-verified, `E1-DERIVED-moved-20261217/`.)
2. **FROM-PEER duplicates (verified)** — deleted 24 of 25 dirs in
   `~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/`
   (112.2 GiB). Verification before removal: every `.pt` sha256 MATCHES its
   `fetch.json` sha256 (24/24, log in
   `~/upb-runtime/storage-cleanup-20261217/frompeer_hashes.txt`), and every
   original exists on dgx2 (`runs/<ARM>/train/` ×22;
   `~/fable-upb-staging/gap_cycle_20261211/runs/PARENT/W2-REL{1,2}/train/` ×2).
   `fetch.json` copies preserved in `frompeer_fetch/`; sizes in
   `frompeer_removed_sizes.txt`. EXCLUDED/KEPT: `R10-HYBRID-XZS-S3` (named by
   12 BLOCKED dgx queue entries).

## dgx2 (527 GB free — already compliant, no action taken)

- Live `FROM-PEER/W2-HYBRID` (pinned + RUNNING/PENDING references) untouched.
- Optional verified duplicates (B3DONOR25-11 copy 14 GB, R10 FROM-PEER copies)
  left in place — not needed for margin.

## Explicitly NOT deleted / not verified

- Peer-runtime mirror (337.5 GiB, dgx): Dec-12 full compare FAILED on 13 WAV
  header-byte diffs → AMBIGUOUS, kept.
- External backup: no external volume mounted on the Mac; the 2026-11-29
  archives on dgx exclude checkpoints/weights/datasets/WAVs by design — no
  checkpoint deletion relied on them.
- E1 rebuild not executed (inputs+procedure verified only); FROM-PEER dgx2
  originals hash-spot-checked previously (4/4) + presence 24/24 today;
  dgx-copy integrity is hash-proven against fetch manifests.
