# Storage recovery on dgx1 (2026-12-26, overnight window)

Problem: free space fell to 351G (df), 1G above the keeper's 350G
fail-closed line, before six PLAST trainings (~15G each in checkpoints)
queued behind the KABIG generations. Guard NOT weakened or edited.

Rule applied (2026-12-24 precedent, reviews/20261224_night/
DISK_RECLAIM_RECEIPT.md): remove intermediate-step `.pt` files only from
concluded arms whose intermediates are named by no record; every final
(max-step) checkpoint, every queue-referenced step and every `.json`
sidecar kept. TFATTN-S71B dump untouched (named/kept, as on 2026-12-24).

Verification per arm before deletion: (a) no queue entry command
references the step (`exp/nc1/<arm>/train/checkpoint_NNNNNN.pt` census
over standalone.json), (b) no PLAN/STATE/FINDINGS/registry/review record
names the step (readout receipts checked where they exist).

Removed (22 files, ~110G):
- T3FRAGQ-S11 train: 000100, 000250 (final 000500 kept)
- SEQDEESR-S11 train: 000100, 000250 (000500 kept; queue GENs ref 500 only)
- DEFS0-S11, DEFS0-S23 train: 000100, 000250 each (000500 kept)
- PTA-W2, PTA-DE train: 000050, 000200, 000350 each (000100/000500 kept:
  both queue-named)
- KAEJ2AR2-S23, KAEJ2FS0AR-S23 train: 000100, 000250, 000500 each
  (001000 kept; records name the D1000 step only)
- ANCHORXL4000-11 train: 002000 (004000 kept)
- H1T01-S23 train: 000500 (001000 kept; readout receipt names H1T01@1000)

Explicitly NOT touched although large: SEQSTEP5D3AAR-S11 intermediates
(named/kept per 2026-12-24 receipt), K0Xb (2000/3000/4000 all
record-named), DEACQ-S11/S23 (PLAST parents), TFATTN-S71B.

Result: free space 376.8G -> 487.3G (statvfs GB; df avail 454G after).
Machine-readable receipt: ~/upb-runtime/disk_reclaim_20261226.json on dgx1
(sha256 prefix 00d5f8b8836b0784).
