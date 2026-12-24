# D2B receipt — PT-native recognizer (2026-12-23/24 night)

Design: `D2B_DESIGN_NOTE.md`. Review: `d2b_review/` (OpenCode,
APPROVE-WITH-FIXES; fixes applied). Corpus: FLEURS pt_br via
`d2b_corpus_prep.py` (fixed version): TRAIN_CTC 3170 rows / 11.39 h,
VAL_CTC 914 / 3.19 h, inventory 75 phones, zero phone-tuple/PCM
overlap vs battery, G2P fail rate 0 (espeak-ng 1.51 route measured).

## Head-only arm (trainer v2, cached final features)
- v1-native smoke (2 epochs, 64 rows): pipeline OK, PER ~0.94 (void
  metrics per review). Full v1 run stopped by coordinator at epoch 1
  (15+ min/epoch through frozen encoder backward).
- v2 (d2b_train2.py): equivalence selftest PASS (rel 1e-7 sum-to-sum
  after CTC reduction alignment). Cache float16. TRAIN2 (lr 1e-3):
  crashed epoch 7 (atomic-save rename bug, fixed). TRAIN3 (lr 3e-3,
  60 epochs): **best VAL PER 0.367 @ epoch 54** (receipt in
  D2B-HEAD3/head/train_receipt.json). Above Neon's 0.25-0.30 gate:
  head-only arm insufficient -> unfreeze arm triggered.
- Battery with HEAD3 (d2b_calib_battery, phone mapping census
  196/196): see lock result appended below when complete.

## Unfreeze arm (encoder top-4) — incidents
- v3 manual-encoder trainer (d2b_train3.py): equivalence PASS with
  random head (rel 5e-3) but FAILS with trained init head (rel 1.53):
  padded-batch extraction leaks conv-edge effects (projection of
  zero pad frames) into valid-edge features, amplified by trained
  head weights. Per-row extraction + per-row equivalence then hit a
  CUDA device-side assert in the manual encoder path (TRAIND3).
  Manual path abandoned for tonight.
- Two kernel OOM kills during in-RAM extraction (01:51, 02:10) also
  killed the queue worker and the detached battery; worker recovered
  via keeper procedure (heartbeat moved aside, start_worker.sh).
  Disk-streamed extraction fixed the OOM in v3 anyway.
- Fallback (running): v1 native forward + init-head-from HEAD3 +
  unfreeze-topk 4 @ 0.1x lr, 12 epochs (entry SA-E1-DGX-D2B-FTNATIVE).
  Native path needs no equivalence proof (it is the reference).

## Lock test status
Pending: battery(HEAD3) result + battery(FT) result under the
unchanged v3 lock rule (d2b battery variant, mapping recorded).
