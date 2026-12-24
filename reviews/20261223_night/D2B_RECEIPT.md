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
- Fallback: v1 native forward + init-head-from HEAD3.
  FTNATIVE (head + top-4 joint, topk lr 3e-4): epoch 0 PER 0.713,
  epoch 1 0.685 — joint training destroyed the converged head init;
  killed by coordinator (exact PID) at ~epoch 1.
  FTNATIVE2 (head frozen, top-4 @ lr 1e-3): diverged at epoch 0
  (loss 14977, VAL PER 1.000) — encoder features destroyed under a
  frozen head; killed by coordinator. FT arm abandoned: the binding
  constraint is not encoder adaptation but dialect (below).

## pt-PT data path (checked 04:11, rejected)
- FLEURS has no pt_pt config (google/fleurs at pinned rev and at
  main: only pt_br) — European Portuguese awaited data does not
  exist in FLEURS.
- remynd/common_voice_pt_pt mirror (2093 train + 524 test rows,
  ~1.9 h): declared accents include Brazilian ones ("Nordestino");
  dialect provenance unverified and size small. Not used.
- Consequence: HEAD3 is a pt-BR recognizer scored on a pt-PT
  battery; its lock result characterizes the dialect confound, it
  cannot certify a PT-native instrument. A verified pt-PT corpus
  (Common Voice pt-PT locale with speaker/accent metadata, under
  its CC0 terms from the canonical source) is required next.
- Procurement probe 04:36: HF canonical CV17 (mozilla-foundation/
  common_voice_17_0) exists but exposes no parquet conversion
  (endpoint 404) and no licence in card metadata; CV18 is gated
  (401). Pseudo-labelled mirrors rejected (ASR-generated labels).
  Scoped next step: Mozilla bulk dump for the pt locale, filter
  validated.tsv by accent metadata to the Portugal subset, record
  CC0 terms from the canonical source at download, then the same
  prep/train/battery chain with unchanged gates.

## Lock test status — battery(HEAD3): LOCK_FAILED (2026-12-24 04:26)
Full output: worker `~/upb-runtime/d2b_battery_out.json`,
sha256 cf0f6ec7…2e1, battery_version d2b-1, unchanged v3 lock rule
(recall ≥0.9, false-complete ≤0.1, pooled over languages).
- Pooled: LOCK_FAILED no_feasible_tau (0 feasible tau / 4493
  candidates); best Youden recall 0.175 @ false-complete 0.073.
  Pooled positives include languages outside the recognizer
  inventory (2090 mapping abstentions per label).
- PT slice (post-hoc descriptive, NOT a lock): 196/196 measured, 0
  abstentions (census held). At pooled tau: COMPLETE recall 0.913
  but DROP_LAST1 false-complete 0.827, WRONG_FINAL 0.816 — the
  pt-BR head cannot certify the final (usually reduced) PT phone.
  PT-only best Youden: recall 0.668 @ FC 0.230 (tau 0.112).
- Verdict: PT-native instrument NOT locked. D3 oracle stays gated
  OFF. Next instrument step requires a verified pt-PT corpus
  (canonical Common Voice pt-PT locale, CC0, with accent/speaker
  metadata) or a recognizer whose inventory/training matches the
  battery dialect; gates unchanged.

## Budget (this D2B arm)
GPU entries finished after the 23:38 guard merge: D2B2/D2B3
selftests+trains (incl. HEAD3-producing TRAINC), FTNATIVE,
FTNATIVE2, PTPT-failed ≈ 2.65 GPU-h wall (queue finished-started).
Formalised 04:34Z via standalone/budget.py (guard COMPLETE):
**used_h 214.417/380, remaining 165.583** — includes the TRAINB
interruption charge 01:02→03:34Z (2.53 h) for an attempt that
actually ran ~0.14 h (OOM-killed 02:10 local); corrected value
≈212.0. TRAINB stale RUNNING resolved by qrecover (--assume-dead,
verified no process) + qhold (HELD); worker restarted, heartbeat
verified. Deployed-file hashes verified on dgx1 04:34 (d2b_train,
prep_ptpt, tf_attn_abl match local; worker budget_guard.py
differs from local main — sync pending, formal reading used the
worker copy). dgx2 read-only: staging UPB ef1cb714, STIT pin
8b9631f3, untouched.
