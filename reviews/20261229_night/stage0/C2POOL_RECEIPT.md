# C2 labeled pool build receipt (2026-12-29)

Builder: `build_c2_pool.py` (this directory), run on dgx1 via cpu.sh
(detached, PID recorded in session log), output
`~/upb-runtime/exp/nc1/N28C2POOL/` (donor_labeled.jsonl,
replay_labeled.jsonl, wav/ trimmed tails, pool_receipt.json).
Elapsed 7997 s. STIT speech_bounds sha256 afe2ca24…;
progress_labels sha256 36d0c812… (frame-start semantics).

Inputs: pilot pools (SEQSTEP6C0 config) — donor
staging-step4/ar_donor/R1.jsonl seeded subset 4000/10074 (seed 23),
replay staging-step4/replay_pvdeespt_trim.jsonl full 3021.
Trainer-identical encode path (convert_audio 24 kHz, no
UPB_TRIM_SILENCE as in pilot entries); rows with trailing silence
>0.25 s retrimmed to speech_end+0.1 s (1281 rows), labels computed
on the exact wav the trainer encodes.

Coverage (fail-closed rejects counted, never repaired):
- kept 5323 (donor 2541/4000 = 63.5%, replay 2782/3021 = 92.1%)
- reject_unmapped 1666 (Arabic inventory gaps dominate donor),
  reject_no_speech 31, reject_viterbi 1, reject_len_mismatch 0.

acoustic_done positives: donor median 2.0/row (mean 1.59, 94.1% of
rows ≥1), replay median 2.0 (mean 1.69, 96.4%). Prereg degenerate
rule (median < 2) NOT triggered — ending lane thin but viable.

Shootout feasibility: 500 steps × batch 8 needs 1000 donor draws
(pool 2541) and 3000 replay draws (pool 2782, sampler cycles) —
complete without pool size being a confound. A0/A1 use identical
labeled pools (A0 ignores label fields).

Next gate: SA-N28-C2SMK-S1 (run.sh smoke, 6 steps) queued after
this receipt; matched arms only after smoke telemetry shows
progress_frames > 0 and checkpoint carries progress_heads.
