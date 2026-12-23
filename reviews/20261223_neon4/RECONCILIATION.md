# Neon #4 reconciliation (2026-12-23)

Answer: `ANSWER.md` (marker confirmed; Neon also read live source).
Verdict: pin-bump + rerun plan INSUFFICIENT as scoped; extend per
D0-D5 roadmap revision. No GO granted (none inferred).

Adopted + executed locally same day:
- F-4 fix verified PARTIALLY sufficient by Neon (side-channel fragility
  + residuals noted; leak itself closed, tests pass). Residuals logged
  in roadmap (return-value refactor preferred long-term).
- S69-04 five-file fix confirmed directionally correct; NEW-2
  (viterbi None crashes), F-7 (training empty-span counters), NEW-4
  (test blank-in-targets) FIXED locally after Neon #4.
- Part A: NEW-1 (untruncated head-silenced wav) + F-3 fixed locally
  (stop-slicing, None->abstain, empty-IPA guard, offset without +1);
  completeness redesign (verify-based, calibrated battery) adopted as
  roadmap D2 prerequisite — no Part A rerun before calibration gates.
- STIT helper: Neon NEW-3 confirmed (no owner, None crash, silent
  out-of-range). Superseded by pin-lineage branch
  `upb-pin/8b9631f-contract-fixes` (0bc58f9): owner-aware fail-closed
  phone_frames + phone_spans, viterbi blank/OOV validation, map_phones
  NFC-collision refusal; full suite 558 passed. Divergent
  research-branch helper abandoned. Pin bump NOT executed (owner GO
  required; byte-identical fixture replay pending).
- Highest-risk unexamined seam (worker-only kab_probe*/score_recognition/
  eos_head_refit) adopted as roadmap D0 item 1.

Rejected: nothing material. F-34 correction (clock mismatch not the
cause of 0/23) accepted — deterministic under the encoding bug.
