# Neon CFG investigation reconciliation — 2026-12-15

Reviewer: Neon High (`gemini-4-neon-high`, effort high, read-only plan mode).
Bundle (11 files, 74,525 bytes): `PROMPT_NEON_CFG1_20261215.md`.
Answer: `NEON_CFG_INVESTIGATION_20261215.md`. Marker confirmed, rc=0.
Verdict: **PROCEED TO STAGE 0 FIRST; HOLD GPU SWEEPS UNTIL STAGE-0 + STAGE-1
TOMOGRAPHY COMPLETE.** No training, threshold or serving change authorised.

## Accepted corrections to our framing (all applied to receipts)

1. Bookkeeping: the single cfg=2 cap (`fr__7239_2432_000061`, capped under
   both, peak ≈ −2.78 → −5.48) sits in `cfg1_capped`, not completed-both.
2. Metric aliasing: cfg=1 PER 0.168 is **not** "near-natural" — total edits
   +61% vs cfg=2, deletions ×2.58. Receipt wording corrected.
3. `tail_ins≈0` does not prove non-stopping leaves PER unaffected:
   truncation deletions are the blind spot. Stage-0 v2 measurement:
   tail deletions 82 total (63 on capped) vs 1 at cfg=2 — real but minority;
   internal deletions dominate (404 vs 186).
4. `eos_last` on completed items is right-censored at the crossing frame
   (countdown=1): means of `eos_last` on completed items are uninformative
   beyond "crossed". Tomography must log pre-crossing trajectories and
   shadow frames.
5. Implementation facts now on record: `row_uncond` drops voice **and**
   text (CFG extrapolates both); `out_norm` precedes CFG so guided z leaves
   the LayerNorm sphere (norm inflation candidate, testable by rescale);
   `objective3.py` draws text/voice dropout independently, so a
   voice-only unconditional row is in-distribution (Neon arm 4A feasible).

## Adopted mechanism hypotheses (not conclusions)

- **Direct contrastive EOS:** `eos_guided = eos_uncond + cfg·(eos_cond −
  eos_uncond)` (affine head) — mid-utterance Δeos<0 suppresses false stops
  (pre-stop mean −7.11 at cfg2 vs −5.30 at cfg1), at utterance end Δeos>0
  boosts crossing; weak cond-only calibration (eos_weight 0.1) is masked
  at cfg=2.
- **M-A absorbing post-end attractor:** capped traces peak (mean max −3.48)
  then decay to −6.14 — miss the narrow end peak once, never recover.
- **M-B duration-stretch truncation:** cfg=1 completed items run +46%
  duration; capped items already longer at cfg=2; wall truncation yields
  tail deletions (measured component above).
- **M-C speaker/prompt clustering:** confirmed by Stage-0 speaker counts
  (fr-8582 6/6, fr-8778 7/8, fr-12541 7/8 vs fr-12981 0/3).
- **4k link (opposite poles hypothesis):** overexposure grows
  `‖z_cond−z_uncond‖` under constant LR → guided norm inflation (insertions,
  RMS +3.7 dB) at cfg=2, while cfg=1 removes the contrastive EOS boost.
  Falsifier pre-registered in §23 Stage-2 (`FX3-4k @ cfg=1.5`).

## Adopted programme (preregistered in SUPERVISED_TRACK §23)

Stage 0 (done at takeover, 0 GPU-h) → Stage 1 tomography 28 items ×
{TF, C22, C11, C21, C12} + shadow frames + R=1/R=2 parity (~0.2 GPU-h,
needs the diagnostic script + pure tests first) → Stage 2 gated arms
(cfg 1.35/1.6, best decoupled/rescale/text-only, FX3-4k@1.5 falsifier;
~0.3–0.45 GPU-h) → Stage 3 only on a Stage-2 pass. Efficiency honesty:
any cfg≠1 keeps R=2 (zero per-step saving); cfg=1 is net slower
end-to-end (1.7× frames); RTF_ref protocol adopted for any future claim.

## Unverified by Neon (explicit)

`objective3.py` dropout/EOS-loss details (now checked by coordinator:
independent draws; EOS loss on all rows), raw per-frame traces/WAVs,
runtime `n_steps`/`eos_countdown` values. Stage-1 script must verify
parity (`R=2,cfg=1` vs `R=1,cfg=1`) before any mechanism claim.
