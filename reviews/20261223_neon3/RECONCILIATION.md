# Neon consultation #3 — reconciliation (2026-12-23)

Bundle: `BUNDLE.md` (6 files, 103,425 bytes, marker confirmed). Answer:
`ANSWER.md`. Verdict: HOLD on building verifiers/FSMs/training arms;
execute measurement and diagnosis first (D0/D1 measurer recovery,
calibrated Part A free-run autopsy, prefix-attention head scan).

## Adopted (confirmed against local evidence)

1. **D0->D1 order + enriched real-PT split + cache-once.** D1 alone cannot
   separate bug vs peakiness vs representation (span diagnostics needed);
   per-pair gates were vacuous at ~16 held nasals. Adopted into roadmap
   P0 (with hierarchical lock: D2 arms only if D1 fails to lock).
2. **Part A fix is insufficient alone** — forced Viterbi always ends at
   L-1, so index fix flips 0% complete to vacuous complete without a
   posterior/margin criterion calibrated on complete-vs-TRUNC_ONLY real
   speech (recall >= .90, false-complete <= .10). Adopted: Part A rerun
   is gated on that calibration. This also corrects my earlier implicit
   assumption that the one-line fix suffices.
3. **K-surrender roles separated.** Offline measurer: NO streaming-
   causality gate, YES flanking-masking context-isolation analogue
   (deep bidirectional layers can cause false negatives on steered
   audio via oral-context pull). Causal runtime verifier: W146/W114
   hard gate; bidirectional lv60 disqualified by construction. Adopted.
4. **Anti-leak structural rule (Q3 core):** acoustic scorer must consume
   ONLY causal generated latents — never z_pre_eos/hidden states (they
   contain the plan). My design doc's family B (GRU on z_t) violates
   this as a VERIFIER (fine as diagnostic probe). Adopted: verifier
   acoustic model is target-blind + causal; z-based probes are
   diagnostics only, never the gating verifier.
5. **Oracle EOS-suppression test** (~5 min GPU): suppress premature EOS
   +20 frames on failing pt items; phones-recovered vs garble decides
   whether any P2 retrofit guard can work. Adopted as P0.
6. **Head scan + ABL-TERM/SHIFT-END (Q4)** adopted as P0/P1 experiment
   (prefix-attention centre-of-mass heads under BASE/RATE_SLOW/
   TRUNC_ONLY + free-run failing items; causal masking interventions
   reuse Track C machinery).
7. **Q5 decision measurement adopted:** P3 aux-progress training only if
   free-run autopsy shows intact cursor + clean acoustics with spurious
   EOS firing; exposure-bias mitigation if cursor/latents drift under
   rollout; nothing if H-rate (faster clean speech) dominates.
8. **Ranking (iii) > (ii) > (i)** adopted. NeuTTS FSM (i) last: solves
   symbolic skip prevention UPB already has under TF, inherits
   unverified-plan risk, unit-scale mismatch at phone rate.

## Overclaims in MY documents (Neon items 1,2,7,8) — corrections applied

- S71B receipt Part A: "removes the urgency in any case" conflates TF
  capacity with free-run reliability — withdrawn (corrigendum appended
  to receipt). Joint-reading precision: "no measurable elapsed-time
  component" overstates; accurate form: pure timer rejected, pure
  progressx-silence rejected, consumed-length x missing-content
  interaction remains (FREEZE_TRUNC vs TRUNC_ONLY contrast).
- PROGRESS_TRACKING_DESIGN family D: 80 ms adequacy for phone progress
  and for sec.69d nasalisation are both UNVERIFIED hypotheses; vowel-
  nucleus/word-granularity fallback noted.
- DATASET_TIMING_AUDIT option 1: word-boundary jitter 1-3 frames is
  NOT small for short function words; Omni PT accuracy unverified.
- NEUTTS_AUDIT items (Neon 3,4): subagent text overclaims invariant
  enforcement (symbolic only) and says "Pocket cross-attention" —
  corrected by pointer note in dossier README (audit file itself is a
  dated subagent deliverable; corrections recorded here + roadmap).
- DUPLEX excerpt item 5 (Neon): W214b masking "would have caught" the
  collapse — superseded by bug diagnosis (S69-04); duplex sec.9b lv60
  paragraph likewise pre-fix snapshot.

## Rejected / modified with evidence

- Neon Q1 D1 "cache layers {6,8,10,12,16,18,20} once": adopted with the
  hierarchical lock caveat (their own condition); layer 18 addition is
  fine (forward is one pass anyway).
- Nothing else rejected; where Neon proposed gates stronger than my
  drafts (Part A calibration thresholds, Q3 battery thresholds), they
  are adopted verbatim into the roadmap — gates are raised, not lowered.
