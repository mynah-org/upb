# Level-II temporal-supervision feasibility screen — independent preregistration

Status: PREREGISTERED (2026-12-25 night, Neon High design Q4 adopted).
Independent of the original INDUCTION_PREREG variant (c), which remains
blocked on R_oracle (owner ratings A2 + ES oracle v2 pending). This screen
tests LEARNABILITY of temporal representations only. Zero EOS-efficacy,
serving, or promotion claims. Owner GO for experimental training screens
was granted for this window; this preregistration does not spend it until
arms L0/L1 (CPU) have run and the L2 implementation path is reviewed.

## Question

Do weak progress signals (variant-(a) p_hat AUC 0.72 natural-pre, M3
word-emission AUC 0.681) reflect (H_readout) a nonlinearly accessible
signal already in the frozen backbone, or (H_repr) a missing temporal
representation requiring minimal adaptation under temporal supervision?

## Targets (words[] QA'd anchor pools, no phone interpolation)

Per frame t (12.5 fps codec frames):
1. Word-emission event y_emit(t): 1 inside word intervals (nucleus-weighted
   word spans from anchor_words_shifted_v3; pt 158 valid, de 415, es 214,
   en 217 after EN fix; QA: offset<=250ms vs speech_bounds, window-filtered).
2. Remaining-word state y_rem(t) in {0,1,2,3+}; scored binary 0-left vs >=2-left.
Phonetic granularity stays IPA; controller granularity is lexical (binding
distinction from INDUCTION_PREREG).

Deconfounder (mandatory): elapsed-time-matched pairs — evaluate 0-left vs
>=2-left only on utterance pairs matched at the same elapsed frame t;
a pure clock scores AUC 0.50 there. Explicit CPU f(t) elapsed-time baseline
on every table. Also: pause-drift (flat target during inserted pauses),
warp slope (targets warped 0.75–1.40x), speaker-disjoint splits.

## Arms (same parent D3A3000, same splits, 1 seed)

- L0-lin: frozen backbone features (TF captures H taps L12/L20 + z) +
  linear head. CPU. (~0 GPU-h)
- L1-mlp: frozen + 2-layer MLP head / multi-tap. CPU. (~0 GPU-h)
- L2-adapt: LoRA r=8 on last 2–4 blocks + head, joint loss
  L_FM + lambda*L_temp (lambda frozen before run; FM term mandatory),
  500 steps, anchor-pool replay-balanced subset. GPU ~0.8 h. REQUIRES
  trainer LoRA/aux-loss implementation + tests + smoke before queueing
  (not present in acquire3 today — implementation item, separately reviewed).
- L2-ctrl: identical LoRA params/data/steps/LR/seed, lambda=0 (FM only),
  then frozen linear probe fitted on top. GPU ~0.7 h. Mandatory.
- Free-running transfer eval: ~100 held-out generations per arm
  (L0/L1 readouts applied to FREECAP-style captures; L2 arms generate),
  ASR/CTC realized-word alignment, probe AUC + WER + STIT QC. ~0.4 GPU-h.

Total envelope: < 3 GPU-h. Budget guard must read COMPLETE before queueing.

## Gates (fail-closed, pre-registered)

- G1 deconfounded progress: elapsed-matched 0-vs->=2 AUC >= 0.80 with
  utterance-bootstrap lower95 >= 0.75, and >= f(t) baseline + 0.25.
- G2 word-emission: held-out TF AUC >= 0.80 AND free-running AUC >= 0.75.
- G3 non-regression (L2-adapt vs L2-ctrl): held-out FM loss and free-run
  WER delta <= +0.5pp, no STIT QC degradation.
Decision readout:
- L1 within 0.03 AUC of L2-adapt and passes G1/G2 -> H_readout (head/tap
  upgrade only; backbone stays frozen).
- L0+L1 fail, L2-adapt passes and beats L2-ctrl by >= +0.08 AUC -> H_repr
  (temporal supervision induces representation without FM harm; EOS
  testing still waits for R_oracle).
- Otherwise NEGATIVE for this supervision/scope. No arm-shopping after results.

## Data prerequisites before L2 queueing

- words[] QA receipt per language subset used (identity join, window
  filter, offset vs speech_bounds, two-build equality).
- TF capture coverage for chosen items (existing D3A3000 cells pt/de;
  words-valid pt items are disjoint from ptbase cell items — measured
  zero overlap 2026-12-25 — so L0/L1 CPU arms run on REAL_RT latents
  (pt196, word-labelled) + TF captures with duration-derived targets
  labelled as such; L2 training items must intersect words-valid sets,
  verified by manifest join receipt before training).
- Trainer change (LoRA + aux loss) reviewed + smoke (one entry first,
  outputs read, not just rc=0).

## Explicit non-goals

No serving controller, no EOS claim, no HF publication, no backbone
promotion. A PASS here licenses only a future EOS-coupled design
preregistration gated on R_oracle + owner GO.
