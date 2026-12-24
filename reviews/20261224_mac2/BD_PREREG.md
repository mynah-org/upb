# B+D preregistration draft — TF progress probe screen + causal localization (2026-12-24)

Status: DRAFT for next LAN window. Neon prog review:
PROCEED-WITH-PROBE-FIRST / HOLD-TRAINING (neon_prog/ANSWER_RAW.txt).
No GPU spent until smoke passes. Probe is diagnostic only; no serving
verifier claim from backbone states (plan leakage), per Neon.

## M0 (CPU, on existing TFATTN dump; null + band aggregation)

Script `d4_null.py`: (a) per-item cache of per-head term10/bin metrics
from the 123 GB dump (streaming, bounded RAM — load one npz at a time);
(b) split-half reliability: scan384 score computed on disjoint item
halves, Spearman correlation over 384 heads + top-K overlap;
(c) permutation null: shuffle cell labels per item (BASE/SLOW/TRUNC),
recompute diverge distribution (200 permutations, seeded) -> empirical
p for observed top-head scores; (d) layer-band shares L0-5/L6-11/
L12-17/L18-23 of total score.
Falsifier: if split-half Spearman < 0.5, per-head rankings are noise —
do not localize on them; band-level aggregates only.

## M1 TF capture + probe screen (~0.5-1.0 GPU-h, frozen D3A3000)

Capture (compact, bounded: per item per frame float16):
z_pre_eos + residual stream at 6 layers (L4, L8, L12, L16, L20, L23) +
per-head prefix-attention summaries (384 floats × term10/COM/entropy)
for TF cells: BASE, RATE_SLOW 1.25x, RATE_FAST 0.8x, PAUSE_INSERT +1 s,
TRUNC_ONLY, SUFFIX_SWAP (first 70% target latents, last 30% other
utterance same speaker, duration-matched), TARGET_MISMATCH.
Items: 120 (PT 60 + DE 60), >=15 speakers/lang, speaker-disjoint
train/test split for probes. Targets: fractional progress by phones
and by syllable nuclei (from IPA segmentation).
Baselines REQUIRED: Clock (t/N) and VAD-Clock (speech frames/N̂).
Probes: linear (ridge) + 1-hidden-layer MLP (small), per layer band.
Falsifiers (any => no continuous cursor at that layer):
F1 RATE_SLOW at T_orig closer to 1.0 than 0.80 or not beating Clock.
F2 PAUSE_INSERT drift > 50% of clock drift.
F3 SUFFIX_SWAP/TARGET_MISMATCH terminal AUC < 0.75 or <= VAD-Clock.
F4 TRUNC_ONLY false-complete > 15% at BASE-calibrated threshold.
M1-DECONFOUNDED split (mandatory, Neon IND review 2026-12-24): a second
probe trained on BASE + RATE_WARP + PAUSE_INSERT (held-out warp factors
and pause durations at test) must be run before any "representation
absent" conclusion. On uniform-rate BASE, clock and progress are
collinear (Duplex W214b/W247: Clock beats generative state under
uniform rate, loses when rate varies), so a BASE-only linear failure
cannot distinguish absent from clock-masked. The deconfounded probe is
tested zero-shot on SUFFIX_SWAP / TARGET_MISMATCH / TRUNC_ONLY.
PRE-0 (0 GPU-h, piggyback on M0): fit ridge/MLP progress heads on the
M0 384-head attention-summary cache (BASE/RATE_SLOW/TRUNC_ONLY) on CPU.
Limits: no PAUSE_INSERT/SUFFIX_SWAP cells and no residual states in
that dump — passing cannot clear the VAD shortcut, failing does not
rule out residual-stream representations. Sharpens priors only.
What M1 failure NEVER means (Neon IND): (1) never "a progress cursor
cannot be learned" — M1 probes frozen D3A3000 only; learnability is
Level II (see INDUCTION_PREREG.md); (2) never "progress information is
absent from h_t" from a BASE-only probe (see M1-DECONFOUNDED);
(3) never "TF EOS is a clock" — §66/D4 falsified that; M1 failure with
TF EOS still passing RATE_SLOW/TRUNC_ONLY points instead to a local
terminal-match + acoustic-end detector, not a global cursor;
(4) never "M3 target-blind verification cannot work" — M3 reads Mimi
latents, independent of backbone states.
Transfer: winning probe applied read-only to existing EOSDUMP
trajectories is NOT possible (dumps lack hidden states) — transfer
test = apply probe during M1's own free-running spot cells (20 items,
normal stopping, probe read at each frame vs actual stop).

## M2 causal localization (gated on M1 pass; ~1.0-1.5 GPU-h)

Layer-band residual patching (BASE<->RATE_SLOW/TRUNC_ONLY) with
matched-progress cross-utterance control; then in band L*:
EOS-gradient alignment vs probe subspace U_P; rank-r (4/8) U_P-only
patch+erase vs norm-matched orthogonal control; log stop shift AND
flow-head MSE. H-SAME falsified if U_P-only inert while orthogonal
moves EOS. Single-head ablation NOT repeated.

## M3 target-blind soft-DP feasibility (parallel; ~1.0-1.5 GPU-h)

Tiny causal emission head on Mimi latents (frozen) -> broad classes
(10-14 universal classes from IPA + silence). Speaker-disjoint AUC
gate >= 0.80 held-out; soft forward DP with free-loop LLR on
COMPLETE vs TRUNC_ONLY/SUFFIX_SWAP/WRONG_TARGET/APPEND_BABBLE +
reversed/babble negatives; REAL_MIMI_RT vs FREE_RUN_GEN gap <= 0.05.
Kill criteria per Neon. Deadlock guard design (grace window) is
design-only until M4 R_oracle known.

## Runner/smoke plan (LAN window, order)

1. Memory preflight (free RAM/disk asserts) + 3-item smoke of capture.
2. M0 null on existing dump (CPU, detached).
3. M1 capture entry (GPU) -> probe screen (CPU) -> F1-F4 verdict.
4. M4 human-oracle triage already delivered (owner rating pending);
   R_oracle branches M5 training design (held until M1-M4).

Prerequisite artifacts on worker: TFATTN-S71B dump (M0), D3A3000
checkpoint, pt11 panel_items.jsonl, de11 manifest, pinned eval stack.
words[]: local subset screen done (9925 rows structurally clean,
AF/HI pilot subset); anchor-pool coverage needs DGX checklist
(timing_artifacts/REPORT.md §6) before nucleus targets for EN/DE.
