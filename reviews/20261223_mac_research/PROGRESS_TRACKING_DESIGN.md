# Explicit phonetic-progress verification — design evaluation (2026-12-23)

Status: DESIGN DOCUMENT (pre-Neon-#3). No implementation yet. Every
family judged against the sec.66-71b evidence and the verified
architecture (ARCHITECTURE_NOTES.md: single causal prefix stream,
z_pre_eos per step, Mimi latents 12.5 fps, no cross-attention module).

## Evidence constraints any design must respect

1. EOS already behaves as content-plan completion x acoustic end:
   insertions tracked exactly (K=25/50), uniform warp tracked exactly
   (RATE_SLOW d_manip=0), missing terminal content suppresses firing
   far past Tend_orig (TRUNC_ONLY dk3~-10). So the backbone INTERNAL
   state carries plan-progress information sufficient for these
   behaviours under teacher forcing. The open failures are free-running
   (premature/late stops, trajectory drift), not TF firing.
2. E6 found no LINEAR remaining-content signal in z beyond
   elapsed+length (partial dR2 <= 0, 6 cells). Any probe claiming
   progress must beat that null on the same dumps and, crucially,
   follow CONTENT under manipulations (warp/trunc), not clock.
3. DELETE derails at any D: midpoint discontinuities destroy the
   mechanism under study. Manipulation-based validation must prefer
   warp/trunc/insert families.
4. Waveform-side alignment (lv60) is uncalibrated on generated audio
   (Part A: 0/23 on-time complete). Verifiers consuming WAVEFORM via
   lv60 inherit this; verifiers consuming LATENTS/activations avoid
   the codec+ASR domain gap but need their own calibration.
5. Word-level timing supervision exists historically (omni_align
   words[], DATASET_TIMING_AUDIT.md); phone-level does not (only weak
   within-word allocation). Training-time supervision is available;
   inference-time only the target IPA + generated stream.

## Family-by-family evaluation

### A. Progress probe on backbone activations
- Claim: a readout (linear/MLP/attention-mass features) on z_pre_eos /
  block outputs / prefix-attention summaries predicts fractional
  content progress generalising across manipulations.
- For: zero new modules at inference if used diagnostically; captures
  infrastructure exists (Gate-0B captures on DGX); attention to prefix
  positions is the architecture-native plan variable candidate.
- Against: E6 linear null on z. Must use richer features (multi-layer,
  attention mass over phonetic prefix, entropy) and manipulation tests.
- Discriminating test (THE control): train probe on BASE trajectories
  (target = aligned fractional progress from GT bounds), evaluate on
  RATE_SLOW (probe must follow warped completion, not original clock)
  and TRUNC_ONLY (probe must NOT reach 1.0 at manip end). A probe that
  tracks elapsed time fails both. Cost: CPU on existing captures/dumps
  + one small capture run with manipulations if states not saved.
- Verdict: P0/P1 diagnostic. High information, low cost.

### B. Small causal GRU/head predicting progress state
- Claim: a ~50-200k param causal GRU over (z_t or latent_t) with
  target-IPA conditioning tracks realised progress online.
- For: streaming, cheap, trainable on dumps+words[] targets; can serve
  as retrofit guard (P2) without touching backbone.
- Against: inference-time module (separate claim from backbone
  universality — must be reported as such); conditioning leak risk.
- Falsifier: wrong-target control (scrambled IPA) must stall the GRU;
  RATE_SLOW/TRUNC behavioural tests as in A.
- Verdict: P2 candidate, after A/D establish feature sufficiency.

### C+F. Monotonic alignment tracker on target IPA (DP over frames x phones)
- Claim: incremental DP with acoustic phone scores + monotonicity +
  evidence-gated advance estimates realised phones causally.
- For: interpretable; outputs timings (word/phone) as by-product;
  no free ASR; matches NeuTTS-style word-timing need if implemented
  on latents.
- Against: needs phone scores from somewhere (family D). Monotonic DP
  alone can hallucinate progress (leak): advance must require acoustic
  evidence (posterior margin), with explicit stall state = "content
  missing" output. DELETE-derailment warns that latent discontinuities
  break alignment — tracker must expose low-confidence states, not
  force a path.
- Verdict: P1 prototype on dumps (offline), P2 if calibrated.

### D. Phonetic recognizer on Mimi latents
- Claim: phone classifier(s) on Mimi latents of REAL pool speech
  (weak labels: words[] spans + within-word allocation) transfer to
  generated latents (same codec space, on-manifold).
- For: avoids waveform ASR domain gap that killed lv60 measurers;
  80 ms/frame vs ~60-100 ms/phone is adequate for progress (not for
  fine phonetics); training data exists (pools with words[] re-join);
  CPU-cheap to prototype tonight on dumps? Latents for real pools need
  one encode pass on DGX (existing precompute may already store them —
  check tonight).
- Against: weak phone labels (allocation error); nasal/non-nasal
  contrast at 80 ms might be exactly the hard case (sec.69 lesson:
  measure first on real held-out speakers).
- Falsifier: held-out real-speaker phone accuracy/AUC gates before any
  generated-audio use; anchor separation on Gate-0B clean wavs' latents.
- Verdict: P1, highest-value measurer-adjacent experiment. Also serves
  §69d (acoustic leg) if it calibrates.

### E. Contrastive verifier (target vs alternatives)
- Claim: score generated stream under target IPA vs shifted/wrong IPA
  hypotheses; completion = target wins decisively at final phone.
- For: calibration by construction (wrong-target is built-in negative
  control); directly estimates "was the EXPECTED content realised".
- Against: needs phone scores (D) or CTC-style machinery on latents.
- Verdict: decision layer on top of C/D/F, P1/P2.

### G. Explicit progress supervision in training
- Claim: auxiliary loss (fractional progress from words[] targets,
  on z_t or attention-mass summary) + zero-init gate into EOS head
  improves free-run stopping without hurting quality.
- For: Neon #2 Q4 design (adapted: scalar head or prefix-attention
  summary instead of cross-attention); reversible (w=0 = parent
  bit-exact); matched 3-arm test defined.
- Against: needs words[] re-join at scale; training-side change =
  Track S discipline (matched baseline first); E6 null warns the
  information may already be used implicitly under TF — benefit would
  show only free-running (exposure bias), which aux loss may not fix.
- Verdict: P3, gated on A/D showing a usable signal + Part A style
  free-run failure decomposition with a WORKING measurer.

### H. Separated architecture (content/progress/duration/completion)
- Verdict: P4 only. Current evidence (exact TF tracking) shows the
  implicit state already carries plan information; separation is
  unjustified until A/B/D show information present-but-unused or
  unusable causally.

### I. Distill ASR/aligner teacher into native module
- Omni CTC (already the words[] producer) as teacher for a latent-space
  student is the realistic version (lv60 teacher inherits sec.69
  defects). Student = family D classifier; distillation adds soft
  frame posteriors instead of hard spans — better weak labels.
- Verdict: fold into D's training recipe (soft targets from Omni
  posteriors where available), not a separate project.

## Retrofit vs native (keep claims separate)

- Retrofit guard (B/C/E on frozen checkpoint): serving-side EOS
  modulation. Legitimate engineering, but NOT evidence about backbone
  representation; report as guard with its own gates (premature/late
  rates on dumps, wrong-target stalls, quality preservation).
- Native supervision (G): changes what the backbone learns; claims
  about universality/composition only via matched comparisons.
- Diagnostic probes (A/D): measurement instruments; gated by
  calibration on real speech + manipulation behaviour, never by the
  generated outputs they will later judge.

## Risks common to all families

- Target-conditioning leak (tracker advances on plan, not acoustics):
  wrong-target/scrambled-IPA controls are mandatory in every design.
- Measurer circularity: never calibrate on the outputs under judgment.
- Free-run/TF gap: TF-exact behaviour does not imply free-run control;
  every candidate must be evaluated free-running on dumps.
- Silence confound: pauses inside content vs terminal silence —
  progress variable must be content-indexed (phones), not time-indexed.

## Minimal discriminating experiments (tonight -> DGX queue)

P0-1 words[] coverage re-join measurement on current pools (CPU, DGX files).
P0-2 Attention-weight capture feasibility (2-3 items, overhead + layout).
P0-3 Listening pack build from DGX wavs + owner A/B (measurer of record §69).
P1-1 Progress probe (A) trained on BASE captures, tested on RATE_SLOW/
     TRUNC_ONLY streams (content-vs-clock discrimination).
P1-2 Latent phone classifier (D) on real pools; held-out speaker +
     anchor gates; monotonic tracker (C/F) prototype on dumps.
P2-1 Retrofit guard (B/E) on frozen D3A3000 evaluated on free-run dumps.
P3-1 Matched 3-arm progress-supervision training (only if P1/P2 justify).

## Corrigenda (2026-12-23, Neon #3 adopted)

- Family D: "80 ms adequate for progress" and "serves sec.69d" are both
  UNVERIFIED hypotheses (tension noted by Neon). Feasibility check with
  vowel-nucleus/word-granularity fallback is P1-2 before any commitment.
- Family B as VERIFIER must be target-blind on generated latents only
  (never z/hidden states, which contain the plan) — Neon Q3 structural
  rule. z-based GRU remains a diagnostic probe (family A), not a gate.
- NeuTTS FSM (family H/i route) ranked last: symbolic-only enforcement,
  unverified plan risk, phone-rate unit mismatch (Neon Q2).
