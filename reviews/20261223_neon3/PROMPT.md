# Neon High consultation #3 — explicit phonetic-progress verification for UPB

Independent co-investigator review. Read-only: diagnose, prioritise,
propose falsifiers; do not grant GO. Classify claims MEASURED /
INFERENCE / HYPOTHESIS.

Context inlined after this prompt, in order:
1. S71B_READOUT_RECEIPT — EOS mechanism resolved against pure timer AND
   pure progressx-silence (RATE_SLOW exact content tracking;
   TRUNC_ONLY suppression). Part A trigger there is marked INVALID by
   corrigendum (see file 2).
2. MEASURER_RECOVERY excerpt (sec.3 design) + its sec.0 bottom line is
   summarised here: a state-encoding bug in UPB's sec.69-family
   consumers (expected extended-state indices 2j+1; STIT
   viterbi_states returns phone indices) invalidated the sec.69 CTC
   measurer, the sec.69b LDA probe features, the sec.69c sweep ranking,
   and the Part A completeness classifier. Bug fixed locally with
   regression test; CTC peakiness (1-frame labelled spans) and lv60
   PT-nasal vocab gaps remain as secondary causes. Full analysis:
   MEASURER_RECOVERY.md sec.0-2 (not inlined for size; excerpt sec.3
   carries the sec.69d design: bug-fix prerequisite, peak-window
   pooling, forward-backward posterior-weighted pooling, DSP arm).
3. NEUTTS_AUDIT — NeuTTS Mini 1 source audit: word timings are
   model-generated START/DUR/END/GAP event tokens under a hard Grammar
   FSM (done-counter over word units; EOS only when done == n_units;
   durations committed as tokens; 20 ms grid). Timings are intentions,
   never acoustically verified. Licence incompatible with adoption;
   ideas-only transfer.
4. DUPLEX excerpt sec.9 — Pocket Duplex imports for UPB (masked
   within-utterance scoring, K-surrender causality audits costing
   ~15 min CPU, complete-trace eval contract; no monotonic tracker
   exists there — falsified/not built) and UPB findings for Duplex.
5. PROGRESS_TRACKING_DESIGN — UPB families A-I evaluated (probes on
   activations, causal GRU head, monotonic DP tracker on target IPA,
   latent-space phone classifier, contrastive verifier, explicit
   training supervision, architectural separation, ASR distillation),
   with the content-vs-clock manipulation test as the universal control.
6. DATASET_TIMING_AUDIT — word timings exist upstream (omni_align
   words[] in historical train_ipa manifests) but current pool builders
   drop them; recovery by deterministic re-join.

Architecture facts (verified): Pocket-TTS/UPB = single causal prefix
stream (voice prompt + phonetic tokens + latents, KV cache); NO
cross-attention module. z_pre_eos per step; Mimi latents 32-dim @12.5fps.

Q1 (measurer recovery order). Bug-fix rerun of the sec.69c sweep (D1)
vs peak-window/forward-backward front-ends (sec.69d) vs blind human A/B
as measurer of record: what order, what gates before ANY generated-audio
scoring, and is a single fixed rerun enough to distinguish bug vs
peakiness vs representation? Should the K-surrender causality audit
(duplex W146) gate the bidirectional wav2vec2 front-end?

Q2 (progress mechanism choice). Three candidate routes to explicit
phonetic-progress verification:
 (i) NeuTTS-style native event tokens + FSM over UPB phonetic units
     (duration-as-token, hard grammar) — but Mini 1 never verifies the
     plan events acoustically;
 (ii) retrofit causal verifier (latent phone classifier + monotonic DP
     with evidence-gated advance + wrong-target controls) gating the
     existing EOS head on frozen checkpoints;
 (iii) diagnostic-first: attention-mass/activation probes that must
     pass the content-vs-clock manipulation battery (RATE_SLOW/TRUNC)
     before any mechanism is built.
Rank them by information-per-cost for UPB's actual failure mode
(free-run premature/late stops under TF-exact behaviour). What would
each route need to demonstrate to justify the next, and what is the
strongest argument that (i) solves a problem UPB does not have (TF
tracking already exact) while inheriting Mini 1's unverified-plan risk?

Q3 (leak-safe verifier). A tracker conditioned on the target IPA can
advance on plan rather than acoustics. Design the anti-leak controls
you would require (evidence margins, stall semantics, wrong-target and
scrambled-target batteries, deletion-insertion asymmetry checks) and
state the acceptance rule for "tracker says content complete".

Q4 (Track C connection). Can the internal content-plan variable be
isolated causally with Track C machinery (anchored steering at prefix
symbol positions, ablations)? Propose one discriminating experiment:
e.g. steer/ablate terminal-token or plan-position representations and
measure EOS-logit + progress-probe response under RATE_SLOW streams.
What result would localise the plan variable, and what would falsify
localisation (distributed plan)?

Q5 (training supervision). With words[]-derived fractional-progress
targets recoverable by re-join, assess the matched 3-arm design
(baseline / aux-progress-loss-only / aux + zero-init EOS gate) adapted
to prefix-attention or scalar head: is the aux loss likely to change
free-running behaviour given TF behaviour is already exact, or does it
only help under exposure-bias training (self-rollout)? What single
measurement decides whether to spend training budget here vs on
exposure-bias mitigation?

Q6 (roadmap critique). Our draft order: P0 measurer fixed reruns +
words[] coverage + attention-capture feasibility + listening pack;
P1 progress probe manipulation test + latent phone classifier +
tracker prototype; P2 retrofit guard on frozen checkpoint; P3 matched
training arms; P4 architectural separation. Attack this ordering:
what is over/under-weighted, what cheap experiment is missing, which
paper/mechanism (monotonic attention TTS, duration modelling,
CTC-based duration, causal ASR endpointing) should we read before
building? End with your ranked top-3 next experiments and any
OVERCLAIMED item in the inlined receipts.
