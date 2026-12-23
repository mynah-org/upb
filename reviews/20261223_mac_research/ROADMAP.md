# Experiment roadmap — explicit progress verification (2026-12-23)

Consensus after Neon #3 (`reviews/20261223_neon3/RECONCILIATION.md`):
**HOLD on building mechanisms; execute measurement and diagnosis.**
Order below is the DGX queue for tonight (LAN restored). Costs are
marginal GPU-h estimates on dgx1; budget now 207.654/380.

## P0 — indispensable diagnostics (tonight, in order)

### P0-1 D0: deployed-bug liveness check (CPU, minutes)
- Hypothesis: deployed STIT/consumers on DGX carry the 2j+1 bug
  (inference from pin; local source verified).
- Action: sha256 deployed ctc_tail.py + consumers vs local fixed
  revisions; synthetic sustained-posterior probe through deployed span
  code; lv60 vocab PT-nasal inventory dump; 20-utts forward timing.
- Falsifier/gate: if deployed code already correct, S69-04 scope shrinks
  to local-only and D1 still reruns (results were computed with the
  buggy local copies? — NO: sec.69 runs executed copies of the same
  scripts on DGX; D0 settles which bytes ran).

### P0-2 D1: bug-fixed sec.69c sweep + enriched real-PT split (CPU, ~1 h)
- Hypothesis: encoding bug was sufficient to explain AUC~0.53; correct
  spans restore calibration.
- Design: exact sec.69c split first (bug attribution), THEN enriched
  split (n>=30 held nasals/pair; cache lv60 logits + hidden layers
  {6,8,10,12,16,18,20} once for D2). Hierarchical lock: D2 arms only
  if D1 fails to lock. Health gates: empty_rate<5% (j<L/2), span_len
  distribution, blank fraction reported.
- Branch: locks -> anchor calibration -> score A2 steered cells
  (decide69c with muffled/random/notarget gates) -> sec.70 unblocked
  for design. Peakiness binding (spans 1-2 frames, AUC<0.80) -> P1-1.
  Healthy spans + AUC~0.55 -> representation/vocab problem -> P1-1 F-C/F-D.

### P0-3 Part A autopsy, calibrated (CPU + spot-listen)
- Prerequisite calibration: completeness classifier (posterior margin,
  not bare Viterbi end-state) on complete vs TRUNC_ONLY(-25) real/TF
  speech: complete-recall >= .90 AND false-complete <= .10 REQUIRED
  before scoring EOSDUMP-S71.
- Then: pt early-stop omission rate, pv late-stop silent-tail rate,
  + ~20-item human spot-listen (worst pt early / pv late).
- Decides H-rate vs H-omission vs H-garble; gates ALL of P2/P3.

### P0-4 Oracle EOS-suppression test (GPU ~5 min)
- Force EOS logit -inf for +20 frames past premature stop on ~20
  failing pt items (frozen D3A3000). Phones recovered -> retrofit guard
  has headroom (P2 alive). Silence/garble -> P2 dead, exposure-bias
  route (P3 decision below).

### P0-5 Prefix-attention head scan (light GPU capture + CPU)
- Capture frame->prefix attention (all layers/heads) on BASE,
  RATE_SLOW, TRUNC_ONLY + free-run failing items. Centre-of-mass /
  terminal-mass trajectories per head. Pass criteria: monotonic head
  tracks RATE_SLOW completion (d_manip~0) and stalls on TRUNC_ONLY.
- Feeds P1-3 causal masking (Track C ABL-TERM/SHIFT-END design in
  Neon #3 Q4) and the P3-vs-exposure-bias decision (Q5 measurement).

### P0-6 Listening pack (owner A/B, measurer of record fallback)
- build_listening_pack.py ready (smoke-tested). Build from DGX wavs
  tonight (90 files: 15 pairs x clean_host/clean_mod/C9/C1 + anchors),
  owner rates blind; >=12/15 sign gate per decide69c mapping.
  Run in parallel with P0-2; becomes primary if D1/D2 fail to lock.

## P1 — measurer completion + latent instrument feasibility

### P1-1 §69d D2 arms (only if D1 fails): F-A peak-window, F-B
forward-backward gamma pooling, F-C DSP (A1-P0/F1-bandwidth via STIT
dsp_features), F-D IPA-recogniser swap gated by phonetics.calibrate.
Plus flanking-masking context-isolation gate (Neon Q1) for any
bidirectional front-end. Gates identical to sec.69c (none lowered).

### P1-2 Latent phone-classifier feasibility (CPU/GPU small)
- Mimi latents of real PT pool (encode pass or cached precompute):
  phone/vowel-nucleus classification, speaker-disjoint; test BOTH
  frame-linear and small causal GRU readouts (duplex lesson: GRU can
  underperform linear). 80 ms granularity risk explicit: vowel-nucleus
  / word-unit tracker fallback pre-registered.
- Gate: held-out speaker accuracy/AUC + clean-anchor separation on
  Gate-0B latents before any generated use.

### P1-3 Causal localisation (Track C machinery): ABL-TERM / SHIFT-END
masking interventions on prefix KVs under BASE/RATE_SLOW (Neon Q4
design). Localisation supported iff terminal-masking reproduces
TRUNC_ONLY-scale suppression with >=5x specificity vs early/rand-head
controls and SHIFT-END triggers EOS in lockstep with probe cursor.
Falsified (distributed plan) if masking is inert — then plan lives in
acoustic KV history; redirect to P1-2 verifier route.

## P2 — retrofit guard (ONLY if P0-3 shows genuine omissions AND
P0-4 oracle test recovers phones)
Target-blind causal latent classifier (P1-2) + evidence-gated monotonic
DP (Neon Q3 battery: silence freeze, wrong-target <=5% false-complete,
scrambled-target, suffix-swap stall, TRUNC_ONLY/RATE_SLOW/FREEZE
behaviour, deletion/insertion asymmetry; fail-closed CONTENT_COMPLETE
rule). Evaluated on free-run dumps: premature/late rates vs frozen
checkpoint, quality preservation. No backbone claim.

## P3 — training-side (ONLY if autopsy implicates cursor/EOS decoupling
with clean acoustics; exposure-bias route if drift implicates rollout)
Matched 3-arm: baseline / aux attention-alignment supervision
(words[]-derived, prefix-attention span loss preferred over scalar
p_t per Neon Q5) / aux + zero-init EOS gate. Track S discipline:
pre-registration, matched seed/data, retention guards.

## P4 — architectural separation / NeuTTS-style event FSM
Last resort. Adopt only if P1-3 localises a plan variable that is
present-but-causally-unused, or P2/P3 both fail with the representation
shown sufficient-but-uncontrollable. NeuTTS Mini 1 FSM specifically
NOT adopted (unverified symbolic plan; licence) — ideas only:
duration-as-token events + grammar enforcement could be reimplemented
natively IF P1-3 shows a localisable cursor worth enforcing.

## Cross-cutting (adopted from Pocket Duplex, MEASURED-prototype)
- Masked within-utterance scoring (dead-tail masking) for all
  probe/decomposition reads.
- Complete-trace eval contract: first-fired EOS reads.
- K-surrender/prefix-truncation causality audits for any causal
  runtime component; flanking-masking analogue for offline measurers.
- Pool hygiene: ctc_required_len feasibility + alignment-failure
  counting in every new pool build.

## Literature to read before building (Neon Q6)
Monotonic attention (Raffel 2017; MoChA 2018; Stepwise-MA 2019;
location-relative attention 2020); guided attention (DC-TTS 2018;
RAD-TTS 2022); CTC peakiness (Zeyer 2021); causal endpointing
(joint endpointing/decoding 2019/2020); exposure-bias mitigation for
continuous AR latent TTS (scheduled sampling / noisy-context).
