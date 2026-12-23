# Experiment roadmap — explicit progress verification (2026-12-23)

Consensus after Neon #3 (`reviews/20261223_neon3/RECONCILIATION.md`):
**HOLD on building mechanisms; execute measurement and diagnosis.**
Order below is the DGX queue for tonight (LAN restored). Costs are
marginal GPU-h estimates on dgx1; budget now 207.654/380.

**Readiness verified 2026-12-23 (Mac-only): `DGX_READINESS.md` (same dir)**
holds per-step script/hash/prereg/gate/cost status and the ordered
sync→smoke→D0→D4 checklist. Summary: D0/D1/D2 ready; D3/D4 machinery
exists but entry assembly + one-entry smoke still pending; §70 blocked
on the §69c lock. No new Neon round this window: Neon #3/#5 already
fixed the D2/D3 gating conditions, and the missing input is D2/D3
evidence, not more opinion.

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

## Revision 2026-12-23 evening (Neon #4 contracts + Neon #5 AVP-FSM)

Supersedes P-labels above with D-labels. Consumer fixes already landed
locally (None-guards, empty-span counters, Part A stop-slicing + offset
fix, F-4 leak fix + tests). STIT candidate branch
`upb-pin/8b9631f-contract-fixes` (commit 0bc58f9) implements fail-closed
owner-aware `phone_frames` on the pin lineage; divergent research-branch
helper is superseded. Pin bump remains an explicit owner decision.

- **D0 — deployed identity + worker-only seam audit (CPU, ~15 min).**
  SHA-256 of deployed STIT/consumers vs tested revisions; lv60 vocab
  checks (NFC collisions F-13, `<pad>`==0 F-14); grep+synthetic-oracle
  probe of worker-only `kab_probe*`/`score_recognition.py`/
  `eos_head_refit.py` (Neon #4 highest-risk seam); F-2 `phone_mapping`
  split count in stored ITEMS.jsonl. Rescore audits F-4/F-5/F-6 from
  stored artifacts (0 GPU-h) where denominators were affected.
- **D1 — measurer recovery rerun (CPU ~1 h).** Bug-fixed sweep with
  enriched real-PT split (n>=30 held nasals/pair), cache-once layers;
  healthy-span gates; hierarchical lock (D2 arms only if D1 fails).
  Deploy FIXED consumer scripts only (pin unchanged).
- **D2 — Part A redesign + calibration (CPU).** Slice-at-stop fixed;
  completeness via `stit.ctc_tail.verify` posterior/margin (NOT forced
  Viterbi reachability) locked blind on COMPLETE_REAL /
  TRUNC_ONLY_30 / LAST2 / LAST1 / WRONG_FINAL battery (recall>=.90,
  false-complete<=.10; Neon #4). Only then autopsy EOSDUMP-S71 rows.
- **D3 — oracle counterfactuals + Tier-0 guard.** Matched-seed oracle
  EOS suppression (+5/+10/+20/+40) on truncated pt subset ->
  R_oracle/H_oracle; oracle forced-EOS on pv late tails. Decision:
  Type1>=50% recoverable or clean pv tails -> Tier-0 zero-param guard
  (duration floor + EOS hysteresis/energy + latent loop backstop) as
  mandatory control; Type2 (R_oracle<30%) -> exposure-bias route;
  Type3 garble dominates -> stop AVP track; Type4 fast-speech -> stop
  premature-stop track.
- **D4 — head scan + causal localisation.** Prefix-attention head scan
  under BASE/RATE_SLOW/TRUNC_ONLY; ABL-TERM/SHIFT-END masking tests
  (Track C machinery) for distributed-vs-localised plan variable.
- **D5 — Tier-1 soft-DP verifier / P3 training (gated).** Only if
  D2/D3 pass: broad-class (10-16 universal classes) causal latent
  scorer at 12.5-25 fps + soft forward DP + free-loop LLR (Neon #5),
  or matched Arm0/Arm1 native supervision if Type2/3 dominates.
  Greedy AVP-FSM prototype ABANDONED as designed (Neon #5).
- **STIT pin bump (separate, owner GO):** candidate 0bc58f9 on pin
  lineage; require byte-identical fixture replay + full-suite pass +
  symmetric dual-worker deployment with rollback preserved.

Ready-for-deploy (tonight, DGX): fixed consumer scripts (s==j, None
guards, counters, Part A slicing), D0/D1/D2 scripts, listening-pack
builder. Requires smoke: attention capture, oracle suppression cells.
Design-only: Tier-1 soft-DP verifier, Tier-0 guard tuning, P3 arms,
pin bump.
