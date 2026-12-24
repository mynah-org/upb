# Conditional temporal-supervision induction preregistration (DRAFT)

Status: CONDITIONAL DRAFT, 2026-12-24. Design only — no implementation,
no GPU this window. Branch-gated on M1/M2/M4 (BD_PREREG.md). Neon IND
review: neon_ind/ANSWER_RAW.txt + RECONCILIATION.md. Budget context:
214.676/380 GPU-h used, 165.324 remaining.

## Identification vs induction (binding distinction)

frozen D3A3000 states h_t = f_theta0(prefix, history).
- I-a explicit cursor: low-capacity readout fit on natural BASE
  trajectories decodes progress and passes counterfactuals zero-shot.
- I-b causal cursor: that subspace drives EOS under patching/erasure.
- I-c implicit information: a head trained on FROZEN h_t (even nonlinear
  or with counterfactual augmentation) extracts information already in
  h_t; by DPI it cannot create information absent from h_t. It induces
  the readout, not the representation.
- II induced representation: updating theta under temporal supervision
  creates/reorganizes progress features and may couple them to EOS.

M1-M4 failure can falsify I-a/I-b/I-c on frozen D3A3000. It can NEVER
falsify II (learnability), M3 (target-blind Mimi-latent verification),
or TF EOS content-coupling (§66/D4). A BASE-only probe failure cannot
even falsify I-c: clock and progress are collinear at uniform rate
(Duplex W214b/W247), so the deconfounded split in BD_PREREG is
mandatory before any absence claim.

Granularity distinction (binding): the phonetic granularity of the
content representation (IPA/phonetic identity, the UPB universal
mission) is separate from the temporal granularity of the progress
controller. The controller may operate syllabically or lexically
(word-interval targets below) without coarsening the phonetic
representation; a coarse timing target implies nothing about phonetic
resolution.

## Target (all induction variants)

Syllable-nucleus-weighted word-interval progress: anchor on words[]
spans [start_k, end_k]; weight word k by max(1, nuclei(k)) (STIT
vowel_indices); interpolate within the span; flat in inter-word gaps
(real pauses >=200 ms are 15.6% of gaps, mls23 subset). Huber loss
with +-1 frame (80 ms) boundary tolerance; down-weight words <80 ms.
Never interpolate phone timings inside words (no phone ground truth;
fabricated sub-word dynamics disagree with real duration ratios).
Prerequisite QA before any training use: words[] onset/offset vs
stit.speech_bounds (reject rows >250 ms mismatch), ~30-item
cross-language spot check, anchor-pool coverage audit (DGX checklist,
timing_artifacts/REPORT.md §6).
Do NOT filter phoneme-CTC-infeasible rows (6.22% overall; up to 36-39%
in some subsets): they are the fastest/most-reduced speech; filtering
truncates rate tail and distorts language balance. Nucleus-weighted
targets need no such filter (nuclei > frames: 0 rows; corrected
accounting in neon_ind/RECONCILIATION.md).

## Variant (a) — frozen deconfounded head FIRST (~0.5-1.5 GPU-h)

Backbone frozen; 2-channel causal head (p_hat progress, m_hat on-track)
on h^(L*) (+ attention summaries in later arm). Arms: A0 Clock +
VAD-Clock; A1 linear/MLP; A2 tiny causal GRU-64; A_neg = A2 on
SHUFFLED_TARGET (must fail, R^2 ~ 0 beyond mean; leakage check).
Source comparison (capacity-matched, same head budget/parameter count
reported per arm): H = backbone hidden states only; Z = acoustic
latents only (teacher-fed latents in TF cells; generated latents in
free-running cells — the two regimes evaluated and reported SEPARATELY);
H+Z = concatenation. Reading: H-only success = information on the
internal plan; Z-only success = information on the acoustic
realization; H+Z > max(H, Z) = complementary information. Z is NOT an
independent verifier: in free-running it is produced by the same
backbone whose plan it would be checking (plan leakage applies to Z
exactly as to H); Z-only results support a realization monitor, never
a target-blind or independent verification claim (that remains M3).
Data: ~300-500 utterances, >=2 languages with QA-passed words[],
speaker-disjoint train/val/test. Augmentations: uniform warps
0.75-1.40 + piecewise warps (warped targets); PAUSE_INSERT +0.4..2.0 s
with NATURAL room-tone/Mimi-encoded silence (never digital zeros,
Duplex W179 floor) and flat target; SUFFIX_SWAP/INFIX_INSERT/
TARGET_MISMATCH audio cells PLUS zero-splice text-side cells
(TEXT_SUFFIX_SWAP, TEXT_MISMATCH, TEXT_EXTEND on untouched audio);
benign matched audio splices as controls.
Gates (unseen speakers, held-out warp factors/pauses, active-speech
masked, Clock/VAD-Clock on every table):
- pause drift <= 0.03 total over unseen +1..2 s pause (or <=15% clock)
- warp MAE <= 0.06 and <= 0.5x Clock; slope ratio within +-0.10 of 1/a
- TEXT_SUFFIX_SWAP: post-divergence advance <= 0.08; terminal AUC
  >= 0.85 and >= VAD-Clock + 0.25
- TEXT_MISMATCH: m_hat AUC >= 0.90; max p_hat <= 0.20
- TRUNC_ONLY/TEXT_EXTEND: false-complete <= 5% at BASE 95%-recall
  threshold; MAE(p_hat(T_end), f) <= 0.08
- APPEND_BABBLE: p_hat stays ~1, m_hat drops
Free-running: read-only rollout on 30-40 generations. BLOCK serving use
if p_hat > 0.85 at human-verified premature stops (cursor hallucinated
with EOS) or M4 R_oracle < 0.30. STOP frozen line if A1/A2 fail gates
or A_neg R^2 > 0.25. Plan-leakage caveat: this head is an internal
belief monitor, never a target-blind verifier (that is M3's role).

## Variant (b) — minimal adaptation SECOND, gated (~4-8 GPU-h)

Only if: M1/M2 localize signal at L* >= 12 AND failures are
EOS-coupling type (H-PARALLEL) AND M4 R_oracle >= 0.50. Upper layers
L*..23 or LoRA + EOS head, co-trained with flow-matching + EOS +
balanced replay (adapting upper layers without flow loss misaligns
them with a frozen flow head). Aux grad norm capped at 5-10% of flow
grad norm. Arm 1 (aux loss only, head dropped at export) before
Arm 2 (zero-init residual gate into eos_logit). Promotion gates:
Track S retention, phonetic contrast (recall + twin FA), speaking-rate
variance (no tempo flattening/robotic prosody), blind listening —
never TF R^2 alone.

## Variant (c) — short Track S continuation DEFERRED (~15-25 GPU-h)

Full backbone + balanced replay + aux progress loss, 3-arm matched
control. Only if frozen h_t lacks signal across all layers (true
Level II) or exposure bias dominates. Requires its own preregistration,
independent review, smoke, and owner GO for the training change.

## Branch matrix (Neon IND, adopted)

| M1+M2+M4 outcome | Green-lit | Closed on this backbone |
|---|---|---|
| M1 pass, H-SAME, decoupled free-run, R_oracle>=0.50 | (a) advisory + M3; (b) if training needed | — |
| M1 pass, H-PARALLEL, R_oracle>=0.50 | (b) targeted EOS coupling (highest ROI) | single-head serving steering |
| M1 pass but cursor jumps at premature EOS, or R_oracle<0.30 | M3 offline/retry auditor; (c) noisy-history if warranted | all serving EOS-blocking guards |
| BASE-only fail, deconfounded (a) pass | free-run+M4 gate, then (b)/(c) | linear subspace steering on frozen |
| (a) fail across all taps | M3; (c) if global progress proven needed | M2 patching, (a) heads, narrow last-layer (b) |

## LAN-window prerequisites (in order)

1. M0 null + PRE-0 CPU pretest on existing TFATTN cache (0 GPU-h).
2. words[] anchor-pool coverage audit + speech_bounds QA (DGX checklist).
3. M1 capture incl. deconfounded cells; M4 oracle readout.
4. Only then: variant (a) capture/runner smoke -> gated run.
