# A20H-v1 — hybrid segment + gated modifier lane vs factorised CPE (pre-registered 2026-12-05 ≈07:50 UTC, before any A20H
# training and before the A20P-v1 outcome is known)

Design source: `A20_REPRESENTATION.md` (hybrid v3, A20H-v1 prospective screen) and the coordinator's weekend programme
(item 2: prepared independently of A20P; both branches launch). New model code → independent Sol implementation review before GPU.

## Question
A20 (FAIL, kept): the factorised CPE realigned on the held teacher (ðˤ never seen by backbone or interface) reaches d .046 at
the held-out ðˤ|ð cell vs exposed ceiling .797, seen zˤ .443. Does a representation with an explicit, same-length modifier lane
(one shared pharyngealisation event vector added to a base-segment embedding) compose the unseen conjunction ðˤ = base(ð) +
pharyngeal event better than the factorised feature MLP, at equal capacity, data, teacher and steps?

## Arms (all on the A20 held teacher hf_v3_a20_held1500 = 7c4df571, rows holdout_u3/data/ho (4,509 train rows used), holdout
## ðˤ,ðˤː removed from training (must report removed_train_rows = 0), init released UPB-23 seed1, KR2/U3 recipe: 800 updates,
## batch 8, lr 3e-4, warmup 100, distill layers 4,12, z/layer/flow/EOS 1/.5/.25/.1, feature v1, seed 20261201)
- **fac** — current factorised CPE: the existing A20-enc-ho run (checkpoint 47c3f81f…), REUSED, not retrained. Justification:
  identical recipe and seed; the A20H trainer copy reproduces the original trainer's factorised code path bitwise (CPU smoke,
  2 steps, checkpoint cmp) and the A20 generations are reused only after a bitwise regeneration check on GPU.
- **hyb** — `HybridCPE` (hybrid_cpe.py): base path = the released modules fed the feature vector with the "pharyngealized" column
  zeroed; lane = out + m·σ(w·h_ctx + b)·u, u ∈ R^1024 one shared event vector (zero init), gate from the base contextual state;
  same sequence length. Active parameters 896,514 vs 895,233 (+0.143 %, within ±1 %).
- **hybp** — equal-capacity control: the same HybridCPE, but during TRAINING ONLY the lane flags of each row are permuted among
  segments of the same context class (consonant / vowel × word-initial / medial / final) by a frozen per-row shuffle
  (sha256(20261205|text)); evaluation uses the true flags. On the HO train rows: 870 flags in 737 rows, 830 moved, 7 unmovable.
CPU parity (parity_cpu.json): zero-lane hybrid == released encoder bitwise on all 4,355 rows without a pharyngealised segment;
== parent forward on base features on all 765 rows with one; a nonzero lane moves only pharyngealised positions; permutation
deterministic (72/72 batches) and absent in eval mode. The lane is built without consuming the torch RNG (explicit zero
parameters), so the random stream matches the factorised arm.

## Evaluation (a20h_gen.py; the A20 panel and serving path unchanged)
The same 297 Kabyle items as A20 (100 per eval role, alias-free same-speaker prompts, null CPE language, stock decoding).
Seeds 11 and 12. Seed-11 outputs of held+fac, held+upb (floor), held+table and ceil+facc (exposed ceiling) are the A20 wavs
(rescored on CPU with `--tokens-out`, no regeneration); the generator first regenerates held+fac and ceil+facc at seed 11 on 3
items and must match the A20 wavs bitwise (else TECHNICAL_FAILURE). New: s11 hyb, hybp; s12 fac, hyb, hybp, upb, table, facc
(2,376 clips). Evaluator: kab_probe_score.py (c9eca6c9…, unchanged), Kabyle L12 neutral-aligned probes; VALIDATED cells only:
ðˤ|ð medial and final (primary = medial ∪ final, the P-DOSE convention), zˤ|z pooled (seen-modifier competence).
Token universe frozen from the A20P census (text only). d = hit − fa; CC and MF denominators (MF: marked missing → 0, plain
missing → 1); two-stage speaker→item bootstrap (2,000, seed 0), both systems on the same resample.

## Decision rule (primary: held-out ðˤ|ð, medial ∪ final, seeds 11+12; both denominators must agree)
- **PASS (hybrid advantage):** d_hyb ≥ .5 × d_ceil; lower 95 % (d_hyb − d_fac) > 0; lower 95 % (d_hyb − d_hybp) > 0; upper 95 %
  (fa_hyb − fa_fac) ≤ .05; EOS: cap and ≤3-frame rates of hyb ≤ fac + .02; working ceiling (d_ceil ≥ .50) and seen competence
  (d_hyb at zˤ|z ≥ .30).
- **FAIL (this configuration):** ceiling and seen competence working, upper 95 % d_hyb < .5 × d_ceil and upper 95 % (d_hyb − d_fac)
  < .15.
- **INCONCLUSIVE:** anything else, including a broken ceiling or a hybrid that does not learn the seen modifier (lane not learned).
- **TECHNICAL_FAILURE / BLOCKED:** parity or generation failure / encoder run not COMPLETE (job never reaches readout).
Secondary (descriptive): hybp − fac (capacity / architecture effect without correct placement), hyb − table (lane vs pieces),
novel-word stratum, medial only, per-seed values, dev distillation losses from the trainer.

## Two preregistered readings, fixed now (the run is the same; the interpretation depends on A20P-v1)
- **Branch "A20P positive"** (A20P PASS: the "ˤ" table piece carries a learned ≥ .10 effect). H+: an explicit lane strengthens the
  composition already visible at piece level. Supporting pattern: A20H PASS; hyb − table ≥ 0 is consistent; hyb − table lower > 0
  would show that the lane composes better than the piece route.
- **Branch "A20P negative"** (A20P FAIL or INCONCLUSIVE). H−: an explicit lane creates composition that table pieces do not carry.
  Supporting pattern: A20H PASS together with hyb − table lower > 0. A20H FAIL in this branch narrows the hypothesis to "neither
  pieces nor a shared additive lane compose ðˤ on this frozen teacher" (teacher/backbone bottleneck), which motivates a matched
  parent/representation experiment rather than closing the hybrid route.
A PASS in either branch needs replication (new training seed + a structurally different held conjunction) before any scale-up.

## Limits
Probe endpoint on native held-out voices; one training seed per arm; frozen held teacher (the hybrid is tested as an interface,
not as a backbone change); preservation of other languages through the hybrid CPE path is NOT TESTED beyond dev distillation
loss; no listening.

## Budget
2 × ≈12 min training + ≈21 min generation (2,376 clips + parity) ≈ 45 GPU-min; booked 60. CPU scoring ≈1 h.
