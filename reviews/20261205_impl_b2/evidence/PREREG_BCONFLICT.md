# PREREG B-CONFLICT-600 (hypothesis H-conflict): gradient-conflict mitigation in shared consolidation

Written before any B-CONFLICT training (timestamps / sha256 in RUNLOG.md). Track: worker B weekend2. NEW TRAINER CODE:
no GPU run before the independent Sol review of the bundle `review_bundles/B-CONFLICT-600/`.

## Hypothesis
H-conflict: when the Tamil and Kabyle donor gradients oppose each other during joint consolidation from sum11, the
opposing components cost one donor what the other gains; projecting away ONLY the opposing donor components (PCGrad
between donor groups) recovers lost native cells relative to the ordinary optimizer at the same data, steps, gradient
evaluations and trainables. Distinct from H-layer (zero-update weight surgery) and H-target (carrier exposure; B30U-S,
the replication path of Stage-U exposure weighting).

## Fixed design (identical across arms)
- Start: Mixed23 08d0698a + sum11 76faf5a6 → scratch base sha 03078725c660c825979803af11f4b88f1232b7b408a75265bf78484e734940a3
  (rebuilt in weekend2_dgx2/init/sum11_w2 with the B30U-S builder code; sha identical to the B30U-S scratch base).
- Plan: weekend/shared/joint_b30u (789d2707; 300 ta + 300 kab target/twin carriers, 480 replay rows; EXPOSURE PASS,
  STIT preflight rc 0) — the B30U / B30U-S carrier and replay plan.
- Recipe (B30U-S): LoRA r16 / α32 on all 24 layers + text table (10,394,624 trainables), target share .5, CFG dropout .2,
  w_eos .1, KC twin hinge h:ħ (kab, w 5e-4, margin 6), batch 8, lr 1e-4 / 2e-4, warmup 200, clip 1.0, AdamW (.9, .95),
  UPB_TRIM_SILENCE .10,.15, max 20 s, prompt 5 s, seed 20261201, 600 steps, checkpoints 300 / 600.
- Trainer: `bconflict/code/train_r1_twin_pcgrad.py`, a gradient-mode copy of train_r1_twin.py (6f7043cd). Every arm uses
  the same per-step computation: the parent's minibatch (same python RNG draw) split into row groups (ta, kab, replay),
  one forward per group normalised by the full minibatch denominators (group losses sum to the batch loss form), one
  autograd.grad per group (equal gradient evaluations). Separate forwards are required (pocket's LSD flow loss frees its
  inner graph at the first backward). Same torch RNG stream in every arm.

## Arms
| arm | grad mode | step gradient |
|---|---|---|
| ORD (ordinary) | ordinary | g_ta + g_kab + g_rep |
| PCG (conflict-projected) | pcgrad | PCGrad between ta and kab only (when g_ta·g_kab < 0, each is projected onto the normal plane of the other's original gradient); g_rep never projected; sum |
| NMO (update-norm-matched ordinary) | normmatch | ordinary gradient and optimizer state; each step's parameter update rescaled to PCG's recorded update norm at that step |
Run order ORD → PCG → NMO (NMO reads PCG's grad_log.jsonl). B30U-S seed 1 (e38000e2; same plan / recipe / seed, parent
trainer single-forward draws) is a historical reference, not the ordinary arm.

## Logged training diagnostics (grad_log.jsonl, every step)
Loss split by donor and replay (group loss and per-row flow mean per group), group gradient norms, donor-donor cosine,
projected flag, combined norm, update norm, normmatch scale. Summaries: fraction of steps with cos < 0, mean cos, the
per-group loss trajectories (50-step windows) per arm, and PCG − ORD update-norm ratio. Diagnostics only.

## Evaluation (existing tools, unchanged; same as B30U-S / B-LAYER-MERGE)
Each arm exported relative to Mixed23 (sum11 + trainer delta, numeric parity ≤ 1e-5), rendered on dev (seed 11), stress
(11 / 12), DEVX (seed 11) with wk_gen.py; 36-clip bitwise control tie vs the B25 dev controls (else TECHNICAL_FAILURE);
PER on dev / stress. Probes: Tamil ssl_probe_v2 (validated cells only; ɳ|n excluded), Kabyle probe_L12_neutral; frozen
cmerge_readout paired item-cluster bootstrap, complete-case and all-item; wk_triage clip triage (triage only).
Pairs: PCG − ORD (primary), PCG − NMO, ORD − sum11, PCG − sum11, ORD − B30U-S (historical consistency).

## Decision rule (prospective gate rule v2 per cell; development panels)
**H-conflict supported (development level) iff:** on at least one lost cell (dev ta ɻ|r or ɭ|l; DEVX kab zˤ|z, q|k or ðˤ|ð)
PCG − ORD point ≥ +.10 with lower > 0 in both denominators, AND PCG − NMO lower > 0 in both denominators on that cell,
AND no MATERIAL LOSS (v2) of PCG vs ORD on any deciding cell, AND clip triage net harm PCG vs ORD lower ≤ .05 on dev and
stress. **FAIL (this configuration):** no lost cell meets the gain rule. **INCONCLUSIVE:** gain vs ORD that NMO matches
(update-norm effect), or gain with a material loss. Also reported: the fraction of conflicting steps; if < 5 % of steps
have cos < 0 the projection was nearly inactive and the arm is labelled "projection inactive" (the comparison then tests
almost nothing; reported as INCONCLUSIVE for H-conflict whatever the panel numbers).
A pass only qualifies the mechanism for a replication seed / B-SHARED-DOSE; it is not a hold or promotion result.

## Budget
3 GPU jobs × booked 28 GPU-min (train ≈ 9, renders ≈ 8, tie + PER ≈ 3, margin) = 84; item cap 120. CPU readout after.
Conditional: none of the arms runs before the Sol review returns without a blocking finding.
