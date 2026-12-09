# PREREG B-LAYER-MERGE (hypothesis H-layer): zero-update layer-selective merge vs scalar sum11

Written before the interference measurement's full run and before any panel output of a layer-selective merge exists
(timestamps and sha256 in RUNLOG.md). Track: worker B weekend2. Exploratory development comparison (dev + DEVX are
reused development panels; no hold, no confirm panel, no fresh panel is read).

## Hypothesis
H-layer: part of what sum11 (1·B11 + 1·KC) loses relative to the specialists is donor interference concentrated in a
few layers; attenuating the interfering contributions in those layers, chosen on TRAINING data only, recovers lost
native cells relative to sum11 beyond what a global norm reduction of the same size does.
Distinct from H-conflict (gradient projection during training) and H-target (carrier exposure, B30U-S).

## Parents and fixed objects (sha256)
- Mixed23 hf_v3 08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e (immutable).
- B11 a65b2fedfd2ed82d5ce6aa5c7d80893de1a490738a793e208277ab909454bee9, KC 1a90071546fa612b32dfc46b94638ee91c17a96e0f1b75c6e7a353cd4bc33ec4
  (preserved_candidates/, chmod a-w).
- sum11 76faf5a60e29ade0a9294acd25a87725bede796d533a9d9011ab80cc53cbea4c; B25 conflict variant d6640ab8 (sign-conflict
  quartile, existing comparator).
- Text table: every new merge uses sum11's table rows unchanged (frozen rule; the table is never selected on).

## Layer-selection criterion (training data only; implemented in blayer/code/wk2_interference.py, review bundle)
1. Train-only balanced development set: from the joint_b30u plan's training roles (sha 789d2707 plan), deterministic
   draw (seed 20261205): 64 Tamil + 64 Kabyle target/twin rows, 96 replay rows round-robin over the 23 legacy languages;
   audio ≤ 20 s; prompts exactly as the trainer assigns them (seed 20261201); trainer helpers for latents / tokens;
   UPB_TRIM_SILENCE 0.10,0.15. These rows are training rows of the specialists (in-sample for B11 / KC; recorded as a
   limitation). No evaluation panel is read.
2. Loss: trainer flow-matching loss per row (train_r1_twin.plain_losses, text present), noise and flow time fixed per
   batch seed, so all weight variants are paired.
3. Operations per layer l (24 layers): HK_l = KC's layer-l tensors × .5; HT_l = B11's × .5; A_l = both × .5.
   dBal(op) = .5·mean_ta[loss(op) − loss(M)] + .5·mean_kab[...]; dRep(op) = mean_rep[...]; 95 % speaker-cluster
   bootstrap within role (2,000 draws, seed 20261205).
4. Eligible: dBal upper < 0 and dRep upper ≤ .25·|dBal point| (legacy cost at most a quarter of the donor gain).
   Per layer keep the eligible op with the lowest dBal point; rank layers by it; keep ≤ 6 (quartile, as the B25
   conflict variant). Combined LS (all kept ops at once) must itself be eligible, else drop the last-ranked op (greedy)
   until it is or nothing is left.
5. Gradient compatibility at sum11 (per layer: cosines of ta / kab / replay gradients, first-order predicted change of
   each halving, replay first-order change of the merged delta) is reported as the legacy gradient-compatibility
   diagnostic; it does not change the selection.
6. Outcomes: SELECTED → build LS and NMS; NO_SELECTION → B-LAYER-MERGE panel evaluation BLOCKED by its own
   training-only criterion (NOT TESTED on panels; no GPU spent).
7. NMS (norm-matched scalar) = c·(B11 + KC) on the 96 layer tensors, c = ‖LS layer delta‖_F / ‖sum11 layer delta‖_F;
   table = sum11's. It separates "which layers" from "how much total update".
Smoke observation recorded before this file (8+8+8 rows, layers 0 and 12): every halving lowers the training loss of
both donors and replay, i.e. sum11 overshoots along the summed delta; the NMS control is therefore decisive for any
attribution to layer choice.

## Panel evaluation (only if SELECTED; existing generation / scoring tools, unchanged)
- Arms rendered: LS, NMS (new). Reused comparators with identical generator / settings: sum11, KC, B11, c1_75, base,
  B25 conflict (dev only), B30U-S seed 1 (dev, DEVX) from the existing combined sets; a 12-clip bitwise control tie
  against the B25 dev controls must PASS (else TECHNICAL_FAILURE; no reading).
- dev.json (c83f34ce; 48 ta / 72 kab families, seed 11), stress.json (29c83974; seeds 11 / 12), DEVX Kabyle panel
  (weekend/shared/devx, 613 utterances, seed 11): wk_gen.py, stock decoder (CFG 2, temp .3, threshold −1, countdown 1,
  one flow step, 375 frames, 5 s prompt), score_recognition PER on dev / stress.
- Evaluators: Tamil ssl_probe_v2 L12 (validated cells: ɖ|d, ɻ|r pooled + medial; ʈ|t medial; ɭ|l pooled / final;
  ɳ|n REJECTED → not used); Kabyle probe_L12_neutral (q|k, ðˤ|ð per context, zˤ|z, ħ|h validated); frozen
  cmerge_readout.py paired item-cluster bootstrap (complete-case and all-item); wk_triage.py clip triage
  (EXISTS_UNCALIBRATED, triage only). Any cell without a validated evaluator is NOT TESTED.

## Decision rule (prospective gate rule v2 for new cells)
Per cell, comparator X ∈ {sum11 (primary), NMS}: NI if both denominators give lower Δd ≥ −.10 and upper ΔFA ≤ .10;
MATERIAL LOSS if both upper Δd < −.10 or both lower ΔFA > .10; any drop with upper Δd < 0 reported separately; else
INCONCLUSIVE.
**H-layer supported (development level) iff:** on at least one lost cell (dev ta ɻ|r or ɭ|l; DEVX kab zˤ|z, q|k or
ðˤ|ð), LS − sum11 point ≥ +.10 with lower > 0 in both denominators, AND LS − NMS lower > 0 on that cell; AND no
MATERIAL LOSS of LS vs sum11 on any deciding cell; AND clip triage net harm LS vs sum11 lower ≤ .05 on dev and stress.
**FAIL (this configuration):** no lost cell meets the gain rule. **INCONCLUSIVE:** a gain on a lost cell vs sum11 that
NMS matches (norm effect, not layer choice), or gains with a material loss elsewhere. TECHNICAL_FAILURE / BLOCKED as
defined above. A PASS here only qualifies LS to enter the training comparison (B-SHARED-DOSE start) and the fresh-panel
comparison; it is not a hold or promotion result.

## Budget
Interference measurement: CPU (worker B, ≈ 1.5 h, 10 threads, nice 15), 0 GPU-min. Panel evaluation: one GPU job,
booked 30 GPU-min (2 arms × (dev + stress + DEVX) + 12-clip tie + recognition); CPU readout afterwards. Item cap 65.
