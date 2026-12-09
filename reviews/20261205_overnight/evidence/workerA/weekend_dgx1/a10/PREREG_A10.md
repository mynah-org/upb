# A10 — complementary donor acquisition, new seed + rotated core (pre-registered 2026-12-04 ~21:50 UTC, before any A10 training or generation)

Source: weekend plan `reviews/20261204_plan/out/EXECUTION_PLAN.md` § A10 (owner conditional GO) + owner amendment: A10 must add
evidence beyond U7 (U7 sentinel / A150 / U7S2 / U7G a-d exist on worker B): new seed, rotated core, the plans balance
checks, a strict held-out host-voice panel and an absolute donor floor. If the balanced build fails -> A10F.

## Data (frozen before training; all CPU, worker A)
- Selection `weekend/donor/selection.json` = `u7_select.py` unchanged via `a10_select.py` (weights/gates added BEFORE the run):
  core salt **core2** (rotated; 11/20 core speakers shared with core1), seed 20261202, halves 1.35 h, arms a/b/c only (no d).
  Added gates: plain k ±5 % (U7 had 215/300/279), q and k by word position ±10 % where mean ≥20 tokens (k@init mean 3 -> pooled).
  Result: status PASS; q 403/405/404, k 223/225/224, ħ 393/400/397, ʕ 351/366/358, ðˤ 198/192/195, zˤ 0 in halves (core 112).
- Build `weekend/donor/u7_{a,b,c}/{plan.json,train.jsonl,target_only.jsonl}` = `u7_build.py` unchanged via `a10_build.py`
  (prompt seed 20261202 = independent same-speaker prompts of a new draw). Same 1,320 corrected kab1b replay rows.
  Hours: a 2.694, b 2.686 (kab 1.343 + ar 1.342), c 2.692 (±0.3 %). Speakers: a 40 kab, b 20 kab + 20 ar, c 120 kab.
- Realised order `weekend/donor/order.json` = `u7_order.py` unchanged via `a10_order.py` (sampler replayed at seed 20261202,
  K=48): fed q @1500 a 2008 / b 1976 / c 2011, k 1037/1006/1036 (all within ±2.2 % of expectation). Effective fed speakers
  a 39.7 / b 37.9 (−4.5 %, within ±10 %) / c 66.0. Fed target seconds a 24921 / b 24574 / c 24800 (±1.4 %).
- Structural imbalance (reported, not matched): h (fed a 507 / b 2170 / c 1045), t, s, ð, ʁ, rˤ (Kabyle-only), dˤ (Arabic-only);
  genre (Arabic vowelled CV17 = religious/poetry heavy) and channel. SNR bins: NOT MEASURED (no SNR field on kab rows);
  duration quantiles comparable (median a 3.94 / b 3.82 / c 3.82 s). The 20 Arabic speakers are the same as U7 b (top-20 by audio):
  the b half is NOT an independent Arabic speaker draw; 641/1168 b-half rows recur from U7.
- STIT (copy 06ba2d8) training-contract per arm: WARNING only (transcript-rate heuristic, as U7), relation 100 %
  independent_same_speaker; coverage-loss vs K1 and atlas in `regression/weekend_dgx1/a10/stit/`. Trainer dry run
  (real loader, real forward) = the data gate in each jobs preflight.

## Training (worker A, one GPU job at a time)
`train_r1.py` unchanged, `--arm lora` (r16/alpha32, all 24 layers + table), batch 8, target share .5, cfg dropout .2,
warm-up 200, w_eos .1, LR 1e-4 / 2e-4, `UPB_TRIM_SILENCE=0.10,0.15`, **--seed 20261202**, 1,500 steps, ckpt 500/1000/1500,
parent Mixed23 hf_v3 sha 08d0698a. Three arms a, b, c. No continuation is queued.

## Evaluation (identical code / items / seeds for base, a, b, c)
- Donor competence (native): U7S2 panel `u7s2_items.json` (sha 95394bd0, B copy), roles kab2_q / kab2_kctx / kab2_k,
  seeds 11 + 12, Kabyle L12 neutral probes (`u7_score_inlang.py`, B version), readout `u7_readout.py s2` (B version).
  Donor d = hit(q) − FA(plain k), item = unit.
- Strict held-out host-voice panel: eval_items role `h1_qk_held` = the 104 `x_source=heldout` q|k pairs of `items_u7.json`
  (6 calibrated host languages; 74 xtrain units excluded), unseen host voices with own clean prompt, seeds 11 and 12,
  `h1_score.py` unchanged, `u7_readout.panel` per seed and pooled over seeds (unit = host sentence; both seeds of a pair in one unit).
- Preservation: eval_replay 120 rows × seeds 11/12, score_recognition + preservation.py + frozen preserve gate copy
  (sha cd0f75b7) per arm, reference base.
- Base is regenerated on worker A (same model sha); its U7S2 d is compared to worker Bs base d (.133) as a determinism check.

## Decision (copied from the plan; host = pooled seeds, paired bootstrap 2000 over host sentences)
- **PASS (redundancy)** iff b−a and b−c host Δd ≥ .15 with paired 95 % lower bounds > 0, plain FA upper increase ≤ .05
  (b vs a and b vs c), donor (U7S2) d ≥ .30 in each deciding arm, b within .10 of the best competent donor arm, and frozen
  preservation passes. If c beats a and b≈c (both CI bounds within ±.10): record the speaker-diversity explanation, favour A31.
- **FAIL** iff a powered, competent comparison establishes b≈a and c≈a (CI inside ±.10, all arms donor d ≥ .30), or b has a
  confirmed twin/donor/preservation cost.
- **INCONCLUSIVE** for inadequate donor (any arm donor d < .30), mixed evidence, missing controls or a wide interval.
  European host cells are calibrated for false alarm only (no positive-class validation): any acoustic reuse claim stays
  INCONCLUSIVE even if the probe rule passes; the probe endpoint is reported as such.
- Branches: PASS -> A20 as queued + stage a second balanced draw for review; FAIL -> keep checkpoints, prioritise voice path (A31);
  INCONCLUSIVE -> continue A20. No automatic 4,000-step continuation in any branch.
- Budget: A10 slot cap 2.45 GPU-h (training ≈ 3 × 18-20 min, generation ≈ 75-80 min).
