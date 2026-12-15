You are Neon High (gemini-4-neon-high, effort high), scientific co-investigator for UPB. Read-only: do not edit, run, queue or authorise. Confirm END OF INPUT + file count first. Classify facts vs hypotheses; end with PASS / PASS-WITH-FIXES / HOLD for launching B2B-11 training (after its 6-step smoke is read).

CONTEXT: B1 Stage-1 finished. D1 reading (inlined): replay composition falsified as stabiliser (BAL-CTRL ns everywhere; retention @4k FAIL both arms; caps fail @500 both arms); seed-23 skipped per prereg adaptive rule; operating point t*=500. Your B2-B conditional branch is now triggered in its schedule form. The completion preregistration (inlined section 24.1) adapts your B2-B design in two ways needing your validation:
(1) Seed strategy: ONE seed first (seed 11, paired against the existing CTRL-11 which differs ONLY in lr-min-ratio 1.0 -> 0.1), second seed only if seed-11 separates - instead of your original fresh 2-seed pair. Rationale: CTRL-11 is an exact same-seed control already paid for.
(2) Trigger reading: both B1 arms degrade by 4k on French AND retention fails @4k in both (your trigger text emphasised French stability; the completion treats schedule as the surviving common-cause variable for both degradations, donor-share titration as named fallback, not parallel spend).

QUESTIONS: Is the single-variable schedule isolation clean (anything else in the trainer config that interacts - warmup, EMA decay at constant 0.999 under decaying LR, eval_every, clip)? Are the D2 decision rules decidable with checkpoints 100/250/500/1k/2k/4k RAW+EMA on FR n=100 + panel_test8? Is lr_min_ratio=0.1 (cosine to 10% over 4000 steps, warmup 100) the right dose vs 0.05 or decay over 2000, given French converged by 250-500 steps at constant LR? Budget realism (train entry estimate 1.3 GPU-h from historical FX3, evals ~1.8, ceiling 6)? Any blocking flaw or missing discriminator cheaper than this training (e.g. split-loss trajectories across existing CTRL checkpoints - already planned as parallel CPU/GPU diagnostic)?

END OF INPUT follows the inlined files.

===== FILE: SUPERVISED_TRACK_S24_1_B2B.md =====

### 24.1 B2-B completion (2026-12-15, after B1 D1; the schedule arm)

**D1 trigger reading (recorded numbers).** B1 Stage-1 (seed 11, both arms):
French degradation 500→4k in both arms (corpus +0.034 CTRL / +0.044 BAL;
BAL−CTRL paired +0.0050 ns @500, +0.0205 ns @4k); parent-panel retention
@4k FAIL in both arms (macro CTRL +0.0204 [+0.003,+0.037], BAL +0.0339
[+0.015,+0.053]); calibrated caps @500 FAIL in both (Δ+9 CTRL, Δ+6 BAL vs
W2). Replay composition is therefore falsified as the stabiliser and the
split-outcome cell is not met (BAL retention is worse, not better, at 4k).
Seed-23 is skipped per §22.3. The surviving common-cause candidate for
*both* French degradation and retention/cap erosion is the constant-LR
schedule itself (lr_min_ratio=1.0, zero weight decay, 22 epochs over the
722-row donor pool at 4k) — hence B2-B, not B2-A, executes next. Donor-share
titration (0.25) is the named fallback if the schedule arm also degrades
identically; it is not run in parallel.

**Arm (single variable vs CTRL-11).** `B2B-SCHED-11`: byte-identical to
CTRL-11 (same parent, donor R3 722 rows, replay subset 3000, donor-share
0.5 explicit, seed 11, batch/flow-multiplier, 4,000 steps, saves
100/250/500/1k/2k/4k) except `--lr-min-ratio 0.1` (trainer cosine decay
after warmup 100, `upbn/train.py:165`). Paired control = existing CTRL-11
checkpoints, so the comparison is rescue-vs-identical-baseline at equal
seed and exposure. One seed first (adaptive): if B2B-11 holds French
4k−500 ΔPER CI-upper ≤+0.015 (both bases) with retention macro within gate
and caps within gate, the schedule is implicated and a second seed confirms
before any method change; if B2B-11 degrades like CTRL-11, schedule is
falsified at this dose and the next variable is donor-share/EOS (new
preregistration, not a silent extension). Budget: smoke 0.05 + train 1.3 +
evals (FR EMA 500/4k/1k + RAW 4k + PV 500/4k ≈ 1.8) ≈ 3.2 GPU-h charged;
hard ceiling for B2-B as constituted here: 6 GPU-h including a possible
seed-23 confirmation. Gates: §22.4 as amended, evaluated with
`retention_curves.py` against W2 (FR) and W2-PV parents, plus the direct
paired B2B−CTRL contrast at 4k (the decision statistic). Status:
NON-PROMOTABLE diagnostics (FR donor receipt closed on workers, KB/TA
receipts still open; B2-B trains on FR donor only). Launch requires:
this section committed (done), 6-step smoke read, Neon validation of this
completion. No other B2 branch runs in parallel.

===== FILE: B1_D1_READOUT_20261215.md =====
# B1 Stage-1 readout and D1 decision — 2026-12-15

Status: `PROVISIONAL` (PER/retention evidence classes as in
`R0_PARENT_RETENTION_20261215.md`; French Rule-2 contrast cells and codec
closure still pending, so no §22.4 acquisition *pass* is claimed — the
acquisition gates below are the PER component only). Trains: CTRL-11 sweep
(dgx, PASS 15:15–16:17 UTC) and BAL-11 (dgx2, PASS 15:10–16:11), checkpoints
100/250/500/1k/2k/4k saved (note: 2k/3k saves exist on disk but were not in
the Stage-1 eval list). All eval generations/scoring PASS via queue (manual
scoring only where the queue score entry failed on the known template bug).
Readouts computed with the new `experiments/prosody/retention_curves.py`
(worker receipts `b1_d1_fr.json/.md`, `b1_d1_pv.json/.md`) and
`paired_recognition.py` direct contrasts; gates file = §22.4 as amended.

## French curve (corpus PER, floor 0.178, parent W2 0.351)

| step | CTRL EMA | BAL EMA | CTRL RAW | BAL RAW |
|---:|---:|---:|---:|---:|
| 100 | 0.1487 (2 caps) | 0.1434 (8) | — | — |
| 250 | 0.1145 (1) | 0.1095 (1) | — | — |
| 500 | 0.1031 (1) | 0.1096 (1) | 0.1049 (0) | 0.1078 (1) |
| 1000 | 0.1027 (3) | 0.1082 (1) | — | — |
| 4000 | 0.1373 (1) | 0.1532 (2) | see text | 0.1718 (0) |

Acquisition vs W2 (paired, 500 EMA): CTRL −0.2476 [−0.262,−0.233],
BAL −0.2426 [−0.258,−0.227] — both arms pass the PER acquisition component
already at 100 steps (tool gates: PASS 10/10 on the FR run, incl. 100-step
arms; contrast-cell component not evaluated). Direct BAL−CTRL paired:
@500 EMA +0.0050 [−0.004,+0.014] (ns), @500 RAW −0.0006 (ns),
@4k EMA +0.0205 [−0.010,+0.063] (ns, point BAL worse). Both arms degrade
500→4k (corpus +0.034 CTRL, +0.044 BAL) with no replay-composition rescue.

## Parent-panel retention (panel_test8 seed 29, calibrated = cs/en/it/sw/xh)

| arm | macro Δ vs W2 [95% CI] | macro gate | calibrated caps (W2=2) |
|---|---|---|---|
| CTRL PV500 | +0.0034 [−0.011,+0.017] | INCONCLUSIVE (straddles +0.015) | 11 (Δ+9 FAIL) |
| BAL PV500 | +0.0028 [−0.012,+0.018] | INCONCLUSIVE | 8 (Δ+6 FAIL) |
| CTRL PV4000 | +0.0204 [+0.003,+0.037] | FAIL | small (see receipt md) |
| BAL PV4000 | +0.0339 [+0.015,+0.053] | FAIL | 8 (Δ+6 FAIL) |

Direct BAL−CTRL PV: @500 calibrated Δ −0.0006 [−0.012,+0.011] (ns; caps
8 vs 11); @4k BAL macro is the worse of the two. Per-language @500 both arms
pass except BAL xh point +0.036 (FAIL point bound, CI straddles 0);
@4k it/sw/xh degrade in both arms (BAL it +0.030 significant).

## D1 decision (per §22.3/§24 rules, recorded before B2 preregistration)

1. **Replay composition is falsified as the stabiliser in this form:**
   uniform replay (BAL) separates from CTRL nowhere significant — not on
   French stability, not on retention, not on caps. The split-outcome cell
   (BAL protects retention while French degrades) is **not** met: BAL
   retention @4k is worse (macro +0.034 vs CTRL +0.020) and caps fail in
   both arms already at 500.
2. **Seed-23 pair is skipped** (pre-registered adaptive rule: hypothesis
   decided at seed 11; both arms degrade by 4k). Saved Stage-1 spend:
   2 trains + 18 eval generations ≈ 7–8 GPU-h charged, inside the
   30 GPU-h B1 sub-ceiling with the remainder unspent.
3. **Operating point t\* = 500 steps** (100 already passes the PER
   acquisition component; 500 is the first point with caps at floor level
   on French (1/100 both arms) — pending Rule-2 contrast closure before
   any acquisition *claim*).
4. **Next branch = B2-B (schedule/EOS)**, trigger reading: both arms
   degrade by 4k at equal exposure on French *and* retention fails at 4k
   in both — constant-LR overexposure is the surviving common-cause
   candidate. B2-B preregistration completion (cosine LR decay arm vs
   CTRL seed-11, identical everything else) is the next committed step;
   donor-share titration remains the named alternative if the schedule
   arm also degrades identically. No B2 run is authorised by this receipt.

## Not verified here

French Rule-2 contrast cells (y|i, nasal/oral) and codec round-trip
closure; RAW at 100/250/1k (not evaluated); retention at seed 29 only with
12 units/language (macro CIs at 500 straddle the gate — retention *at the
operating point* is INCONCLUSIVE, not PASS, at this panel power);
split-loss mechanism reading (smoke queued); CFG tomography (queued).
Parent-language retention for the historical FX arms under the current
contract remains as in Gate-0.

===== FILE: CFG_TOMOGRAPHY_READOUT_20261215.md =====
# CFG tomography readout (Stage 1) — 2026-12-15

Design: `docs/SUPERVISED_TRACK.md` §23 + Neon investigation
(`NEON_CFG_INVESTIGATION_20261215.md` §3). FX3-500 EMA, seed 11, 28 stratified
French items (8 clean caps / 8 high-deletion caps / 6 stretched / 5 controls /
1 insertion, from the cfg1/cfg2 decomposition). Five passes per item with the
diagnostic runner (`experiments/prosody/cfg_tomography.py`, pinned evaluator
unmodified, R=2 forced for logging): TF (teacher-forced real latents),
C22, C11, C21 (cfg_flow=2, cfg_eos=1), C12 (cfg_flow=1, cfg_eos=2), +8 shadow
frames. Receipts on dgx: `tomography/*.npz` (140), `instrument.json`
(script SHA `3278c1d8…` pre-fix deployed copy — the deployed file includes
the partial-import and teacher-resample fixes, hashes equal on both workers),
analysis `readout-input-r0r5/cfg_tomo_analysis.json`.

## Results (caps per pass / stratum)

| pass | all 28 | clean caps (8) | high-del caps (8) | stretched (6) | controls (5) | insertion (1) |
|---|---:|---:|---:|---:|---:|---:|
| TF (teacher) | 0* | 0 | 0 | 0 | 0 | 0 |
| C22 (2/2) | 0 | 0 | 0 | 0 | 0 | 0 |
| C11 (1/1 logged R=2) | 16 | 7 | 7 | 1 | 0 | 1 |
| C21 (flow2/eos1) | 1 | 1 | 0 | 0 | 0 | 0 |
| C12 (flow1/eos2) | 8 | 1 | 6 | 0 | 0 | 1 |

*TF has no stopping by construction; caps=0 is structural, not a result.
TF at the true phonetic end (teacher-frames index): eos_cond mean **+1.099**,
median +0.22, crossed −1.0 in **64.3%** of items; eos_eos (cfg_eos=2) mean
+2.635; Δeos mean +1.535.

## Decision-matrix reading (Neon §3, hybrid row)

- **Direct contrastive EOS is real but not load-bearing on guided
  trajectories:** C21 (EOS guidance removed, flow still guided) caps only
  1/28 — on clean cfg=2 latents the conditional EOS logit crosses by itself,
  consistent with TF (cond crosses at true end in 64% of items with mean
  +1.1 even teacher-forced). Removing EOS guidance does **not** recreate
  the cfg=1 collapse.
- **Indirect trajectory drift dominates the hard cases:** C12 (EOS guidance
  restored, flow unguided) rescues clean-ending caps (7/8 → 1/8) but not
  high-deletion caps (6/8 remain) — on drifted trajectories the conditional
  EOS signal never forms, so amplifying its contrast cannot stop them.
  This is the hybrid pattern (direct boost for clean endings + indirect
  drift/truncation for the rest), not either pure mechanism.
- **M-A (miss-once attractor) remains open** for the clean-cap subset:
  C12 rescue shows the end signal exists on cfg=1 trajectories for those
  items; whether eos_cond peaks narrowly then decays needs the shadow-frame
  traces (logged, analysis pending as Stage-2 prep).
- **Answer to the efficiency question:** any cfg_flow≠1 or cfg_eos≠1 keeps
  R=2 (measured fact from the loop); C21-style decoupling saves nothing per
  step. The only R=1 saving path (cfg=1 both) is the broken operating point.

## Gate to Stage 2 (§23)

Stage-1 acceptance met (parity probe served coupled by construction —
evaluator contract PASS inside the run; affine identity by construction in
`eos_decompose` and unit-tested; 140/140 npz written). Stage-2 arms proceed
in the order: coupled cfg 1.35 / 1.6 (Pareto frontier, zero code change),
FX3-4k @ cfg=1.5 falsifier for the shared-axis hypothesis, then decoupled
arms only if the coupled frontier leaves a gap they can answer. No serving
or threshold change is authorised by this readout.

===== FILE: NEON_T1_DESIGN_20261215.md =====
**Input confirmation:** `END OF INPUT` marker confirmed. **6 inlined files** read in full:
1. `R0_R5_READOUT_20261215.md`
2. `R0_PARENT_RETENTION_20261215.md`
3. `R0_CONTINUITY_PREREG_PROPOSAL_20261215.md`
4. `NEON_R49_RECONCILIATION_20261215.md`
5. `MIT_COUNT_RECONCILIATION_20261215.md`
6. `STIT_INVENTORY_20261215.md`

---

## 0. Evidence Classification: Measured Facts vs. Unverified/Inconclusive vs. Hypotheses

### Measured Facts (all currently `PROVISIONAL` pending retention/codec closure)
1. **French acquisition & 4k degradation (EMA, frozen `n=100` panel, `upb_true_cfg2`, seed 11; real-speech diagnostic floor PER `0.177792`):**
   - `W2-HYBRID` parent EMA (8k, pin `16ceef2`): corpus PER `0.351`, per-sentence mean `0.3527`, caps `2/100`.
   - `W2-HYBRID` parent RAW (dgx2 peer): corpus PER `0.368`, per-sentence mean `0.3738`, caps `6/100`.
   - `FX3` EMA (pin `e58f996`): corpus PER `0.104` (500) → `0.108921` (2k) → `0.144416` (4k); caps `1/1/1`.
   - `FX3b` EMA (pin `e58f996`): corpus PER `0.105` (500) → `0.108709` (2k) → `0.143145` (4k); caps `1/2/4`.
   - Paired ΔPER (STIT paired v3, 100 units): `FX3-500 − W2 = −0.2472 [−0.2623, −0.2319]`; `2k − 500` is `+0.0075 [−0.0013, +0.0168]` (`FX3`) and `+0.0073 [−0.0028, +0.0184]` (`FX3b`); `4k − 2k` is `+0.048553 [0.019479, 0.093373]` (`FX3`) and `+0.064422 [0.018841, 0.129200]` (`FX3b`); `4k − 500` is `+0.0561 [+0.0272, +0.1015]` (`FX3`) and `+0.0717 [+0.0223, +0.1433]` (`FX3b`).
2. **French 4k degradation has BOTH a bulk shift AND a tail/insertion spike (existing zero-GPU edit diagnostic):**
   - Bulk shift: 60/100 (`FX3`) and 67/100 (`FX3b`) items worsen from 2k→4k; median ΔPER `+0.0245` / `+0.0201`; 10% trimmed mean `+0.0286` / `+0.0267`; cap-excluded mean `+0.0487` / `+0.0253`.
   - Edit breakdown (2k→4k): `FX3` ins/del/sub `262/176/590 → 386/234/743` (**+47% ins, +33% del, +26% sub**); `FX3b` `260/162/604 → 422/225/704` (**+62% ins, +39% del, +17% sub**).
   - Tail/EOS instability: the worst regression in *both* seeds is the exact same text (`fr__13634_14327_000098`), with erratic duration outcomes (`FX3`: 2.32 s / 29 frames → 8.56 s / 107 frames; `FX3b`: 19.2 s cap / 240 frames → 6.88 s / 86 frames).
3. **Kabyle calibrated `q|k` cell (validated, AUC 1.0, 33 `q` / 41 `k` scored tokens; K0L rescore unified with dgx probe):**
   - `W2` parent EMA 8k: `q = 0.121 [0.029, 0.242]`, `k` FA `= 0.024 [0.000, 0.081]`.
   - `K0L` EMA 2k: `q = 0.576 [0.419, 0.742]`, `k` FA `= 0.000`.
   - `K0Lb` EMA 2k: `q = 0.576 [0.429, 0.742]`, `k` FA `= 0.024 [0.000, 0.081]`.
   - Real reference: `1.000 / 0.000`.
4. **Operational & provenance facts:**
   - `W2` uses encoder pin `16ceef2` whereas `FX3/K0L` use `e58f996` (so `500 vs 2k vs 4k` comparisons are encoder-matched; `W2 vs FX3` spans the pin change).
   - `FX3-500` checkpoints retain both `model` (RAW) and `ema` state dicts.
   - Pinned STIT (`8b9631f`) already provides `acoustic`, `speech_bounds`, `eos_margin`, `ctc_tail`, `recognition`, `identity.calibrate`, `integrity`, `preflight`, `paired.compare`, and `scan`; only speaker embeddings and HTML/ZIP pack writers are absent.
   - `MIT_COUNT_RECONCILIATION` establishes `381` unsafe / `3,681` candidate-clean for `sidecar-v2` (byte-identical across workers); acoustic equivalence remains unverified and the CTC recognizer is blind to Xhosa clicks.
   - **Minor receipt discrepancy to verify:** `R0_R5_READOUT` lists the Kabyle 2k panel as `292 items` while `R0_PARENT_RETENTION` lists `146 items` (both report `33 q / 41 k` scored tokens — likely 146 utterances × 2 voices/arms, but verify denominator/pairing identity before computing paired `K0L − W2` CIs).

### Unverified / Inconclusive (Blocking Promotion or Mechanism Claims)
- Parent-language retention (all 7 G1 languages) under the current contract for `FX3/FX3b` and `K0L/K0Lb`.
- Codec round-trip calibration (Gate-2) per language/contrast cell.
- RAW weights for all continuations (`FX3/FX3b` at 500/2k/4k; `K0L/K0Lb` at 2k).
- Non-`q/k` Kabyle contrasts (e.g., `zˤ`), `K0X/K0Xb@4000`, and French per-contrast recall + twin false alarm.
- Speaking-rate, active-duration, and tail-vs-core edit decomposition on existing French WAVs.
- Upstream dataset receipts for the existing French and Kabyle training pools (incomplete per prompt; disqualifies promotion under `docs/reproducibility.md` until closed).
- R49/E0–E2/M/U remain HELD (`NEON_R49_RECONCILIATION_20261215.md`).

### Hypotheses (Not Established)
- All causal explanations below for French 4k degradation, French `<0.178` PER at 500 steps, EMA-vs-RAW dynamics, replay sufficiency, and UPB100 scaling strategies are **hypotheses** until tested by the discriminating experiments specified.

---

## Q1. Ranked Mechanisms & Cheapest Discriminating Experiments

### (a) French 4k Degradation

Notice two critical features in the data that constrain the mechanism space:
- Drift is **monotonic and starts before 2k** (`2k − 500` is `+0.0075` and `+0.0073` in both seeds before jumping `+0.0486` / `+0.0644` by 4k).
- The 2k→4k jump splits cleanly into a **bulk degradation** (60–67% of items worse, trimmed mean `+0.027–0.029`, substitutions +17–26%, deletions +33–39%) **plus a disproportionate insertion/duration tail** (insertions +47–62%, `fr__13634_14327_000098` exploding 2.32 s → 8.56 s, FX3b caps 1→2→4).

**Ranked Hypotheses:**
1. **Rank 1 (Primary): Overexposure / optimization drift under constant LR on a finite donor pool (jointly causing bulk acoustic drift and latent/stop-boundary destabilization).** Repeated constant-LR updates after French has already converged (≤500 steps) push the flow-matching velocity field and conditioning projections away from the pretrained Pocket TTS manifold. Even mild latent-norm or trajectory drift degrades core articulation (+17–39% sub/del) and triggers occasional runaway generations (+47–62% ins, caps).
2. **Rank 2: EOS / stop-head and trailing-hallucination instability (specifically driving the insertion surge and cap outliers).** Target-tail distribution mismatch or stop-head drift causes either failure to terminate (caps, 2.32 s → 8.56 s) or post-utterance babble that CTC transcribes as extra phones (+47–62% insertions). Unlikely to be the *sole* cause because bulk substitutions and deletions also rise on cap-excluded, trimmed utterances, but very likely the dominant driver of the severe tail.
3. **Rank 3: Insufficient / unbalanced replay causing shared-backbone representational drift (catastrophic interference).** If French updates dominate the gradient budget, shared phonetic/acoustic layers lose multi-lingual regularization, degrading *both* parent languages and French generalization to unseen texts/speakers. (Separable from Rank 1 by checking whether parent languages degrade in lockstep with French from 500→2k→4k.)
4. **Rank 4: EMA lag / basin-crossing averaging artifact.** EMA *lag* alone cannot cause monotonic degradation from a good 500-step model unless **RAW already degraded much earlier (e.g., 1k–2k)** and EMA merely delayed visibility of the collapse, OR RAW drifted across incompatible parameter basins between 2k and 4k so the EMA average sits in a high-loss ridge between them. Either way, RAW-vs-EMA is an essential diagnostic, not likely the standalone root cause.
5. **Rank 5 (Lowest for 4k degradation): Speaking-rate / recognizer-sensitivity artifact.** Faster speech at 4k could raise deletions/substitutions slightly, but cannot plausibly explain +47–62% insertions, doubling cap counts, or 2.32 s → 8.56 s elongation on the same sentence.

**Cheapest Discriminating Experiment for (a) — 0 GPU-h CPU first, then ~2.5–3.5 GPU-h inference-only (ZERO new training):**
1. **CPU Forensics (0 GPU-h, pinned STIT `8b9631f` via `$STAGE/cpu.sh`):**
   - Run `stit.scan` (`acoustic`, `speech_bounds`, `ctc_tail`, `recognition`) on the **existing** `W2`, `FX3` (500/2k/4k), `FX3b` (500/2k/4k), and `Real FR` WAVs.
   - Split edit increases (2k→4k) into **core-aligned edits** (between first and last aligned reference phone) vs **tail/head edits** (`ctc_tail`, audio energy after speech end), and compute `phones / active_speech_s`.
   - *Discrimination:* Tail-concentrated insertions + longer active tails → Rank 2 confirmed for the tail; core-utterance sub/del rise on normal-duration items → Rank 1/3 confirmed for the bulk; faster speech without tail babble → Rank 5.
2. **Existing-Checkpoint Inference (~2.5–3.5 GPU-h across dgx + dgx2):**
   - Generate & score `FX3` and `FX3b` **RAW** at `500, 2k, 4k` on the French panel (6 small runs).
   - Generate & score `FX3` **EMA** at `500, 2k, 4k` (plus `W2` EMA) on the **7-language G1 parent retention panel**.
   - *Discrimination:*
     - `RAW` already bad at 2k while `EMA` degrades at 4k → early overexposure masked by EMA lag.
     - `RAW` good at 4k while `EMA` degrades at 4k → EMA basin-averaging defect (Rank 4).
     - Both `RAW` and `EMA` degrade at 4k **AND** G1 parent PER degrades 500→2k→4k → replay deficiency / catastrophic drift (Rank 3).
     - Both `RAW` and `EMA` degrade at 4k on French **WHILE** G1 parent PER remains flat → constant-LR donor overfitting / French tail/EOS defect (Rank 1/2).

---

### (b) French Acquisition Completing by 500 Steps with PER (`0.104–0.105`) Below Real-Speech Floor (`0.178`)

This splits into two distinct phenomena: *(i) why PER beats human speech by 7.3 pp*, and *(ii) why convergence takes ≤500 steps whereas Kabyle `q` is 0.576 at 2k*.

**Ranked Hypotheses:**
1. **Rank 1 (for PER < 0.178): Hyper-articulation / canonical IPA realization + speaking-rate/noise asymmetry, amplified by `CFG=2` mode sharpening.** Real human French speech contains fast coarticulation, schwa elision, liaison variability, dialectal reduction, and recording noise — plus discrepancies between broad/canonical reference IPA and actual human pronunciation. A flow-matching TTS model conditioned *directly* on that exact reference IPA at `cfg=2.0` seeks the clean, unreduced, hyper-canonical mode of every phoneme, which a CTC recognizer scores *lower* in PER than natural human speech. **Critical consequence:** `0.104 < 0.178` does *not* prove naturalness or complete acquisition; it can indicate slowed, robotic, mode-collapsed realization.
2. **Rank 2 (for ≤500-step speed): High phonetic-space overlap with the 7-language G1 backbone (fast symbol/feature routing rather than de novo articulatory learning).** W2 already begins at `0.351` (far better than unaligned speech). Most French segments already lie inside or near the articulatory hull of `cs/en/hi/it/sw/xh/yo`; 500 steps primarily binds a small set of French-specific phonetic coordinates (e.g., `/ʁ/`, front-rounded `/y, ø, œ/`, nasal vowels, French stress/prosody) or updates unseen IPA-symbol/feature projections. By contrast, Kabyle `/q/` (and `zˤ`) is genuinely out-of-hull for G1, requiring slower acoustic carving.
3. **Rank 3 (Confound to rule out immediately): Train/eval leakage (speaker, text, or recording-domain overlap) or codec smoothing.** Because upstream French dataset receipts are incomplete, overlap between the French training pool and the 100-item eval panel has not been formally excluded here.
4. **Rank 4: Encoder-pin shift (`16ceef2` → `e58f996`) contributing to part of the `W2 → FX3-500` jump.** Unlikely to explain the bulk of `−0.247` ΔPER, but strictly unseparated until checked.

**Cheapest Discriminating Experiment for (b) — 0 GPU-h CPU + ~0.5–1.0 GPU-h inference:**
1. **CPU Forensics (0 GPU-h):**
   - Run `stit.preflight` / `stit.integrity` across the French training manifest and the 100-item French eval manifest (speaker ID, prompt ID, text n-gram overlap) → **immediately rules Rank 3 in or out**.
   - Compare `phones / active_speech_s`, `active_speech_s`, and `snr_db_est` of `FX3-500` vs `Real FR` (existing WAVs) → tests the speaking-rate/noise component of Rank 1.
   - Compute the **per-phoneme confusion delta** (`W2` errors vs `FX3-500` errors vs `Real FR` errors): if `Real FR` errors cluster on schwa/reduction/liaison while `FX3-500` realizes them literally → Rank 1 confirmed; if >60–70% of the `W2 → FX3-500` drop comes from a small set of French-specific symbols/features (`/ʁ/`, nasal vowels, `/y, ø, œ/`) → Rank 2 confirmed.
2. **Tiny Inference / Codec Check (~0.5–1.0 GPU-h):**
   - Score **codec round-tripped** real French reference WAVs with the exact same CTC recognizer (required for Gate-2 anyway) → separates codec smoothing from TTS canonicalization.
   - Run **1 inference pass** of `FX3-500` at `cfg=1.0` on the 100-item French panel (~0.15–0.20 GPU-h) → directly measures how much of the `0.104 vs 0.178` gap is `CFG=2` mode sharpening.

---

## Q2. Next Training Block Design (+ One Conditional Branch)

### Governance Prerequisite (Binding)
1. **Run Pre-Training Gate-0 first (~4–5 GPU-h, 0 training — detailed in Q4).** Do not spend 20–30 GPU-h training before knowing whether `FX3` already degraded parent retention and whether `FX3` RAW collapsed before 4k.
2. **Dataset Reproducibility Contract (`docs/reproducibility.md`):** Because upstream receipts for the existing French and Kabyle pools are incomplete, either (a) close their STIT-compatible upstream receipts on CPU before launching, OR (b) explicitly register this block as **`DIAGNOSTIC / MECHANISM-ONLY (NON-PROMOTABLE)`** — checkpoints may guide recipe design and conditional branching, but **cannot be promoted to a release candidate** until receipt-complete pools exist.

### Chosen Primary Training Block: `B1-REPLAY-TITRATION` (Combines Short Titration + Matched 50/50 Replay Screen to 4k)
**Why this beats the other standalone options:**
- Running **only** `100/250/500` titration leaves the 4k stability/replay question unanswered.
- Running **only** a `500/2k/4k` 50/50 screen misses the entire French acquisition curve (`0 → 500`).
- Running `T1-BAL` now violates `R0_CONTINUITY_PREREG_PROPOSAL` Decision Tree #4 (host/tail balancing is triggered *only* if plain continuation preserves parents yet shows calibrated host collapse — neither is established yet).
- **Critical methodological fix to the 50/50 comparison:** A 50/50 replay arm sees *fewer* French gradient updates per step than a low-replay control. Comparing only at equal total steps (e.g., 4k vs 4k) confounds **replay protection** with **reduced French exposure**. Therefore `B1` logs cumulative French updates/tokens and compares arms at **BOTH equal total steps (`500, 2k, 4k`) AND equal French-exposure steps** (e.g., `CTRL@2k` vs `BAL@4k`, `CTRL@250` vs `BAL@500`).

#### Specification of `B1-REPLAY-TITRATION`
- **Parent checkpoint:** `G1/W2-HYBRID` (pinned SHA-256, identical on both workers, encoder pin and weight basis locked in queue receipts; exact same pinned trainer & encoder across both arms).
- **Manifests:**
  - *Donor:* Frozen, hash-locked French training manifest (verified zero speaker/text overlap with the 100-item French eval panel via `stit.preflight`; STIT `prompt_quality`/`acoustic` scan recorded; tagged `NON-PROMOTABLE` if upstream receipt remains incomplete).
  - *Replay:* Frozen 7-language G1 training pool (`cs/en/hi/it/sw/xh/yo`), language-balanced (uniform 1/7 share per parent language), using **exact W2-training IPA parity** (do *not* mix in unvalidated MIT frontend changes inside a replay-isolation experiment).
- **Matched Arms (1 variable isolated — replay share):**
  - **Arm A (`CTRL-PLAIN`):** Exact historical `FX3` replay ratio and constant LR schedule on the current pinned trainer (reproduces `FX3` baseline on the identical code path).
  - **Arm B (`BAL-50-50`):** Identical parent, batch size, optimizer, and LR schedule; **50% French / 50% balanced 7-language G1 replay**.
  - *(Pre-registered Gate-0 adaptation rule: ONLY if Gate-0 proves `FX3` at 4k already preserves all 7 parent languages within `+0.015` ΔPER AND shows both RAW+EMA collapsing on French, swap Arm B to `BAL-50-50 + cosine LR decay to 0.1×` — otherwise keep LR identical so replay is cleanly isolated.)*
- **Steps, Seeds, Checkpoints:**
  - Mandatory **6-step smoke** per arm first (inspect actual output artifacts, not just rc=0).
  - Run to **4,000 steps**, **2 independent seeds** per arm (e.g., seeds 11 & 23, parallelized across `dgx` and `dgx2` under identical SHA-verified immutable staging trees).
  - Save **both `model` (RAW) and `ema`** at steps **`100, 250, 500, 1000, 2000, 4000`**.
- **Evaluation Contract (RAW + EMA):**
  - *French frozen panel (`n=100`, `upb_true_cfg2`):* RAW & EMA at all 6 checkpoints (`100, 250, 500, 1k, 2k, 4k`), reporting paired ΔPER vs `W2` and vs `t=500`, active-duration/speaking-rate ratio vs real speech, edit breakdown (core vs `ctc_tail`), and cap rate.
  - *French calibrated contrast cells (Rule 2 — recall AND twin FA):* At least two speaker-disjoint calibrated cells via `stit.identity.calibrate` (e.g., front-rounded vs unrounded `/y|i/` or `/ø|e/`, and nasal vs oral `/ɑ̃|a/` or `/ɔ̃|o/`), reporting target recall, twin false alarm, alignment coverage, paired common-sample deltas, and missing-sample bounds.
  - *Parent retention panel (7 G1 languages):* EMA at `500, 2k, 4k` and RAW at `500, 4k` (paired against `W2` baseline from Gate-0).
- **Codec-Cell Handling (Binding):**
  - Every language and contrast cell must pass real-speech + codec-round-trip calibration (`stit.identity.calibrate` AUC/threshold and codec PER floor).
  - Any cell failing codec/recognizer validity (e.g., Xhosa clicks where CTC cannot emit clicks) is explicitly classified **`INCONCLUSIVE`**, excluded from pass/fail promotion arithmetic, and routed to acoustic inspection — never silently dropped or treated as model pass/fail.
- **Pre-Registered Acceptance Gates (fail closed):**
  1. *French Acquisition (at best candidate operating point `t*`):* paired ΔPER (`cand − W2`) ≤ `−0.18` (95% CI upper `< −0.15`); active speech duration ratio within `[0.80, 1.25]` of real French reference; calibrated French contrast target recall ≥ `0.70` (or ≥ `+0.40` over `W2`) **AND** twin false alarm ≤ `0.05` (95% CI upper ≤ `0.10`), alignment coverage ≥ `0.95`.
  2. *Parent Retention (per calibrated G1 language — no macro-averaging hideouts):* paired ΔPER (`cand − W2`) 95% CI upper bound ≤ `+0.015` on **every** calibrated parent language, and macro-mean ΔPER ≤ `+0.008`.
  3. *EOS / Tail Stability (French + Parents):* cap rate ≤ `3%` (and paired increase vs `W2` ≤ `+1` item per 100); `SILENT TAIL` / premature-end increase ≤ `+2 pp`; no statistically significant increase in `ctc_tail` post-speech insertions vs `W2` or `t=500`.
  4. *4k Stability Criterion (comparing `4k` vs `500` within arm, and equal-French-exposure pairs):* non-degradation requires paired ΔPER (`4k − 500`) 95% CI upper ≤ `+0.010` on both RAW and EMA without cap/EOS regression.
- **GPU-h Budget for `B1`:**
  - Smoke (2 arms × 6 steps): `~0.2 GPU-h`.
  - Training (2 arms × 2 seeds × 4k steps): `~12–16 GPU-h` (hard cap `20 GPU-h`).
  - Evaluation (French RAW+EMA × 6 ckpts + Parent retention + French contrast probes): `~6–10 GPU-h`.
  - **Hard sub-budget ceiling for `B1`: `30 GPU-h`** (11.4% of remaining `263.1 GPU-h`).

#### One Conditional Branch (`B2` — Hard Ceiling `30 GPU-h`; ONLY ONE sub-branch executes)
- **Trigger A → `B2-A: SEQ-FR-KAB` (Cumulative Sequential Acquisition `W2 → FR(t*) → KAB`):**
  - *Trigger:* `B1` identifies a winning recipe & operating point `(recipe*, t*)` (expected `t* ∈ {250, 500, 1000}`) that passes **French acquisition + Parent retention + EOS gates** cleanly.
  - *Design:* Initialize from the winning `FR(t*)` checkpoint (both seeds). Train on **50% Kabyle / 50% balanced replay (7 G1 languages + French equally weighted)** for `2,000` steps (checkpoints `250, 500, 1000, 2000`, RAW+EMA; extend to `4k` *only* if `2k` is still improving `q` recall with zero French/parent/EOS regression).
  - *Gates:*
    - Kabyle calibrated `q|k`: `q` recall ≥ `0.55` (paired non-inferiority vs `K0L/K0Lb` `0.576`) **AND** `k` twin FA ≤ `0.05` (95% CI upper ≤ `0.10`), alignment coverage ≥ `0.95`. (`zˤ|z` reported *only* if Gate-2 passes; else `INCONCLUSIVE`.)
    - **French retention after Kabyle:** paired ΔPER (`FR→KAB − FR(t*)`) 95% CI upper ≤ `+0.015`; French contrast recall drop ≤ `0.05` with twin FA ≤ `0.05`.
    - **G1 7-language retention:** same per-language 95% CI upper ≤ `+0.015`.
    - **EOS gates:** same as `B1` across Kabyle, French, and G1.
- **Trigger B → `B2-B: SCHEDULE-EOS-FIX` (Only if `B1` fails stability in BOTH arms):**
  - *Trigger:* Even `BAL-50-50` degrades significantly between `500` and `4k` on both RAW and EMA (at equal French exposure) while preserving parent languages — proving replay alone does not fix constant-LR/EOS destabilization.
  - *Design:* Hold `SEQ-FR-KAB`. Test matched `BAL-50-50` with **cosine LR decay (to `0.1×` or `0.05×` over `1k`–`2k` steps) + warmup** (2 seeds, RAW+EMA at `100/250/500/1k/2k`), with identical `B1` gates.

#### Failure Interpretation Matrix
| Observed Outcome | Causal Interpretation | Next Action |
|---|---|---|
| `B1`: `BAL-50-50` passes at `t* ≤ 500` AND stays stable at `4k` (and at equal French exposure); `CTRL` degrades | Replay share was the primary stabilizer | Execute `B2-A (SEQ-FR-KAB)`; adopt 50/50 balanced replay as Track S default |
| `B1`: `BAL-50-50` looks better at `4k` vs `CTRL@4k`, **but degrades identically at equal French exposure** (`BAL@4k ≈ CTRL@2k` or worse) | Replay only dilated the exposure axis; root cause is target overexposure / constant LR | Do NOT claim replay solved 4k; pick optimal short `t*` (if `≤500` passed all gates) or run `B2-B` (LR decay) |
| `B1`: `RAW` degrades early (`500→1k/2k`) while `EMA` degrades later (`2k→4k`) | Optimization already diverges after `~500` steps; EMA only delayed visibility | Shorten continuation horizon (`100–500` steps) + add LR decay (`B2-B`) |
| `B1`: French passes at `250–500` with `PER < 0.178`, **but active duration > 1.25× real or contrast recall < 0.70 / FA > 0.05** | Metric artifact (slowed/hyper-articulated mode or high-frequency phone gain without true contrast acquisition) | Audit speaking-rate/CFG and contrast-targeted data before promoting |
| `B2-A`: Kabyle `q` reaches `≥0.55` (FA `≤0.05`) AND French + G1 stay within `+0.015` | Cumulative multi-hop acquisition is viable on a single shared backbone | Proceed to receipt-clean pools, composition re-test on the cumulative checkpoint, and UPB100 basis planning |
| `B2-A`: Kabyle `q` succeeds **but French forgets** (`ΔPER > +0.015`) while G1 stays intact | Newly acquired capabilities are less consolidated than anchor languages under equal replay weight | Test higher replay weight for recently acquired languages or brief joint multi-donor consolidation (small `G1.x` anchor refresh) |
| `B2-A`: Kabyle `q` stalls `<0.45` (worse than `K0L`) or `zˤ` collapses onto host `z` | Capacity/host-diversity ceiling in W2 backbone | Now (and only now) trigger `T1-BAL` (host/tail-balanced selection) or plan a new English-foundation multi-host anchor |

**Combined envelope for Gate-0 + B1 + B2:** `≤ 65 GPU-h` (preserving `~200 GPU-h` of the `263.1 GPU-h` remaining).

---

## Q3. Original Ideas Toward UPB100 (Without Per-Language Models or Heavy Training)

1. **Zero-Weight "Phonetic Projection Profiles" (Frontend Calibration) vs. Backbone Acquisition Triage:**
   - Separate a language's **articulatory primitives** (owned by the single shared backbone) from its **broad-IPA-to-narrow-phonetics realization rules** (allophony, vowel-space centering, consonant lenition, phonotactic duration scaling).
   - For any candidate language $L$ toward UPB100, run a **0-training diagnostic pass** on 50–100 sentences with the frozen backbone, then partition errors into **In-Hull** (articulatory primitives already spanned by the backbone) vs **Out-of-Hull** (genuinely missing features/combinations like `/q/`, `ˤ`, clicks, ejectives, tones).
   - For **In-Hull** languages (likely a large fraction of the 100-language ambition once a well-chosen ~15–20 language basis exists), build a **Lightweight Language Profile**: a declarative, MIT-licensed, zero-parameter narrow-IPA rewrite + prosodic-timing rule table at the frontend that maps $L$'s broad phonemes onto the exact universal phonetic coordinates the backbone already renders. Reserve backbone training strictly for **Out-of-Hull** capabilities (or tiny 100–250-step pooled multi-language feature-completion updates, never one 4k fine-tune per language).

2. **Minimum Spanning Phonetic Basis + Contrast-Dense Micro-Pools (Selection by Capacity, Not Hours):**
   - Select the next backbone languages via a **greedy covering design over the articulatory feature-pair graph**, with one strict compositionality rule: **every phonetic modifier** (nasalization, rounding, pharyngealization, palatalization, labialization, aspiration, gemination, tone) must appear across **≥3 distinct articulatory hosts** in the basis set. (1 host → atomic memorization; 2 hosts → dual prototypes; ≥3–4 hosts inside a compact backbone creates compression pressure toward a factored, reusable modifier representation.)
   - Within each chosen language, replace raw multi-hour Zipfian dumps (90% common vowels/coronals that drive the 4k overexposure seen in French) with **STIT-QC'd contrast-dense micro-pools** (15–45 min stratified by rare contrast × flanking-vowel host × utterance length × prompt/target tail profile).

3. **Sharper Causal Composition Tests on the 20 Valid Held-Out Vowel Cells (0 Training GPU-h):**
   - **2×2 Minimal-Pair Squares with Joint Host + Modifier Scoring:** For every held-out vowel cell `(X, +m)`, evaluate `{(X, -m), (X, +m), (Y, -m), (Y, +m)}` (where `(X, -m)` and `(Y, +m)` are trained). Require simultaneous (a) `+m` recall on `(X, +m)`, (b) low `+m` twin FA on `(X, -m)`, AND (c) **preserved host identity `X` vs `Y`** (acoustic formant F1–F2–F3 + calibrated STIT identity), directly catching *host collapse* (where the model cheats by outputting the seen neighbor `(Y, +m)`).
   - **Continuous Single-Feature Dose-Response Sweep:** Interpolate the single modifier coordinate in the phonetic encoder (`m ∈ {0.0, 0.25, 0.5, 0.75, 1.0}`) on held-out host `X`. A truly compositional backbone produces a **smooth, monotonic acoustic trajectory** along the modifier's acoustic correlate while keeping primary host formants stationary; a lookup-table model yields either a flat line or a sharp jump onto a memorized neighbor. Run under both donor-language and host-language voice prompts (enforcing Rule 3: report both absolute curves, never gap alone).

4. **Cross-Model Weight-Space & Activation Patching (Zero-Training Causal Localization):**
   - We already have `W2`, `FX3-500`, `FX3-4k`, and `K0L-2k` from one parent — a ready-made causal laboratory:
     - **Layer-wise Task-Vector Audit (0 GPU-h CPU):** Compute `Δ_FR500 = FX3-500 − W2`, `Δ_FR_deg = FX3-4k − FX3-500`, `Δ_KAB = K0L-2k − W2`, and `(EMA − RAW)` per module. Checking *which layers moved* in `0→500` (expected: phonetic encoder / conditioning / early cross-attention) vs `500→4k` (expected: late flow blocks / stop-head) immediately localizes where acquisition happens vs where instability grows.
     - **Zero-Training Task-Vector Merge (~0.5–1.0 GPU-h inference):** Test `W2 + α·Δ_FR500 + β·Δ_KAB` (full-model and layer-selective) on French + Kabyle `q/k` + G1 parent. If `cos(Δ_FR500, Δ_KAB) ≈ 0` and merging retains both capabilities, UPB can periodically consolidate parallel micro-acquisitions into one shared backbone cheaply; if specific layers collide, those layers identify the exact architectural bottleneck.
     - **Activation Patching `FX3-500 ↔ FX3-4k` (~0.5 GPU-h):** On the 10–15 worst-regressing French utterances (including `fr__13634_14327_000098`), patch encoder vs flow-block vs stop-head activations from `FX3-500` into `FX3-4k` to isolate the exact module causing 4k elongation and insertions.

5. **Sequencing Prompt Conditioning / EOS (`CFG-DeltaEOS`, Prompt Factorial) Relative to Training:**
   - **Do NOT serialize `B1` behind the full R49 runner rebuild, and do NOT launch a large G2/UPB100 anchor before closing EOS/prompt mechanics:**
     1. *Immediate (Gate-0):* Run pinned STIT `speech_bounds`/`ctc_tail` on existing `W2`/`FX3`/`FX3b` audio + one `FX3-500` `cfg=1.0` run.
     2. *Parallel with `B1` (CPU):* Repair the R49/E0–E2 preregistration and immutable staging runner (true teacher forcing in E1, seed 47, separated content vs acoustic speech-end in E0, lead+tail trim in E2).
     3. *After `B1`, BEFORE any expensive new anchor training:* Run repaired `CFG-DeltaEOS` and the Prompt Factorial — plus **test decoupled inference CFG (`CFG=2.0` on flow velocity, `CFG=1.0` on the stop/EOS head)**, a zero-training hypothesis that directly tests whether flow-guidance amplification pushes late-utterance states off the stop-head manifold.

---

## Q4. What to STOP Doing & Single Highest-Information Experiment in the Next 48h

### STOP Doing Immediately
1. **STOP running untitrated 4,000-step constant-LR continuations as a default recipe** (`FX3`/`FX3b` degraded significantly in both seeds; do not extrapolate 4k schedules to `K0X` or new languages until `B1` closes exposure/replay dynamics).
2. **STOP treating raw CTC PER — especially `PER < real-speech floor` — as sufficient evidence of acquisition or quality.** Always pair it with speaking-rate/active-duration ratio, codec round-trip floors, and Rule-2 contrast recall + twin false alarm (and mark recognizer-blind cells like Xhosa clicks `INCONCLUSIVE`).
3. **STOP launching new training while parent-language retention and RAW-vs-EMA remain unclosed on existing checkpoints.** Training blind to whether `FX3` forgot G1 wastes GPU-h testing the wrong hypothesis.
4. **STOP training prospective promotion candidates on pools with incomplete upstream dataset receipts.** Close receipts first or explicitly quarantine runs as non-promotable diagnostics.
5. **STOP using mutable staging roots or unverified per-worker scripts** (two operational confounds already occurred: Kabyle probe divergence between workers and `dgx2` EOS runner hash divergence).
6. **STOP writing custom audio/silence/EOS QC scripts** when pinned STIT (`8b9631f`) already implements `scan`, `acoustic`, `speech_bounds`, `eos_margin`, `ctc_tail`, `identity.calibrate`, and `preflight`.

### Single Highest-Information Experiment in the Next 48 Hours
**`R0-CLOSURE + WEIGHT-DELTA` (0 training GPU-h; `~4–5 GPU-h` inference-only on existing checkpoints + CPU forensics):**
- **Hours 0–4 (0 GPU-h CPU via `$STAGE/cpu.sh` + pinned STIT `8b9631f`):**
  1. Run `stit.scan` (`acoustic`, `speech_bounds`, `ctc_tail`, `recognition`), speaking-rate (`phones / active_speech_s`), core-vs-tail edit split, and per-phoneme confusion delta on existing `W2`, `FX3/FX3b` (500/2k/4k), and `Real FR` WAVs.
  2. Run `stit.preflight` for train/eval speaker & text overlap on the French and Kabyle pools, and verify the Kabyle `146 vs 292` item receipt count.
  3. Compute layer-wise weight-delta norms & cosine similarities for `FX3-500 − W2`, `FX3-4k − FX3-500`, `K0L-2k − W2`, and `EMA − RAW`.
- **Hours 4–16 (`~4–5 GPU-h` across `dgx` + `dgx2` in parallel, immutable SHA-verified runner):**
  1. **Parent-language retention** (7 G1 languages) on `W2` EMA, `FX3` EMA (`500, 2k, 4k`), and `K0L` EMA (`2k`).
  2. **Gate-2 codec round-trip calibration** (`stit.identity.calibrate` + codec PER floors) on French, Kabyle, and G1 parent panels.
  3. **`FX3` & `FX3b` RAW** (`500, 2k, 4k`) on the frozen French panel + `FX3-500` at `cfg=1.0` (1 run).
  4. *(Optional `+0.5 GPU-h`)*: 1 zero-training task-vector merge `W2 + (FX3-500 − W2) + (K0L-2k − W2)` on French + Kabyle `q/k` + G1 parent.
- **Hours 16–48:** Immediately commit the locked `B1-REPLAY-TITRATION` preregistration (informed by the Gate-0 parent-retention and RAW-vs-EMA verdict) and launch its 6-step smoke followed by the primary `B1` run on both GPUs.

---

## Scientific Verdict & Concrete Recommendations

**Verdict: `CONDITIONALLY READY FOR GATE-0 → B1` (HOLD new training until the `~4–5 GPU-h` Gate-0 closure completes; NO checkpoint promotion or release authorized from current `PROVISIONAL` readouts).**

1. **Execute `R0-CLOSURE + WEIGHT-DELTA` (`~4–5 GPU-h`) immediately** to close parent retention, Gate-2 codec floors, RAW-vs-EMA on `FX3/FX3b`, speaking-rate/CFG confounds, train/eval overlap, and layer-wise weight deltas.
2. **Pre-register and run `B1-REPLAY-TITRATION` (`≤ 30 GPU-h`)** right after Gate-0, evaluating `100/250/500/1k/2k/4k` (RAW+EMA) at **both equal total steps and equal French-exposure steps**, with Rule-2 French contrast recall + twin FA, per-language G1 retention bounds, and EOS gates; label `NON-PROMOTABLE` unless upstream French/Kabyle receipts are closed first.
3. **Gate `B2` (`≤ 30 GPU-h`) strictly on `B1`:** execute `B2-A (SEQ-FR-KAB)` if a stable non-forgetting French point exists; otherwise pivot to `B2-B (SCHEDULE-EOS-FIX)`.
4. **In parallel on CPU:** repair R49/E0–E2 (`NEON_R49_RECONCILIATION_20261215.md`), close upstream French/Kabyle dataset receipts, and verify the Kabyle `146 vs 292` item-count receipt note.
5. **Preserve `~200 GPU-h` of the remaining `263.1 GPU-h` envelope** for Track C held-out vowel composition, repaired EOS/prompt-factorial tests, and receipt-clean multi-host backbone scaling once continuation stability is causally solved.

END OF INPUT
