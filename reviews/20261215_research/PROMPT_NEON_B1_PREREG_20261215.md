You are Neon High (gemini-4-neon-high, effort high), scientific co-investigator for UPB. Read-only review: do not edit, run, queue or authorise. Begin by confirming the END OF INPUT marker and the inlined file count. Classify facts vs hypotheses; end with PASS / PASS-WITH-FIXES / HOLD for launching B1 Stage-1 training (CTRL seed11 + BAL seed11) after smokes.

CONTEXT: your Gate-0 -> B1 design was adopted (reconciliation inlined). Gate-0 is complete (RAW French arms, parent-panel retention, STIT forensics inlined). Two coordinator adaptations need your validation:
(1) BAL-UNIFORM is defined as identical to CTRL (historical FX3 recipe, trainer donor-share default 0.5 for both arms) except replay pool composition: CTRL --max-replay-rows 3000 natural proportions; BAL --max-replay-rows 2436 --replay-stratified (348/language uniform). Equal total steps therefore also means equal French exposure by construction.
(2) Adaptation rule evaluated on Gate-0: FX3-4k calibrated retention delta +0.0207 (CI upper 0.034) exceeds the +0.015 preservation clause, so the LR-decay swap does NOT trigger; Arm B stays identical-LR.
(3) Adaptive staging: seed-23 pair only if the seed-11 decision point D1 leaves the replay question open; checkpoints 100/250/500/1k evaluated first.

QUESTIONS: Is the BAL definition a clean isolation of replay composition? Are the D1 decision rules and gates decidable with the planned checkpoints/panels (French n=100, panel_test8 seed29 12 units/language, RAW+EMA)? Any blocking flaw in recipe cloning (donor MLS-French R3 manifest 722 rows CC BY recorded; replay manifest G1 pool; parent W2 EMA; save-every list)? Budget realism: train entries carry the historical 1.3 GPU-h estimate per 4000 steps; eval generations 0.3/0.15. What would you change before Stage-1 launch, and what single additional discriminator would you add cheaply?

END OF INPUT follows the inlined files.

===== FILE: SUPERVISED_TRACK_S22_B1_PREREG.md =====

## 22. Block B1-REPLAY-TITRATION: the cheapest acquisition point, and what replay composition does to stability (PRE-REGISTERED 2026-12-15, coordinator takeover; design by Neon High co-investigator, `reviews/20261215_research/NEON_T1_DESIGN_20261215.md` + reconciliation)

**Question.** French acquisition is already complete at 500 steps (PER 0.104 vs parent 0.351, real floor 0.178),
unchanged at 2k, and significantly degraded at 4k in both seeds, in RAW and EMA (Gate-0, §22.1). What is the
minimum-cost acquisition point (100/250/500 steps), and does replay *composition* (not donor share: both arms
run the trainer default `--donor-share 0.5`, so French exposure per step is identical by construction) change
the stability/retention outcome at equal exposure? B1 is a mechanism block, not a search for a per-language
recipe: its checkpoints are the substrate for cumulative acquisition (B2) and for the universal-backbone
programme (language profiles for in-hull capabilities; backbone training only for missing ones).

### 22.1 Gate-0 evidence this block is conditioned on (2026-12-15, exploratory/provisional)

- RAW French: FX3 0.100/0.106/0.188 and FX3b 0.107/0.122/0.162 at 500/2k/4k (caps 0–1); RAW ≈ EMA at 500,
  RAW worse by 4k (FX3 paired Δ +0.039, sign p≈1.7e-5) → overexposure lives in the weights; EMA averaging is
  not the root cause. Receipts: `R0_PARENT_RETENTION_20261215.md` + worker paired files.
- Parent-panel retention (panel_test8, seed 29, 12 units/language): FX3-500 calibrated Δ −0.0094
  CI [−0.0226, +0.0030] (intact); FX3-4k calibrated Δ +0.0207 CI [+0.0066, +0.0340] (outside the +0.015 gate
  bound below). K0L-2k retention PER intact but caps 20 vs parent 10. Small panel: intervals are wide and
  EOS counts noisy; nothing here promotes a checkpoint.
- STIT CPU forensics: generations run *faster* than real speech (10.2–10.9 vs 8.27 phones/active-s), RMS level
  drifts up with exposure (−27.1 → −23.4 dBFS, 500→4k, both seeds), parent trail 1.09 s improves to
  0.58–0.82 s in continuations. Hypothesis only.
- Adaptation rule from the Neon design, evaluated on Gate-0: switch Arm B to a cosine-LR variant **only if**
  FX3-4k preserved all parents within +0.015 AND both RAW+EMA collapsed on French. Gate-0 fails the first
  clause (calibrated Δ +0.0207), so Arm B stays identical-LR replay composition. Recorded; not re-decided later.

### 22.2 Arms (one variable: replay pool composition)

Parent for every arm: W2-HYBRID EMA step 8,000 (`0eedf70c…`), trainer revision 6 via `run.sh train`
(`UPB_GATE_STAGE=R6P`), `--scope joint --twin-weight 0 --parent-weights ema --flow-batch-multiplier 4`.
Donor (both arms, identical): MLS-French manifest `fr_dose/R3.jsonl` (722 rows, SHA-256 `c9a10496…`,
licence CC BY 4.0 recorded in its worker receipt; dev `89beaaf0…`). No new donor data enters B1.

- **CTRL-PLAIN:** exact historical FX3 recipe — `--max-donor-rows 100000 --max-replay-rows 3000`
  (replay subset by filename-hash order, natural language proportions), donor-share default 0.5.
- **BAL-UNIFORM:** identical except `--max-replay-rows 2436 --replay-stratified` (quota 348/language:
  uniform 1/7 replay pool over cs/en/hi/it/sw/xh/yo from the same replay manifest), donor-share default 0.5.

Seeds 11 and 23 (stage-gated, §22.3). Runs to 4,000 steps with `--save-every 100,250,500,1000,2000,4000
--no-initial-save`. A 6-step `run.sh smoke` per arm (seed 11) precedes any training entry; smoke output files
are read before launch (exit 0 is not a pass).

### 22.3 Adaptive stages and decision points (budget discipline)

Charged estimates use entry `UPB_STAGE_ESTIMATE_H` (train 1.3 h per 4k run at the historical rate; generation
0.3 h FR panel, 0.15 h parent panel). The block stops spending as soon as its hypothesis is decided; unused
budget is not carried into bigger runs.

- **Stage 1 (seed 11 pair):** train CTRL-11 (dgx) and BAL-11 (dgx2) to 4k in parallel. While training, no
  further training is queued. After each run completes, evaluate in this order: FR EMA at 100/250/500/1k,
  FR RAW at 500/4k, parent-panel EMA at 500/4k. **Decision D1** (both arms' Stage-1 readouts + Gate-0):
  - Acquisition-cost finding stands if 100 or 250 steps already reach the §22.4 acquisition gate zone
    (paired Δ vs W2 ≤ −0.18 with CI excluding −0.15, duration ratio in [0.80, 1.25]) — then the *minimum-cost*
    question is answered at that step and Stage 2 trains only to confirm stability/retention at that point,
    not to chase 4k.
  - Replay effect exists if BAL and CTRL separate at equal steps (= equal French exposure, donor-share 0.5):
    BAL non-degrading 500→4k (CI upper Δ ≤ +0.010, EOS within gates) while CTRL degrades → Stage 2 proceeds
    with BAL as the recipe carried into B2; CTRL seed 23 is **skipped** (hypothesis decided, budget saved).
  - If both arms degrade identically by 1k–2k, replay composition is falsified as the stabiliser: skip seed 23,
    go to B2-B (schedule/EOS) design instead of spending Stage 2.
- **Stage 2 (conditional):** seed 23 pair, launched only if D1 leaves the replay question open (arms not
  separated and not both collapsed). Hard sub-ceiling for B1: 30 GPU-h charged; expected spend if D1 decides
  early: ~2 trains (2.6) + Stage-1 eval (~12 gens ≈ 3.0) ≈ ≤6 GPU-h.

### 22.4 Evaluation contract and gates (fail closed; every contrast recall + twin false alarm)

Panels: frozen French n=100 (seed 11, cfg 2) for the titration curve; panel_test8 parent panel (seed 29) for
retention; codec round-trip + `stit.identity.calibrate` cells required per language/contrast — a cell that
fails calibration is INCONCLUSIVE and excluded from pass arithmetic (never a model pass/fail). French Rule-2
cells: at least two speaker-disjoint calibrated contrasts (front-rounded/unrounded and nasal/oral), target
recall and twin FA with coverage and missing=attempted bounds.

- **Acquisition at operating point t\*:** paired ΔPER (candidate − W2) point ≤ −0.18 and CI upper < −0.15;
  effective-speech duration ratio vs real in [0.80, 1.25]; French contrast recall ≥ 0.70 (or ≥ +0.40 over W2)
  AND twin FA ≤ 0.05 (CI upper ≤ 0.10); alignment coverage ≥ 0.95.
- **Retention:** per calibrated parent language paired ΔPER CI upper ≤ +0.015 vs W2; macro mean ≤ +0.008.
- **EOS/tail:** cap rate ≤ 3% per panel and paired increase vs W2 ≤ +1 item/100; SILENT TAIL / premature-end
  increase ≤ +2 pp; no significant `ctc_tail` insertion increase vs W2 or vs t=500.
- **Stability:** ΔPER(4k − 500) CI upper ≤ +0.010 on RAW and EMA without EOS regression, at equal steps
  (equal exposure by construction, donor-share 0.5 in both arms — logged from the arm configs).

### 22.5 Status and prohibitions

B1 checkpoints are **NON-PROMOTABLE** diagnostics until the French/Kabyle upstream dataset receipts are closed
to the `AGENTS.md` dataset contract (worker receipts exist for the FR donor; repo-level receipt + KB donor
receipt are pending CPU closure tasks). No checkpoint from B1 becomes a release or a B2 parent by virtue of
passing a gate alone: B2 (SEQ-FR-KAB or SCHEDULE-EOS-FIX, ≤30 GPU-h) triggers only on the §22.3/D1 reading,
was designed by Neon High, and needs its own gate check at that point. Replay-by-contrast/trait/context
variants are *successors* to B1's composition control, not B1 arms. Nothing of this section authorises
publication; HF releases remain owner-GO.

===== FILE: R0_PARENT_RETENTION_20261215.md =====
# R0 parent baseline + retention closure — 2026-12-15

Status: `PROVISIONAL` (operational PASS; scientific promotion still requires
the codec/Gate-2 closure and Neon interpretation). Zero training. Parent
generations are inference-only on checkpoints already pinned in
`R0_PRELOCK_RECEIPT_20261215.md`; panels are the frozen R0 French (n=100)
and Kabyle (146 items / 33 q / 41 k tokens) panels.

## Encoder pin resolution (per checkpoint)

| checkpoint family | training-time encoder source | generation pin used |
|---|---|---|
| FX3/FX3b, K0L/K0Lb continuations | `e01aa348…` | `e58f996` (R0R5, PASS) |
| W2-HYBRID parent | `6e078808…` | `16ceef2` (R0P7) |

R0P6 (parent at `e58f996`) failed closed with CONTRACT_VIOLATION and is
preserved as a technical failure; R0P7 at `16ceef2` passed generation on
dgx (FR) and dgx2 (FR RAW, peer checkpoint file, SHA-256 prefix
`0eedf70c…` = W2 index). Queue SCORE entries for R0P7 did not execute
(dependency BLOCKED / worker exception); scoring was completed manually
with the same validated wrappers (`preserve_score.sh` SHA `d23ad76b…`,
Kabyle `run.sh score`), so no generation was repeated.

## French: parent vs continuations (EMA, matched panel, seed 11)

Corpus PER (real-speech floor 0.178, cap rows in parens): parent W2
0.351 (2/100); FX3 500/2k/4k = 0.104/0.109/0.144 (1/1/1);
FX3b 500/2k/4k = 0.105/0.109/0.143 (1/2/4).

Paired per-sentence change (STIT paired v3, candidate − parent, 100 units):

| comparison | mean ΔPER | 95% CI |
|---|---:|---|
| FX3-500 − W2 | −0.2472 | [−0.2623, −0.2319] |
| FX3-2k − W2 | −0.2397 | [−0.2553, −0.2235] |
| FX3-4k − W2 | −0.1911 | [−0.2207, −0.1492] |
| FX3-2k − FX3-500 | +0.0075 | [−0.0013, +0.0168] |
| FX3-4k − FX3-500 | +0.0561 | [+0.0272, +0.1015] |
| FX3b-2k − FX3b-500 | +0.0073 | [−0.0028, +0.0184] |
| FX3b-4k − FX3b-500 | +0.0717 | [+0.0223, +0.1433] |

Paired files (worker-local): dgx `paired_parent_fr_dgx.json`
SHA-256 `8a2ddce6…`, `paired_fr500_dgx.json` `2249cd0b…`; dgx2
`paired_fr500_dgx2.json` `d719ba10…`.

Reading: the parent cannot realise the French panel (0.35 vs floor 0.178);
500 steps of continuation already reach 0.104–0.105 — below the
real-speech floor, which forbids a naive "acquisition complete" claim
(speaking-rate/active-duration covariate required, see R0R5 readout).
2k adds nothing detectable over 500; 4k degrades significantly in both
seeds. Retention on parent languages is **not** measured by this panel
(it is the French target panel); historical continuation readouts reported
parent PER preserved on calibrated languages, still to be re-closed under
the current contract before any promotion.

## RAW vs EMA (parent, French)

Parent RAW (dgx2, peer checkpoint): corpus PER 0.368, cap 6/100;
per-sentence mean 0.3738 vs FX3b-2k EMA 0.1127 (Δ +0.2611). Parent EMA
per-sentence 0.3527. RAW continuations were not generated in this closure;
RAW checkpoint state exists (`model` + `ema` keys verified by mmap key
listing on FX3-500), so a RAW/EMA discriminator cell is feasible when the
next training block is designed. This readout does not separate RAW/EMA
for the continuation arms themselves.

## Kabyle: parent vs continuations (calibrated q|k cells, validated, AUC 1.0)

| arm | q judged marked (33 tok) | k judged marked — false alarm (41 tok) |
|---|---:|---:|
| W2 parent EMA 8k | 0.121 [0.029, 0.242] | 0.024 [0.000, 0.081] |
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 | 0.000 |

Acquisition over parent ≈ +0.455 q-recall at unchanged false alarm.
Parent probe rescored artifacts: dgx `R0P7-W2-KAB-EMA` probe/tokens
(2026-12-15, manual `run.sh score`, rc=0).

## Gate-0 CPU forensics (STIT pinned `8b9631f`, existing WAVs, 0 GPU-h)

Energy-estimate instruments (`stit.speech_bounds` + `stit.acoustic`, not
calibrated VAD), same 100-item French panel and references:

| arm | effective speech mean (s) | trail mean (s) | phones/active s⁻¹ | RMS dBFS mean |
|---|---:|---:|---:|---:|
| Real FR | 11.43 | 0.42 | 8.27 | −26.18 |
| W2 EMA parent | 8.77 | 1.09 | 10.85 | −27.58 |
| FX3 500 / 2k / 4k | 8.67 / 9.06 / 9.24 | 0.58 / 0.68 / 0.68 | 10.92 / 10.49 / 10.34 | −27.13 / −25.79 / −23.45 |
| FX3b 500 / 2k / 4k | 8.78 / 9.01 / 9.41 | 0.70 / 0.82 / 0.69 | 10.78 / 10.51 / 10.23 | −27.25 / −26.08 / −23.40 |

Readings (hypotheses, pending core-vs-tail edit split): generated speech
is *faster* than real (phones/active ≈10.2–10.9 vs 8.27), so the
sub-floor PER is not slow hyper-articulation; effective-speech ratio
gen/real is 0.76–0.82. Trail improves from parent (1.09 s) to continuations
(0.58–0.82 s) but stays above real (0.42 s). RMS level drifts upward with
exposure (−27.1 dBFS at 500 → −23.4 at 4k, both seeds), a concrete
overexposure correlate. Clip fraction is 0 everywhere. Worker receipts:
`fr_forensics_dgx.json` / `fr_forensics_dgx2.json` under
`readout-input-r0r5/` on each worker.

## Not verified here

Parent-language retention under the current contract, codec round-trip
closure per cell, RAW continuations, K0X/K0Xb@4000 (manifest solution:
frozen Kabyle panel SHA `2b27382d…`, queued only after budget/design
decision), and any causal mechanism for the 4k degradation. No checkpoint
is promoted by this receipt.

===== FILE: R0_R5_READOUT_20261215.md =====
# R0R5 continuity readout — 2026-12-15

Status: `PROVISIONAL`; operational chain complete, scientific promotion deferred pending independent interpretation and the missing retention/codec closure. Neon specifically recommends reserving `REQUIRES RE-EVALUATION` for a discovered defect, not for a readout that is simply incomplete.

## Scope and integrity

This is the lean, generation-only R0 continuation block. It reused the frozen French and Kabyle panels and existing checkpoints; it did not train or regenerate the already valid smoke panels.

- dgx: `FX3` EMA at 2,000 and 4,000 steps; `K0Lb` EMA at 2,000 steps.
- dgx2: `FX3b` EMA at 2,000 and 4,000 steps; `K0L` EMA at 2,000 steps.
- Generation, scoring, provenance and expected record/audio counts passed for every live R0R5 entry.
- Generator SHA-256: `b3ecc70371bb8021241d1fde790eba76aca5d423866625d4c68ac9d607c6b58c`.
- Scoring wrapper SHA-256: `d23ad76b42d34103a0726f25768272e6e76aca769c6816283f253ef243bc7606`.
- Pairing source used for this readout: `experiments/nc1/paired_recognition.py`, SHA-256 `d34bebee55182c0fe5f0f30e5be98efc76485fed3269f71e1d921baeadc44b40`.
- Remote pairing output: `~/upb-runtime/readout-input-r0r5/paired_r0r5.json` on dgx, SHA-256 `6f548eed802e839f9c1ba9a7542285e9d8f2f5cb34ed508e8fcb6fa434e9ff0e`.

The first failed R0 chains and their recovery remain preserved in `R0_RECOVERY_20261215.md`; they are not scientific evidence.

## French: matched dose result

All four recognition readouts contain 100/100 items, use the same `fr` panel and `upb_true_cfg2`, and pass the scorer contract. The real-speech diagnostic floor is PER `0.177792` (recognizer/instrument reference, not a model target).

| comparison | paired mean PER change (candidate − baseline) | 95% paired interval | cap count | interpretation |
|---|---:|---:|---:|---|
| FX3 4k − FX3 2k | +0.048553 | [0.019479, 0.093373] | 1 vs 1 | worse at 4k on this matched panel |
| FX3b 4k − FX3b 2k | +0.064422 | [0.018841, 0.129200] | 4 vs 2 | worse at 4k on this matched panel |
| FX3b 2k − FX3 2k | −0.000375 | [−0.011409, 0.011126] | 2 vs 1 | no detectable seed/worker difference at 2k |
| FX3b 4k − FX3 4k | +0.015494 | [−0.013118, 0.057066] | 4 vs 1 | no decisive cross-seed difference at 4k |

Corpus PERs were:

- FX3: `0.108921` at 2k and `0.144416` at 4k;
- FX3b: `0.108709` at 2k and `0.143145` at 4k.

The lean matched result strengthens the already registered hypothesis that prolonged constant-rate exposure can degrade French rather than improve it. It does **not** identify whether the mechanism is forgetting, learning-rate exposure, EMA/stopping, or another cause. It also does not close parent-language retention because no new parent panel was generated in this lean block.

## Kabyle: calibrated q/k probe

Both 2k panels contain 292 items and 1,464 tokens; 12 items were flagged and 2 tokens abstained as specified by the probe. The calibrated `q|k` cells are usable for the all-position aggregate.

| arm | q judged marked | k judged marked (false alarm) |
|---|---:|---:|
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 [0.000, 0.000] |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |

This is compatible with acquisition of a partially expressed `q` contrast at 2k, but it is not a promoted finding: the observed q recall is below the real reference, the K0L/K0Lb difference is small and not independently adjudicated here, and existing R0 rules still require the full retention and codec closure. No claim is made for other Kabyle contrasts from this block.

### Rule-2 denominator and worker-probe correction

The q/k cells above were checked against the scored-token denominators rather than inferred from the aggregate token count. Each model and the real reference has exactly 33 scored `q` tokens and 41 scored `k` tokens in the 2k panel on both worker outputs. The 12 flagged items and 2 unmapped tokens belong to other contrasts and are not silently included in either q or k cell.

The original K0L worker probe used a different local probe implementation from the dgx K0Lb probe. To remove that operational confound, K0L was rescored on dgx2 with the exact dgx probe source, SHA-256 `c9eca6c9de04938e2b7b9fed3e968068150bf3de33eaa3d6a08759e495e0b8d9`, into separate `.unified.json` and `_unified.jsonl` artifacts. The unified K0L output is `~/upb-runtime/exp/nc1/R0R5-K0L-2000-EMA/gen_kab_zx_k0l/R0R5-K0L-2000-EMA_probe.unified.json`, SHA-256 `7b24868d97638105ecbd47f57030306ff79ab4ef26e1c71287e1949dd8092fbf`; its q/k cells and aggregate statistics are identical to the original K0L result. This closes the q/k cell comparison, but not broader probe-output parity or the remaining non-q/k contrasts.

## Zero-GPU French tail diagnostic

The worker CPU wrapper was used to compute edit-operation counts, paired item deltas and generated WAV durations from the same four recognition outputs. This is diagnostic, not a new evaluator contract.

- `FX3` 4k−2k: mean item delta `+0.048553`, median `+0.024490`, 10% trimmed mean `+0.028572`; 60/100 items worsened, 34 improved, 6 tied. Removing the one capped item from each arm leaves mean delta `+0.048727`, so the degradation is not explained by cap rows alone. Aggregate edit counts (insertions, deletions, substitutions) changed `262/176/590` → `386/234/743`.
- `FX3b` 4k−2k: mean `+0.064422`, median `+0.020105`, 10% trimmed mean `+0.026707`; 67/100 worsened, 22 improved, 11 tied. Removing both capped rows leaves mean delta `+0.025299`; aggregate counts changed `260/162/604` → `422/225/704`.
- The worst regression is the same text, `fr__13634_14327_000098`, in both seeds, but with different failure modes: FX3 grows from 2.32 s / 29 frames to 8.56 s / 107 frames, while FX3b changes from a 19.2 s cap / 240 frames to 6.88 s / 86 frames. This supports a text-triggered instability with stochastic EOS/flow outcomes, not a uniform phoneme shift.
- FX3b also has two cap rows at 2k and four at 4k; the cap-excluded degradation remains positive. The diagnostic therefore supports investigating EOS/tail dynamics first, while it cannot distinguish them from target overexposure or recognizer sensitivity.

## Decision

1. Keep French 2k as the economical continuation operating point for the next preregistered comparison; do not extend plain exposure to 4k as an automatic default.
2. Do not start a new training from this readout alone. The registered R0 budget was respected, and the next training decision still needs parent-retention evidence and Neon reconciliation.
3. Preserve the continuation-vs-balanced-replay and new-anchor alternatives. The data support investigating exposure/retention controls, not choosing continuation as the universal solution.
4. R49/E0–E2/M/U remains held independently by the preregistration defects recorded in `NEON_R49_REVIEW_20261215.md`; this R0 result does not repair those gates.

## Not verified here

Parent-language retention, RAW-vs-EMA separation, codec/recognizer closure for every planned contrast, a causal mechanism for the French 4k degradation, and any universal-language or zero-shot conclusion were not verified by this lean block.

===== FILE: NEON_T1_RECONCILIATION_20261215.md =====
# Neon T1-design reconciliation — 2026-12-15

Reviewer: Neon High (`gemini-4-neon-high`, effort high, read-only plan mode).
Prompt+bundle (6 files, 31,988 bytes): `PROMPT_NEON_T1_DESIGN_20261215.md`.
Answer: `NEON_T1_DESIGN_20261215.md`. Marker + file count confirmed; rc=0.

## Classification of findings

| finding | class | action |
|---|---|---|
| Gate-0 before any training (~4–5 GPU-h inference-only: RAW French arms, parent retention panel, STIT CPU forensics, train/eval overlap preflight, cfg=1 probe) | CONFIRMED / ADOPTED | Gate-0 queued at takeover: FX3/FX3b RAW 500/2k/4k FR gen+score and parent-panel (panel_test8) W2/FX3-500/2k/4k/K0L/FX3b-500 EMA gen+score on both workers (2.7 GPU-h by entry estimates). cfg=1 and task-vector merge deferred as optional Gate-0b, not silently dropped. |
| B1-REPLAY-TITRATION as the single primary training block (CTRL historical recipe vs BAL 50/50, 2 seeds, to 4k, checkpoints 100/250/500/1k/2k/4k RAW+EMA, comparisons at equal total steps AND equal French-exposure steps, Rule-2 French contrasts, per-language retention bounds, EOS gates; adaptation rule to cosine-LR variant only if Gate-0 triggers it) | CONFIRMED / ADOPTED as the design basis | Preregister B1 after Gate-0 readout, inside the ≤30 GPU-h sub-ceiling; label NON-PROMOTABLE until FR/KAB upstream dataset receipts close (see below). |
| B2 conditional (SEQ-FR-KAB if B1 finds a stable non-forgetting point; else SCHEDULE-EOS-FIX), ≤30 GPU-h, jointly ≤65 with Gate-0 | CONFIRMED / ADOPTED | Recorded as the only conditional branch; trigger evaluated on B1 gates exactly as written. |
| Mechanism ranking: 4k degradation = bulk overexposure drift + EOS/tail insertion spike; PER<floor = hyper-canonical/CFG sharpening + in-hull phonetic overlap; both hypotheses | ADOPTED as hypotheses (not conclusions) | Gate-0 CPU forensics (core-vs-tail edits, speaking rate, per-phoneme confusion, overlap preflight) discriminates before training. |
| Original ideas: zero-weight language profiles for in-hull languages, ≥3-host modifier coverage rule, contrast-dense micro-pools, 2×2 vowel-cell squares + dose sweeps, task-vector merge/patching, decoupled CFG for EOS head | ADOPTED as research programme (each needs its own gate/measurement) | Sequenced after Gate-0/B1 per Neon Q3; vowel-cell and weight-delta analyses are CPU/zero-training and can run in parallel. |
| Kabyle count note (292 vs 146) | RESOLVED (receipt wording) | 146 utterances per arm; 292 = both 2k arms combined in the R0R5 readout phrasing; scored q/k denominators are 33/41 **per arm** in parent and continuations (verified in probe cells). No paired-CI impact. |
| Stop list (no untitrated 4k defaults, no raw-PER-only claims, no training before retention/RAW closure, no promotion on receipt-incomplete pools, no mutable staging, no new QC scripts where STIT exists) | CONFIRMED / ADOPTED | Reflected in `AGENTS.md` dataset/audio rules and in the queue/evidence practice from takeover onward. |

## What remains unverified after this review

Neon read reports and receipts, not the underlying pairing/scoring/probe
implementations or raw binaries. Gate-0 must still close: parent-language
retention under the current contract, codec round-trip cells, RAW
continuations, French contrast cells (y|i, nasal|oral), speaking-rate
confound, and train/eval overlap. Upstream FR/KAB dataset receipts remain
incomplete (documented gaps: no upstream corpus name/revision/licence in
scoped receipts) — B1 checkpoints from those pools are mechanism-only
until receipts close on CPU.

## Decision recorded

Verdict to implement: **Gate-0 now → B1-REPLAY-TITRATION preregistration →
B2 only on trigger**, all inside the 380 GPU-h envelope (Gate-0+B1+B2 ≤65
GPU-h by Neon estimates; entry-estimate accounting prevails in the guard).
No checkpoint promotion from PROVISIONAL readouts. Next Neon consultation:
Gate-0 readout interpretation + B1 preregistration review (one bundle).

END OF INPUT
