Confirmed: I can see the `END OF INPUT` marker (`===== END OF INPUT. Files inlined above, in order: R0_R5_READOUT_20261215.md =====`) and the inlined file count is **1** (`R0_R5_READOUT_20261215.md`).

> **Scope note (read-only review):** Only `R0_R5_READOUT_20261215.md` was inlined. The pairing script (`experiments/nc1/paired_recognition.py`), pairing output (`paired_r0r5.json`), generator/scorer wrappers, Kabyle probe implementation, training configs/logs, `R0_RECOVERY_20261215.md`, and `NEON_R49_REVIEW_20261215.md` were **not** inlined and cannot be verified here.

## 1. Measured Facts (from `R0_R5_READOUT_20261215.md` only)

- **Operational scope & pinning:** Generation-only lean R0 block on existing checkpoints (`FX3` EMA 2k/4k and `K0Lb` EMA 2k on `dgx`; `FX3b` EMA 2k/4k and `K0L` EMA 2k on `dgx2`). All six live R0R5 entries passed generation, scoring, provenance, and record/audio count checks with pinned SHA-256 hashes for generator (`b3ecc703...`), scoring wrapper (`d23ad76b...`), pairing script (`d34bebee...`), and remote pairing output (`6f548eed...`). Earlier failed chains are reported as excluded and preserved in `R0_RECOVERY_20261215.md`.
- **French recognition (100/100 matched items per arm, same `fr` panel, `upb_true_cfg2`):**
  - Corpus PERs: `FX3` `0.108921` (2k) → `0.144416` (4k), arithmetic corpus delta `+0.035495`; `FX3b` `0.108709` (2k) → `0.143145` (4k), arithmetic corpus delta `+0.034436`.
  - Real-speech diagnostic floor: PER `0.177792` (higher than all four synthetic arms).
  - Paired mean PER changes (95% paired bootstrap intervals):
    - `FX3 4k − FX3 2k`: `+0.048553` `[0.019479, 0.093373]`, cap count `1 vs 1`.
    - `FX3b 4k − FX3b 2k`: `+0.064422` `[0.018841, 0.129200]`, cap count `4 vs 2`.
    - `FX3b 2k − FX3 2k`: `−0.000375` `[−0.011409, 0.011126]`, cap count `2 vs 1`.
    - `FX3b 4k − FX3 4k`: `+0.015494` `[−0.013118, 0.057066]`, cap count `4 vs 1`.
  - Arithmetic consistency check: `(FX3b 4k − FX3b 2k) − (FX3 4k − FX3 2k) = +0.015869`, matching `(FX3b 4k − FX3 4k) − (FX3b 2k − FX3 2k) = +0.015869` exactly, confirming an additive paired per-item mean estimator.
  - Observed structural discrepancy: for both seeds, the paired item-mean degradation (`+0.0486`, `+0.0644`) is notably larger than the corpus PER degradation (`+0.0355`, `+0.0344`, ratios `1.37×` and `1.87×`), and both 4k−2k bootstrap CIs are right-skewed (`FX3` lower/upper half-widths `0.029 / 0.045`; `FX3b` `0.046 / 0.065`) alongside a doubled cap count in `FX3b` (`2 → 4`).
- **Kabyle calibrated `q|k` probe (all-position aggregate, 2k EMA):**
  - `K0L` and `K0Lb`: each `292` items / `1,464` tokens, with `12` items not scored (flagged) and `2` tokens abstained unmapped.
  - `q` judged marked: `0.576 [0.419, 0.742]` (`K0L`), `0.576 [0.429, 0.742]` (`K0Lb`), `1.000 [1.000, 1.000]` (real reference).
  - `k` judged marked (false alarm): `0.000 [0.000, 0.000]` (`K0L`), `0.024 [0.000, 0.081]` (`K0Lb`), `0.000 [0.000, 0.000]` (real reference).
- **Absent from the report:** parent (0-step) baseline on both panels, parent-language retention readouts, RAW-vs-EMA readouts, error-type decompositions, exact `n_q`/`n_k` denominators, stratum alignment coverage, paired common-sample Kabyle comparisons, and missing-sample bounds.

## 2. Direct Answers to the Review Questions

### Q1. Are the French exposure and Kabyle `q` results correctly classified as provisional rather than promoted evidence under UPB rules?

**Yes.** Promoting either result would violate multiple binding UPB rules (`AGENTS.md`):

1. **Rule 2 (incomplete contrast/readout reporting):**
   - *Kabyle `q|k`*: reports target recall (`0.576`) and twin false alarm (`0.000` / `0.024`), but **omits** exact `n_q` and `n_k` denominators, alignment coverage by target stratum, paired common-sample contrasts (`K0L` vs `K0Lb`, and critically both vs **parent 0-step**), and **missing-sample bounds** for the `12` unscored items and `2` abstained tokens. The wide 95% CIs (`±0.16` around `0.576`) indicate a modest effective `q` cluster/item count (on the order of ~30–45 items/tokens), meaning `12` unscored items could shift worst-case recall or false-alarm bounds substantially. Without a parent 0-step readout on the same panel, `0.576` is an unanchored level, not a measured acquisition gain.
   - *French*: omits parent 0-step anchor, cap definition/sensitivity, and error-type decomposition.
2. **Rule 4 (matched controls & pre-registered criteria):** Neither French nor Kabyle includes a matched control arm (e.g., replay, LR decay, or RAW vs EMA) or parent-language retention. French `4k vs 2k` shows degradation within a single recipe, not its cause.
3. **Rule 5 (fail-closed gates):** Parent retention and codec/recognizer closure are explicitly missing, so those dimensions are `INCONCLUSIVE` and block promotion. Additionally, the French real-speech floor (`0.177792`) sits well above the synthetic PERs (`0.109–0.144`), leaving recognizer calibration in this regime unclosed without error/acoustic checks.
4. **Rule 1 (non-equivalence of zero-spanning CIs) & worker confounding:** At 4k, `FX3b − FX3` is `+0.015494 [−0.013118, 0.057066]` (cap count `4 vs 1`)—too wide to claim cross-seed equivalence. Also, `FX3`/`K0Lb` ran on `dgx` while `FX3b`/`K0L` ran on `dgx2`, confounding seed with worker.
5. **Rule 7 (`REVIEW_POLICY.md`):** Because the pairing script, scorer, and probe code were not inlined for independent source review, the results cannot be promoted on the basis of this summary alone.

*Minor status-label refinement:* `PROVISIONAL` is strictly correct. `REQUIRES RE-EVALUATION` under UPB conventions usually denotes results tainted by a discovered defect; if no defect is suspected in the six live R0R5 runs themselves, `PROVISIONAL (blocked on missing baseline, retention, Rule 2 bounds, and source/codec closure)` is clearer than `REQUIRES RE-EVALUATION`.

### Q2. What alternative mechanisms best distinguish forgetting, overexposure/LR effects, EMA/stopping, and data/panel artifacts for the French 4k degradation, using existing artifacts before new training?

**Competing hypotheses (all currently unverified):**

- **H1 — Tail decoding / EOS / duration instability (amplified by `cfg=2`):** The large gap between paired item-mean delta (`+0.0486` / `+0.0644`) and corpus delta (`+0.0355` / `+0.0344`), right-skewed CIs, and rising cap count (`2 → 4` in `FX3b`) suggest that a subset of short or unstable items may be suffering severe insertions/deletions/truncation/babbling rather than uniform phonetic drift.
- **H2 — Constant-LR overexposure / French overfitting:** Continuing at constant LR past 2k may over-sharpen the flow field or memorize French training idiosyncrasies, hurting held-out panel generalization (especially under `upb_true_cfg2`).
- **H3 — EMA lag masking an already-degrading RAW trajectory:** At 2k, EMA weights remain pulled toward the parent/early checkpoints; by 4k, EMA catches up to a RAW trajectory that was already unstable or degraded by 2k. Under H3, “2k is better” is actually an implicit interpolation/early-stopping effect, not a true raw optimum at 2k.
- **H4 — Catastrophic forgetting of shared backbone priors:** Extended single-language updates erode shared alignment, duration, codec, or speaker-conditioning priors learned in the parent, degrading both parent languages and eventually French itself.
- **H5 — Recognizer / G2P / panel artifact:** Because the real-speech floor (`0.1778`) is *worse* than synthetic 2k (`0.109`) and 4k (`0.144`), the recognizer clearly favors canonical TTS acoustics over real French variability; part of the 2k→4k PER rise could reflect a shift in speaking rate, schwa/liaison realization, or prosody that moves toward natural variability (or toward recognizer blind spots) rather than pure phonetic collapse.

**Zero-training discriminator plan (ordered by cost):**

1. **Zero-GPU analysis of existing `paired_r0r5.json`, transcripts, audio, and training logs:**
   - *Distinguish H1 (tail collapse) vs uniform degradation:* Compute median paired `ΔPER`, 5%/10% trimmed mean, sign-test/Wilcoxon fraction of items worse at 4k, and **cap-excluded** paired `ΔPER`. Decompose PER into **substitutions vs. deletions vs. insertions**, correlate `ΔPER` with utterance length and generated-to-reference **audio duration ratio**, and check whether the worst 10 regressing/capped items are the *same* items across `FX3` and `FX3b` (panel/text trigger) or *different* items (stochastic EOS/flow instability).
   - *Distinguish H5 (recognizer/panel artifact):* Build the 2k vs 4k vs real-speech phoneme confusion matrix (checking whether errors concentrate on legitimate French variation like schwa/liaison vs real intelligibility failures) and perform a small blinded listening spot check on ~10 stratified pairs (5 worst regressions, 3 median, 2 improvements).
   - *Check H2/H3 in logs & checkpoints:* Inspect training/validation loss curves, gradient norms, parameter drift `||θ_t − θ_0||`, and RAW–EMA divergence `||θ_raw(t) − θ_ema(t)||` at 2k and 4k.
2. **Inference-only readouts on existing checkpoints (zero training):**
   - *Test H3 (EMA lag):* Score existing **RAW** checkpoints at 2k and 4k (and any already-saved intermediate checkpoints, e.g., 1k/3k) plus **parent 0-step** on the same 100-item French panel. If RAW 2k is already bad while EMA 2k is good, H3 is confirmed.
   - *Test H4 (shared forgetting):* Score existing `parent (0)`, `FX3/FX3b 2k`, and `FX3/FX3b 4k` on the **parent-language retention panel**. If parent PER/alignment degrades sharply from `0 → 2k → 4k` with matching failure modes (e.g., duration/EOS collapse), H4 is supported; if parent retention stays flat from `2k → 4k` while French drops, H4 is **not** the primary cause of the 2k→4k French regression.
   - *Optional cheap probe for H1/H2:* Re-decode `FX3 2k` and `4k` at `cfg=1` (or lower CFG) on the same 100 items if H1/H2 points to over-sharpening/babbling.

### Q3. Is the Kabyle `q` result sufficient to justify a small matched retention readout, and what is the cheapest discriminating next experiment between plain continuation and balanced replay?

**Part A — Matched retention readout on Kabyle:** **Yes, conditional on a quick zero-GPU Rule 2 audit first.** Two independent 2k runs (`K0L`, `K0Lb`) achieving `0.576` `q`-marked rate with `0.000` / `0.024` `k` false alarm is a genuine, non-trivial signal worth evaluating further—*provided* two checks pass:

1. *(Zero GPU)* Inspect existing Kabyle probe outputs to report exact `n_q`, `n_k`, alignment coverage, and worst-case missing-sample bounds for the 12 unscored items and 2 unmapped tokens.
2. *(Included in the same small inference readout)* Score **parent (0-step)** on the exact same 292-item Kabyle `q|k` panel alongside **parent-language retention** on `parent (0)`, `K0L 2k`, and `K0Lb 2k` (and `FX3/FX3b 2k & 4k`). Evaluating retention on existing checkpoints costs no training GPU-hours and immediately measures whether plain 2k continuation forgets parent languages.

**Part B — Cheapest discriminating next experiment (plain continuation vs. balanced replay):** Do **not** launch until the zero-training diagnostics (Q2) and retention readout above complete. Once complete, the cheapest clean discriminator is a **single matched 50/50 balanced-replay training run to 4,000 total steps (checkpoints saved/evaluated at 2k and 4k, RAW + EMA), matched to the exact parent, recipe, optimizer/LR, and seed of an existing plain baseline (`FX3` for French):**

- At **2k total steps** (`1k` target + `1k` parent): matches total steps against `FX3 2k` and tests whether replay slows target acquisition while protecting parent retention.
- At **4k total steps** (`2k` target + `2k` parent): simultaneously gives a matched **target-exposure control** against `FX3 2k` and a matched **total-optimizer-step control** against `FX3 4k`.

**Decision matrix (pre-register exact thresholds before running):**

- If 50/50 replay at 4k preserves parent retention and matches/beats `FX3 2k` on French, balanced replay is favored.
- If replay preserves parent retention but still degrades French relative to `FX3 2k`, total-step constant-LR / EMA dynamics drive the drop; test LR decay/stopping next.
- If plain `FX3 2k` already retains parent languages well and replay only slows acquisition, early-stopped plain continuation (or light replay) remains viable, and a 2k-vs-4k LR-decay control is cheaper than heavy replay.

A one-seed matched replay run is a discriminating screen; any winning recipe still requires a second seed and full gate closure before promotion.

### Q4. What evidence is still required before selecting a next training candidate, and what should remain explicitly unverified?

#### Required evidence before selecting a next training candidate

1. **Zero-GPU diagnostic closure on existing R0R5 outputs:** French sub/del/ins breakdown, cap definition and cap-excluded paired delta, median/trimmed delta, audio duration ratio, failing-item overlap across seeds, phoneme confusion matrix, and training-log/weight-drift telemetry; Kabyle Rule 2 table with `n_q`, `n_k`, alignment coverage, missing-sample worst-case bounds and paired `K0L vs K0Lb`.
2. **Inference-only checkpoint closure:** parent 0-step on French and Kabyle, matched parent-language retention for parent/FX3/FX3b/K0L/K0Lb, RAW vs EMA at 2k/4k, and a stratified acoustic/listening sanity check.
3. **Independent source and artifact review:** actual source/tests of `paired_recognition.py`, the scoring wrapper and Kabyle probe, plus `paired_r0r5.json` invariants.
4. **Pre-registered experiment spec:** hypothesis, matched control separating total-step from target-step, recall/false-alarm/retention thresholds, failure interpretation and GPU-hour cap committed before training.

#### Must remain explicitly UNVERIFIED

- Correctness of `paired_recognition.py`, generator, scoring wrapper, Kabyle probe, raw `paired_r0r5.json`, recovery report, and exact recipe/config parity across workers was not verified by this review because those files were not inlined.
- Parent-language retention, net acquisition over parent, causal mechanism of French 4k degradation, RAW-vs-EMA/intermediate dynamics, Kabyle missing-sample bounds and stratified cells, codec/perceptual closure, cross-seed equivalence at 4k, worker-vs-seed separation, Track C claims, release/licence/IPA provenance closure, and R49/E0–E2/M/U remain unverified.

## 3. Recommendations (Ordered Execution Sequence)

1. **Keep status `PROVISIONAL`; do not launch new training yet.** Retain French 2k as interim reference over 4k, without treating plain 2k continuation as approved or universal.
2. **Run zero-GPU diagnostics first** on existing R0R5 artifacts: French tail/cap/sub-del-ins/duration/confusion breakdown and Kabyle Rule 2 denominators/missing-sample bounds.
3. **Run one small inference-only closure block** on existing checkpoints: parent 0-step baseline, parent-language retention, and RAW vs EMA.
4. **Submit the actual pairing/scoring/probe source and tests for independent code review** to satisfy Rule 7.
5. **Pre-register the cheapest discriminating training experiment:** one matched 50/50 balanced-replay run to 4k total steps, evaluated at 2k and 4k with RAW + EMA, using diagnostics to decide whether LR decay is also needed.

## Verdict

**AGREE WITH PROVISIONAL / NO-PROMOTION STATUS; HOLD NEW TRAINING UNTIL ZERO-TRAINING DIAGNOSTICS AND INFERENCE-ONLY RETENTION/BASELINE CLOSURE COMPLETE.**

The R0R5 operational chain provides clean provisional evidence that plain constant-LR French exposure degrades at 4k relative to 2k on this 100-item panel across both seeds, and that 2k Kabyle runs show a reproducible, low-false-alarm `q`-marked signal (`0.576`). The evidence is insufficient to establish causal mechanism, net gain over parent, parent-language retention, or Rule 2 missing-sample bounds, and this review did not inspect the underlying pairing/probe code.
