Confirmed: `END OF INPUT` marker present; **4 inlined files** read (`SUPERVISED_TRACK_S22_B1_PREREG.md`, `R0_PARENT_RETENTION_20261215.md`, `R0_R5_READOUT_20261215.md`, `NEON_T1_RECONCILIATION_20261215.md`).

---

## 1. Facts vs. Unverified Claims vs. Hypotheses

### Measured facts (verified directly in the inlined receipts)
- **French EMA dose curve (frozen FR n=100, seed 11, cfg 2; provisional):** W2 EMA parent corpus PER `0.351` (2/100 caps; real diagnostic floor `0.178`); FX3 EMA `0.104 / 0.109 / 0.144` (caps `1/1/1`) and FX3b EMA `0.105 / 0.109 / 0.143` (caps `1/2/4`) at `500 / 2k / 4k`.
- **French EMA paired deltas:** `FX3-500 − W2 = −0.2472 [−0.2623, −0.2319]`; `2k − 500` is small/ambiguous (`+0.0075 [−0.0013, +0.0168]` FX3; `+0.0073 [−0.0028, +0.0184]` FX3b); `4k − 500` degrades significantly in both seeds (`+0.0561 [+0.0272, +0.1015]` FX3; `+0.0717 [+0.0223, +0.1433]` FX3b). Cap-excluded `4k − 2k` degradation remains positive in both seeds (`+0.0487` FX3; `+0.0253` FX3b), with all edit types (ins/del/sub) increasing.
- **STIT CPU forensics on FR WAVs (`8b9631f`):**
  - Effective speech mean: Real FR `11.43 s`; W2 EMA `8.77 s` (ratio `0.767`); FX3 `8.67 / 9.06 / 9.24 s` (`0.759 / 0.793 / 0.808`); FX3b `8.78 / 9.01 / 9.41 s` (`0.768 / 0.788 / 0.823`).
  - Speaking rate: `10.23–10.92` phones/active-s vs Real `8.27`; RMS rises monotonically `−27.13 → −25.79 → −23.45 dBFS` (FX3) and `−27.25 → −26.08 → −23.40 dBFS` (FX3b) from `500 → 2k → 4k` with 0% clipping.
- **Parent RAW French:** W2 RAW corpus PER `0.368` (6/100 caps).
- **Encoder pin split observed historically:** W2 parent used training-time encoder `6e078808…` (gen pin `16ceef2`), whereas FX3/FX3b continuations used `e01aa348…` (gen pin `e58f996`); mismatched pin failed closed (`CONTRACT_VIOLATION`, R0P6).

### Reported in §22.1 summary only (NOT independently verifiable from this bundle)
- **Gate-0 RAW French continuations** (`FX3 0.100/0.106/0.188`, `FX3b 0.107/0.122/0.162`, FX3 4k RAW−EMA paired `Δ +0.039`, `p ≈ 1.7e-5`) and **Gate-0 `panel_test8` parent retention** (`FX3-500 Δ −0.0094 [−0.0226, +0.0030]`, `FX3-4k Δ +0.0207 [+0.0066, +0.0340]`, `K0L-2k` caps `20` vs parent `10`) are cited in `SUPERVISED_TRACK_S22_B1_PREREG.md` §22.1, **but are absent from the inlined `R0_PARENT_RETENTION_20261215.md`** (which explicitly lists both as "Not verified here"). No dedicated Gate-0 readout receipt, per-language `panel_test8` breakdown, or `acquire3.py` source was inlined.

### Hypotheses / unverified assumptions
- That uniform replay composition at fixed `--donor-share 0.5` stabilizes `500 → 4k` French or parent-language performance.
- That RMS drift (`−27.1 → −23.4 dBFS`) is causally linked to the 4k PER degradation rather than a correlated symptom of overexposure.
- That `fr_dose/R3.jsonl` (722 rows) has zero text/speaker overlap with the frozen FR n=100 eval panel (Gate-0 overlap preflight not reported).
- That `acquire3.py` rev 6 defaults match historical FX3 identically, that `--donor-share 0.5` was historical FX3's exact setting, and that `--replay-stratified` stratifies pool construction vs mini-batches cleanly.

---

## 2. Review of the Specific Questions

### Q1. Is `BAL-UNIFORM` a clean isolation of replay composition?
**Mostly yes on donor exposure, with two residual confounds and one critical scope distinction:**
1. **Clean on donor share:** Fixing `--donor-share 0.5` in both arms ensures equal French exposure per step at equal total steps by construction — **provided** `--donor-share 0.5` is passed explicitly on both CLIs (not left to an implicit default) and matches batch size / flow multiplier identically.
2. **Confound A — Replay pool size (`3000` vs `2436`, −18.8% in BAL):** BAL cycles through its unique replay rows **~23% more frequently** per step than CTRL (`348 × 7 = 2436` vs `3000`). This is a minor confound relative to rebalancing skewed language shares, **but** it is easy to avoid if you want a pure single-variable control (either set CTRL to `--max-replay-rows 2436` as well, or explicitly document `3000` as the intentional price of cloning historical FX3 verbatim).
3. **Confound B — Unreported CTRL language distribution & sampler semantics:** Neither the natural per-language counts of CTRL's 3,000 rows nor `acquire3.py`'s `--replay-stratified` code are inlined. If CTRL is already near-uniform, BAL is a weak manipulation; if CTRL is strongly skewed, BAL drastically reduces majority-language replay while boosting minority languages (so macro-average retention could hide opposing per-language moves). Both arms' exact per-language row/speaker/duration distributions must be logged from the 6-step smoke before Stage-1 launch.
4. **Scope distinction (important for B2):** Because **both** arms run `--donor-share 0.5` on only **722 French rows** for 4,000 steps at constant LR, B1 isolates **replay language balance** at fixed 50% donor share — it does **not** test **donor-share reduction** (e.g., `0.10–0.25` vs `0.50`). If both arms degrade on French by 4k, replay *composition* at 50% donor share is falsified, **not** replay *ratio*; keep donor-share titration on the table for B2-B alongside LR schedule/EOS.

### Q2. Adaptation (2) — Gate-0 evaluation of the LR-decay swap rule
**Procedurally valid, with one 0-GPU-h prerequisite:**
- Taking the reported Gate-0 figure (`FX3-4k` calibrated parent `Δ = +0.0207`, CI `[+0.0066, +0.0340]`) at face value, the `+0.015` parent-preservation clause clearly failed (CI even excludes 0). Keeping Arm B identical-LR obeys the pre-registered adaptation rule.
- **Required before launch (0 GPU-h):** Archive the actual Gate-0 readout receipt (RAW French + `panel_test8`) and inspect the **per-language** breakdown of `FX3-4k`'s `+0.0207`. Knowing *before* training whether `+0.0207` was concentrated in CTRL's under-represented replay languages or spread uniformly across all 7 languages sharpens your pre-registered interpretation of BAL.

### Q3. Are D1 decision rules and §22.4 gates decidable with the planned checkpoints & panels?
**No — there are four concrete decidability / self-contradiction bugs that must be fixed BEFORE launching Stage-1 (under `AGENTS.md` Rule 5, never launch with a broken gate you would later have to weaken):**

1. **BLOCKING: `FR EMA at 4k` is missing from the Stage-1 evaluation list.**
   - §22.3 lists: `FR EMA at 100/250/500/1k`, `FR RAW at 500/4k`, `parent-panel EMA at 500/4k`.
   - Yet §22.4 Stability explicitly requires `ΔPER(4k − 500) CI upper ≤ +0.010` on **RAW and EMA**, and D1 compares `500 → 4k` stability. You cannot decide EMA stability without evaluating `FR EMA at 4k`!
   - Also, §22.3 says *"If both arms degrade identically by 1k–2k"* — yet (a) `2k` is not in the Stage-1 eval list, and (b) historical FX3/FX3b did **not** degrade significantly at 2k (`+0.0075 [−0.0013, +0.0168]`), only by 4k. Change the D1 horizon wording to **"by 4k (or earlier)"**, add **`FR EMA 4k`** to the mandatory Stage-1 list, and keep `FR EMA 2k` conditional (run only if `1k` is intact and `4k` degraded and you need to bracket onset).

2. **BLOCKING: The `[0.80, 1.25]` effective-speech duration ratio vs. real gate ALREADY FAILS W2, FX3-500, FX3b-500, FX3-2k, and FX3b-2k!**
   - From `R0_PARENT_RETENTION_20261215.md` (`stit.speech_bounds` effective speech vs Real `11.43 s`):
     - W2 parent: `8.77 / 11.43 = 0.767` (**FAIL**)
     - FX3-500: `8.67 / 11.43 = 0.759` (**FAIL**); FX3b-500: `8.78 / 11.43 = 0.768` (**FAIL**)
     - FX3-2k: `9.06 / 11.43 = 0.793` (**FAIL**); FX3b-2k: `9.01 / 11.43 = 0.788` (**FAIL**)
     - Only the **degraded** 4k arms cross `0.80` (`0.808`, `0.823`)!
   - Why: W2 already speaks ~25–30% faster than real MLS-FR (and `stit.speech_bounds` energy bounds differ between reverberant real speech and clean TTS). As written, this gate will **falsely reject 100/250/500 steps** at D1.
   - **Fix:** Replace with a **W2-anchored** duration-ratio gate (`effective-speech ratio vs W2 in [0.85, 1.15]`, guarding against truncation or runaway) plus an empirically feasible real-speech bound (e.g. `≥ 0.70` vs real) and explicit metric definition (ratio of means vs median of per-item ratios).

3. **BLOCKING: `panel_test8` (`n=12/lang`) cannot statistically pass the per-language retention CI gate OR the `≤ 3%` cap gate.**
   - **Retention CI power:** On `panel_test8`, the *pooled* calibrated aggregate (`~60–84` items) already has a 95% CI half-width of `±0.013` (`FX3-500` `[−0.0226, +0.0030]`, `FX3-4k` `[+0.0066, +0.0340]`). For a **single language (`n=12`)**, the 95% CI half-width scales by `~√6` to **`±0.030–0.040`**. Requiring **per-language `CI upper ≤ +0.015`** will falsely fail even a zero-degradation model (`true Δ = 0`) on most languages.
   - **EOS cap gate on `panel_test8`:** §22.1 states W2 parent already has **10 caps** on `panel_test8` (`10/84 = 11.9%` or `10/96 = 10.4%`). Requiring `cap rate ≤ 3% per panel` demands a 4× cap reduction below W2 itself!
   - **Fix:** For B1's non-promotable diagnostic `panel_test8`:
     - Apply `CI upper ≤ +0.015` (and point `≤ +0.008`) to the **calibrated macro aggregate**; for individual languages at `n=12`, require **no statistically significant degradation** (`CI lower ≤ +0.010` and point `≤ +0.025`, flagging any `CI lower > 0`).
     - Apply `cap rate ≤ 3%` to the **French panel** (where W2 is `2/100`), and on `panel_test8` gate on the **paired cap delta vs W2** (e.g., `≤ +2 items` / `≤ +2 pp` above W2's 10).

4. **D1 decision logic gaps (noise floor, missing head-to-head arm contrast, missing split-outcome cell, unclosed Rule-2 cells):**
   - On FR n=100, even same-step cross-seed noise (`FX3b-2k − FX3-2k`) has 95% CI `[−0.0114, +0.0111]` (`±0.0113`), wider than the `CI upper ≤ +0.010` stability bound! Relax single-arm stability to `point ≤ +0.005` AND `CI upper ≤ +0.015`, **and add the direct paired arm contrast `BAL − CTRL`** (on FR EMA 4k, FR RAW 4k, and `panel_test8` 4k) so D1 does not commit the "difference between significant and non-significant" fallacy.
   - Explicitly specify the **split-outcome cell** (very plausible under fixed `donor-share 0.5`): if both arms degrade similarly on **French** at 4k, **but BAL significantly outperforms CTRL on parent retention** at 4k, conclude that uniform replay protects retention (adopt BAL replay for B2) while French 4k overexposure requires early stopping / B2-B schedule or donor-share control.
   - **French Rule-2 contrasts (`y|i`, nasal/oral) + codec round-trip calibration** are required by §22.4 for acquisition pass, yet are not yet closed. They do **not** block starting Stage-1 training (they run on CPU against real/codec WAVs), **but** must be completed before D1; otherwise D1 can only declare provisional PER acquisition, not a §22.4 gate pass.

### Q4. Any blocking flaws in recipe cloning?
No fatal conceptual flaw, but **five concrete pre-launch verification items** must be closed in the preregistration and 6-step smokes:
1. **Unpinned G1 replay manifest:** §22.2 pins parent (`0eedf70c…`) and FR donor (`c9a10496…`), **not** the G1 replay manifest path or SHA-256. Pin it identically on both `dgx` and `dgx2`.
2. **Encoder pin alignment:** Confirm in both smokes which training-time encoder hash `acquire3.py` rev 6 loads (`e01aa348…` vs `6e078808…`), confirm identical encoder hashes across `dgx` and `dgx2`, and verify the matching generation pin so Stage-1 eval does not repeat R0P6's `CONTRACT_VIOLATION`.
3. **`--save-every 100,250,500,1000,2000,4000` parser & checkpoint payload check:** Verify in the 6-step smoke (e.g., `--save-every 2,4,6`) that `acquire3.py` rev 6 actually accepts a comma-separated step list (not only a single interval int), writes checkpoints at each listed step with **both** `model` (RAW) and `ema` keys, and leaves ≥100 GB free per worker across 6 checkpoints.
4. **Explicit `--donor-share 0.5` + exact FX3 config parity:** Pass `--donor-share 0.5` explicitly in both entries, diff the smoke's emitted training config against historical FX3's config (LR, schedule, EMA decay, batch size, optimizer, grad clip), and verify whether historical FX3 was seed 11 (if so, CTRL-11@500/4k doubles as a direct replication audit of FX3).
5. **Worker symmetry (`dgx` vs `dgx2`):** Because CTRL-11 runs on `dgx` and BAL-11 runs on `dgx2`, arm is confounded with machine unless `AGENTS.md` Rule 11 effective symmetry (script/trainer/wrapper SHA-256s, STIT `8b9631f`, Python/torch/CUDA versions, manifests) is recorded before launch.
6. **0-GPU-h train/eval overlap preflight:** Verify text and speaker disjointness between `fr_dose/R3.jsonl` (`c9a10496…`) and the frozen FR n=100 panel before Stage-1 launch.

### Q5. Budget realism
- **Training (`1.3 GPU-h` per 4k run):** Realistic if grounded in historical FX3's measured `UPB_STAGE_ESTIMATE_H` on the same DGX hardware and `--flow-batch-multiplier 4` (3 extra checkpoint saves add negligible I/O).
- **Stage-1 evaluation arithmetic is understated in §22.3:**
  - The entries *already listed* in §22.3 total **16 gens = 4.2 GPU-h** (`12 FR × 0.3 h = 3.6 h` + `4 parent × 0.15 h = 0.6 h`), not `~12 gens ≈ 3.0 h`.
  - Adding the **mandatory `FR EMA 4k`** brings Stage-1 eval to **18 gens = 4.8 GPU-h** (or `20 gens = 5.4 h` if `FR EMA 2k` is run).
  - **Realistic Stage-1 total:** `2.6` (trains) + `4.8` (18 gens) + smokes/scoring ≈ **7.5–8.5 GPU-h** (not `≤6 GPU-h`).
  - **Worst-case Stage-1 + Stage-2 (full seed-23):** **~15–17 GPU-h**, still safely inside the `30 GPU-h` B1 hard sub-ceiling (~13–15 GPU-h margin).
- **Eval-order optimization (saves 0.6 h if unneeded):** Evaluate `500` & `4k` (FR EMA, FR RAW, parent EMA = 12 gens / 3.0 h) + `100` & `250` FR EMA (4 gens / 1.2 h) first; trigger `1k` / `2k` FR EMA only if needed to bracket onset or peak. Confirm whether `SCORE` entries or smokes carry non-zero `UPB_STAGE_ESTIMATE_H` in the budget guard.

### Q6. Changes before Stage-1 launch & one cheap additional discriminator

#### Must-fix before Stage-1 launch (preregistration + 0-GPU-h / smoke checks)
1. **Fix §22.3 & §22.4 gates/evals:**
   - Add `FR EMA 4k` to Stage-1 evals; correct the D1 horizon ("by 4k or earlier") and realistic Stage-1 spend (`~7.5–8.5 GPU-h`).
   - Fix the broken duration-ratio gate (`[0.85, 1.15]` vs W2 + `≥ 0.70` vs real, with exact definition).
   - Fix the undecidable `panel_test8` gates (macro-aggregate CI `≤ +0.015`, per-language no-significant-regression check, and paired cap delta vs W2 instead of absolute `≤ 3%`).
   - Add direct paired `BAL − CTRL` arm contrast, slightly widen single-arm FR stability CI bound to `≤ +0.015` (with point `≤ +0.005`), and define the split-outcome rule (parent saved, FR degraded).
2. **Close pre-launch provenance & smoke checks:**
   - Archive the Gate-0 RAW+retention receipt (with per-language `panel_test8` breakdown).
   - Pin G1 replay manifest SHA-256, pass `--donor-share 0.5` explicitly, decide/document `3000` vs `2436` replay pool size, and run the 0-GPU-h FR train/eval overlap check.
   - Verify in both 6-step smokes: `--save-every` list parsing + RAW/EMA keys, exact FX3 config parity, encoder hash alignment, per-language CTRL vs BAL replay counts, and `dgx`/`dgx2` environment symmetry.
3. **Run in parallel during Stage-1 (do not block training launch):**
   - Close French Rule-2 contrast calibration (`y|i`, nasal/oral + codec round-trip) on CPU so D1 can evaluate §22.4 completely.

#### Single cheapest, highest-value additional discriminator (~0.03 GPU-h, zero trainer edits)
- **Post-hoc teacher-forced split validation loss (flow-matching loss and EOS loss separately)** on the saved Stage-1 checkpoints (`t = 0, 100, 250, 500, 1k, 2k, 4k`, RAW + EMA) across three small frozen slices (~100–200 utterances each):
  1. `fr_dose/R3` training slice,
  2. `fr_dose/dev` (`89beaaf0…`) held-out French,
  3. per-language parent holdout (7 languages).
- **Why this single discriminator beats every alternative:** It costs **< 2 minutes of GPU** (~0.03 GPU-h), requires **zero changes to `acquire3.py`**, has **zero ASR/CFG/sampling confound**, and cleanly separates all three mechanisms:
  - FR-train loss ↓ while FR-dev loss ↑ (`500 → 4k`) ⇒ classic 722-row **donor memorization**;
  - Both FR-train & FR-dev flow loss ↓ while generated PER ↑ ⇒ **generation-time / EOS / CFG / gain-drift** instability;
  - Per-language parent loss ↑ in CTRL but flat in BAL ⇒ measures replay-composition retention at much higher precision than `n=12/lang` ASR PER.
- *(Free 0-GPU-h companion on the generated Stage-1 WAVs: STIT RMS dBFS + speaking-rate + core-vs-tail edit trajectory across `100 → 4k` to track whether RMS drift tracks PER and retention.)*

---

## 3. Verdict

**PASS-WITH-FIXES** for launching B1 Stage-1 training (`CTRL-11` + `BAL-11`) after the 6-step smokes.

The core Stage-1 design (paired CTRL vs BAL-UNIFORM to 4k with dense `100/250/500/1k/2k/4k` checkpoints, adaptive seed-23 staging, identical LR per Gate-0 adaptation rule, and NON-PROMOTABLE status) is scientifically sound and ready to run **once the four pre-launch preregistration fixes above are committed** (mandatory `FR EMA 4k`, fixed duration-ratio and `panel_test8` retention/EOS gates, direct `BAL − CTRL` + split-outcome D1 rules, realistic Stage-1 budget) **and the 6-step smokes + 0-GPU-h preflights pass** (Gate-0 receipt archived, G1 manifest & encoder pins verified, `--save-every` list + RAW/EMA payload verified, explicit `--donor-share 0.5`, CTRL/BAL per-language replay counts logged, worker symmetry verified, and FR train/eval overlap cleared). Escalate to **HOLD** if any smoke check fails or reveals material FR train/eval overlap or encoder/config mismatch.
