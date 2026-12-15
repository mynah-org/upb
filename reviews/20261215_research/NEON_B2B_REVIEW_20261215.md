**Input confirmation:** `END OF INPUT` marker confirmed. **4 inlined files** read in full:
1. `SUPERVISED_TRACK_S24_1_B2B.md`
2. `B1_D1_READOUT_20261215.md`
3. `CFG_TOMOGRAPHY_READOUT_20261215.md`
4. `NEON_T1_DESIGN_20261215.md`

*(Read-only source verification performed on the local checkout to avoid guessing trainer/gate behavior: [train.py](file://~/source/personal/upb/upbn/train.py), [acquire3.py](file://~/source/personal/upb/upbn/acquire3.py), [run_train.sh](file://~/source/personal/upb/standalone/run_train.sh), [SUPERVISED_TRACK.md](file://~/source/personal/upb/docs/SUPERVISED_TRACK.md#L1169-L1415), and [retention_curves.py](file://~/source/personal/upb/experiments/prosody/retention_curves.py#L1-L250). No files were edited, no commands executed, and nothing was queued or authorised.)*

---

## 1. Evidence Classification: Facts vs. Unverified/Missing vs. Hypotheses

### Measured & Code-Verified Facts
1. **B1 Stage-1 D1 outcomes (PROVISIONAL; seed 11, French n=100 & `panel_test8` seed 29):**
   - **French EMA (corpus PER, W2 = 0.351, floor = 0.178):** `CTRL-11` `0.1487 (100) → 0.1145 (250) → 0.1031 (500) → 0.1027 (1k) → 0.1373 (4k)`; `BAL-11` `0.1434 → 0.1095 → 0.1096 → 0.1082 → 0.1532`. Both degrade `500 → 4k` (`+0.034` CTRL, `+0.044` BAL). Direct `BAL − CTRL` paired contrasts are non-significant everywhere (`+0.0050 [-0.004, +0.014]` @500 EMA, `-0.0006` @500 RAW, `+0.0205 [-0.010, +0.063]` @4k EMA).
   - **Parent retention (`panel_test8` seed 29, 5 calibrated languages `cs/en/it/sw/xh`, 60 units):**
     - `@500`: `CTRL +0.0034 [-0.011, +0.017]` and `BAL +0.0028 [-0.012, +0.018]` — both **INCONCLUSIVE** (straddle `+0.015` gate; CI half-width `±0.014–0.015`).
     - `@4k`: `CTRL +0.0204 [+0.003, +0.037]` and `BAL +0.0339 [+0.015, +0.053]` — both **FAIL** (`BAL` worse than `CTRL`).
     - **Calibrated caps (W2 = 2):** `@500` **FAIL** in both (`CTRL 11, Δ+9`; `BAL 8, Δ+6`); `@4k` `BAL 8 (Δ+6 FAIL)`, `CTRL` listed only as `"small (see receipt md)"`.
   - **Wall-clock & budget calibration:** 4k training took **1.03 h** (`CTRL-11`, dgx) and **1.02 h** (`BAL-11`, dgx2).
   - **Checkpoints already on disk:** `CTRL-11` and `BAL-11` saved `100/250/500/1k/2k/4k` (with `2k` not yet evaluated in Stage 1).
2. **CFG tomography Stage-1 (FX3-500 EMA, 28 stratified FR items):**
   - Hybrid mechanism: `C21 (flow=2/eos=1)` caps only `1/28`, whereas `C12 (flow=1/eos=2)` rescues clean-ending caps (`7/8 → 1/8`) but fails on high-deletion drifted trajectories (`6/8` remain capped). Any `cfg≠1` retains `R=2`.
3. **Code-verified trainer mechanics ([acquire3.py](file://~/source/personal/upb/upbn/acquire3.py) & [train.py](file://~/source/personal/upb/upbn/train.py)):**
   - **LR schedule ([train.py:165–173](file://~/source/personal/upb/upbn/train.py#L165-L173), [acquire3.py:748–750](file://~/source/personal/upb/upbn/acquire3.py#L748-L750)):** Identical `lr_factor(step, total, warmup, min_ratio)` multiplies both `backbone` (`1e-5`) and `upb_encoder` (`2e-4`). For `step <= warmup`, `progress == 0.0`, so `lr_min_ratio` has **zero effect during warmup**.
   - **EMA schedule ([train.py:176–177](file://~/source/personal/upb/upbn/train.py#L176-L177), [acquire3.py:606, 790–791](file://~/source/personal/upb/upbn/acquire3.py#L606)):** `ema_decay_at(step, 0.999) = min(0.999, (1 + step) / (10 + step))`. Over 4,000 steps, `0.999` is **never reached** (requires `step = 8,990`); actual decay rises from `0.9824` (@500) to `0.9978` (@4k).
   - **Telemetry omission ([acquire3.py:793–799](file://~/source/personal/upb/upbn/acquire3.py#L793-L799)):** Unlike `train.py:630`, `acquire3.py` does **not** log `lr_backbone` or `lr_encoder` in `train_telemetry.jsonl`. Effective LR is recorded only in checkpoint `optimizer.param_groups`.
   - **Dev evaluation isolation ([acquire3.py:263–281, 699–709](file://~/source/personal/upb/upbn/acquire3.py#L263-L281)):** `eval_terms` snapshots and restores CPU/CUDA/flow RNGs, and logs RAW `donor_dev` and `replay_dev` split losses (`flow_diag`, `flow_distill`, `eos`, `total`) every `eval_every` steps into `progress.jsonl`.
   - **Launcher passthrough ([run_train.sh:55–57](file://~/source/personal/upb/standalone/run_train.sh#L55-L57)):** Passes caller options (`"$@"`) directly to `upbn/acquire3.py` after guard checks.

### Unverified / Missing Before D2
- Exact `CTRL-11 RAW @4k` PER and `CTRL-11 PV4000` calibrated cap count (both omitted/deferred in `B1_D1_READOUT_20261215.md`).
- Per-language breakdown of the `CTRL PV500` (`11`) vs `CTRL PV4000` (`"small"`) cap counts.
- `CTRL-11` / `BAL-11` `progress.jsonl` (split RAW `donor_dev` vs `replay_dev` loss curves across 0→4k) and `train_telemetry.jsonl` (`grad_norm_by_group`, `clipping`).
- `CTRL-11 @2k` evaluation (checkpoint exists on disk; needed to separate LR-integral shrinkage from terminal annealing if B2B rescues 4k).
- French Rule-2 contrast cells (`y|i`, nasal/oral) and codec round-trip closure (so all acquisition/retention gates remain `NON-PROMOTABLE` diagnostics).

### Hypotheses (Not Established)
- Constant-LR schedule (`lr_min_ratio=1.0`, zero weight decay) is the common cause of both `500→4k` French degradation and `500→4k` parent-retention erosion.
- Cosine annealing to `0.1×` over 4,000 steps stabilizes `4k` via terminal variance reduction (rather than merely shrinking the integrated LR budget from `3,951` to `2,196` peak-LR step-units).
- `PV500` calibrated cap spikes (`+9` CTRL / `+6` BAL) are caused by early-step donor-entry EOS shock (or small-panel variance) rather than constant-LR decay.
- `BAL`'s worse `@4k` retention (`+0.0339` vs `+0.0204`) reflects its smaller replay pool (`2,436` vs `2,997` rows, ~23% higher replay repetition and lower `cs/en/it/sw` diversity).

---

## 2. Validation of the Two Preregistration Adaptations

### Adaptation (1): One seed first (seed 11 vs. existing `CTRL-11`), seed 23 only if seed 11 separates
- **Assessment: Approved (sound and budget-disciplined), with one explicit clarification.**
- Pairing `B2B-SCHED-11` against existing `CTRL-11` gives an exact same-seed, same-data-order paired baseline at half the training cost (`1.3` vs `5.2` GPU-h). If `B2B-11` degrades at 4k like `CTRL-11`, schedule is cleanly falsified at this dose for `~3.2 GPU-h`.
- **Required clarification for §24.1:** Because `CTRL-23` was skipped at D1, **seed-23 confirmation (`B2B-SCHED-23`) has no same-seed `CTRL-23` partner**. State explicitly before launch that seed-23 confirms **within-arm gates** (`FR 4k−500` stability on RAW+EMA, `PV4000` retention & caps vs `W2`), not a paired `B2B-23 − CTRL-23` contrast.

### Adaptation (2): Trigger reading (both FR degradation and retention/cap failure → schedule arm first, donor-share fallback)
- **Assessment: Justified for the `500→4k` failure; one critical caveat on `PV500` caps.**
- Running `B2-A (SEQ-FR-KAB)` is correctly blocked: `B1` produced no clean `t*` (caps failed at 500, retention failed at 4k, `BAL` failed to rescue either). Running schedule alone before donor-share titration (`0.25`) preserves single-variable discipline.
- **Caveat (do not conflate `0→500` caps with `500→4k` drift):** Under `total=4000, warmup=100, lr_min_ratio=0.1`, `lr_factor` is `1.000` through step 100 and `0.977` at step 500 (mean LR over steps `101..500` is **`0.992×` CTRL-11**). Therefore **`B2B-SCHED-11` at step 500 is mathematically ~99% identical to `CTRL-11` at step 500** and **cannot be expected to fix the `PV500` calibrated cap spike (`Δ+9`)**. Moreover, `B1_D1_READOUT` notes `CTRL PV4000` caps were `"small"` despite `PV500` having 11 caps — indicating the `PV500` cap spike is likely an early-step transient or single-seed panel fluctuation, not monotonic constant-LR erosion.

---

## 3. Direct Answers to Your Five Questions

### Q1. Is the single-variable schedule isolation clean? (warmup, EMA 0.999, `eval_every`, `clip`, AdamW)
**Yes — the training loop isolation is clean, with one important smoke-verification catch:**
- **Warmup (`100`):** Exact identity with `CTRL-11` for steps `1..100` (`progress = 0.0`). Both `backbone` and `upb_encoder` scale by the same `lr_factor`, preserving the `20:1` LR ratio throughout. Bonus: steps `1..100` telemetry (`train_telemetry.jsonl`) provides a free 0-GPU-h pipeline parity check against `CTRL-11` before trajectories diverge at step 101.
- **EMA (`--ema-decay 0.999`):** **No long-lag pathology.** Because [train.py:177](file://~/source/personal/upb/upbn/train.py#L177) ramps decay as $d(t) = \min(0.999, (1+t)/(10+t))$, the `0.999` cap is never hit in 4,000 steps. Because $\prod_{j=k+1}^T \frac{j+1}{j+10} \approx (k/T)^9$, at $T = 4000$:
  - Steps `≤ 2000` carry only **`0.2%`** weight; steps `≤ 3000` carry **`7.5%`**; **`50%`** of EMA mass sits in `[3704, 4000]` where `lr_factor ∈ [0.100, 0.113]`.
  - Thus EMA does *not* drag stale high-LR weights into 4k; instead, `EMA` and `RAW` at 4k should converge much closer together in `B2B` than in `CTRL`.
- **`weight_decay = 0.0`:** Pure Adam (`betas=(0.9, 0.95)`, ~20-step $v_t$ window) — no LR × weight-decay coupling.
- **`clip = 1.0`:** Separate L2 clipping per param group (`backbone`, `upb_encoder`) applied to raw gradients *before* `opt.step()` — no direct coupling with LR scaling.
- **`eval_every`:** RNG-isolated (`rng_snapshot`/`rng_restore` + `flow_rng_state`); no training-trajectory perturbation.
- **BLOCKING SMOKE CATCH:** Because `acquire3.py` does **not** log LR in `train_telemetry.jsonl` ([acquire3.py:793–799](file://~/source/personal/upb/upbn/acquire3.py#L793-L799)) and `lr_factor` is `1.0 × warm` whenever `step <= warmup`, a 6-step smoke run with `--warmup 100` (or `>= 6`) **never executes the cosine decay branch**. The 6-step smoke MUST pass `--warmup 2` (or `<= 4`) and inspect `checkpoint_000006.pt["optimizer"]["param_groups"]` to verify `backbone.lr ≈ 1e-6` and `upb_encoder.lr ≈ 2e-5` (while the 4k run keeps `--warmup 100`), plus diff `config.json` against `CTRL-11`.

### Q2. Are the D2 decision rules decidable with `100/250/500/1k/2k/4k` RAW+EMA on FR n=100 + `panel_test8`?
**Not as currently written in §24.1 — three decidability defects must be fixed before launch:**
1. **Missing `FR RAW 500` in the eval list:** §24.1 gates on `FR 4k−500 ΔPER CI-upper ≤ +0.015 (both bases)`, yet lists only `FR EMA 500/4k/1k + RAW 4k + PV 500/4k` — **`FR RAW 500` is absent**, making the RAW stability gate undecidable (fail-closed `INCONCLUSIVE`). **Fix:** Swap out `FR EMA 1k` (where `lr_factor = 0.887` and cumulative LR is 96.5% of CTRL — low diagnostic value) for **`FR RAW 500`** (`0.0` net GPU-h change!). Also verify and record `CTRL-11 RAW @4k` (currently `"see text"` with no number in `B1_D1_READOUT`).
2. **`panel_test8` retention macro dead zone (n=60 units, CI half-width `±0.015`):** On `panel_test8` seed 29, even a clean `PV4000` rescue from `+0.0204` down to `+0.003 [-0.011, +0.017]` returns **`INCONCLUSIVE`** on the `W2` gate (`CI upper ≤ +0.015`), leaving it stranded between §24.1's only two clauses (*"within gate"* vs *"degrades like CTRL-11"*). **Fix:** Pre-register an explicit 3-way D2 rule using **both** within-arm/W2 gates and the **direct paired `B2B − CTRL @4k`** contrast:
   - *Implicated → seed-23 confirmation:* FR `4k−500` passes on RAW+EMA (`point ≤ +0.005, CI upper ≤ +0.015`) AND `B2B − CTRL @4k` improves FR (`CI upper < 0`) AND `PV4000` macro point `≤ +0.008` without FAIL (if `vs W2` is `INCONCLUSIVE` on 60 units, require direct paired `B2B − CTRL PV4000` point `≤ −0.010` with `CI upper < 0`, optionally adding a second `panel_test8` eval seed before training seed 23) AND `@4k` caps pass.
   - *Falsified at this dose → stop B2-B, pivot to donor-share/replay/EOS:* FR `4k−500` degrades (`CI lower > 0` or `point ≥ +0.020` on RAW or EMA) with `B2B − CTRL @4k` CI crossing `0`, OR `PV4000` retention macro still FAILS (`CI lower > 0`, `point > +0.015`).
   - *Partial / split outcome:* explicitly trigger conditional `CTRL-11@2k` (and `B2B@2k` if needed) rather than ad-hoc branching.
3. **Ambiguous cap checkpoint (`PV500` vs `PV4000`):** State explicitly that D2 gates on **`@4k` caps** (FR `4k` and calibrated `PV4000`), while `PV500` caps are logged as a trajectory/replication check (since LR at 500 is 99.2% identical to `CTRL-11`). Record the exact `CTRL PV4000` cap count before launch.

### Q3. Is `lr_min_ratio=0.1` over 4,000 steps (warmup 100) the right dose vs. `0.05` or decay over 2,000?
Exact schedule geometry (`warmup = 100`):

| Schedule | `lr_factor` @500 | @1k | @2k | @4k | Integrated LR @2k (peak-step eq.) | Integrated LR @4k (peak-step eq.) |
|---|---:|---:|---:|---:|---:|---:|
| `CTRL-11` (`4k, min=1.0`) | `1.000` | `1.000` | `1.000` | `1.000` | `1,951` | `3,951` |
| **Proposed `B2B` (`4k, min=0.1`)** | `0.977` | `0.887` | `0.518` | `0.100` | `1,636` | **`2,196`** |
| `4k, min=0.05` | `0.976` | `0.880` | `0.491` | `0.050` | `1,618` | `2,098` |
| `2k, min=0.1` | `0.903` | `0.592` | `0.100` | — | `1,096` | — |

- **4,000 steps beats 2,000 steps for Track S:** Even though French alone converges by 250–500 steps, **Track S's binding problem is 4k stability** (Kabyle `q`/`zˤ` requires 2k–4k steps for a consolidated G2 run, and `FX3/FX3b` had not yet collapsed on French at 2k). Decaying over 2,000 steps would avoid the `2k→4k` failure regime entirely and leave G2 undecided.
- **`0.1` vs `0.05` over 4,000 steps:** Minor difference (`2,196` vs `2,098` integral, `<5%`). `0.05` offers slightly tighter terminal annealing over `[3500, 4000]` where EMA puts most of its weight, while `0.1` matches §24's pre-registered value; **keeping `0.1` is acceptable (not a blocker)**.
- **Essential exposure-integral confound to control at readout:** `B2B@4k` integrates **`2,196`** peak-LR step-units — nearly identical to **`CTRL-11@2k`** (`1,951`), which is **already saved on disk**. If `B2B@4k` rescues `4k` over `CTRL@4k`, evaluate **`CTRL-11@2k` (FR EMA + PV EMA, `0.45 GPU-h`)** to discriminate:
  - `B2B@4k` significantly better than `CTRL@2k` (esp. on RAW/PV/caps) → **genuine annealing benefit**.
  - `B2B@4k ≈ CTRL@2k` (both clean) → **effective LR-budget reduction** (works at 22 French passes, and tells you a 4k cosine joint run will deliver ~2.2k peak-LR-equivalent Kabyle progress).
  - `B2B@4k` degrades like `CTRL@4k` (worse than `CTRL@2k`) → **data-pass overfitting** (22 epochs on 722 FR rows / 5.3 epochs on 3k replay) dominates even at low LR → directly points to **donor-share titration (`0.25`) + full 11,412-row replay pool**.

### Q4. Budget realism (`train 1.3`, `evals ~1.8`, `ceiling 6 GPU-h`)
- **Seed-11 estimate is realistic:** Historical `CTRL-11` / `BAL-11` 4k runs took `1.02–1.03 h` actual wall-clock, so `1.3 GPU-h` charged has a healthy ~25% margin. The fixed eval set (`FR EMA 500/4k` + `FR RAW 500/4k` + `PV EMA 500/4k`) charges **`1.50 GPU-h`** (`0.60 + 0.60 + 0.30`), or `~1.8 GPU-h` with scoring/overhead → **~3.1–3.2 GPU-h** for seed 11.
- **Ceiling of `6.0 GPU-h` is slightly too tight if seed 23 triggers:** Seed 11 (`~3.2`) + conditional `CTRL-11@2k` (`0.45`) + seed 23 (`1.3 + 1.5 = 2.8`) = **`6.45 GPU-h`** (zero headroom for a second `panel_test8` eval seed or a retry). **Fix:** Raise the B2-B hard ceiling to **`8.0 GPU-h`** (with a `4.0 GPU-h` Stage-1 sub-cap for seed 11), still well inside the original 30 GPU-h B2 envelope.

### Q5. Any blocking flaw or cheaper discriminator before training?
- **No scientific blocker to training `B2B-11` once Fixes 1–4 are applied.**
- **Zero-GPU-h diagnostics to run immediately (parallel with the 6-step smoke, non-blocking unless they reveal a trainer/receipt anomaly):**
  1. **Read `CTRL-11` & `BAL-11` `progress.jsonl` and `train_telemetry.jsonl` (0 GPU-h):** `acquire3.py` already logged RAW `donor_dev` and `replay_dev` split losses (`flow_diag`, `flow_distill`, `eos`) every 250 steps plus `grad_norm_by_group` and `clipping` every 50 steps. Checking whether `donor_dev.flow` rises while `train.flow` falls (memorization) vs `eos`/gradient-norm spikes sharpens mechanism attribution *before* `B2B-11` finishes.
  2. **Extract exact `CTRL-11 RAW @4k` PER, `CTRL PV4000` cap count, and per-language `PV500` vs `PV4000` cap counts (0 GPU-h)** from existing Stage-1 receipts so the D2 baseline table is complete.
  3. **Keep §23 Stage-2 `FX3-4k @ cfg=1.5` (`~0.15 GPU-h`) running in parallel** — it cleanly tests the inference-time shared-axis hypothesis alongside `B2B-11`'s training-time schedule test without blocking either.

---

## 4. Verdict

### **`PASS-WITH-FIXES`** for launching `B2B-SCHED-11` training (after its 6-step smoke is read)

**Required pre-launch fixes (amend §24.1 before queuing `B2B-SCHED-11`; no trainer code changes needed):**
1. **Smoke must actually exercise cosine decay:** Run the 6-step smoke with `--warmup 2` (not `100`), verify `config.json` matches `CTRL-11` on every non-smoke option except `lr_min_ratio: 0.1`, and verify inside `checkpoint_000006.pt` that `optimizer.param_groups` reached `lr_backbone ≈ 1e-6` and `lr_encoder ≈ 2e-5` (keeping `--warmup 100` on the 4,000-step training entry).
2. **Fix the eval list for RAW decidability:** Replace `FR EMA 1k` with **`FR RAW 500`** (zero net GPU-h) so `FR 4k−500` is decidable on both EMA and RAW, and record exact `CTRL-11 RAW @4k` and `CTRL PV4000` cap counts from existing Stage-1 receipts.
3. **Close the D2 rule ambiguities in §24.1:** (a) specify the explicit 3-way D2 rule handling the `panel_test8` n=60 `INCONCLUSIVE` band via direct paired `B2B − CTRL @4k`; (b) state that D2 gates on **`@4k` caps** (logging `PV500` as trajectory/replication only); (c) state that seed-23 confirmation tests within-arm/vs-W2 gates (no `CTRL-23` exists); and (d) pre-register conditional **`CTRL-11@2k` (FR EMA + PV EMA)** if `B2B@4k` rescues `4k` to separate LR-integral shrinkage from terminal annealing.
4. **Add ceiling headroom:** Raise the B2-B hard ceiling from `6.0` to **`8.0 GPU-h`** (`≤ 4.0 GPU-h` for Stage-1 seed 11) so seed-23 confirmation plus conditional `CTRL-11@2k` fit without tripping the guard.

*(Note: This review is scientific validation only; launch still requires the amended §24.1 commit and reading the 6-step smoke outputs per UPB rules.)*
