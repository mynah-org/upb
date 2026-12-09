# C-MERGE — additive merge of the Tamil and Kabyle acquisition deltas: pre-registration
(2026-12-04, written before any C-MERGE generation)

**Label: RESEARCH_ONLY_EOS_LIMITED.** This is a research lineage, never a production path:
- Own queue ids: `CMERGE-gen`, `CMERGE-readout`.
- Own outputs: `regression/cumulative3/out_cmerge/` and the run directories `CMERGE-*`.
- The production CUM3 selector, its prerequisites, `run/cum_tk3/`, `CUM3_FROZEN_sha256.txt` files and the CUM3 queue
  entries are not touched.
- The merged delta is never a training parent, never a CUM3 input and never a production candidate. Neither parent
  passed its extended full gate:
  - PX Tamil gate FAIL;
  - PX Kabyle gate INCONCLUSIVE.
  Both keep their known EOS / duration limits (stock head; KC duration INCONCLUSIVE).

## Question
Does a cheap additive accumulation (no second training stage) keep each donor's acquired contrast?
- Where does interference start?
- This is the first step of the research-only cumulative protocol (cross-review, Agreements).

## Parents (frozen; sha chain verified by `cmerge_delta.py` at run time)
- **Tamil.** B11 lora4000, stock EOS head:
  - `PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors`, a byte copy of
    `B11-ta3-lora4000-20261204T031320Z/train/delta_004000.safetensors` (sha a65b2fed…);
  - its PX evaluation is model `lora4000` in `PX-ta-eval-20261204T105611Z`.
- **Kabyle.** KC t4000, twin-contrastive:
  - `PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors`, a byte copy of
    `KC-kab1c-twin-lora-20261204T061654Z/train/delta_004000.safetensors` (sha 1a900715…);
  - its PX evaluation is model `t4000` in `PX-kab-eval-20261204T084213Z`.
- **Base.** Mixed23 hf_v3 (sha 08d0698a). Both metas carry this base sha.

## Merge rule (fixed)
- merged = δ_ta + δ_kab for every tensor, in fp32.
- Both deltas cover the same 97 tensors: LoRA-merged dense deltas of 24 layers (in_proj, out_proj, linear1, linear2)
  plus the table `conditioner.embed.weight`. No EOS-head tensor is present; the audit asserts this.
- **Table rows.** The audit counts the rows touched by each donor (CPU pre-check: Tamil 1,321, Kabyle 1,362, overlap
  1,313).
  - Overlapping rows are **summed** (additive, no reweighting).
  - Each overlapping row's per-donor norms and cosine are logged, with the target / twin symbol rows named.
  - A different overlap rule would be a separate preregistered arm.
- **Audits.** Any failure gives PREFLIGHT_FAILED and stops generation:
  - parent sha chain;
  - base sha = sha256(hf_v3 model);
  - identical keys, shapes and dtypes (fp32), every key a backbone parameter;
  - tied-weight candidates (base tensors of the table's shape) listed;
  - merge(δ_ta, δ_kab) == merge(δ_kab, δ_ta) bit for bit.
- **Logged, not gating:**
  - merged − δ_kab vs δ_ta (fp32 rounding);
  - sequential W + δ_ta + δ_kab vs W + merged on the real tensors (max abs).

## Generation (CMERGE-gen, GPU, worker B main lane)
- Generation uses `u7_gen.py` (the serving table path; one delta applied in memory from a snapshot), seeds 11 and 12.
- **Items.** `cmerge_items.json` is built exactly as generate_acquisition builds the PX items (same plans, manifest
  reader, `assign_prompts(…, 20261201)` and target fields). It is identical to the PX item sets:
  - Tamil ta3_x: seen 72 + novel 27 + twin 241;
  - Kabyle kab1c_x: seen 173 + novel 115 + twin 856 + replay 202.
  - In total: 1,686 items × 2 seeds = 3,372 utterances, ≈ 40–50 GPU-min.
- **Single-delta reproduction / generation parity (required for pairing).** On a fixed subset (the first 3 eval_twin + 3
  eval_seen_word items per language, seed 11), the same u7_gen path generates base + lora4000 (Tamil) and
  base + t4000 (Kabyle).
  - PASS = every wav is sample-identical to the PX wav of the same (model, role, filename, seed).
  - Parity FAIL makes the decision **INCONCLUSIVE**: the PX comparators cannot be reused as paired controls. It is
    never relaxed afterwards.
- **Recognition.** `score_recognition.py` on the merged records (the same recogniser as PX).

## Readout (CMERGE-readout, CPU)
- **Assembly.** `cmerge_combine.py` (the combine3 method; combine3 stays untouched) builds one evaluation directory:
  - base: Tamil items from PX-ta-eval, Kabyle + replay items from PX-kab-eval;
  - ta_orig = lora4000 (Tamil items);
  - kab_orig = t4000 (Kabyle + replay items);
  - cmerge = everything.
- **Scoring.**
  - preservation.py;
  - the frozen preserve gate (`preserve_gate.py`, kab1c_x eval_replay, models cmerge then kab_orig);
  - STIT prep;
  - Tamil probes `ta_acq/ssl_probe_v2` and Kabyle probes `kab_acq/probe_L12_neutral`, both with the new opt-in per-token
    export (default outputs of both scorers unchanged);
  - the frozen `adapt_gate.py` with `--adapted ta,kab --prior ta:ta_orig --prior kab:kab_orig` on models cmerge, ta_orig,
    kab_orig. This is **information only**, attached to the artifact, never a selector input.

## Decision rule (`cmerge_readout.py`)
- **Deciding cells.** Each is prior-contrast retention of cmerge vs that language's original single acquisition, on that
  language's non-replay items:
  - **Tamil** (vs ta_orig): ɻ|r, ɖ|d, ʈ|t, ɭ|l.
    - Judged retroflex = p > .5.
    - A pair is evaluable only if its probe is USABLE (held-out AUC ≥ .90).
  - **Kabyle** (vs kab_orig): q|k, ħ|h, zˤ|z, ðˤ|ð.
    - Judged marked = score > 0.
    - Only (pair, position) cells VALIDATED in `kab_calibration_summary.json` are used.
- **Measure.**
  - d = hit − FA. Hit = the marked / retroflex member judged so; FA = the plain member judged so.
  - Unit = item; both seeds belong to one unit.
  - Paired cluster bootstrap: 2,000 resamples, seed 0, the same resample for both systems.
- **A cell PASSES** iff:
  - the lower 95 % bound of Δd (cmerge − single) ≥ −.10; **and**
  - the upper 95 % bound of the FA rise (cmerge − single) ≤ .10.
- **Evaluable** means ≥ 10 units with marked tokens and ≥ 10 with plain tokens.
- **Status.**
  - **NO_GO** if any evaluable cell fails.
  - **COMPLETE** if all 8 cells are evaluable and pass.
  - **INCONCLUSIVE** otherwise, or on parity FAIL.
- No multiplicity adjustment: this is joint non-inferiority (intersection-union).
- **Reported, not deciding:**
  - **missing-as-failure bounds.** Expected tokens = union over cmerge / single / base of located tokens. Absent or
    unlocated counts as a marked miss or a plain false alarm;
  - speaker-cluster intervals;
  - cmerge − base and single − base per cell;
  - the preserve gate verdict for cmerge and kab_orig;
  - the adapt_gate verdict (information);
  - the merge audit (table overlap, cosines).
- **Outputs:** `out_cmerge/CMERGE.{txt,json}`, `out_cmerge/adapt_gate_info.{txt,json}`, `out_cmerge/preserve_gate.json`,
  `out_cmerge/combined/`. The jobs refuse to start if CMERGE.json / .txt or combined/ exist.

## Limits
- EOS-limited parents. Both use stock heads with known early-stop / duration issues. KC duration is INCONCLUSIVE.
- One merge rule. There is no known-bad control (K1 / TAE2) in this run; they are available as PX anchors if needed.
- Probes are validated on Tamil / Kabyle speech only. There is no listening.
- The preserve panel is kab1c_x replay only. The Tamil parent's own replay result stays in PX-ta-probes.
- A COMPLETE result establishes a scoped scientific result only. It qualifies nothing for production.

## Amendment 1: owner follow-up, 2026-12-04 (written before any C-MERGE generation)

### Added to the readout (reported, not deciding; the decision rule above is unchanged)
- **EOS**, per group (Tamil items / Kabyle items / replay) and per system (base, single, cmerge):
  - empty rate: < .2 s or an empty recogniser transcript;
  - max-frame cap rate;
  - mean frames;
  - last-phone match: the recogniser's last phone equals the reference's last phone, length marks ignored;
  - paired item bootstrap of cmerge − single and cmerge − base.
- **Plain / marked confusion.** The 2×2 table per pair and system for every probed pair. This includes the ħ|h twins (also
  a deciding cell) and ħ|χ, ʕ|ħ, ʕ|ʁ, tˤ|t, sˤ|s, ɳ|n.
- **Cross-voice access.** The U7 host-voice held-out q|k panel: 208 `h1_qk_held` texts, unseen host voices with their own
  clean prompts, seed 11.
  - Systems: base, kab_orig (KC t4000) and cmerge, generated in CMERGE-gen (≈ 10 GPU-min extra).
  - Scored with `h1_score.py` and the H1 panel protocol (`u7_readout.panel`).
  - Reported: d per system, plus paired unit-bootstrap cmerge − kab_orig, cmerge − base and kab_orig − base.
- **Per-layer delta diagnostics (CPU, in the merge audit).** Per tensor and per layer: the norm of each delta, cosine
  alignment, the sign-conflict fraction, and ||a+b|| / (||a||+||b||).
  - Measured at pre-check:
    - layers 0–23: cos .12–.46, sign conflict .38–.46;
    - table: cos .55.
  - The deltas share a positively aligned component (shared replay / generic adaptation). The naive sum therefore
    over-applies that component (≈ 1.2–1.5× its single-delta scale). This is the main a-priori risk for naive addition.
- **Outcome wording.**
  - COMPLETE = NAIVE_ADDITION_PASS.
  - A NO_GO is reported as **"naive addition fails"** (no evaluable cell passes) or **"naive addition partial"** (some
    cells pass, some fail). It is never reported as "merging fails".

### Fallback ladder
- **Trigger.** Prepared, NOT queued. It runs only if CMERGE-readout is NO_GO (naive addition fails or partial), and each
  step needs its own queue entries (`CMERGE-A-*`, `CMERGE-B-*`, …).
- **Common rules for every step:**
  - Label RESEARCH_ONLY_EOS_LIMITED. Production CUM3 and its selector are untouched.
  - The same parents, items, probes and parity requirement apply.
  - **Same pass rule** as the naive merge: every deciding cell has Δd (candidate − single) lower 95 % ≥ −.10 and FA rise
    upper 95 % ≤ .10, plus missing-as-failure bounds reported.
- **Frozen dev / held-out split, now.** Items are split 50/50 by sha256("cmerge_split|" + speaker), separately per
  language and role.
  - Selection inside a step uses **dev** only, with seed 11.
  - The selected candidate is confirmed once on **held-out**, with seeds 11 and 12 and the pass rule above.
  - A held-out failure ends that step: no re-selection on held-out.
- **Order.** The steps run in the order a → b → c and stop at the first held-out PASS. Step d is conditional (see below).
  - Costs are estimates at the measured rates: generation 0.65–0.85 s per utterance; the U7 sentinel trained 1,500
    steps in ≈ 18 min.

**(a) Independent merge coefficients**
- Candidates: W + λ_ta·δ_ta + λ_kab·δ_kab with λ ∈ {0.5, 0.75, 1.0} each. That gives 8 new combinations; (1, 1) is the
  naive result.
- Selection on dev: maximise the minimum over the 8 cells of the lower 95 % bound of Δd vs single, among the
  combinations whose FA-rise upper bound is ≤ .10 in every cell. Ties go to the larger Σλ.
- Cost: 8 × ≈ 843 dev items × 1 seed ≈ 8 × 10 = 80 GPU-min, plus held-out confirmation ≈ 25 GPU-min. That is
  **≈ 1.8 GPU-h** with overheads, plus ≈ 2 h CPU of probes per scored batch (the probes run in parallel shards).

**(b) Selective / conflict-aware merge**
- Two fixed variants:
  - **TIES**: trim each delta to its top 20 % magnitude per tensor, elect the sign per element by summed magnitude, then
    take the disjoint mean of the agreeing entries, λ = 1;
  - **layer-exclusion**: in the layers whose sign-conflict fraction lies in the top quartile of the audit, use the mean
    (δ_ta + δ_kab)/2; elsewhere use the sum. The table rows follow the same rule by row overlap.
- Selection on dev between the two variants uses the criterion of (a).
- Cost: 2 × ≈ 10 GPU-min dev, plus ≈ 25 GPU-min held-out, ≈ **0.8 GPU-h**.

**(c) Short consolidation fine-tune**
- 400 steps of train_r1.py, lora arm (r16 + table, the parents' hyper-parameters, w_eos .1), starting from the merged
  backbone. If (a) or (b) produced a candidate that passed dev, start from the best of those instead.
- Data:
  - a balanced clean mix of Tamil target rows (ta3 plan train_target) and Kabyle target rows (kab1c plan train_target /
    train_twin);
  - the cached multilingual replay rows, at a 1/3 : 1/3 : 1/3 share;
  - all rows disjoint from every evaluation item (plan guard).
  - STIT preflight and data_gate before any training.
- Head parameters stay out: no EOS refit.
- Cost: ≈ 6 GPU-min training + ≈ 50 GPU-min full evaluation + CPU readout, ≈ **1.2 GPU-h**.
- Decision: the pass rule on held-out, and additionally the frozen preserve gate is not worse than the worse single
  parent (pooled ΔPER upper bound).

**(d) UPB encoder realignment against the merged backbone**
- Only after a merged backbone has PASSED (naive, a, b or c).
- It addresses encoder access, not acquisition retention, so it cannot rescue a failed merge.
- It reuses the KR4 / U3 realignment recipe (worker A) unchanged, with the merged backbone as target and a frozen
  feature-combination holdout.
- Cost: ≈ 0.5–1 GPU-h realign + ≈ 0.5 GPU-h evaluation, ≈ **1–1.5 GPU-h**.
- Decision: its own preregistration before the run (the encoder-access cells of KR4 / U3, held-out speakers and texts).
  The bar there: realigned − stock-encoder on the merged backbone has Δd lower 95 % > 0 on the deciding contrasts, with
  FA rise ≤ .10.

**Reporting.** Each step is reported with the label of what failed, for example "naive addition fails; coefficient
merge (a) passes / fails". A failure of the whole ladder is reported as "the tested merge procedures fail", with the
list.
