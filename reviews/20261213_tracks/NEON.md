### 1. Kabyle curve (16.1)

**What the EMA readings at 3,000 / 4,000 steps establish (descriptively, on verified runs):**
- **First two-seed EMA pass on `zˤ`**: Both `K0X` (`116 / 110` of 150) and `K0Xb` (`121 / 117`) clear the gated threshold (`≥ 100`) with intact `z` twins (`0–1/24` marked), reaching the real-speech level (`121`), whereas 2,000 steps (`K0L`/`K0Lb`) split across seeds (`86 / 101`).
- **Continued `q` growth with intact `k` twin, and ceiling `sˤ` at 4,000**: `q` marked+decoded rises in both seeds from 3,000 to 4,000 (`81→120`, `93→121`; judged marked `290→327`, `290→330`) without damaging plain `k` (`43–46/73` decoded `k` vs real `47`; `0–2` judged `q`), though `q` remains under half of real speech (`261`). At 4,000 steps, `sˤ` matches real recordings (`37`, `39` vs `39`).
- **Stopping on EMA does not degrade with steps**: parent cap counts at 3,000/4,000 (`16→12`, `12→10` of 188) settle near anchor EMA (`10`).
- **Reproducible Swahili retention cost with steps**: Swahili PER rises over anchor EMA (`0.261`) by `+0.032 / +0.045` at 3,000 (`0.293 / 0.306`) and `+0.079 / +0.070` at 4,000 (`0.340 / 0.331`), crossing the `0.05` margin in both seeds; Czech rises `+0.041` in one seed (`K0X`).

**What they do NOT establish:**
- **Formal paired rules are owed**: The 2,000-step EMA panels for `K0X`/`K0Xb` are not yet scored (`upb-n2k-readout`), so block rules 1–3 (paired 2k→4k climb, `q` verdict, stopping vs steps) have not been applied, and `paired_recognition.py` for parent languages against the anchor is owed—meaning none of the Swahili or Czech deltas yet have paired CIs.
- **No 3,000-vs-4,000 inference rule**: As 16.2 explicitly notes, 3,000 vs 4,000 is purely descriptive; the 4–6 token `zˤ` dip (`116→110`, `121→117`) is neither paired-tested nor evidence of a peak, and `sˤ` at 3,000 is not yet reported.
- **Narrow scope and measurement limits**: All runs are two seeds from **one parent** (`W2-HYBRID` EMA), evaluated on EMA only (raw at 3k/4k unread; third seed `K0Xc` not yet run). The `q` headline relies on an **exploratory/greedy decode** whose sensitivity on real speech is only `261/426` (`61%` of marked real `q`); calibrated identity is untested (finding 07); uncalibrated parent languages and listening are absent.
- **Not a joint-run schedule**: 3,000 steps of Kabyle-alone (12,000 Kabyle draws) is not equivalent to 3,000 steps of a joint Kabyle+French run.

**Is "3,000 rather than 4,000 steps" a defensible provisional choice for a consolidated run?**
- **Defensible only as a provisional ceiling on the current fixed-replay recipe—not yet as a committed G2 step count.** Between 3,000 and 4,000 on the current 3,000-row replay pool, 3,000 is the only point that passes `zˤ` in both seeds while keeping Swahili under the `+0.05` margin (and near the `0.298` real-speech floor), whereas 4,000 violates Swahili retention in both seeds for an incremental `+28–39` `q` tokens. However, it remains fragile because (i) Swahili at 3,000 is already `+0.032–0.045` (close to `0.05`), (ii) `sˤ` and Czech at 3,000 are not yet shown, and (iii) in a joint run, splitting donor slots with French changes the Kabyle-exposure-to-replay-step ratio.

**Single additional reading that would settle 3,000 vs 4,000 (on the current recipe):**
- **The paired parent-language table (`paired_recognition.py`) at step 3,000 and step 4,000 against anchor EMA (plus 4,000 vs 3,000) on existing `K0X`/`K0Xb` checkpoints** (ideally alongside `sˤ` at 3,000 from the same saved checkpoints). Retention is the blocking gate: if paired CIs confirm 4,000 reliably exceeds `+0.05` on Swahili while 3,000 stays credibly below `+0.05` (with `cs/en/it` flat), 4,000 is ruled out on fixed 3,000-row replay regardless of `q`; if 3,000's CI already overlaps `0.05` or matches 4,000, step reduction alone is insufficient and replay must change.

---

### 2. Swahili regression: ranked causes and cheapest discriminating checks

The pattern to explain is **monotonic growth with steps** (`+0.032/+0.045` at 3k → `+0.079/+0.070` at 4k in both seeds), **strong language asymmetry** (Swahili `+0.075`, Czech `+0.041/+0.009`, Italian `+0.017/+0.020`, English `+0.003/+0.008`), and **intact stopping** (`12, 10` vs anchor `10`). Ranked from most to least plausible:

1. **Swahili's share, speaker diversity, or duration/corpus profile in the 3,000-row replay pool (likely interacting with Cause #2).**
   - *Why #1*: A sharp asymmetry across the 7 parent languages is most directly explained by an asymmetry inside the replay pool itself—e.g., if Swahili has fewer rows, fewer speakers, noisier Common Voice clips, or skewed durations than English/Italian, it receives less effective gradient protection and overfits its replay slice first as steps climb.
   - *Cheapest check (0 GPU, manifest/table audit)*: Tabulate per-language row count, total hours, speaker count, duration quantiles, and source corpus in the fixed 3,000-row replay manifest across all 7 languages, and check whether Swahili (and Czech) sit at the bottom of row/speaker diversity or at an extreme of duration/source—and inspect the 3 uncalibrated languages from existing parent tables.

2. **Replay re-read / pool exhaustion as steps double (4,000 steps ≈ 16,000 replay draws ≈ 5.3 passes over 3,000 rows vs 2.7 at 2,000).**
   - *Why #2*: Explains the smooth, seed-consistent climb from 2k → 3k → 4k. By itself it predicts some drift across multiple languages rather than Swahili alone, which is why it most plausibly acts as the *step-dependent driver* amplified by Swahili's thinner replay coverage (#1).
   - *Cheapest check (0 new training)*: Read **Swahili PER at 2,000 and 4,000 in Block F2 (French donor, already running)** alongside `K0L`/`K0Lb` (2k) and `A0` (2k). If Swahili degrades by a similar `+0.06–0.08` at 4,000 under *French* (a completely different donor), the cause is donor-agnostic replay staleness/steps. (Optionally, scoring ~24 Swahili rows drawn *from inside* the 3,000-row replay pool on existing `K0X@4k` weights—~2 min GPU—directly separates replay memorisation from general drift.)

3. **Phonological and/or Common Voice domain interference between Kabyle and Swahili.**
   - *Why #3*: Both have Common Voice rows (shared crowdsourced acoustic/channel signature) and overlapping/neighboring phonetic space. Extended Kabyle updates could pull Common-Voice-like Swahili acoustic or phonetic representations toward Kabyle consonants (`q, ħ, ʕ, zˤ, sˤ` or shared stops/fricatives).
   - *Cheapest check (0 GPU on existing tables + F2 comparison)*:
     - Compute the **phone-level confusion matrix** (substitutions vs insertions/deletions) on existing Swahili recognition outputs (anchor vs 3k vs 4k) to see if the `+0.075` error concentrates on specific phones shared with or adjacent to Kabyle contrasts.
     - Compare Swahili PER in **`A0` (2k, `q, ħ, ʕ` excluded)** vs **`K0L`/`K0Lb` (2k, full Kabyle)** and against **F2 (French@4k)** once ready: if F2 preserves Swahili at 4,000 while N2 degrades it, Kabyle–Swahili interference is confirmed.

4. **Recogniser artefact / calibration sensitivity (note anchor EMA `0.261` is *below* the real-speech floor `0.298`).**
   - *Why #4*: Because the recogniser scores clean anchor synthesis better than real Common Voice Swahili, a benign shift in voice timbre, prosody, or recording-like coloration inherited from Kabyle Common Voice could raise ASR error without true phonetic loss—or 2–3 outlier sentences out of 24 could dominate the mean. Unlikely to explain the full, clean 3k→4k climb in both seeds, but can inflate its apparent size.
   - *Cheapest check (0 GPU)*: Inspect the **per-sentence paired error distribution** (`paired_recognition.py`) across the 24 Swahili sentences to check for outliers/duration anomalies, and **spot-listen** to the top 5–8 highest-delta Swahili pairs (anchor vs `K0X@4k` from existing WAVs) to confirm whether the errors are audible phonetic corruptions vs acoustic/recogniser artefacts.

5. **EMA window (smoothing lag or drift).**
   - *Why #5*: Least plausible. EMA lags raw weights toward earlier steps (closer to anchor), which would dampen rather than manufacture a monotonic `+0.075` regression at 4,000; and in 14.1(d), raw and EMA parent PER agreed within `±0.013` across all arms.
   - *Cheapest check (~2–6 min GPU, 0 training)*: Generate and score the **RAW weights** Swahili/parent panel from the already-saved `K0X` and `K0Xb` step-4,000 checkpoints. If raw at 4,000 shows the same `~0.33–0.34` Swahili PER, EMA is ruled out immediately.

---

### 3. Minimal, pre-registrable experiment to test targeted replay

**Could targeted phonetic replay or better selection preserve parents without more steps?**
Plausibly yes *if* Causes #1 or #3 dominate (rebalancing Swahili's share/diversity or targeting high-confusion phones increases gradient protection per replay draw at fixed step count). If Cause #2 dominates (the pool is simply too small for 16,000 draws), expanding the pool uniformly solves it without targeting complexity.

**Experiment: Block R1 (3-condition comparison, 2 new arms + reused `K0X`/`K0Xb` baseline)**

- **Arms (2 seeds each, matching `K0X` and `K0Xb` seeds for paired control):**
  1. **`R0` (Reused baseline — 0 new training):** Existing `K0X` and `K0Xb` (3,000-row default replay pool), read at **step 3,000** (*"fewer steps"* benchmark, `R0@3k`) and **step 4,000** (*failing baseline*, `R0@4k`).
  2. **`R_more` ("more replay rows", untargeted):** Identical recipe to `K0X`/`K0Xb` for 4,000 steps, except `--max-replay-rows 16000` (matching 16,000 replay draws ≈ 1 pass instead of ~5.3 passes) drawn by the **exact same default untargeted sampler/language mix** as `R0`.
  3. **`R_targ` ("better-chosen replay rows", fixed 3,000-row budget):** Identical recipe to `K0X`/`K0Xb` for 4,000 steps with `--max-replay-rows 3000` held constant, but the 3,000 rows are selected by a **frozen, deterministic targeting rule** defined from the Q2 manifest/confusion audit before queueing: equal per-language floor (ensuring Swahili and Czech are not under-represented; e.g., uniform 1/7th share or 2× baseline Swahili share up to a fixed cap), maximum speaker coverage, and priority for rows containing the high-delta phones identified in Q2.
- **Held fixed:** Parent checkpoint (`W2-HYBRID` EMA), Kabyle donor manifest, training seeds (`K0X`, `K0Xb`), batch size and 50/50 donor:replay batch ratio, plain flow-matching loss (`--twin-weight 0`), optimizer/LR/EMA schedule, step count (`4,000`, saved at `3,000` and `4,000`), EMA evaluation weights, and pinned panels/recognisers.
- **Measurements (EMA weights, step 4,000 primary; both seeds):**
  - *Retention (paired via `paired_recognition.py`)*: Swahili PER delta vs anchor EMA (`Δ_sw`) and paired reduction vs `R0@4k`; guardrail deltas for `cs, en, it` vs anchor; parent cap count vs anchor.
  - *Acquisition*: `zˤ` gated verdict (`joint ≥ 100`, twin OK); `q` marked+decoded count (paired vs `R0@4k` and `R0@3k`) and plain `k` twin; `sˤ` joint at 4,000.
- **Pre-registered decision rule:**
  Define **PASS(arm@4k)** in **both seeds** as: (a) Swahili `Δ_sw ≤ +0.05` vs anchor AND paired improvement over `R0@4k` `≥ 0.025` with 95% CI excluding 0; (b) `cs, en, it` each `Δ ≤ +0.05` vs anchor and cap count not worse (`≤ anchor + 2` per calibrated language); (c) `zˤ` ACQUIRED with intact twin, and `q` retains the 4k advantage over `R0@3k` (no significant drop vs `R0@4k`, `k` twin intact).
  - If **`R_more` PASSES** → adopt larger untargeted replay (`R_more`) at 4,000 steps (even if `R_targ` also passes, prefer untargeted expansion by parsimony unless `R_targ` beats `R_more` on Swahili by `≥ 0.02` with CI excluding 0 and zero cost elsewhere).
  - If **`R_more` FAILS** Swahili retention and **`R_targ` PASSES** in both seeds → adopt targeted replay (`R_targ`) at 4,000 steps.
  - If **both `R_more` and `R_targ` FAIL** (or seeds split) → do not adopt targeted replay; fall back to **"fewer steps" (`R0@3k`)** or redesign replay batch fraction rather than row selection.
- **Expected GPU time:**
  - Training: 2 new arms × 2 seeds × 4,000 steps (`42–80 min`) = **168–320 min (2.8–5.3 GPU-h)**.
  - Evaluation (step 4,000 EMA: parent + `zˤ` + `q` + `sˤ` = 4 panels × 4 checkpoints = 16 panels × `2–6 min`) = **32–96 min (0.5–1.6 GPU-h)** (plus ~4 min if `sˤ` is added to `R0@3k`).
  - **Total: ~3.3–6.9 GPU-hours** (~1.7–3.5 h wall-clock split across two workers).
- **What result would make me NOT adopt targeted replay:**
  1. `R_more` already passes retention and acquisition (pool size alone fixes Swahili, making phonetic targeting unnecessary engineering risk);
  2. `R_targ` fails to bring Swahili below `+0.05` or fails to beat `R0@4k` by `≥ 0.025` (CI excluding 0) in either seed;
  3. Whack-a-mole regression: `R_targ` rescues Swahili only by pushing `cs`, `en`, or `it` above `+0.05` or degrading stopping; or
  4. `R_targ` forfeits Kabyle acquisition (`zˤ` gate fails, or `q` falls back toward `R0@3k`, erasing the reason to run past 3,000 steps).

---

### 4. Raw against EMA (14.1): forking rule, export rule, and missing measurements

Because raw vs EMA reverses direction across arms and seeds on short continuations (`K0L` EMA loses 22 `zˤ` joint tokens, loses plain `k`, and worsens stopping `20 vs 9`; `K0Lb` EMA gains 9 `zˤ` tokens and `-0.013` calibrated PER; `AB6n` and `B6d` gain on EMA; anchor G1 EMA vastly improves stopping `10 vs 34` and halves spurious `q` marks `39 vs 78`), neither weight set can be picked by a blanket heuristic or cherry-picked per metric.

**Right rule for the next generation:**
- **Weights to fork from (initialization):** Keep a **fixed, auditable convention—fork from the exported weights of the parent generation (EMA for G1)** across all arms of an experiment block. G1's EMA is strictly safer at step 0 (far better stopping, half the spurious marks, same PER), and keeping the parent weights constant prevents confounding comparisons. Do not switch to raw-forking unless a controlled fork-ablation shows raw initialization beats EMA downstream.
- **Weights to export (candidate selection):** Evaluate **both raw and EMA** of the candidate checkpoint(s) on the **complete** registered gate suite (never mix raw on one language and EMA on another):
  1. **Hard-gate filter**: A weight set is eligible only if it passes all acquisition, twin, retention (`≤ +0.05`), and stopping gates across seeds. If only one weight set passes all gates, export it.
  2. **Pre-registered tie-breaker if both pass**: Prioritize **stopping and parent-retention safety** first (paired cap counts and calibrated PER, given stopping failures are severe release defects), then donor acquisition/twin balance. If paired differences are statistically null (`p ≥ 0.01` / CI spans 0), default to **EMA** for consistency with G1.

**Measurements still missing to decide:**
1. **Already owed from 14.1**: (a) Gated pass/fail verdicts per arm on both raw and EMA (`verdicts.py`, rule f); (b) the **French raw vs EMA** paired comparison (rule c); and (c) **calibrated identity** (finding 07).
2. **Raw vs EMA at the actual operating regime (3,000–4,000 steps)**: N2 only read EMA; F2 reads EMA parent only at 4,000. Generating raw parent + Kabyle panels on existing `K0X`/`K0Xb` 3k/4k checkpoints (and EMA parent at 2k/3k in F2) is needed to see whether `K0L`'s 2,000-step EMA reversal was an early-step EMA-lag transient that vanishes by 3k–4k steps or persists.
3. **A direct fork-ablation (never measured)**: Continuing one matched arm from raw vs EMA parent weights (e.g., `A0` raw vs `A0` EMA into `A0B0`, or G1 raw vs G1 EMA) to test whether parent weight smoothing affects downstream convergence, acquisition, or stopping.

---

### 5. Block F2 (section 17): is the five-row table sufficient for a JOINT Kabyle + French run?

**No.** Even before its tables exist, four gaps make the five-row decision table insufficient to pick a step count for a joint G2 run:

1. **Step 3,000 is absent from F2's generations and decision table.** Rule 4 only branches on `t = 2,000` and `t = 4,000`. Given N2 (Kabyle splits at 2,000 on EMA, passes at 3,000 with Swahili `< +0.05`, and fails Swahili at 4,000), if F2 lands in **Row 3** (admissible at 2,000, fails at 4,000—very likely if Swahili also regresses at 4,000 or French degrades), the table locks you at `2,000` (too short for Kabyle) without ever reading the one candidate step (`3,000`) that could work for both. Conversely, **Row 4** (admissible at 4,000 under French) still does not authorize a 4,000-step joint run while Kabyle fails Swahili at 4,000.
2. **Weight-basis mismatch (RAW in F2 vs EMA in N2).** Rule 4 decides admissibility on **RAW** weights (with EMA parent only generated at 4,000), whereas N2's Kabyle acquisition and Swahili regression were measured on **EMA** weights. A joint G2 release exports one weight set; combining an EMA Kabyle curve with a RAW French curve cannot validate a single checkpoint.
3. **Single-donor exposure does not map 1:1 to a joint run.** F2 devotes 100% of donor slots to French (4,000 steps = 16,000 French draws ≈ 22 passes). In a 50%-replay joint run, splitting donor slots 50/50 between Kabyle and French halves each language's exposure per total step: 3,000 total steps gives Kabyle only 1,500 donor-equivalent steps (below its 2,000–3,000 acquisition knee), while giving Kabyle 3,000 donor-equivalent steps requires ~6,000 total steps (compounding replay re-reads and Swahili drift).
4. **Rule 3 lacks paired uncertainty and cross-block attribution.** Parent retention uses a point cutoff (`≤ +0.05`) without paired CIs, and nothing in Rule 4 compares F2's Swahili slope to N2's.

**What must be added to the READING (without modifying the running training jobs):**
Because F2 already saves checkpoints at `500, 1000, 2000, 3000, 4000` with both raw and EMA weights, all additions are readout/analysis only:
- **Generate and score the already-saved step-3,000 checkpoints** (`FX3`, `FX3b`) on both the French and parent-language panels (EMA and raw, explicitly labelled as an exploratory/amended readout under Rule 0) so F2 and N2 share the `2,000 / 3,000 / 4,000` grid.
- **Complete the EMA readout for weight parity**: add the **EMA parent-language panel at step 2,000 (and 3,000)** (EMA French at 2k/4k and EMA parent at 4k are already scheduled) so both raw and EMA have a full 2k/3k/4k French + parent trajectory directly comparable to N2.
- **Add paired parent-language CIs (`paired_recognition.py`) and a direct Swahili comparison against N2**: report sentence-paired 95% CIs vs anchor EMA for `cs, en, it, sw` at 2k/3k/4k (raw and EMA) and compare F2's Swahili delta directly against N2's at matching steps—this discriminates replay-driven vs Kabyle-specific Swahili loss for free.
- **Report the F2 curve on two axes—*donor draws/passes* and *total replay passes***—so the reading actually informs joint batch-mixing ratios (e.g., weighting Kabyle higher than French per step if French saturates early while Kabyle needs more draws), and flag the **cross-worker split** (`FX3` worker 1 vs `FX3b` worker 2) explicitly if seeds fall in Row 5.

---

### 6. Minimum effective supervised dose

The existing evidence shows that minimum effective supervised dose is not a single universal step or hour threshold, but instead reflects an interaction between **exposure per unique donor row** and **phonetic novelty relative to the 7-language anchor**: on French—which shares most of its inventory with anchor languages—1 h was acquired by 500 steps (~8.5 passes) and degraded across all four arms by 1,000 steps (~17 passes), whereas the 3 h arm (`722` rows, `2.92 h`) only reaches ~17 passes near step 3,000 (~22 passes at 4,000); by contrast, Kabyle (`~3,000` rows) introduces genuinely unseen contrasts (`zˤ, sˤ, q`) and requires `3,000` steps (~4 passes) for a two-seed EMA pass on `zˤ` while `q` is still climbing at 4,000 steps and below half of real speech. What this evidence does *not* say is how much of that gap comes from dataset size/diversity, per-phone token density (how often `q` or `zˤ` actually occurs in the 3,000 rows), passes-per-row overfitting, or intrinsic articulatory distance, because French has only been read at 1 h (≤1,000 steps) and Kabyle has only been trained at one fixed 3,000-row size—leaving language, corpus size, and repetition rate completely confounded. The next cheapest test has two immediate steps: first, read the already-running 3 h French curve (Block F2) across 500–4,000 steps at zero training cost to see whether French degradation shifts from step 1,000 to ~3,000 (confirming a ~15–17 pass ceiling rather than a fixed step limit); second, run one minimal Kabyle **donor-size titration** (comparing a 1,000-row random subset vs a 1,000-row `q`/emphatic-enriched subset against the existing 3,000-row `K0X` curve over 2,000–3,000 steps, ~21–40 min GPU per arm on matched seeds with replay fixed), which cleanly separates unique row/speaker diversity from target-phone exposure count.
