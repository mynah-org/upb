Confirmed: saw `===== END OF BUNDLE (confirm you saw this marker) =====`. Review is read-only against commit `beecfd5` using the provided bundle; unbundled internals (`upbn/acquire3.py` after L140, donor manifest row counts) are flagged explicitly where code verification is required before queueing.

---

### Most Critical Findings First (Cross-Cutting Blockers)

1. **[BLOCKER] Three of four decision rules require exceeding real human speech on joint `zˤ` (ceiling-impossible) and omit the unsaturated metrics (`q`, `sˤ`).**
   - Evidence: `NIGHT_READOUT.md` §34 (`real speech` joint `zˤ = 121/150`, `K0L = 108`, `K0Lb = 92`; `q = 0.965` vs `0.492/0.479`; `sˤ = 39` vs `23/22`); `docs/SUPERVISED_TRACK.md` §16 Rules 2, 3, 4.
   - `K0L` (108) sits only 13 tokens below real speech (121). Requiring `> 108 + 18` (**≥ 127**) means:
     - **`K0W` Rule 3** ("above `K0L` and `K0Lb` BOTH by more than 18") **cannot pass without beating real speech by 6 tokens**, and has no `q`, `sˤ`, or degradation branch. Even hitting human perfection (`zˤ = 121`, `q = 0.96`, `sˤ = 39`) yields "not shown".
     - **`K0X` Rule 2** ("still rising = step 4,000 above step 2,000 by > 18") calls hitting real speech (`108 → 121`, +13) **"FLAT"** and has no curve rule for `q` or `sˤ`.
     - **`T6L` Rule 4**'s `zˤ` branch is likewise unreachable (`≥ 127`), forcing the entire verdict onto `d'` (which is itself statistically broken below).

2. **[BLOCKER] Block N2's RAW-weight readout plan directly contradicts §14.1 Rule (e) and puts 5.8 of 9 GPU-hours at waste risk.**
   - Evidence: `docs/SUPERVISED_TRACK.md` §14.1 Rule (e) ("If nothing is flagged ... **later readouts use EMA** (the fork and export weights)") and Rule (b) (if flagged, re-state on EMA) vs §16 ("Readouts on EMA AND raw weights only if section 14.1 reports 'EMA CHANGES THE READING' for an arm of the same length; **otherwise on raw weights**").
   - In **both** outcomes of §14.1, later readouts are mandated to use **EMA**—and all key Track S partners (`G1`, `K0`, `K0b`, `K0L`, `K0Lb`, `AB6n`, `B6d`) are *already* getting EMA readouts in §14.1. Moreover, "for an arm of the same length" creates a loophole excluding 4,000-step `K0X` (absent from §14.1).

3. **[BLOCKER] `T6L` is not "equal exposure", breaches the §14 / §35 rev-6 moratorium, and tests an already-disqualified recipe.**
   - Evidence: `NIGHT_READOUT.md` §30.4(7), §31.4(1)(c), §35 ("No further GPU time goes to revision 6 before [plain A→B] is pre-registered and reviewed"); `docs/SUPERVISED_TRACK.md` §14, §16; `upbn/acquire3.py` L91–97.

4. **[BLOCKER] `AB0` cannot answer plain sequential retention (rev-5 twin parent `A`) and falls into an `[86, 107]` indecisive dead zone.**
   - Evidence: `NIGHT_READOUT.md` §35 (asked for plain A→B, 2,000 steps each; `A` already has `q = 30/110 = 0.273`; `AB = 89`, `AB6n = 104`, `A = 110`); `docs/SUPERVISED_TRACK.md` §16 Rule 1.

---

### 1. Arm-by-Arm Audit (GPU Value, Matchedness, Confounds)

#### `T6L` — **[BLOCKER: DROP]**
- **GPU value**: Lowest in the block (~2.2 GPU-hours to re-confirm a known leak of unanchored `--twin-detach` from the anchor, while violating §14 and §35's moratorium on rev-6 work).
- **Not "equal exposure" to `K0L`/`K0Lb`**:
  - Per `upbn/acquire3.py` docstring & L90–96 and `NIGHT_READOUT.md` §31.4(1)(c), `--twin-weight 1` activates `--contrast-batch 4` (4 extra rows/step specifically drawn from rows containing target segments). With `--batch-size 8 --donor-share 0.5`, `K0L` sees **4 Kabyle rows/step** (8,000 draws); `T6L` sees **4 main + 4 targeted contrast = up to 8 Kabyle rows/step** (16,000 draws).
  - Mathematically, `--twin-detach` stops gradient through `L_twin`, leaving $\mathbf{1}[L_{\text{true}} > \mathrm{sg}(L_{\text{twin}}) - m]\nabla_\theta L_{\text{true}}$ on the top 25% edit-sensitive frames—i.e., extra targeted positive supervision gated by margin. Any win over `K0L` remains completely confounded between contrastive gating and 2× targeted exposure.
- **Not matched to rev-5 seen arm OR to `B6d`/`AB6n`**:
  - vs rev-5 seen arm (1,000 steps, full-frame repulsive twin): changes both steps (1k→2k) and objective (rev-5→rev-6 detached 25% frames). Does not test readout §31.4 M1.
  - vs `B6d`/`AB6n` (1,000 steps, B's rows excluding emphatics, `--twin-pairs q:k,ħ:h`): changes steps (1k→2k), donor pool (B-only→all Kabyle), and twin pairs (2→7 default pairs `q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r`), diluting the 4-row `contrast_batch` across 7 segment classes.
- **Unanchored leak risk**: `B6d` already failed plain-`k` (`29/73` judged `q`, `d' = 0.85`) when starting from the anchor with `--twin-detach` and `--twin-keep-weight 0`. Applying the same unanchored detached loss across all 7 pairs also risks `plain z → zˤ` and `plain h → ħ` leaks—neither of which is gated in §16 Rule 4 (which checks only `plain k`).
- **Missing flag check (`NOTE`)**: §16 preamble omits `--max-donor-rows 3000` (argparse default in `upbn/acquire3.py` L77 is `0`); `T6L`'s spec must explicitly pin `3000` if ever run.

#### `AB0` — **[BLOCKER: REPLACE WITH PLAIN `A0 → A0B0`]**
- **Does twin-trained parent `A` make "plain second stage" uninterpretable? YES, for Track R/S.**
  - `A` was trained with rev-5 repulsive twin loss (`--twin-weight 1.0`, `q:k,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r`, 1,000 steps), producing aggressive emphatic marking (`135` vs plain `K0` `105` and even 2,000-step `K0L` `121`, `NIGHT_READOUT.md` §34–35) and likely distorted `k/ɡ` geometry (unmeasured: `A`'s full `q` panel is `—`). Retention of a contrastively carved representation says nothing about whether a *plainly* acquired `A0` survives a plain stage B (the question §35 explicitly demanded: "A then B without any twin term, 2,000 steps each").
  - **Stage-1 `q` contamination**: `A` only excluded `'ħ,ʕ'`, NOT `q`, and trained `q:k` with twin weight 1.0—so `A` starts stage 2 already at `q = 30/110` (`0.273`, §35). Rule 1 declares "second stage happened" at `q ≥ 0.32` (a tiny +0.05 creep from an already-trained segment) while **never gating `ħ`**, the only B segment excluded from `A`!
  - **Confounded even as a narrow stage-2 ablation against `AB`/`AB6n`/`AB6`**:
    1. `AB`/`AB6n`/`AB6` had `--twin-weight 1.0` → extra 4 targeted B rows/step (`contrast_batch`). `AB0` (`--twin-weight 0`) receives less B exposure and fewer B updates, confounding lower forgetting with weaker B learning (cf. `AB6` vs `AB6n` in §35: higher `zˤ` 122 vs 104 paired with lower `q` 0.410 vs 0.721).
    2. `A` and `AB` lack full `q`-panel readouts (`NIGHT_READOUT.md` §35), and `A`, `AB`, `AB6` are absent from §14.1's EMA table.
    3. `AB0` forks from `--parent-weights raw` (matching `AB`/`AB6n`, diverging from Track S's EMA fork contract). Verify `--max-donor-rows` matches `AB`/`AB6n` (omitted from §16 preamble; default is `0`) and `--allow-existing-language` is passed (`upbn/acquire3.py` L70).
  - **Indecisive dead zone**: With `AB = 89`, `AB6n = 104`, `A = 110`, any `AB0` score in **`[86, 107]`** is within 18 tokens of **both** `AB` and `AB6n` (`[92, 107]` is also within 18 of `A`!). That swallows most of prediction (i)'s `70–99`. Worse, `AB0 = 95` is labelled "PARTIAL" while `AB6n = 104` is "RETAINED" despite a 9-token gap Rule 1 itself calls indecisive.
- **Verdict on chain**: A **fully plain chain** (`A0` plain 2,000 steps from `G1-EMA` → `A0B0` plain from `A0-EMA`) is needed *instead of* `AB0`, not merely in addition. (Before running `A0`, check on CPU how many rows survive `--exclude-donor-segments 'q,ħ,ʕ'` vs `'ħ,ʕ'`; if `q` can be excluded without starving the pool, exclude it for a clean split; otherwise gate `ħ` acquisition explicitly in stage 2.)

#### `K0W` — **[BLOCKER: HOLD FOR CPU MANIFEST AUDIT + FIX RULE]**
- **Missing prerequisite (`BLOCKER`)**: Neither §9–16 nor §30–35 reports the total admitted Kabyle row count. If the manifest has only ~3,500–5,000 rows, `--max-donor-rows 100000` vs `3000` is a weak or near-null contrast (~2.0 vs 2.67 passes over 2,000 steps) not worth ~2 GPU-hours.
- **Unverified sampling confound (`BLOCKER`, inspect `upbn/acquire3.py` > L140)**: If `--max-donor-rows 3000` slices the *first* 3,000 manifest rows rather than a seeded random subset, `K0W` confounds unique-row count with speaker set, utterance-duration distribution (which directly shifts stopping, §14 item 3), and target-segment frequency (`zˤ, sˤ, q, ħ` density).
- **Weak treatment contrast at 2,000 steps (`SHOULD FIX`)**: Even if the pool has ≥ 10,000 rows, 2,000 steps = 8,000 donor draws = **2.67 passes** over 3,000 rows vs **1.0 pass** over 8,000 rows—far milder repetition than French `FR1` (17 passes). Unique rows matter most if 3,000 rows overfits/plateaus at 4,000 steps (5.33 passes). Run `K0X` first; test `K0W` only if the pool is ≥ 2–3× larger than 3,000 and preferably at the step count where repetition binds.
- **Single-seed / worker mismatch (`NOTE`)**: Uses seed `20261209` on worker 2 (`K0L` worker 2, `K0Lb` worker 1); once dataset size changes, batch draws diverge from step 1 anyway, so it is a single-seed arm with a ceiling-impossible Rule 3 (`≥ 127`).

#### `K0X` — **[SHOULD FIX (HIGHEST-VALUE ARM ONCE FIXED)]**
- **GPU value**: Testing whether plain supervision plateaus or climbs from 2,000→4,000 steps on `q` (0.49 vs 0.965), `sˤ` (23 vs 39), and `zˤ` marking (121 vs 139) directly informs the §14 Track S/C criterion—**if** paired with a second seed (`K0Xb`) and fixed rules/panels.
- **Missing parent-language stopping curve (`BLOCKER` for its stated question)**: §16 asks for `"stopping against steps"`, yet runs the parent-language panel **only at step 4,000** (steps 1k/2k/3k run only `zˤ` and `q`). Per `NIGHT_READOUT.md` §31.4(3)(a) and §34, `K0L`/`K0Lb` are already at `0/304` cap on Kabyle `zˤ/sˤ/ħ` while showing `9` and `6/188` on parent languages. Without parent-language panels at steps 2k and 3k (and EMA weights), there is no stopping curve.
- **Wasted re-evaluation & cross-worker mismatch (`SHOULD FIX`)**:
  - `K0L` ran on **worker 2** (§14.1 table), while `K0X` is placed on **worker 1** (§16). Move `K0X` to worker 2 (same GPU/stack as `K0L`).
  - Evaluating `zˤ` and full `q` at steps 1,000 and 2,000 burns ~1.5 GPU-hours duplicating `K0` (whose full `q` `K0-RAW-QX` is running in §14.1) and `K0L`. Run a 2-second CPU weight-diff check at step 2,000 against `K0L` first; skip 1k/2k generation if weights match.
- **Replay-pool repetition confound (`NOTE`)**: At 4,000 steps with `--max-replay-rows 3000`, replay also hits 5.33 passes (~428 rows/language across 7 languages). Record replay dev loss per language to separate donor exposure from replay memorization.
- **Flag verification (`NOTE`)**: Explicitly pass `--max-donor-rows 3000` (default `0`) and `--save-every 1000,2000,3000,4000` (default `"250,500,1000"`, `upbn/acquire3.py` L128).

---

### 2. Rules Decidability & Threshold Defensibility

1. **The 18-token margin on joint `zˤ` (`150` tokens) — [BLOCKER]:**
   - **Too narrow for single-seed between-arm comparisons**: Empirical single-arm SD pooled across all existing multi-seed replicates in the bundle—seen arm `112/100/118` (§9, $df=2$, SS = 168), `K0/K0b` `85/72` (§34, $df=1$, SS = 84.5), `K0L/K0Lb` `108/92` (§34, $df=1$, SS = 128)—is $\hat\sigma = \sqrt{380.5/4} = \mathbf{9.75}$ **tokens**. Two independent single-seed arms therefore differ with $\text{SD} \approx \sqrt{2}\times 9.75 = \mathbf{13.8}$ **tokens** (normal 95% threshold $\pm 27$, wider with $t_4$). Eighteen tokens is only $1.30\,\sigma$ (~19% two-sided false-positive rate).
   - **Simultaneously too wide above `K0L` (108)**: Real speech is `121`, so `+18` (`≥ 127`) has **0% power** up to human ceiling.
   - **Fix**: Replace raw single-seed `+18` count gates with (a) paired McNemar / paired-item bootstrap intervals on common non-capped items (closing §31.4 item 5), (b) reporting `q` recall / Youden's $J$ and `sˤ` alongside `zˤ` marking, and (c) requiring **two seeds** before any comparative claim (as §14 already demands).

2. **The `d' + 0.5` bar and `plain k decoded k ≥ 45` gate (`T6L` Rule 4) — [BLOCKER]:**
   - **`d'` is undefined at `0/73` false alarms** ($\Phi^{-1}(0) = -\infty$) with no continuity correction specified.
   - **Dominated by 1–2 tokens of `plain k` noise**: At `K0L` ($H = 213/433 = 0.492$, $F = 2/72 = 0.0278$, $d' = 1.89$), delta-method within-panel variance is $\text{Var}(z_H) = 0.0036$ vs $\text{Var}(z_F) = 0.0919$ (**96% of variance comes from `n = 72` plain `k`!**), giving $\text{SD}(d') = 0.31$ and $\text{SD}(\Delta d') \approx \mathbf{0.44}$ (95% CI $\pm 0.86$) *before* training-seed variance. Holding `q` recall completely flat at `0.492`, moving `k → q` from `2/73` to `1/73` adds `+0.30` to `d'`, and `0/73` (with 0.5 smoothing) gives `d' = 2.45 > 2.39`—**passing `d' + 0.5` with zero `q` improvement!** Conversely, at real-speech false-alarm rate (`4/73`), `d' > 2.39` demands `q > 0.785` (+0.29 recall).
   - **Defective `plain k decoded k ≥ 45` re-imported**: `NIGHT_READOUT.md` §31.4(4) already showed real speech (`47/73`) fails `≥ 45` ~25% of the time and `K0Lb` (`44/73`) missed it by 1 token, forcing the §13.1 amendment. Rule 4 omits that amendment and labels a `44/73` arm "acquiring at the twins' cost, as `B6d`".
   - **Fix**: Keep the `plain k judged q ≤ 4/73` gate (with real-speech interval), compare `plain k decoded k` against real speech (`47/73`) via interval rather than hard `45`, and once twin gates pass, compare **`q` recall** (434 tokens, SE = 0.024) and **Youden's $J = H - F$** (bounded, finite at 0, shifts only 0.014 per `k` token).

3. **`K0X` same-seed replication check at step 2,000 — [BLOCKER (conceptual) / SHOULD FIX (code check)]:**
   - **Code check from bundle (`upbn/train.py`, `upbn/acquire3.py`)**:
     - `lr_factor` uses `min_ratio + (1 - min_ratio) * 0.5 * (1 + cos(pi * progress))`. Because `acquire3.py` L121 defaults to `--lr-min-ratio 1.0`, `1 - min_ratio = 0.0`, so LR is constant (`warm * 1.0`) and **independent of `--steps`**.
     - `ema_decay_at(step, decay) = min(decay, (1 + step)/(10 + step))` is **independent of `--steps`**.
     - **Unbundled code to verify (`acquire3.py` > L140)**: confirm neither `--steps` nor `--save-every` alters RNG consumption (e.g., no upfront `steps`-length index pre-generation, no RNG calls during checkpoint save), confirm `--eval-every` matches `K0L`, and note whether `torch.use_deterministic_algorithms` is enabled.
   - **Expected behavior**: On the same worker with deterministic kernels, **bitwise** replication is expected; across different workers (`K0L` worker 2 vs `K0X` worker 1) or nondeterministic CUDA atomics, floating-point drift can accumulate over 2,000 steps into either near-replication or chaotic divergence.
   - **Why Rule 2 is invalid**: A same-seed constant-LR rerun checks **software/GPU determinism**, NOT between-seed noise. Passing within 18 gives zero validation of the 18-token margin (already breached/tied by empirical seed differences of 13–18 tokens); failing by > 18 indicates a bug, cross-worker mismatch, or chaotic raw-weight instability—and Rule 2 leaves unspecified what happens to all four arms' verdicts if it fails.

4. **Result patterns that leave the question open:**
   - `AB0`: `zˤ ∈ [86, 107]` (indecisive vs both `AB` and `AB6n`); `q < 0.32` (disqualified); `q ∈ [0.32, 0.45]` with high `zˤ` and unacquired `ħ` (confounded retention–acquisition tradeoff); any outcome (still says nothing about plain `A0 → B0`).
   - `K0X`: step 4k `zˤ ∈ [109, 126]` (called "FLAT" even at real speech `121` or large `q`/`sˤ` gains); stopping (no parent-language curve at 1k/2k/3k).
   - `K0W`: `zˤ ≤ 126` (always "not shown", even at human ceiling or big `q`/`sˤ` gains); `K0W < K0L` (no rule branch); small total manifest (null contrast).
   - `T6L`: win on `d'` (confounded with 2× targeted exposure or `0–1/73` false-alarm noise); fail `k → q > 4` (only repeats `B6d`, leaves rev-5 and anchored rev-6 untested); fail `decoded k = 44/73` (false alarm of defective gate).

---

### 3. Falsifiability & Rescue-Proofness of Predictions

- **Prediction (ii) (`K0X`) — [BLOCKER: effectively unfalsifiable & cherry-pickable]**:
  - `"step 4,000 FLAT or rising by less than 25"` accepts `[step2k − 18, step2k + 24]` = **`[90, 132]`** (11 tokens above real speech!). Only a >18-token collapse falsifies it.
  - `"generations at the cap do not fall with steps"` names no panel: Kabyle `zˤ/sˤ/ħ` is already `0/304` (mathematically cannot fall!), while parent-language cap is unmeasured at 1k/2k/3k on `K0X` and already fell from `K0` (22) to `K0L` (9).
- **Prediction (iii) (`K0W`) — [SHOULD FIX: one-sided unfalsifiable]**:
  - `"within 18 of K0L"` (`[90, 126]`) cannot fail upward without beating real speech (`121`) by 6 tokens, and predicts nothing on `q` or `sˤ`.
- **Prediction (i) (`AB0`) — [SHOULD FIX]**:
  - Numeric and falsifiable as a conjunction (`zˤ ∈ [70, 99]`, `q ∈ [0.32, 0.50)`, `plain h ≥ 12/31`), but `86–99` lets the prediction "HOLD" ("below `AB6n`") while Rule 1 calls the difference to `AB6n` indecisive, and omits `ħ`.
- **Prediction (iv) (`T6L`) — [NOTE]**:
  - Most genuinely falsifiable (`q > 0.6`, `plain k judged q > 4`), though `zˤ` upper bound (`126`) exceeds real speech, `d'` is undefined at `0/73`, and `plain z`/`plain h` are unpredicted.

---

### 4. What Is Missing & Recommended 3-Arm Cut / Reorder

What actually changes the Track S vs Track C/R decision (per §14 and §35) at ~8–9 GPU-hours:
1. **Second seed of the 4,000-step plain curve (`K0Xb`, seed `20261210`)**: `K0Lb` (`92`) is the seed that missed `zˤ ≥ 100` (§34) and still has 29 tokens of headroom below real speech. Two seeds at 2k → 3k → 4k establish whether plain supervision plateaus on `q`/`sˤ`/`zˤ` marking (triggering §14's Condition 1 for Track C) or keeps climbing cleanly (closing Track C).
2. **Stage 1 of a fully plain sequential chain (`A0`, plain 2,000 steps from `G1-EMA`) → followed by `A0B0` once `A0` is verified**: Directly tests §35's plain sequential-retention question without rev-5 twin `A`'s confound (and avoids burning stage-2 GPU time before confirming `A0` actually acquired A).
3. **Targeted-draw plain arm (readout §30.4 #1 / §31.4 M2)**: Needed *before* any future contrastive arm so exposure and objective are separated. Can be done via CPU-built oversampled manifest (verify deduplication in `acquire3.py`) or a small rev-7 flag—do not substitute confounded `T6L` for it.
4. **Held-out composition**: Keep as an inference-only probe on promoted generations (§10 item 7); a new training arm does not resolve Track S vs C tonight.

**Recommended 3-arm cut/reorder for tonight (~3 GPU-hours training, both GPUs utilized):**
- **Cut**: `T6L` (drop), `AB0` (drop), `K0W` (hold pending CPU manifest audit and `K0X` outcome).
- **Queue (training only tonight)**:
  1. **Worker 2**: `K0X` (seed `20261209`, plain, 3,000 rows, 4,000 steps, `--save-every 2000,3000,4000`). Same worker as `K0L`.
  2. **Worker 1**: `K0Xb` (seed `20261210`, plain, 3,000 rows, 4,000 steps, `--save-every 2000,3000,4000`). Same worker as `K0Lb`.
  3. **Worker 2 (after `K0X`) or Worker 1 (after `K0Xb`)**: `A0` (plain A-only from `G1-EMA`, 2,000 steps, `--exclude-donor-segments 'q,ħ,ʕ'` if CPU count ≥ ~1,500 rows, else `'ħ,ʕ'`). Queue `A0B0` (plain B-only from `A0-EMA`, 2,000 steps, saved at 1,000/2,000) only after confirming `A0` acquires A.

---

### 5. What Must NOT Be Concluded From Block N2

1. **Nothing about plain sequential retention or Track R's need for retention losses** from `AB0` (twin-trained raw parent `A`, `q` pre-trained, no `contrast_batch` match, `ħ` ungated).
2. **Nothing separating `AB0` from `AB` (89) or `AB6n` (104)** if `AB0 ∈ [86, 107]`, nor any claim based on crossing the arbitrary 100 cutoff (`95` vs `104`).
3. **Nothing attributing a `T6L` gain to contrastive loss at "equal exposure"** (`T6L` gets up to 2× targeted Kabyle draws via `contrast_batch`), and **nothing claiming "exposure explains the rev-5 gap" or "all contrast losses fail"** if `T6L` fails (it tests unanchored rev-6 across 7 diluted pairs, not rev-5 or anchored/two-sided contrast).
4. **Nothing validating the 18-token between-arm margin** from `K0X@2000` replicating `K0L` (same-seed determinism ≠ between-seed variance).
5. **Nothing claiming plain supervision plateaued (`K0X`) or unique rows don't matter (`K0W`)** from failing `zˤ ≥ 127` (above real speech `121`) or from a manifest of unverified size.
6. **Nothing about monotonic stopping vs steps** from raw weights without parent-language panels at intermediate steps and EMA readouts.
7. **No promotion, recipe lock, or claims on unmeasured gates** (speaker similarity, cross-lingual cloning, uncalibrated languages `hi/xh/yo`, non-cap stopping metrics, or unverified alignment/common-sample bounds per §31.4 item 5).

---

### 6. Wait for Section 14.1 (Raw vs EMA), or Run Tonight?

- **Do NOT queue the 5.8 GPU-hours of RAW generation tonight.** That directly contradicts §14.1 Rule (e) and risks double-spending 5.8 GPU-hours if §14.1 flags an EMA difference (or silently producing non-export-weight numbers if §14.1 does not).
- **Split training from generation (`SHOULD FIX` / `BLOCKER` on generation)**:
  - **Training tonight is safe ONLY for the `G1-EMA`-forked plain arms (`K0X`, `K0Xb`, `A0`)**: training starts from `G1-EMA` regardless of §14.1 and saves both RAW and EMA tensors in every checkpoint (~2.5–3 GPU-hours total). Caveat: if §14.1 uncovers an EMA restart defect requiring a trainer change (§14 item 2), these checkpoints remain valid as constant-LR baselines, whereas `AB0` (forked from `A` **RAW**) would be invalidated immediately.
  - **Hold all ~5.8 GPU-hours of generation until §14.1 finishes**, then run CPU weight-diff checks (`K0X@2000` vs `K0L`, `K0Xb@2000` vs `K0Lb`) and generate **once, on EMA weights** (matching §14.1's `G1-EMA`, `K0-EMA`, `K0L-EMA`, `K0Lb-EMA`), adding RAW only if §14.1 reveals a broken EMA path.

---

### Verdict: **NO-GO** (as written)

Exact changes required before queueing:
1. **Drop `T6L`** (confounded exposure, already-disqualified unanchored `B6d` recipe, violates §14/§35 rev-6 moratorium).
2. **Replace `AB0`** with stage 1 of a fully plain chain **`A0`** (from `G1-EMA`, 2,000 steps, `--twin-weight 0`, after a CPU check of row counts excluding `'q,ħ,ʕ'` vs `'ħ,ʕ'`); gate `A0B0` on `A0` acquiring A (and gate `ħ` explicitly if `q` cannot be excluded).
3. **Hold `K0W`** until a CPU audit reports total admitted Kabyle rows, speaker/duration/segment distribution vs the 3,000-row cap, and `upbn/acquire3.py` (> L140) confirms random sampling rather than head truncation.
4. **Add `K0Xb`** (seed `20261210`, 4,000 steps, worker 1 matching `K0Lb`) alongside **`K0X`** (seed `20261209`, 4,000 steps, moved to **worker 2** matching `K0L`); explicitly pin `--max-donor-rows 3000` and `--save-every 2000,3000,4000`; verify in `upbn/acquire3.py` (> L140) that `--steps` and `--save-every` do not alter RNG.
5. **Rewrite all decision rules and predictions**:
   - Remove every `≥ 127` (`> K0L + 18`) ceiling-impossible rule; evaluate `K0X`/`K0Xb` on **`q` recall (434 tokens) and Youden's $J$**, **`sˤ`**, and **`zˤ` marking**, with paired common-sample bootstrap/McNemar intervals, alignment coverage, and both seeds required for a plateau/climb verdict.
   - Replace `K0X`'s `±18` same-seed noise-calibration claim with a CPU checkpoint weight-diff sanity check at step 2,000 (skipping 1k/2k generation if matched).
   - Add parent-language panels at steps 2,000 (if diverged from `K0L`/`K0Lb`), 3,000, and 4,000 so "stopping against steps" is actually measured; fix prediction (ii) to a tight, falsifiable numeric interval on a named panel (`q` recall and parent-language cap).
   - If any future rule uses `q` vs `k` separation, replace raw `d'` with `q` recall + Youden's $J$ under the `plain k judged q ≤ 4/73` gate, and apply §13.1's real-speech interval amendment to `plain k decoded k`.
6. **Decouple training from evaluation**: queue **training only** tonight for `K0X`, `K0Xb`, and `A0`; hold all generation until §14.1 completes, then run generation **on EMA weights** per §14.1 Rule (e).
