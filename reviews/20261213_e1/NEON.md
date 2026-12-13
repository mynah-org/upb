Confirmed: I saw `===== END OF BUNDLE (confirm you saw this marker) =====`. Read-only review strictly from the bundle.

---

# PART A — Design Review of Block E1

### Verdict: **NO-GO** (do not queue E1 as written tonight)

**Most important reasons first:**
1. **Premature by ~2 hours:** Section 14.2 (`K0L-MIXenc`, `K0L-MIXbb`, `K0L-MIXeos`; ~25 min) and the rest of 14.1 (`G1-RAW`/`G1-EMA` stop tables, `K0`, `K0Lb`, `FR3`) are *already in the queue*. Launching ~4.7 GPU-hours of training premised on the encoder-drift hypothesis before reading a 25-minute module localization—and before running 0-GPU-hour `eos_traces.jsonl` and checkpoint-geometry checks on files already on disk—violates Section 14's own rule (*CPU and existing artifacts before any new training*).
2. **Core experimental confound:** `--lr-min-ratio 0.1` over 2,000 steps cuts the total learning-rate integral by **~45%** (~1,100 effective constant-LR steps) while decaying **both** encoder and backbone together. If the cooled arms stop later (`≥ 1.5 s`), E1 **cannot distinguish** its reading (b) (*every smoother/cooled set of weights stops late*) from simple under-training (`K0b` at 1,000 constant steps is already 1.47 s raw vs `K0L`'s 1.10 s at 2,000).
3. **Broken decision logic & metric distortion:** E1's own predicted outcomes (`PARTLY` gap or `BETWEEN` level) have **no decision branch** in Section 14.3's outcome table. Worse, the `0.25 s` / `0.5 s` / `1.5 s` / `2.0 s` rules use an untrimmed mean polluted by ~15.3 s frame-cap outliers (where 2–3 single-seed flips swing the mean by 0.2–0.3 s).
4. **Queue spec anomaly:** `K0Le-TRAIN` contains an extra positional `0` (`train 0 --max-replay-rows ...`) absent from `K0Lc-TRAIN` and `K0Lcb-TRAIN` (`train  --max-replay-rows ...`), and `--save-every 2000 --no-initial-save` discards all intermediate checkpoints.

What to queue instead tonight is at the end of Part A.

---

## 1. Is `--lr-min-ratio 0.1` the right single factor? Cheaper / cleaner alternatives & zero-training tests first

### Why `--lr-min-ratio 0.1` is NOT a single factor
From `lr_factor`, cosine decay to `min_ratio = 0.1` (neglecting brief warmup) has average multiplier $\frac{1 + 0.1}{2} = 0.55$, and in the final ~400 steps (`progress` $0.8 \to 1.0$, which carry $1 - 0.8^9 = 86.6\%$ of the EMA weight under `ema_decay_at`) the multiplier falls to $0.186 \to 0.100$. That simultaneously changes **four** things:
1. **Encoder late-run step size** drops 5–10× inside the EMA window.
2. **Backbone & stop-head late-run step size** also drops 5–10× (confounding encoder vs backbone vs co-adaptation). Relative norm distance (0.2–0.4% backbone vs 1.6–6.4% encoder) is **not** functional sensitivity; a tiny directional shift in the backbone or cross-attention can move EOS logits strongly.
3. **Total LR integral drops by ~45% for both groups** (~1,100 constant-LR-equivalent steps instead of 2,000). Because constant-rate raw trailing silence already improves from 1.47 s (`K0b`, 1,000 steps) to 1.10 s (`K0L`, 2,000 steps), cutting the integral by 45% confounds "cooling inherently stops late" with "fewer effective training steps" and confounds "cost of cooling" with "cost of 45% less training".
4. **Mechanical collapse of the gap:** Shrinking LR by 10× over the EMA window forces $\|\theta_{\text{EMA}} - \theta_{\text{raw}}\| \to 0$ almost regardless of mechanism. Closing the *gap* by freezing the tail is nearly tautological; it does not test whether EMA *helps* vs merely becoming identical to raw.

### Evaluating the proposed alternatives
- **Constant lower encoder rate (`K0Le`, `5e-5`):** Separates encoder from backbone *if* 14.2 implicates `K0L-MIXenc`, but cuts the encoder's total LR integral **4×**, confounding late-window noise with 4× less encoder adaptation. As a 1-seed arm with no decision rule, it is weak insurance.
- **Decay of the encoder rate only (or late WSD cool-down):** Cleaner *only after* 14.2 confirms the encoder carries the effect. Even cleaner is a **trapezoidal / late cool-down (WSD)** — e.g., constant LR until step 1,600 then cosine to 0.1 over the last 400 steps, or a **400–500 step cool-down continuation from the existing `K0L` / `K0Lb` step-2,000 checkpoints** — which isolates late-run annealing without slashing the LR integral by 45% (and continuation costs ~4× less training GPU-time, provided EMA continuation semantics are explicit).
- **Larger EMA decay / longer window on EXISTING checkpoints — can it be computed from saved checkpoints?**
  - **No.** Only step-1,000/2,000 saves (and soon `K0X` at 2,000/3,000/4,000) exist. A true EMA averages hundreds of dense consecutive updates and cannot be reconstructed from 1,000-step-spaced snapshots.
  - Note also an algebraic trap in `ema_decay_at(step, decay) = min(decay, (1+step)/(10+step))`: the warmup formula reaches `0.999` only at step **8,990**. Raising `decay` above `0.999` on a 2,000-step restarted arm is a **complete no-op**; widening the window requires changing the warmup ramp or continuing the parent's EMA.

### Zero-GPU-training tests on existing files that MUST come FIRST (in order)
1. **CPU only (0 GPU-h), immediately as 14.1 & 14.2 finish:**
   - **Read 14.2 (`K0L-MIXenc`/`bb`/`eos`)** and **14.1's remaining stop tables** (`G1-RAW`/`G1-EMA`, `K0` at 1,000, `K0Lb` at 2,000, `FR3` at 500 vs 1,000).
   - **Read `eos_traces.jsonl` + causal threshold-sweep ROC** on existing 14.1 & 14.2 outputs (see §§2–3).
   - **Checkpoint geometry check on `W2-HYBRID` step 8,000 and `K0L` step 2,000 (and `K0` step 1,000):** Run `derive_weights_mix.py --report` on the *anchor* (missing from the bundle!), plus per-tensor **norm ratio** $\|\theta_{\text{EMA}}\|_2 / \|\theta_{\text{raw}}\|_2$ and **cosine alignment** of $(\theta_{\text{EMA}} - \theta_{\text{raw}})$ with $(\theta_{\text{raw}} - \theta_{\text{parent}})$. This separates trajectory lag (aligned backward toward parent) from rotational/curved-manifold norm shrinkage ($\|\theta_{\text{EMA}}\| < \|\theta_{\text{raw}}\|$ in `cpe` context/output-projection layers).
2. **Eval-only GPU tests (~0.5–0.8 GPU-h on `zx`, 146 sentences, ~8 min/eval):**
   - **Linear interpolation $\theta(\alpha) = (1-\alpha)\theta_{\text{raw}} + \alpha\theta_{\text{EMA}}$** at $\alpha \in \{0.25, 0.5, 0.75\}$ on `K0L` (full weights, or specifically the module implicated by 14.2) — ~25 min total. Reveals whether trailing time rises linearly (monotone drift/bias) or bends non-linearly / crosses a sharp threshold.
   - **Coarse checkpoint averaging of RAW weights** (`mean` of `K0X` raw at 2,000/3,000/4,000 as soon as available, or `0.5*(K0_raw + K0L_raw)` if `K0` and `K0L` share the same run/seed) — ~10 min. If raw endpoints each stop around ~1.1 s (0 at cap) yet their raw midpoint stops at ~2.5+ s (many at cap), that is **direct proof of off-manifold / convex-combination damage** without training a single step!

---

## 2. The Anchor Fact: Compatible Mechanisms, What E1 Separates, and the One Extra Readout

First, notice two striking facts already visible in the numbers:
- **The triangle:** `G1-EMA` (step 0 of every arm) has **0/146** at cap on `zˤ` (and **0/407** on `q`). `K0L-RAW` (step 2,000) has **0/146** at cap (1.10 s trailing). Yet `K0L-EMA` — an average of steps ~1,600–2,000 along a path whose endpoints both have 0 at cap — has **11/146** at cap (2.69 s trailing)! Similarly, every constant-rate arm at steps 1,000 and 2,000 has raw at 0.80–1.47 s (0–3 at cap) and EMA at 1.69–2.69 s (4–11 at cap). **Simple linear trajectory lag along a monotone path is already ruled out:** an average of step-1,000–2,000 raw weights cannot lie *worse* than both step 1,000 and step 2,000 unless averaging itself degrades stopping.
- **`K0s` already flipped sign like the anchor:** In `K0s` (the only arm with cosine decay), EMA stopped *earlier* than raw (`2.80 → 2.33 s`, `10 → 5` at cap, $p = 0.013$), matching the anchor's direction even though both raw and EMA were held late by the stop-logit anchor.

### Mechanisms compatible with BOTH (Anchor: EMA better; Constant-rate arms: EMA worse)
1. **High-LR curved-manifold / rotational norm-shrinkage in the encoder (destructive averaging):** Under AdamW at constant `2e-4` (20× the backbone rate), encoder weights diffuse rapidly along a curved/spherical manifold (1.6–6.4% raw-to-EMA distance). Averaging points across a wide arc pushes $\bar{\theta}_{\text{enc}}$ **off-manifold / inside the sphere** ($\|\bar{w}\| < \|w\|$), especially degrading unnormalized projections like the encoder output projection (2.5% distance). That blurs/attenuates the end-of-phoneme conditioning signal needed to overcome `_eos_loss`'s 50:1–186:1 negative prior, delaying EOS. On the **anchor** (cosine decay over 8,000 steps, EMA decay 0.9989), late-run step sizes were small inside a locally convex basin, so EMA stayed on-manifold and **denoised** single-step stochastic gradient variance (Polyak–Ruppert averaging), fixing raw's noisy cap misses.
2. **Asynchronous encoder–backbone co-adaptation mismatch (20:1 LR ratio):** Because encoder and backbone share one EMA decay (~200-step lag at step 2,000) while moving at 20:1 speeds, the averaged encoder is geometrically out of phase with the near-stationary backbone (0.2–0.4% drift). On the anchor, both groups had decayed and converged together by step 8,000, eliminating cross-module phase mismatch. *(14.2 tests this partly: if `K0L-MIXenc` is even worse than full `K0L-EMA`, cross-module mismatch is active; if `K0L-MIXenc ≈ K0L-EMA` and `K0L-MIXbb ≈ K0L-RAW`, encoder-internal shrinkage dominates.)*
3. **Single-checkpoint minibatch noise on `G1-RAW` + high-LR raw overshooting on Kabyle (refined reading b):** On the anchor we have **only one** raw checkpoint (`W2-HYBRID` step 8,000). With only 1 positive EOS frame per utterance in `_eos_loss`, a single raw step has high EOS gradient variance; `G1-RAW` may simply have landed on an unlucky minibatch (noisy bimodal misses hitting the cap 15/37/34 times) while `G1-EMA` sits reliably *late but below the cap* on Kabyle (consistent with 14.3's note that the parent *"stops late on Kabyle"*). On the arms, high-LR raw weights rapidly over-sharpen EOS to short Kabyle rows, while smoothing reverts toward late stopping—*though this alone does not explain why `K0L-EMA` jumps from `G1-EMA`'s 0/146 at cap to 11/146 at cap unless `G1-EMA` sits very close to the cap or mechanism 1/2 adds degradation on top.*
4. **Non-parameter / precision / training-eval mismatch (must be ruled out, not assumed away):** E.g., any buffer not covered by `EMA.named` (if any normalization/state buffers exist outside `Parameter`s), or subtle checkpoint/eval discrepancy. *(Cheaply ruled out by verifying `EMA.named` coverage and anchor raw-to-EMA distances.)*

### What E1 CAN and CANNOT tell apart
- **Can tell:** Whether cosine decay to `0.1` over 2,000 steps makes raw and EMA agree on `zx` at that reduced LR integral, and whether `K0Le` shrinks the gap in one seed.
- **Cannot tell apart:**
  - Mechanism 1 (encoder off-manifold shrinkage) vs Mechanism 2 (encoder–backbone mismatch) vs backbone/stop-head cooling (`K0Lc` decays both groups).
  - Genuine EMA repair vs trivial $\theta_{\text{EMA}} \to \theta_{\text{raw}}$ collapse as $\eta \to 0.1\eta$.
  - Reading (b) (*smoothed weights inherently stop late*) vs **45% smaller LR integral** (under-trained stopping).
  - Global EOS logit-bias shift vs degraded end-of-speech conditioning SNR vs bimodal tail failures.
  - Why the anchor flipped sign (single-step raw variance vs cosine-basin averaging vs longer 8,000-step convergence).

### The ONE extra existing-file readout that separates them (0 GPU-hours)
**Paired `eos_traces.jsonl` decomposition aligned to STIT's speech-end time $t_{\text{end}}$ across the ALREADY-GENERATED 14.1 checkpoints — crucially including `G1-RAW` vs `G1-EMA` alongside `K0L`, `K0b`, `AB6n`, `B6d`, `K0s` (and 14.2 mixes when ready):**
For each sentence, extract:
1. **Speech-body baseline logit** ($\text{median}_{t < t_{\text{end}}} \ell(t)$),
2. **Post-speech margin / peak** ($\max_{t \in [t_{\text{end}}, t_{\text{end}} + 1\text{s}]} \ell(t)$ and $\ell(t_{\text{end}})$),
3. **End-of-speech contrast** ($\text{post-speech peak} - \text{speech-body median}$),
4. **Causal threshold-sweep ROC** (lowering the EOS threshold $\tau$ on existing traces to see whether a single scalar offset restores 1.1 s stopping on `K0L-EMA` *without* mid-speech false positives).

**How this discriminates:**
- Uniform downward shift in both speech-body and post-speech logits (and clean causal threshold-sweep recovery) $\Rightarrow$ **global EOS prior/bias shift** (stop-head/calibration fix, no cool-down needed).
- Unchanged speech-body logit but **flattened post-speech rise / lower contrast** (poor threshold-sweep separability) $\Rightarrow$ **blurred/attenuated end-of-speech conditioning from averaged encoder** (Mechanisms 1/2).
- `G1-RAW` showing high cross-sentence/cross-frame logit variance with bimodal misses while `G1-EMA` shows low variance (and checking `G1-EMA`'s actual `trail_s_est` in seconds!) $\Rightarrow$ directly resolves the **anchor-vs-arm sign flip**!

*(Pair this with the 5-second CPU check: `derive_weights_mix.py --report` + $\|\theta_{\text{EMA}}\|/\|\theta_{\text{raw}}\|$ on `W2-HYBRID` vs `K0L`.)*

---

## 3. Rules, Thresholds, Unfalsifiable Predictions, and Energy vs `eos_traces.jsonl`

### Decidability: NO — major dead zones right where the authors' predictions sit
1. **`PARTLY` and `BETWEEN` have NO decision branch.** Section 14.3 maps only `CLOSED + NEAR RAW`, `CLOSED + LATE`, `OPEN`, and `LOSS with gap closed`. Yet the authors' *own* Predictions (i)–(ii) expect `CLOSED or PARTLY` and `BETWEEN or LATE`! The most probable outcome of a 4.7 GPU-hour run has no pre-registered action.
2. **Cross-seed disagreements are unhandled.** What if one seed is `CLOSED` and the other `PARTLY` or `OPEN`? Or both `CLOSED`, one `NEAR RAW` (1.45 s) and one `BETWEEN` (1.55 s)?
3. **Sign & test ambiguities in Rule (1):** `CLOSED` uses absolute value (`|Δ| < 0.25 s`), while `OPEN` says *"0.5 s or more with p < 0.01"* — if EMA stopped 0.6 s *earlier* than raw (like `K0s` at −0.47 s or the anchor!), treating it as `OPEN` ("encoder rate is not the lever") would invert the conclusion. Rule (1) also fails to name the paired test (sign test vs Wilcoxon vs t-test behave very differently under heavy cap outliers).
4. **Rule (3) COST is ambiguous and violates Section 14 item 4:**
   - Doesn't state whether `LOSS` triggers on *raw-vs-raw*, *EMA-vs-EMA*, either, or both — nor whether it requires 1 or both seeds (there are 8 uncorrected $p < 0.05$ tests!). Crucially, comparing `K0Lc-EMA` against `K0L-EMA` can **hide** an acquisition drop if `K0L-EMA` is corrupted by cap hits.
   - Ignores the gated verdict tool (`verdicts.py`: coverage, twin false alarm, twin preservation) mandated by Section 14 item 4 and 14.1 rule (f); `plain k judged q ≤ 4 of 73` is only "reported", not gated, and `zˤ` plain-twin preservation isn't mentioned at all.
   - Rule (4) (parent languages) has **no threshold and no veto**.

### Thresholds (0.25 s, 0.5 s, 1.5 s, 2.0 s): NOT defensible on an untrimmed mean
Do the arithmetic on Section 14.2's own `K0L` numbers (146 sentences, 0 capped on raw, 11 capped on EMA):
- `K0L-EMA` overall mean = `2.69 s` ($\sum = 392.74\text{ s}$); 135 uncapped mean = `1.66 s` ($\sum = 224.10\text{ s}$).
- The 11 capped sentences average **15.33 s** of trailing non-speech each! (On those exact 11 sentences, `K0L-RAW` averaged `1.71 s` vs `1.05 s` on the other 135 — they are borderline-EOS sentences that raw closed and EMA lost completely.)
- Therefore, **every single sentence flipping between uncapped (~1.3 s) and capped (~15.3 s) moves the 146-sentence mean by ~0.10 s!**
- **Consequences:**
  - **`0.25 s` (CLOSED):** Rule (1) explicitly permits `≤ 2` cap differences, which *alone* shifts the mean by **~0.20 s** — eating 80% of the `0.25 s` window! Just 3 single-seed cap flips swing the mean by ~0.29 s, tripping `CLOSED` even if the other 143 sentences are identical.
  - **`1.5 s` (NEAR RAW):** Loose relative to `K0L` raw (`1.10 s`, 0 at cap) and real speech (`0.65 s`). Promoting a recipe that leaves 1.50 s trailing silence (2.3× real speech) and 3/146 (~2%) cap runaways as "NEAR RAW" is overly permissive — and was set before seeing `K0Lb` raw's baseline.
  - **`2.0 s` (LATE):** Note `K0L-EMA` uncapped is only `1.66 s` (and `AB6n-EMA` overall is `1.69 s`). A cooled arm with 0–1 cap hits and uncapped trailing of `1.70 s` (just as slow as `K0L-EMA` on every normal sentence!) lands at `~1.7–1.8 s` (`BETWEEN`), escaping `LATE`! Conversely, a bimodal arm with `1.10 s` uncapped + 6 cap hits also lands at `~1.7 s`.
- **Fix:** Decompose stopping into **(a) cap rate**, **(b) uncapped median & mean `trail_s_est`** (on jointly uncapped items, or winsorized), and **(c) `eos_traces.jsonl` post-speech margin**.

### Anything that cannot fail (or is trivial/hedged) in the Predictions?
- **Prediction (i) (`CLOSED or PARTLY`, Δ < 0.5 s):** Nearly unfailable by math alone. Decaying LR to `0.1×` over the EMA window forces raw and EMA within a tiny ball of each other; plus "CLOSED or PARTLY" accepts two of three outcomes (anything short of +0.5 s).
- **Prediction (ii) (`BETWEEN or LATE`, raw ≥ 1.5 s):** Doubly hedged (two of three outcomes, `[1.5, ∞)`), undefined by Rule (2) whenever Prediction (i) lands in `PARTLY`, and **already predicted by the 45% LR-integral cut** (`K0b` at 1,000 steps is 1.47 s raw).
- **Prediction (iii) (`no LOSS on joint zˤ`):** Severely underpowered! On ~73 marked `zˤ` tokens, McNemar $p < 0.05$ cannot even reject an ~8–10 percentage-point drop (e.g., 8 vs 2 discordant pairs gives exact two-sided $p = 0.109$). Only the `q` bound (`< 0.05` drop, assuming proportion on the larger `q` panel, and once raw vs EMA is specified) has real teeth.
- **Prediction (iv) (`K0Le` gap < half of +1.58 s, i.e., < +0.79 s):** Easy to clear merely by cutting cap hits from 11 to ~3 (remember +0.97 s of `K0L`'s +1.58 s came purely from those 11 cap hits!), even if uncapped delay barely moves.

### Energy estimate (`trail_s_est`) vs `eos_traces.jsonl` directly
**Keep both, with clear roles — do NOT rely on `trail_s_est` alone:**
- `trail_s_est` (STIT) is still needed because (a) it measures actual user-audible dead air against real speech (`0.65 s`), and (b) `eos_traces.jsonl` does not know when speech *actually* ended (it needs STIT's speech-end time $t_{\text{end}}$ as reference). Limitation: low-level trailing babble/hum/breath above energy threshold gets miscounted as active speech, and cap-hits explode the mean.
- `eos_traces.jsonl` (anchored to STIT's $t_{\text{end}}$) is **strictly superior for mechanism and paired sensitivity**: uncensored even on cap-hitting items, free of energy-threshold jitter, directly separates global bias vs post-speech contrast, and enables zero-GPU causal threshold-sweep calibration.

---

## 4. Cost / Value Ranking for Tonight's ~5 GPU-Hours on Track S

Ranking the four options **for queueing tonight right as the current jobs finish** (accounting for both information value and **rework risk** before EMA semantics and stopping are settled):

1. **Step-2,000 panels of the curve (+ ~0.5–0.8 GPU-h eval-only probes on `K0L` interpolation & `K0X` raw averaging) — BEST USE TONIGHT.**
   - *Why:* Zero training obsolescence; obeys Section 14 (*existing artifacts before new training*); directly answers two G2-gating questions at once: (a) whether plain acquisition keeps rising from 1,000 → 2,000 (and `K0X` 2,000→4,000) or plateaus (Section 14's gate on revisiting contrastive work), and (b) whether the raw-vs-EMA stopping gap grows, stabilizes, or shrinks as training lengthens and `ema_decay_at` tightens. Keeps both GPUs productively busy while 14.1, 14.2, and `eos_traces` are analyzed.
2. **Second seed of the fully plain chain — SECOND (distant, only if eval-only work doesn't fill the night).**
   - *Why:* Addresses Section 14's single-seed fragility on the provisional plain default, giving cross-seed acquisition evidence. *Major caveat:* A multi-stage chain forks via `--parent-weights ema` using the **unresolved** EMA/stopping recipe and rev 6 (no split EOS loss logging), so stage 2 inherits an unfixed EMA and may need re-running once EMA semantics change.
3. **Block E1 *as currently written* (~4.7 GPU-h) — THIRD.**
   - *Why:* Right *problem* (unblocking Section 14 item 2 is higher priority than new data/chain arms), **wrong timing and wrong design**. Queueing it blind before 14.2 finishes, with a 45% LR-integral confound, undecidable `PARTLY`/`BETWEEN` rules, cap-polluted mean thresholds, no rev 7 EOS logging, and the `K0Le` spec bug risks spending 4.7 GPU-hours for an inconclusive result. *(Note: a **redesigned E1-v2**, gated on 14.2 + `eos_traces`, using matched-integral/late-cooldown WSD or continuation from `K0L`/`K0Lb`, jumps ahead of #2 once the eval-only diagnostics are read!)*
4. **All-rows arm — FOURTH (worst value tonight).**
   - *Why:* Single-seed data-scaling experiment trained on an unsettled EMA/LR recipe without rev 7 pos/neg EOS loss logging. Changing dataset size/length mix also alters the `_eos_loss` class ratio and replay balance, entangling data scaling with the unresolved stopping defect and guaranteeing rework before G2.

---

## 5. What Must NOT Be Concluded (even if E1 runs)
1. **Do not attribute any effect of `K0Lc`/`K0Lcb` to the encoder rate alone** (both groups decayed; LR integral dropped 45%).
2. **Do not conclude reading (b) ("all smoother/cooled weights stop late") from `LATE` or `BETWEEN`:** confounded by the 45% smaller LR integral, and already contradicted on cap rate by `G1-EMA` (0/146, 0/407 vs `G1-RAW`'s 15/146, 37/407).
3. **Do not conclude "no acquisition cost / equivalence" from Rule (3) "no LOSS":** McNemar on ~73 `zˤ` items is severely underpowered (~8–10 pp drops easily miss $p < 0.05$), EMA-vs-EMA hides drops relative to `K0L-RAW`, and `sˤ`, `ħ`, `verdicts.py` twin gates, and parent-language recogniser error are untested/ungated.
4. **Do not conclude "stopping is solved for G2" from `CLOSED + NEAR RAW`:** `1.5 s` trailing (2.3× real speech's 0.65 s) and 3/146 (~2%) cap runaways on one 4 s Kabyle panel (seed 11) says nothing about French's 15 s rows (186:1 EOS ratio), `sˤ`/`ħ`/`q` stopping, or a long multi-thousand-step run with continued parent EMA.
5. **Do not conclude that EMA is *better* than raw from a closed gap:** shrinking LR to 0.1× only proves raw and EMA agree when training nearly stops.
6. **Do not treat `K0Le` (1 seed, 4× lower encoder LR integral) as causal proof**, nor energy-based `trail_s_est` as a substitute for listening/hallucination checks or `eos_traces` calibration.

---

### What to Queue Instead Tonight (Concrete Plan)
1. **Immediate (CPU, 0 GPU-h, as 14.1 & 14.2 finish in <2 h):**
   - Formally read 14.2 (`K0L-MIXenc`/`bb`/`eos`) and 14.1 stop tables (`G1-RAW`/`G1-EMA`, `K0`, `K0Lb`, `FR3`).
   - Run the `eos_traces.jsonl` decomposition + causal threshold-sweep ROC on all 14.1 & 14.2 generations.
   - Run `derive_weights_mix.py --report` + per-tensor $\|\theta_{\text{EMA}}\|/\|\theta_{\text{raw}}\|$ and trajectory cosine alignment on `W2-HYBRID` step 8,000 and `K0L` step 2,000.
2. **Queue on GPUs next (~2–3 GPU-h, zero recipe waste):**
   - **Step-2,000 panels of the curve** (raw + EMA).
   - **Eval-only mechanistic probes on `zx` (~0.5–0.8 GPU-h):** linear raw→EMA interpolation $\alpha \in \{0.25, 0.5, 0.75\}$ on `K0L` (or on 14.2's culprit module), plus coarse raw-weight averaging on `K0X` (2,000/3,000/4,000 once saved).
3. **Only after seeing (1)–(2), choose the remaining ~2–3 GPU-h:**
   - If `eos_traces` shows a pure scalar bias shift (clean causal threshold-sweep recovery) or 14.2 points away from the encoder $\Rightarrow$ skip cool-down training and go straight to Section 14 item 3 (inference EOS threshold calibration + rev 7 pos/neg EOS loss logging).
   - If 14.2 implicates `K0L-MIXenc` AND `eos_traces`/interpolation confirm off-manifold conditioning degradation $\Rightarrow$ queue a **redesigned E1-v2** with: (i) late WSD cool-down (e.g., constant to 1,600 then decay 1,600–2,000) or 400–500 step cool-down continuation from `K0L`/`K0Lb` (preserving LR integral), (ii) encoder-only decay option if supported, (iii) rev 7 split EOS loss logging and intermediate checkpoint saves, (iv) fixed decision rules (separate cap rate, uncapped median/mean `trail_s_est`, and `eos_traces` margin; complete decision table covering `PARTLY`/`BETWEEN` and cross-seed disagreement; `verdicts.py` twin gates + parent-language guard), and (v) the `K0Le-TRAIN` `0` arg verified/removed.

---

# PART B — Provenance Review (arm `K0`, `zˤ` / `sˤ` / `ħ` pairs)

**Verdict: Not yet closed on paper, but NO reason to reject or re-generate — closable in ~2 minutes with three concrete checks (plus one doc correction).**

### Why the trainer-file diff alone is NOT a blocker (with one check)
If the pinned evaluator truly never executes `upbn/acquire3.py` or `upbn/objective3.py`, changes in trainer files cannot affect inference. **However**, two things still need checking:
1. **Verify `upbn/__init__.py`, transitive imports, and non-`upbn` bundle files:** Importing `upbn.encoder` implicitly executes `upbn/__init__.py`. Confirm via `git diff <rev_raw> <rev_ema>` across the **entire** evaluator bundle (not just those three files) that (a) `upbn/__init__.py` and all modules transitively imported by `encoder`, `phonetics_v2`, `schema_v3` are byte-identical, (b) none of them import `acquire3` or `objective3`, and (c) no other bundled inference/vocoder/G2P/config file differed between the two revisions.
2. **Correct `docs/SUPERVISED_TRACK.md` §14.1:** Section 14.1 currently claims *"the `upbn` package is byte-identical at every revision the raw partners recorded — checked with `git diff`"*. This audit disproved that blanket claim for these three `K0` pairs; amend §14.1 to record the exact trainer-file-only diff explicitly.

### The real remaining ambiguity: Inline scoring (12 Dec) vs Collection-script scoring (13 Dec)
"Same scorer bytes" does **not** guarantee identical scoring if the execution context differed:
- External recognizer/ASR checkpoint path, version/SHA-256, or language/threshold flags passed by the wrapper;
- **In-memory float32 waveform** scored inline vs **disk-saved WAV** (16-bit PCM quantization, resampling, peak normalization/clipping) read later by the collection script;
- Batch size / padding differences (if the recognizer is batch-sensitive) or different handling of empty/failed/capped outputs.

### Exact checklist to close provenance before accepting the paired reading
1. **Re-score the existing 12 Dec `K0` raw audio files (`zˤ` / `sˤ` / `ħ`) with today's collection script** and diff every per-item score/label/verdict against the 12 Dec inline scores.
   - Exact item-for-item match $\Rightarrow$ scoring ambiguity is **100% empirically closed**.
   - Any mismatch $\Rightarrow$ keep the raw audio, drop the 12 Dec inline scores, and compare raw vs EMA using the **collection script's scores on both sides**.
2. **Run the full-bundle `git diff`** above (`upbn/__init__.py`, transitive imports, non-`upbn` bundle files) and verify no import path touches `acquire3.py` or `objective3.py`.
3. **Verify the 12 Dec raw generation records** explicitly confirm: (a) `weights = raw` was actually loaded (not silently absent/unlogged before the check was added), (b) no silent item drops/retries differ from the EMA record set, and (c) compatible inference stack (GPU arch, PyTorch/CUDA, precision/vocoder checkpoint SHA-256).

Once checks (1)–(3) pass (and §14.1's wording is corrected), provenance is **closed** and the paired raw-against-EMA reading of `K0` (`zˤ` / `sˤ` / `ħ`) is valid.
