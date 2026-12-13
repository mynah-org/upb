Confirmed: saw `===== END OF BUNDLE (confirm you saw this marker) =====`.

---

### 1. Audit of the probe (`front_norm_probe.py` / readout §33)

**The probe's reading is right about vector angle, wrong about what `front_norm` does, and measures the wrong quantity for recoverability.**

1. **What `front_norm` (`nn.LayerNorm(256, eps=1e-5)`) actually does — and why `cos_pre == cos_post` is an empirical near-identity, not an algebraic identity.**
   - `LayerNorm` computes $\gamma \odot \frac{v - \bar{v}\mathbf{1}}{\sqrt{\frac{1}{d}\|v - \bar{v}\mathbf{1}\|^2 + \varepsilon}} + \beta$. Cosine similarity is invariant to positive radial scaling, **not** to mean subtraction, anisotropic $\gamma$, or nonzero $\beta$. Thus `cos_pre == cos_post` is an **empirical fact** showing that after training, $\bar{v}/\text{rms}(v) \ll 1$, $\gamma \approx \mathbf{1}$, and $\|\beta\| \ll \sqrt{256} = 16$.
   - The seed-1 sweep confirms this to three significant digits. Letting $r = \|m\|/\|c\| = 1.75$ and $\rho = \cos(c, m) = -0.06$, pure radial projection gives $\frac{1 + sr\rho}{\sqrt{1 + s^2r^2 + 2sr\rho}} =$ `0.735, 0.575, 0.456, 0.370, 0.306, 0.221` for $s = 0.5, 0.75, 1.0, 1.25, 1.5, 2.0$ — matching the observed `0.74, 0.58, 0.46, 0.37, 0.31, 0.22` exactly.
   - **Where the readout reverses causality:** `front_norm_probe.py` tested a scale-normalizing layer with a scale-invariant metric (`cos`), never computed `proj_pre = (fm @ fb)/(fb @ fb)`, and then concluded `front_norm` is not operative. In fact:
     - **Before `front_norm`**, `proj_pre` $= 1 + sr\rho \approx 0.90$ at $s=1$ (or $1.00$ if $c \perp m$): adding $m$ barely shrinks the core's amplitude, and any linear map $W$ with $Wm = 0$ recovers $W(c + sm) = Wc$ identically for all $s$.
     - **After `front_norm`**, $\|n_m\| \approx \|n_b\| \approx 16$ forces `proj_post` $\approx$ `cos_post` $\approx \frac{1}{\sqrt{1+s^2r^2}}$ (`0.46` at $s=1$, `0.31` at $s=1.5$). Now even an ideal orthogonal readout $w \perp m$ loses >50% of its core amplitude relative to fixed biases (`lang_film` $\beta$, `ContextBlock` biases) and relative to flanking plain segments entering `dwconv`.
     - However, `front_norm` is **not uniquely responsible** at the encoder output: `ContextBlock.norm`, `out_norm`, and final spherical projection `out / out.norm * out_gain` (lines 199–200 of `upbn/encoder.py`) re-impose constant-radius projection downstream regardless.

2. **Why "share of direction kept" (`cos_post` / `proj_post` / `cos_out`) is the wrong quantity for recoverability.**
   - In $d_{\text{enc}}=256$ (and $d_{\text{model}}=1024$), pharyngealization is a **1-D ray** (one active modifier bit). Shifting every base $c_k$ by the same vector $m$ preserves all pairwise differences $c_j - c_k$ in the 255-D orthogonal complement $m^\perp$; spherical normalization merely scales all pairwise base distances uniformly by $1/\sqrt{1+r^2}$, preserving **100% linear separability** in $m^\perp$.
   - Worse, `cos_out` **confounds modifier strength with base corruption**. On the unit sphere $\text{out} = \alpha \hat{e}_{\text{base}} + \beta \hat{e}_{\text{mod}}$ ($\alpha^2 + \beta^2 = 1$, $\hat{e}_{\text{base}} \perp \hat{e}_{\text{mod}}$), strong marking *requires* large $\beta$, which *forces* small $\alpha = \cos(\text{marked}, \text{base})$ even under **perfect disentanglement**. That directly explains the table's apparent paradox: `A-only` has the smallest `cos_out` (`0.48`) and one of the best decoded bases, while plain arms (`K0`/`K0Lb`) mark less and have the largest `cos_out` (`0.65–0.69`).
   - **Two code-level blind spots in `front_norm_probe.py`:** `whole(enc, x)` runs with `lang_ids = 0` (which zeroes `LowRankLanguageFiLM` by construction, skipping the newly acquired Kabyle `lang_film` row — the highest-variance encoder tensor across acquisition seeds!) and on a 1-segment sequence (`L = 1`, zeroing all non-center taps of `dwconv` kernels 3 and 5). It also never sweeps $s$ through `whole(enc)`.

3. **The right measurement (100% CPU, <1 min on the existing 11 checkpoints):**
   Run on the **actual 150-token `zˤ` and 57-token `sˤ` panel utterances** in the **target language** (`lang_id = kabyle`), recording representations at `front`, `front_norm`, `lang_film`, `ctx_block[0]`, `ctx_block[1]`, and `out` across $s \in \{0, 0.5, 0.75, 1.0, 1.25, 1.5\}$:
   - **Cross-condition linear base decodability:** Fit a ridge linear classifier (and feature probes for voicing, sibilance, manner, place) on **plain segments** (and separately on plain + seen pharyngealized segments excluding `z, zˤ`), and evaluate on held-out `zˤ` and `sˤ` both:
     - *Projected* onto $\hat{u}_{\text{phar}}^\perp$ (where $\hat{u}_{\text{phar}} = \text{mean}_{b \in \text{seen}}(\text{enc}(b^\varsigma)-\text{enc}(b))$): tests whether base information is still linearly intact.
     - *Unprojected* (plus nearest-prototype confusion matrix against `z, s, d, ð, dˤ, sˤ, back vowels`): tests whether the modifier vector **leaks into** base-contrast directions (especially `z - s` voicing and consonant-vs-vowel) and whether **seed 2 diverges from seeds 1 & 3** once `lang_film` and real `dwconv` contexts are turned on.
   - **Compositional parallelogram error:** $\|\text{enc}(z^\varsigma) - (\text{enc}(z) + \bar{\Delta}_{\text{seen}})\| / \|\bar{\Delta}_{\text{seen}}\|$ and base-contrast preservation $\cos(\text{enc}(z^\varsigma)-\text{enc}(b^\varsigma),\; \text{enc}(z)-\text{enc}(b))$ for $b \in \{s, d, \text{ð}, t, r\}$, traced layer-by-layer to pinpoint where equivariance breaks.
   - **Full-encoder `s`-sweep:** Check whether `out(zˤ; s)` is smooth across $s = 0.50 \to 0.75$ or already exhibits a kink inside `ctx_blocks`.

---

### 2. Ranked mechanisms for held-out `zˤ` (threshold, 1/3 seed base loss, high-$s$ collapse)

One internal clue in §13 already narrows the field sharply: *"This agrees with the half-dose cell at the encoder output (section 8)."* If halving the modifier **after the entire encoder** already reproduces the `0.50 -> 0.75` step threshold, the threshold is downstream of the encoder. Meanwhile, the seen arm has virtually identical front geometry (`ratio 1.82`, `cos_post 0.45`, `cos_out 0.54`) to held-out seeds 1–3 (`1.75–1.82`, `0.45–0.47`, `0.55–0.60`), yet is **graded** at $s=0.50$ (`0.55` vs `0.07–0.17`) and degrades far later at $s=1.50$ (`z: 0.65` vs `0.20`).

| Rank | Mechanism | What it explains / fails to explain | Cheapest decisive experiment (existing checkpoints) |
|---|---|---|---|
| **1** | **Backbone cross-attention & flow-matching conditioning nonlinearity (OOD attractor / separatrix)** | Explains ALL three phenomena: (a) sharp threshold for held-out `zˤ` (crossing a basin separatrix in an unvisited region between plain `z` and pharyngealized attractors) vs graded response for seen `zˤ` (trained manifold); (b) $s > 1$ deletion crash (`1 -> 10 -> 20 -> 34`) & back vowels (OOD keys losing cross-attention mass or falling into vowel/emphatic attractors); (c) 1-of-3 seed base loss (small backbone/SGD differences flip an OOD point near a separatrix into an adjacent basin); (d) matches §8 encoder-output half-dose. | **5–10 min GPU inference, 0 training:** (i) First verify on CPU that `enc_seed1` and `enc_seed2` outputs stay aligned on plain tokens ($\cos > 0.95$, same parent). Then run the **2×2 encoder–backbone swap** `(enc_1/2 × bb_1/2)` on the 150 `zˤ` tokens: if `(enc_1, bb_2)` loses `z` while `(enc_2, bb_1)` keeps it, the backbone owns seed-2 failure. (ii) Sweep $\alpha \in \{0.5, 0.75, 1.0, 1.25, 1.5\}$ directly at the **encoder output** $\text{norm}(\text{out}(z) + \alpha(\text{out}(z^\varsigma)-\text{out}(z)))$ and log cross-attention mass on the `zˤ` token: if deletions track collapsing attention mass and the $s>1$ crash replicates at `out`, the trade-off lives in the backbone. |
| **2** | **Encoder downstream layers (`lang_film`, `ctx_blocks`, `out_norm`/`out_proj`, final spherical norm)** | `cos_out` varies strongly across arms (`0.48` to `0.79`) while `cos_post` barely moves (`0.42–0.50`), proving training reshapes geometry *here*. `lang_film` is initialized fresh per acquisition run (large seed variance) and `dwconv` mixes `zˤ` with real Kabyle contexts (unprobed by `front_norm_probe.py`). Cannot alone explain the §8 encoder-output threshold. | **CPU (<1 min) + 5 min GPU:** Run the contextual target-language Q1 probe across seeds 1–3; check if seed 2 diverges at `lang_film` or `ctx_blocks`. On GPU, feed an **algebraically composed output** $\text{norm}(\text{out}(z) + \bar{\Delta}_{\text{seen}})$ into seed 2's backbone: if this rescues `z`, `lang_film`/`ctx_blocks`/`inter` corrupted `zˤ`; if it still loses `z`, the backbone did. |
| **3** | **Front encoder geometry (`ratio ≈ 1.75` + `front_norm` attenuating core)** | **Ruled out** as primary cause of seed-2 loss (seed 2 `1.82/0.45` matches seen `1.82/0.45` and seeds 1,3 `1.75–1.77/0.46–0.47`), across-arm base quality (`A-only` has `1.89/0.42` yet strong base), and the sharp threshold (smooth $1/\sqrt{1+s^2r^2}$ curve). Plausibly **amplifies** high-$s$ base shrinkage by coupling modifier increase with core attenuation. | **5 min GPU inference, 0 training:** Counterfactual core-preserving sweep on seed 1 (and seed 2): hold the post-`front_norm` core component fixed (at its $s=1$ or $s=0$ amplitude) while scaling *only* the orthogonal post-`front_norm` modifier component from $1.0 \to 1.5$. If `decoded as z` stops collapsing between $1.0$ and $1.5$, front-norm attenuation is causally operative; if it still collapses, it isn't. |
| **4** | **Evaluator / uncalibrated recogniser artefact** | Aerodynamically, voiced pharyngealized sibilants (`zˤ`) suffer a real glottal-pressure vs supraglottal-constriction trade-off (weakening voicing $\to$ `s`, or frication $\to$ vowel/deletion) that an uncalibrated recogniser can exaggerate. **Ruled out** as sole driver: real `zˤ` gets `0.87`, seen `zˤ` gets `0.78` (`0.65` even at $s=1.5$), and the same recogniser separates seed 2 from seeds 1 & 3 on identical prompts. | **Zero GPU, existing WAVs (<15 min):** Extract forced-aligned acoustic features on `zˤ` intervals (4–8 kHz sibilant energy ratio, voicing/HNR, segment duration, neighbor F2) + full recogniser confusion matrix for seed 2 and seed 1 ($s=1.0, 1.25, 1.5$) vs real `zˤ`. Distinguish genuine acoustic deletions/devoicing from recogniser mislabeling of intact fricatives. |
| **5** | **Data: held-out contexts & training support gaps** | Explains `zˤ` vs `sˤ` asymmetry (no voiced sibilant emphatic remains when `zˤ` is held out) and flags a **major anomaly in §15**: `sˤ` gets `0.89` decoded as `s` on the 57-token `sˤ` panel, yet the **base swap** (voiceless core + pharyngeal modifier on the 150 `zˤ` contexts) gets only `62/150 = 0.41` `s`! Cannot explain seed 2 vs seeds 1 & 3 or the threshold on fixed prompts. | **Zero GPU + 5 min GPU:** Stratify existing seed 1–3 errors and $s=1.5$ deletions by vowel context, gemination, position, and nearby emphatics. Synthesize `z, zˤ, s, sˤ, d, dˤ` in clean matched carrier frames (`/a_a/`, `/i_i/`, `/u_u/`) across $s \in [0, 1.5]$: if seed-2 loss and high-$s$ collapse persist in `/a zˤ a/`, context quirks are secondary (and this directly diagnoses the `0.89` vs `0.41` base-swap gap). |

---

### 3. Critique of Variant V1 (`hybrid_v4`), a better minimal variant, and pre-parent rejection

1. **Why `ratio_mod_core` was `2.13 -> 1.75` in the first place (code-level root cause):**
   In `UPBEncoder.__init__` (lines 107–111), `self.additive` uses PyTorch's default Kaiming uniform $U(-1/\sqrt{D}, 1/\sqrt{D})$, giving $\|\text{core}\| \approx \sqrt{256 \cdot k / (3D)} \approx 3.1$ for $k \approx 10$ active core features. Meanwhile, `self.modifier` is hardcoded to `randn * 0.5`, giving norm $0.5\sqrt{256} = 8.0$, times `sigmoid(2.0) = 0.881` $\implies \|\text{mod}\| \approx 7.05$, ratio $\approx 2.27$ (observed `2.13`). And `mod_gate.bias = 2.0` starts near saturation ($\sigma' = 0.105$), which is why `gate` froze at `0.88–0.91` across all 11 checkpoints while training tried to turn down `mod_scale` (`1.00 -> 0.77–0.79`).

2. **Does V1 (`h = front_norm(core + inter) + mod_scale * (gate ⊙ modifier)`) change what reaches the backbone?**
   **Structurally, almost not at all — only via initialization!**
   - After `h`, `UPBEncoder.forward` runs `lang_film`, two `ContextBlock`s (each containing an internal `LayerNorm` `blk.norm`), `out_norm` (`LayerNorm`), and **final L2 spherical projection** `out / out.norm * out_gain` (lines 199–200).
   - If V1's trained ratio $\tilde{r} = \|\text{mod}\| / \|\text{front\_norm}(\text{core}+\text{inter})\|$ converges to the same ~1.75, `blk.norm`, `out_norm`, and final spherical projection re-impose the exact same $1/\sqrt{1+s^2\tilde{r}^2}$ base attenuation before the backbone. The only structural difference is negative: unnormalized marked tokens enter `dwconv` with $\sqrt{1+\tilde{r}^2}\times$ larger total norm than adjacent plain segments (distorting contextual mixing and neighbor bleeding as $s$ grows).

3. **Specific failure modes of V1:**
   - **Hidden `inter` bypass bug (critical):** In `upbn/encoder.py` line 191, `inter_in(x)` takes the **entire** feature vector `x`, **including the modifier lane `x[..., a:b]`**. In `hybrid_v3`, `inter` stayed tiny (`0.13–0.24`) only because the explicit modifier lane was already huge (`7.05`) at step 0. In V1, initializing the explicit modifier small while placing `inter` *inside* `front_norm(core + inter)` invites the optimizer to route seen pharyngealizations through `inter` — memorizing seen combinations (`dˤ, tˤ, sˤ`) and **destroying held-out composition**!
   - **Unbounded runaway:** Both `mod_scale` (a scalar receiving summed gradients from 256 channels under Adam) and `modifier` row norms are unconstrained; if the backbone needs large modifier amplitude, $\tilde{r}$ can grow back to ~1.75 (or flip sign).
   - **Under-marking / cold-start trap (and norm-scale pitfall):** `||front_norm(core)|| ≈ 16` (not `3`). At $\tilde{r}_0 = 0.25$, the modifier accounts for only $0.25^2 / (1+0.25^2) = 5.9\%$ of input variance at step 0 (and if accidentally scaled to $0.25 \times 3 = 0.75$, only $0.2\%$!). Rare modifiers can fail to engage early and simply under-mark.
   - **Confounded ablation:** V1 changes *both* LayerNorm placement and initial norm ratio (`2.13 -> 0.25`) simultaneously; a result cannot separate them.

4. **A better minimal variant (ONLY if Q1/Q2 tests actually implicate encoder geometry!):**
   **Bounded disjoint-subspace mixing (`hybrid_v4_split`)**:
   - Split $d_{\text{enc}} = 256$ into dedicated core ($d_c = 224$) and modifier ($d_m = 32$) subspaces, normalized separately:
     $$u = \text{LN}_c(\text{core} + \text{inter}), \qquad v = \text{gate} \odot (x_{\text{mod}} \hat{W}_{\text{mod}})$$
     with **row-unit-normalized** $\hat{W}_{\text{mod}}$ (no norm runaway), `mod_gate.bias = 0.0` (unsaturated $\sigma=0.5$, max gradient $\sigma'=0.25$ so per-base strength like `sˤ` vs `zˤ` can actually learn), and a **bounded** energy budget $\beta = \beta_{\max}\,\sigma(\theta)$ ($\beta_{\max} = 0.65\text{--}0.75$, initialized around $\beta_0 \approx 0.50$, not `0.25`), concatenated with norm-preserving spherical mixing:
     $$h = \big[\sqrt{1 - \beta^2}\,\hat{u} \;\big\|\; \beta\,\hat{v}\big] \cdot \sqrt{256}$$
     (when no modifier bit is active, $h = [\hat{u} \| \mathbf{0}]\cdot \sqrt{256}$, keeping identical total norm $\sqrt{256}$ for `dwconv`!).
   - **Why disjoint subspace beats per-token Gram–Schmidt:** Orthogonalizing $m$ against *this token's* $c_z$ still lets $m$ point directly along $c_s$, $c_d$, or a back vowel! A disjoint subspace guarantees $m \perp \text{span}(\text{all cores})$ and zero leakage into *any* base contrast at the front, caps minimum base share at $\sqrt{1 - \beta_{\max}^2} \ge 0.66\text{--}0.76$ even at $s=1$, and prevents `mod_scale` runaway.
   - **Guard `inter`:** Either mask out `x[..., a:b]` from `inter_in` during the first ~1,000 parent steps or log/regularize `||inter(marked) - inter(base)||` so `inter` cannot steal modifier routing.

5. **Smallest experiment to REJECT V1 before matched 8k-step parents:**
   - **First gate (0 training, ~20 min total):** Run the Q1 CPU probe + Q2 inference counterfactuals (encoder-output $\alpha$-sweep & core-preserved `front_norm` sweep) on existing `hybrid_v3` checkpoints. If the `z` collapse replicates when sweeping $\alpha$ at `out` and is NOT rescued by holding core amplitude constant after `front_norm`, **reject V1 immediately** — a front change cannot fix a backbone separatrix.
   - **Second gate (CPU, <10 min):** Run the Q1 contextual probe on initialized + briefly distilled/trained V1 at **`out`** (not `front_norm`), checking: (a) does base-contrast norm at `out` stay higher than `hybrid_v3` across $s \in [0.5, 2.0]$? (b) does `||inter(marked) - inter(base)||` stay $\ll \|\text{mod}\|$? (c) does $\tilde{r}$ stay bounded? Fail any $\implies$ reject/fix before GPU.
   - **Is re-initializing ONLY the encoder front on the existing 8k-step anchor (`W2-HYBRID`) a valid test? NO — it is doubly confounded:**
     1. *False rejection:* Re-initializing `additive` scrambles all ~100 segment embeddings entering a warm `ctx_blocks` + backbone co-adapted for 8,000 steps to `hybrid_v3`'s basis; short re-training conflates re-alignment tax with architectural quality.
     2. *Operating-point collapse:* The warm backbone already has a pharyngealization threshold calibrated to `hybrid_v3`'s large modifier (`ratio ≈ 1.70`), so gradients will immediately drive V1's unbounded `mod_scale` right back up to ~1.75 (or under-mark if clamped). Do **not** spend GPU on front re-init to accept or reject V1.

---

### 4. Best Track C experiment for 4 GPU-hours tonight + 4 GPU-hours tomorrow

**First choice: Plain supervised + replay (`K0Lb` recipe, NO twin term) on JOINT holdout `{zˤ, sˤ}` in `hybrid_v3` (2 seeds tonight, 2,000 steps each, with inference strength sweep bundled), followed by a pre-registered conditional branch tomorrow (2 seeds of plain `flat_v2` `{zˤ, sˤ}` if plain composes; OR plain `zˤ`-only + twin-term `{zˤ, sˤ}` replication if plain fails).**

**Why this beats the other candidates:**
- Every existing holdout result used the twin term; nobody knows if Track S (plain supervision) already composes.
- **Joint `{zˤ, sˤ}` beats `zˤ`-only** at identical GPU cost (~2 GPU-h/seed): it tests 207 held-out tokens across *both* voiced and voiceless sibilants, eliminates leakage from seen `sˤ` $\to$ held-out `zˤ` (testing true cross-manner composition from stops/taps/dentals to sibilants), matches the existing `joint holdout {zˤ, sˤ}` twin-term checkpoint (§33), and matches the Track C benchmark standard (`NEXT_CYCLE.md`).
- **2 seeds of `hybrid_v3` tonight beats 1 hybrid + 1 flat tonight:** Given the observed 1/3 base-loss seed rate, 1 seed tonight has a 33% chance of an uninterpretable fluke; 2 seeds cuts double-fluke risk to 11% and avoids wasting tomorrow on `flat_v2` if plain `hybrid_v3` doesn't compose at all.
- **Bundling the strength sweep** ($s \in \{0, 0.5, 0.75, 1.0, 1.25, 1.5\}$) on the new checkpoints (plus existing `K0Lb` as a 5-min sidecar) costs ~15 minutes of GPU inference and captures Candidate 3 for free — critically separating *"plain cannot compose"* from *"plain composes at lower gain"*.

**Pre-launch checks (15 min before unattended run):**
1. Audit data exclusion: confirm ZERO `zˤ` or `sˤ` tokens (including stressed, geminate, length-marked, NFC/NFD variants) in either acquisition rows or replay pool.
2. Read the existing twin-term `joint holdout {zˤ, sˤ}` checkpoint on the exact same panels/metrics (not shown in §§13–15; NOT VERIFIED here) so the twin-term baseline is fixed before reading tonight's results.
3. Score **RAW weights as primary** (log EMA only as secondary diagnostic) to prevent the Q6 EMA frame-cap defect from invalidating the run.

**Exact design:**
- **Tonight (4 GPU-h, unattended):**
  - **Arm:** `hybrid_v3` initialized from `W2-HYBRID`; exact `K0Lb` plain supervised + replay trainer/hyperparameters (no twin term, no new trainer code), 2,000 steps, `{zˤ, sˤ}` rows excluded.
  - **Seeds:** 2 independent acquisition seeds (seeds 1 and 2).
  - **Panels (all evaluated on RAW weights; EMA logged separately):**
    1. Held-out `zˤ` (150 tokens) at $s \in \{0.0, 0.50, 0.75, 1.00, 1.25, 1.50\}$.
    2. Held-out `sˤ` (57 tokens) at $s \in \{0.0, 1.00, 1.50\}$.
    3. **Plain-twin control** (plain `z` and `s` without nearby emphatics): specificity / false-alarm & base-preservation check.
    4. **Seen pharyngealized manipulation check** (e.g., `dˤ, tˤ, rˤ`): verifies 2,000 plain steps actually acquired pharyngealization at all.
    5. **Anchor retention / duration panel**: frame-cap hit rate and length ratio vs anchor.
- **Gates (must hold in both seeds on raw weights):**
  - **G1 (coverage/stability):** frame-cap hit rate $\le$ anchor + 5 pp; `zˤ` deletion rate at $s=1.0 \le 15\%$ ($\le 22/150$).
  - **G2 (specificity):** isolated plain-twin `z` marked $\le 0.10$ and decoded as `z` $\ge 0.80$; plain `s` marked $\le 0.10$ and decoded as `s` $\ge 0.85$.
  - **G3 (acquisition check):** seen pharyngealized segments marked $\ge 0.60$.
- **Pre-registered Decision Rule** (using $\Delta_{\text{lane}} = \text{marked}(s=1) - \text{marked}(s=0)$ and exploratory `joint = marked AND decoded base`, anchored to twin-term baselines `zˤ` joint `0.44–0.52` and `sˤ` joint `0.46`):
  - **Outcome A (Plain composes):** G1–G3 pass in both seeds; 2-seed mean `zˤ` joint $\ge 0.40$ ($\ge 60/150$) with $\Delta_{\text{lane}}(z^\varsigma) \ge +0.40$ AND mean `sˤ` joint $\ge 0.35$ ($\ge 20/57$) with $\Delta_{\text{lane}}(s^\varsigma) \ge +0.30$ (neither seed below `0.30` on `zˤ` joint).
    - *Tomorrow (4 GPU-h):* Run **2 seeds of plain `flat_v2`** on joint holdout `{zˤ, sˤ}` (precondition: verify `flat_v2` parent is strictly matched to `W2-HYBRID` in pool/steps/seed).
    - *Track S / C allocation:* **Converge trainers.** Retire the twin term from Track C baselines (eliminating a major confound and hyperparameter); Track S's recipe *is* the base compositional trainer. Focus Track C entirely on encoder/backbone inductive bias (`hybrid_v3` vs `flat_v2`, backbone separatrix) and calibrated identity.
  - **Outcome B (Plain fails to compose despite acquiring seen emphatics):** G3 passes ($\ge 0.60$ on seen emphatics), BUT 2-seed mean `zˤ` joint $< 0.20$ (or $\Delta_{\text{lane}} < +0.20$) AND `sˤ` joint $< 0.20$ at **both** $s=1.0$ and $s=1.5$ (while existing twin-term `{zˤ, sˤ}` clears $\ge 0.35$).
    - *Tomorrow (4 GPU-h):* Run 1 seed of **plain `hybrid_v3` `zˤ`-only holdout** (rules out `{zˤ, sˤ}` difficulty as the cause) + 1 seed (seed 2) of **twin-term `{zˤ, sˤ}`** (confirms twin-term `{zˤ, sˤ}` replicates).
    - *Track S / C allocation:* **Maintain split tracks.** Track S stays the seen-segment production default; Track C is justified as a distinct research track because plain supervision memorizes seen emphatics without generalizing the modifier lane — focus Track C on *what* in the twin term induces composition (e.g., gradient balance vs contrastive base-modifier separation).
  - **Outcome C (Gain-limited / Pareto-shifted / seed-split):**
    - *C1 (G3 fails, OR $s=1.0$ under-marks but $s=1.5$ lifts `zˤ` joint $\ge 0.40$ and `sˤ` joint $\ge 0.35$ with intact base):* Plain **does** compose directionally, just under-amplified at 2,000 steps. *Tomorrow:* run 1 seed plain `{zˤ, sˤ}` to **4,000 steps** + 1 seed plain `flat_v2` `{zˤ, sˤ}` (2,000 steps, also swept to $s=1.5$). *Allocation:* Shift Track C from twin-term engineering to training horizon / modifier gain calibration inside Track S.
    - *C2 (1 seed passes, 1 seed loses base — OR plain gets `0.20–0.40` joint with materially higher decoded base than twin-term at equal marking):* *Tomorrow:* run seed 3 of plain `{zˤ, sˤ}` + 1 seed plain `flat_v2` `{zˤ, sˤ}` to pin down the Pareto curve and seed stability.

**Falsifiable predictions before the run (grounded in §33 `K0Lb` `cos_out = 0.65` vs twin-term `0.55–0.60`):**
1. At $s=1.0$, plain `{zˤ, sˤ}` will **mark less** than twin-term (`zˤ` marked $\approx 0.30\text{--}0.55$, `sˤ` marked $\approx 0.20\text{--}0.40$) while **preserving the base better** (`z` $\approx 0.80\text{--}0.88$, `s` $\approx 0.88\text{--}0.95$, no catastrophic seed collapse).
2. Crucially, unlike twin-term `zˤ` (which collapsed at $s=1.25\text{--}1.50$), plain `{zˤ, sˤ}` will **gain joint identity at $s=1.25\text{--}1.50$ on both `zˤ` and `sˤ`** (Outcome C1), indicating the twin term mainly drove modifier amplitude higher up the threshold curve — pushing `zˤ` onto the base-collapse cliff edge.

---

### 5. What must NOT be claimed

- **From the probe (`front_norm_probe.py` / §33):**
  - Do NOT claim `front_norm` is inoperative (measuring a normalizing layer with scale-invariant cosine misses the `1.0 -> 0.46` amplitude drop of the core).
  - Do NOT claim `cos_post` or `cos_out` measures base recoverability or base preservation (on a unit sphere, stronger orthogonal marking *necessarily* lowers cosine — hence `A-only` has the lowest `cos_out = 0.48` and strong base decoding).
  - Do NOT claim seeds 1–3 are identical in the encoder (the probe disabled `lang_film` via `lang_ids = 0` and disabled `dwconv` context mixing via `L = 1`).
  - Do NOT claim any causal or acoustic link between `ratio_mod_core` and the strength trade-off.
- **From Variant V1 (`hybrid_v4`):**
  - Do NOT claim LayerNorm placement caused any gain unless ablated against `hybrid_v3` initialized at the same `0.25` modifier-to-core ratio.
  - Do NOT claim V1 preserves core amplitude at the backbone input without verifying geometry after `ctx_blocks`, `out_norm`, and final spherical projection.
  - Do NOT claim V1 "fixes base loss" from a higher decoded `z` at $s=1.0$ if marking is lower (must beat `hybrid_v3` on the **matched-marking Pareto curve** across $s$, with calibrated identity, not uncalibrated ASR).
  - Do NOT claim V1 is compositional without checking `inter` did not absorb the modifier lane (`inter_in` reads modifier bits!).
  - Do NOT claim V1 is rejected or accepted from front re-initialization on `W2-HYBRID`.
- **From the proposed Q4 experiment:**
  - Do NOT claim general compositional generalization across languages, articulatory classes, or parent seeds from `{zˤ, sˤ}` in Kabyle on one parent (`W2-HYBRID`).
  - Do NOT claim calibrated phonetic identity from the uncalibrated recogniser alone (especially given the `0.89` vs `0.41` base-swap discrepancy).
  - Do NOT claim plain training eliminates the 1-in-3 seed base-loss failure from 2 passing seeds ($P(\text{2/2 pass} \mid p_{\text{fail}} = 1/3) = 44\%$).
  - Do NOT claim "plain supervision cannot compose" if seen emphatics fail G3 or if $s=1.5$ recovers composition (that is gain/horizon under-training, not structural inability).
  - Do NOT transfer raw-weight results to EMA checkpoints while the Q6 EMA duration/frame-cap defect is unresolved.

---

### 6. EMA +35% duration & frame-cap defect (mechanism and cheapest separation test)

A uniform +35% stretch and surge in frame-cap hits **on every panel** (including long-trained anchor languages, while encoder EMA and raw weights agree to 0.01 in §33) points first to **(A) a partial-EMA / state mismatch** — specifically an EOS/stop head, conditioning projection, LayerNorm affine, or non-parameter buffer excluded from `ck["ema"]` (or mismatched in precision/update scope) so the stop classifier reads an EMA-averaged backbone state slightly shifted off its raw-calibrated threshold — and second to **(B) non-convex averaging of a noisy constant-LR trajectory**, where averaging oscillating backbone iterates shrinks attention Q/K and EOS-projection norms, blunting cross-attention alignment progression and depressing EOS logits below the stop threshold; **(C) pure lag of a restarted 110–220-step EMA** is least likely to cause +35% stretching on *already-converged anchor panels* at step 2,000 (where step-0 weight has decayed to $e^{-2000/220} \approx 10^{-4}$), unless raw stop behavior itself is still drifting heavily between steps ~1,800 and 2,000. The cheapest decisive separation on **existing checkpoints** takes ~10 minutes total: (1) on **CPU (10 s)**, diff `ck["ema"]` keys against every trainable parameter and buffer of `model` and `cpe` (immediately catching missing EOS/norm/adapter tensors) and compute per-module norm ratios $\|\theta_{\text{ema}}\|/\|\theta_{\text{raw}}\|$ (catching constant-LR norm shrinkage); (2) on **GPU (~5–10 min, 20–30 utterances from one anchor panel)**, score **raw weights of an earlier snapshot** ($t - 200$ to $t - 500$, e.g., `K0` vs `K0Lb` or the previous checkpoint) to test **lag** directly — if earlier raw has normal duration, lag is ruled out; then score both **module swaps** (`EMA backbone + RAW EOS/stop head`, plus `EMA backbone + RAW encoder`) to test **partial-EMA / EOS mismatch** and the **Euclidean midpoint of two normal-duration raw checkpoints** $\frac{1}{2}(\theta_{\text{raw}}(t_1) + \theta_{\text{raw}}(t_2))$ — if averaging two normal raw checkpoints immediately reproduces the +35% stretch and frame-cap hits, **constant-LR trajectory averaging** is proven.

---

### Ranked next actions (at most 5)

1. **Run the 10-minute EMA diagnostic (CPU key/norm audit + earlier-raw / EOS-swap / raw-midpoint inference on 20–30 utterances) BEFORE launching tonight's run** — immediately determines whether EMA is a missing-tensor bug or constant-LR averaging, and locks RAW weights as the primary evaluation target for tonight.
2. **Launch tonight's 4 GPU-hour unattended Track C experiment:** 2 seeds of plain supervised + replay (`K0Lb` recipe, 2,000 steps, NO twin term) on `hybrid_v3` with joint holdout `{zˤ, sˤ}` (after verifying zero NFC/NFD/geminate leakage and reading the existing twin-term `{zˤ, sˤ}` baseline), bundling the $s \in \{0, 0.5, 0.75, 1.0, 1.25, 1.5\}$ inference sweep on RAW weights across held-out `zˤ`, held-out `sˤ`, plain-twin controls, seen emphatics, and anchor retention.
3. **Run the CPU contextual encoder probe (<1 min) + existing-WAV acoustic audit (<15 min) while tonight's GPU trains:** (a) layer-by-layer linear base decodability (projected & unprojected), parallelogram error, and full-encoder `s`-sweep in target Kabyle language on real 150-token `zˤ` / 57-token `sˤ` contexts across seeds 1–3, seen, and `A-only`; (b) forced-aligned sibilant energy, voicing/HNR, duration, and recogniser confusion matrices on seed 2 and seed 1 ($s=1.0\text{--}1.5$) WAVs to bound evaluator artefacts and inspect the `0.89` vs `0.41` base-swap gap.
4. **Run the 20-minute GPU causal mechanism probes on existing checkpoints (before approving any V1 architecture work):** (a) 2×2 `enc × backbone` swap between seeds 1 and 2 + attention-mass logging across $s=0.5\text{--}1.5$; (b) encoder-output $\alpha$-sweep vs core-preserved post-`front_norm` sweep on seed 1; (c) matched `/a_a, i_i, u_u/` carrier probe. Use these to decide whether to **kill V1 immediately** (if the separatrix is in the backbone) or replace V1 with `hybrid_v4_split` (disjoint subspace + bounded $\beta$ + `mod_gate.bias=0` + guarded `inter`).
5. **Execute tomorrow's 4 GPU-hour conditional branch per the pre-registered rule:** 2 seeds of plain `flat_v2` joint holdout `{zˤ, sˤ}` if tonight clears Outcome A (testing hybrid vs flat at equal plain data); OR 1 seed plain `zˤ`-only + 1 seed twin-term `{zˤ, sˤ}` if Outcome B; OR 4,000-step plain + `flat_v2` swept to $s=1.5$ if Outcome C1.
