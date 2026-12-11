I can see the `END OF INPUT` marker and all 5 inlined files (`NIGHT_READOUT.md`, `NIGHT_PLAN.md`, `READOUT.md`, `VALIDATION.md`, `upbn/encoder.py`).

---

### 1. Is the hypothesis licensed by the tables? Alternatives and cheapest separating measurements

**Verdict: Only a much narrower first half is licensed; the second half is NOT licensed and is actively undermined by the existing numbers.**

- **Licensed**: In *one seed (seed 1) of one parent*, the modifier lane is **necessary** for the pair-probe score on held-out `zˤ` (`0.727 → 0.087`, `−0.640 [−0.715, −0.564]`, matching feature removal `0.073` and output replacement `0.067`, while adding a norm-matched random vector drops it by only `−0.173`).
- **Not licensed**:
  - *"Causally controls"* requires sufficiency (unread) and acoustic validity (the probe fires on non-`z` outputs: atomic `<unk>` gets `0.42` with `1/150` `marked & z`; shuffled seed 1 gets `0.22` with `0/150` `marked & z`).
  - *"At its trained strength it interferes with base-consonant identity / voicing"* fails on the tables themselves: on **seed 1**, `decoded as z` is `0.75` vs `hybrid seen` `0.78`, `flat seen` `0.78`, and `flat held-out` `0.77`; `marked & decoded otherwise` is **`31` vs `hybrid seen`'s `30` and `flat seen`'s `29`**; and **`decoded s = 0`**! Almost the entire `0.75 → 0.52` drop in `marked & z` on seed 1 comes from lower marking recall (`109` vs `142`), not worse base preservation among marked tokens (`78/109 = 71.6%` vs `hybrid seen 112/142 = 78.9%` and `flat seen 86/115 = 74.8%`).

**Simpler alternative explanations and the cheapest measurement separating each:**

1. **Recogniser mismatch (no `zˤ` symbol) + `0.87` real-speech ceiling**:
   - *Mechanism*: Even on real human `zˤ`, the recogniser decodes non-`z` on `13%` of tokens, and `18` of those `~19` non-`z` tokens are probe-marked—pharyngealisation itself pushes the recogniser off `z`. Both *seen* arms (`hybrid seen` `0.78`, `flat seen` `0.78`) drop another ~9 points on synthesised `zˤ`. Removing the modifier lane turns `zˤ` back into plain `z`, restoring the plain-`z` recogniser rate (`0.87`) without proving any base damage at `α = 1`.
   - *Cheapest separator*: **0 GPU-h (CPU on existing audio)** — run the recogniser on real plain `z` (from the 118-token plain-twin panel), extract full confusion matrices for the `18 / 30 / 31 / 37 / 56` `marked & non-z` tokens, and regress `P(non-z)` on pair-probe log-odds for real `zˤ`. Add **~0.1 GPU-h** for vocoder **copy-synthesis** of real `zˤ` and plain `z` to measure the synthesis ceiling directly (`0.87 → ?`).

2. **Raw architectural norm-swamping at `front_norm` (untrained init norm, NOT "trained strength")**:
   - *Mechanism*: In `upbn/encoder.py`, `self.modifier` is initialised with `std = 0.5` (expected L2 norm `0.5 * √256 = 8.0`) and `mod_gate.bias = 2.0` (`sigmoid = 0.88`). `VALIDATION.md` confirms `‖core‖ = 3.51` vs gated modifier `5.28`—and an **untrained** modifier (labialised) has norm **`5.38`**! Because `front_norm = LayerNorm(256)` runs immediately after `core + mod + inter`, *any* active modifier vector (trained or not) swamps `core`'s post-LayerNorm variance to `~31%` (`3.51² / (3.51² + 5.28²)`). Direct smoking gun in Table 2: **`hybrid parent` (never trained on Kabyle!) already has `19` tokens decoded as `s` (`0.77` z)**, and adding a norm-matched random vector to seed 1 flips `decoded s` from **`0 → 11`** (`decoded z: 0.75 → 0.69`).
   - *Cheapest separator*: **~0.2 GPU-h** (2 inference cells on `zˤ`): (a) run `hybrid parent` with modifier lane removed (if its `19` `s`-decodings vanish, the untrained norm alone causes devoicing); (b) on `hybrid held-out` seed 1 & seed 3, *replace* the pharyngeal modifier vector with the untrained labialised row (norm `5.38`). If `decoded z` drops and `decoded s` jumps to `10–20`, the cause is `LayerNorm` core-dilution by a huge modifier norm, not the trained pharyngeal direction.

3. **Seed noise / seed-3 directional drift (`sˤ`-voicelessness leakage in one seed)**:
   - *Mechanism*: `decoded s` is `0` (seed 1), `11` (seed 2), `22` (seed 3), while `decoded z` is `0.75, 0.67, 0.53`. Meanwhile `hybrid seen` seeds 2–3 and `flat held-out` seeds 2–3 are **missing from Table 2** (Table 2 only shows `hybrid seen` seed 1, which itself had an anomalous twin FA of `0.333`!). Seed 3 also has the highest marked rate (`0.813`) and highest FA (`0.083`): its `modifier[pharyngeal]` row or `mod_scale` may simply have drifted larger or closer to voiceless `sˤ`/`tˤ` during stochastic acquisition.
   - *Cheapest separator*: **0 GPU-h (CPU)** — run the recogniser on already-generated day-queue audio for `hybrid seen` seeds 2–3 and `flat held-out` seeds 2–3; inspect the 3 held-out checkpoints directly for `‖gate * mod_scale * modifier[pharyngeal]‖`, `‖core(z)‖`, and `cos(modifier[pharyngeal], core(s) − core(z))`.

4. **Held-out arm simply under-trained on `z` in emphatic / vowel-backed contexts (plus deletion/alignment slips)**:
   - *Mechanism*: Holding out `zˤ` deletes `131` training tokens of voiced sibilants in emphatic contexts; `hybrid held-out seed 1` has `10` deletions (vs `4` in `hybrid seen`, `1` in `lane removed`), accounting for over half its gap to `seen`. Also `flat held-out` (no modifier lane) has `4` `s`-decodings vs `0` in `flat seen`, and `output replaced by z's` still produces `5` `s`-decodings vs `0` in `lane removed`.
   - *Cheapest separator*: **0 GPU-h (CPU on existing audio)** — tabulate `decoded z`, `decoded s`, and `deleted` on the plain-`z` panel across `hybrid seen` and `hybrid held-out` seeds 1–3; check if the `10` deleted and `22` `s`-decoded tokens cluster in word-final / pre-voiceless / geminate contexts or show ±1-phone alignment shifts in the free decoding.

5. **Probe non-specificity (rewarding voiceless `sˤ` or distortion as marked `zˤ`)**:
   - *Mechanism*: Seed 3 has the *highest* probe score (`0.813`) alongside the *worst* `z` decoding (`0.53`) and *most* `s` (`22`). Because `<unk>` (`0.42`) and `shuffled` (`0.50`) score high on the probe without producing `z`, the `zˤ|z` probe may score `sˤ`-like or muffled fricatives as "marked".
   - *Cheapest separator*: **0 GPU-h (CPU)** — score **real `s` and real `sˤ`** through the `zˤ|z` pair probe, and split seed 3's probe scores across its `66` `z`-decoded vs `22` `s`-decoded vs `8` deleted tokens.

---

### 2. Critique of the modifier-strength sweep (`ZXSW` / `ZXS3` / `ZXSEEN`)

**Can the design show a trade-off?**
**No — not a causal trade-off attributable to trained pharyngeal strength.** First, the full 5-point sweep (`ZXSW`) is run on **seed 1**, which has **`0` `s`-decodings** and `decoded z = 0.75` (nearly equal to `hybrid seen` `0.78`), while **seed 3** (`22` `s`, `0.53` `z`) gets only 3 points (`0, 0.5, 0.75`) and **seed 2** (`11` `s`) is omitted. Second, the design confounds four separate effects:

1. **Inference scaling of the gated lane (`α * mod_scale * (gate @ modifier)`)**:
   - **Nonlinear `LayerNorm` core-dilution**: Scaling `α` from `0 → 0.5 → 1.0 → 1.5` does not hold `core` fixed; because `‖core‖ = 3.51` and `‖mod‖ = 5.28`, `core`'s post-`front_norm` variance share swings from **`100% → 64% → 31% → 16%`**. Any rise in `decoded z` at `α = 0.5` cannot separate "less pharyngeal interference" from "giving `core` back twice its LayerNorm variance".
   - **Off-distribution manifold shift (`−0.17` fragility)**: `lang_film`, `ctx_blocks`, and `out_proj` only ever saw `α ≈ 0` (plain) and `α ≈ 1` (emphatic) during training. Table 1 already proves the network is materially sensitive to OOD perturbations of this norm (`−0.173` marked drop, `−0.06` `decoded z`, and `0 → 11` `decoded s` when adding a random vector). Thus degraded performance at `α ∈ {0.25, 0.5, 0.75, 1.25, 1.5}` mixes OOD fragility with genuine dose-response; conversely, a *lack* of trade-off at inference cannot rule out that *training* with a smaller modifier works.
   - **Interaction term left unscaled**: `inter` still reads raw `x_pharyngeal = 1` while `α` scales the lane; negligible at norm `0.05` on held-out seed 1, but unmeasured on `ZXSEEN`.

2. **Speaker selection/report split**:
   - **Underpowered**: Splitting `150` tokens / `122` speakers leaves **`~75` tokens (`~61` speakers) per half**, inflating CI half-widths by `√2` (from `±0.07` to `±0.10`). On seed 1, there are only `31` `marked & non-z` tokens total (`~15` in the report half) — leaving almost no headroom to detect a statistically significant gain on `marked & z` while keeping `marked` within `0.10`. Splitting the `24`-token plain-twin panel leaves `~12` tokens per half (useless).
   - **Prompt/context leakage**: Splitting by *speaker* allows identical sentences/lexical contexts to sit in both halves, leaking context-specific selection bias from selection to report.

3. **Reading `"decoded as z"` from a recogniser without pharyngealised symbols**:
   - **Built-in artefactual trade-off**: Because the recogniser lacks `zˤ` and prefers plain `z` (`0.87` at `α=0` vs `0.78` on `hybrid seen`), weakening pharyngealisation (`α < 1`) *mechanically* increases `decoded as z` even if the underlying consonant was always voiced `zˤ`. It measures proximity to plain `z`, not base-consonant preservation.
   - **Collapsed error taxonomy**: `non-z` lumps benign `zˤ → ð/ʒ` confusions, genuine devoicing (`s`), and deletions (`10` in seed 1).

4. **Missing control cells**:
   - **Scaling an UNTRAINED / UNRELATED modifier on `zˤ`** (e.g. labialised, norm `5.38`, at `α ∈ {0.5, 1.0, 1.5}`): directly isolates `LayerNorm` core-dilution / OOD norm effect from the trained pharyngeal vector.
   - **Norm-matched random vector *replacing* (not added to) the modifier lane at each `α`** (`0.5, 1.0, 1.5`): Table 1's random control *added* noise on top of the pharyngeal vector (increasing total norm by `~√2`); replacement at matched norms gives the true OOD baseline for `decoded z` and `decoded s`.
   - **Scaling the pharyngeal modifier on plain `z`** (the `118`-token plain-twin panel, `α = 0.5, 1.0, 1.5`): isolates the modifier lane cleanly from emphatic sentence context and `inter` (where `x_pharyngeal = 0`).
   - **LayerNorm-compensated scaling**: fix post-`front_norm` `core` amplitude while varying modifier strength, separating *norm swamping* from *directional collision* with voicing.
   - **Vocoder copy-synthesis of real `zˤ` and plain `z`**, plus **`ZXS2` (seed 2)** and `hybrid parent` at `α = 0`.
   - *(Note: the addendum's plain-twin invariance check is a software smoke test, not a scientific control — on plain `z`, `x_pharyngeal = 0`, so `α` multiplies zero.)*

---

### 3. Independent acoustic evidence of devoicing vs recogniser artefact

**1. Measurements on the consonant span (independent of both the recogniser and the pair probe):**
- **Independent span localization**: Do NOT use the free recogniser's boundaries (circular). Use forced alignment with a voicing-neutral sibilant class `[s/z]` refined by an acoustic high-frequency energy ratio detector (`E[4–8 kHz] / E[0.1–1 kHz]`) between flanking vowels; evaluate the **interior 50–60%** of the fricative span (avoiding vowel-edge voicing bleed).
- **Primary voicing metrics** (computed at native sample rate, 25 ms window / 10 ms hop):
  1. **Voiced-frame fraction (`VFF`)**: share of interior frames with periodic F0 detected by an independent tracker (e.g., pYIN / Praat autocorrelation) consistent with the utterance's own median F0.
  2. **Flanking-vowel-normalized low-frequency voice-bar energy (`ΔE_low`)**: `E[60–400 Hz]` (or `[0.7·F0, 2.5·F0]`) in the fricative interior minus mean `E_low` of the flanking vowels (in dB) — cancels speaker/channel loudness.
  3. **Low-band periodicity (`r_max(F0)` / `HNR[60–500 Hz]`)**: peak normalized autocorrelation at the speaker's F0 lag.
- **Secondary diagnostic metrics** (to distinguish `sˤ`, plain `s`, and strongly pharyngealised `zˤ`): fricative **duration**, high-frequency **spectral centroid (`CoG`, `2–10 kHz`)**, and **flanking-vowel F2 lowering** (speaker-normalized pharyngealisation cue).

**2. Calibration on real `z / s / zˤ / sˤ` (and copy-synthesis):**
- **Must calibrate on `zˤ` vs `sˤ`, NOT just plain `z` vs `s`**: Pharyngeal constriction raises supraglottal impedance and naturally weakens the voice bar in real `zˤ` relative to plain `z`.
- Fit a fixed low-dimensional acoustic voicing score (e.g., 3-feature linear/logistic classifier on `VFF, ΔE_low, r_max(F0)`) via speaker-stratified CV on **real `zˤ` vs real `sˤ`** AND verify it on **real `z` vs real `s`** and **vocoder copy-synthesised `zˤ` vs `sˤ`** (confirming the vocoder preserves voice bars).
- **Calibration gate**: require speaker-held-out ROC-AUC `≥ 0.90` (or `FPR ≤ 0.10` on real & copy-synthesised `zˤ` at `TPR ≥ 0.85` on `sˤ`). Also stratify by phonetic context (intervocalic vs word-final / pre-voiceless cluster, where natural devoicing occurs).

**3. Minimum counts:**
- **Calibration**: `≥ 50` tokens and `≥ 25` speakers per class (`z, s, zˤ, sˤ`); since the `sˤ` test panel has `57` tokens (`53` speakers), supplement from non-panel Kabyle real speech if available, or report exact bootstrap CIs.
- **Seed-3 test (`n = 22` `s`-decoded tokens)**: Paired comparison on those **exact 22 utterances** (`~18–22` speakers) against (i) real `zˤ`, (ii) `hybrid seen`, and (iii) `seed 3` at `α = 0` (`lane removed`) has adequate power for a true voicing collapse (`d ≥ 0.8–1.5`).
- **System-level claim**: `1` seed (`22` tokens) cannot establish a general devoicing mechanism; require the paired acoustic voicing shift (`α = 1` vs `α = 0` and `held-out` vs `seen`) across **all 3 held-out seeds** (or `≥ 3` seeds / 2 parents).

**4. Decision boundary (devoicing vs recogniser artefact):**
- **Accept genuine devoicing** (on seed 3's 22 tokens) only if: (a) calibration passes on real & copy-synthesised `zˤ|sˤ`; (b) `≥ 70%` of the 22 tokens classify acoustically as voiceless (`s/sˤ` distribution); (c) the paired drop in `VFF` and `ΔE_low` vs **both** real `zˤ` and `seed 3 (α = 0)` on the same 22 utterances has a 95% speaker-bootstrap CI clearly excluding zero, and is NOT already present in the real recordings of those contexts.
- **Call it a recogniser artefact** if: (a) the 22 tokens retain `zˤ`-level acoustic voicing (`VFF`, `ΔE_low`, `r_max(F0)` indistinguishable from real `zˤ` and seed 3's `z`-decoded tokens, `≥ 70%` acoustically voiced) while showing deeper vowel F2 lowering, higher fricative RMS/CoG, or longer duration; OR (b) the real recordings of those 22 contexts are already acoustically devoiced and seed 3 merely crosses the recogniser's threshold; OR (c) the consonant span shows deletion / alignment slip rather than voiceless frication.

---

### 4. Explaining the `zˤ` vs `sˤ` asymmetry

**Ranked explanations (strongest to weakest):**

1. **Donor exposure asymmetry coupled with `flat`'s shared pharyngeal column (nearest-neighbour MLP interpolation)**:
   - When `sˤ` is held out, `flat` sees **`131` `zˤ` tokens**—a segment at **Hamming distance 1** (voicing only) in its 87-D input. `flat`'s 2-layer MLP interpolates along the shared pharyngeal column so strongly that held-out `flat` (`0.456 / 0.089`) nearly equals *seen* `flat` (`0.491 / 0.089`)! When `zˤ` is held out, the only sibilant emphatic left is `sˤ` with just **`42` tokens** (3× fewer), while voiced `ðˤ` differs in place/manner—too sparse/distant for `flat`'s MLP (`0.09–0.20`), whereas `hybrid`'s additive modifier lane pools across all emphatics.
2. **Low power, compressed dynamic range, and unverified probe reliability on 57 `sˤ` tokens (plus 1 seed only)**:
   - On `57` tokens, `hybrid − flat` is `+0.097 [−0.063, +0.272]`—a genuine `+0.20` hybrid advantage is not excluded. All *seen* arms are compressed on `sˤ` (`hybrid seen 0.684/0.133`, `flat seen 0.491/0.089`, `shuffled seen 0.509/0.044`; `hybrid seen − flat seen` IS significant at `+0.193 [+0.036, +0.339]`), squeezing the held-out margin. Worse, `shuffled` also scores `0.474` on `sˤ` (just like `0.45–0.50` on `zˤ` where it produced `0` `z`!), and there is **no identity/voicing readout on `sˤ`**: `flat` may be synthesizing voiced `zˤ` (copied from the `131` `zˤ` tokens) and still passing the `sˤ|s` probe.
3. **Context / emphasis-spread / speaker effects**:
   - After 1,000 Kabyle steps, *every* arm (`hybrid`, `flat`, `shuffled`) learns contextual emphasis spread from flanking vowels and other emphatics in the sentence (explaining why `hybrid`/`shuffled` parents start low at `0.14–0.16` while all 3 held-out arms jump to `0.46–0.51`).
4. **`flat`'s shared pharyngeal column *without* exposure asymmetry**:
   - Cannot explain the asymmetry by itself: `flat` has the same pharyngeal column for `zˤ` and similar parent baselines (`R − FA`: `+0.089` on `sˤ` vs `+0.055` on `zˤ`), yet fails on `zˤ` (`0.09–0.20`). Something else (Rank 1's 131-vs-42 asymmetry, or proximity to voiceless `tˤ`) must break the symmetry.
5. **Higher acoustic salience of pharyngealisation in voiceless sibilants (`sˤ`)**:
   - **Contradicted by the seen arms**: every single encoder's *seen* recall is substantially **lower** on `sˤ` (`hybrid 0.684`, `flat 0.491`, `shuffled 0.509`) than on `zˤ` (`hybrid 0.84–0.95`, `flat 0.62–0.87`, `shuffled 0.77–0.92`).

**What the queued cells discriminate:**
- **`SXH / SXF` (feature removed on `sˤ`)**: Discriminates **Rank 1/4 (pharyngeal input bit in `flat`)** vs **Rank 3 (pure context/speaker spread)**. If `SXF` collapses `flat` to twin FA (`~0.09`), `flat` genuinely uses the pharyngeal column; if `flat` stays high while `SXH` collapses `hybrid`, `flat` was riding context/leakage.
- **`XZS` (joint `{zˤ, sˤ}` holdout, both panels)**: Discriminates **Rank 1 (`zˤ → sˤ` 1-bit interpolation)** vs **non-sibilant generalization in `flat`**. If `flat` collapses on `sˤ` in `XZS` while `hybrid` holds on both panels, `flat`'s day `sˤ` result was interpolation from `zˤ`. If `flat` keeps `~0.45` on `sˤ` without `zˤ`, `zˤ` was not the donor (pointing to voiceless `tˤ` or context).
- **`XJH / XJF` (`{zˤ, ðˤ}`)**: Tests voiced-obstruent dependence for `zˤ`, not `sˤ` directly.

**What remains untested:**
1. **Token-count vs segment-identity asymmetry**: No cell downsamples `zˤ` from `131 → 42` tokens when holding out `sˤ` (or tests holding out `{sˤ, tˤ}`).
2. **Consonant identity / voicing on `sˤ`**: Whether `flat` (and `shuffled`) on held-out `sˤ` actually produce `s`, or voice-bleed into `zˤ` (`0 GPU-h` to check with the recogniser on existing audio!).
3. **Seed variance on `sˤ`**: All `sˤ` and `XZS` runs are 1 seed on 57 tokens.
4. **Neighbour-replacement causal cell on `sˤ`**: Needed if `SXF` gives an intermediate drop (separating partial feature use from context spread).
5. **Real-speech ceiling & cross-probe leakage**: Real `sˤ` score on the `sˤ|s` probe and real `zˤ` false-alarm rate on the `sˤ|s` probe are unreported.

---

### 5. One 8 GPU-hour pilot for a more disentangled hybrid

**Choice: Norm-bounded, core-normalised modifier lane (`hybrid_v3_bounded_mod`)** — fixing the **measured structural bug** in `upbn/encoder.py` (`‖modifier‖ ≈ 5.28–5.38` vs `‖core‖ = 3.51` before `front_norm`, which halves `core` amplitude via `LayerNorm` and already causes `19` `s`-decodings in the untrained `hybrid parent`).

- **Exact single-variable change** (do **not** also remove `inter` in the same pilot — `inter` norm is `0.05` and `-0.033 [-0.084, +0.013]` on Table 1; bundling two edits confounds attribution):
  - Normalise `core` *before* adding the modifier: `h_core = front_norm(core)`.
  - Unit-normalise each modifier row `m_k = modifier[k] / (‖modifier[k]‖ + ε)` and replace unconstrained `mod_scale` with a bounded scalar `ρ_max · sigmoid(raw_scale)` (with `ρ_max = 0.5`, initialised at `~0.08–0.10`), adding `h_core + mod_contrib + inter` (with a final unit-variance rescale or no post-add `LayerNorm` that dilutes `core`).
  - Why this beats the other options first: (a) zero extra losses/proxies (no uncalibrated identity-probe hacking); (b) directly tests whether fixing `LayerNorm` core-dilution + huge untrained init norm fixes both parent `19 s` and held-out seed 2–3 base loss; (c) **pre-gate**: run ONLY after tonight's sweep + acoustic voicing confirm a real base/voicing defect (if Exp 2 below shows the defect is directional voiceless leakage rather than norm-swamping, pivot to **local contrast / base-invariance supervision** on the *existing* parent at `0.9 h/seed`, saving the `2.2 h` parent).

- **Budget (`7.5 GPU-h ≤ 8 GPU-h`)**:
  - `1` new parent (exact same seed, corpus, and recipe as `hybrid_v3` parent 1): **`2.2 h`**
  - `1` seen arm (`zˤ` in training, seed 1) + readouts: **`0.9 h`**
  - `3` held-out `zˤ` arms (seeds 1, 2, 3 — mandatory because devoicing was `0 / 11 / 22` across seeds!) + readouts: **`2.7 h`**
  - `1` held-out `sˤ` arm (seed 1) + readout (checks whether bounding the lane hurts the harder segment): **`0.9 h`**
  - Necessity + sufficiency + calibrated acoustic voicing & identity readouts (seed 1 + worst-voicing seed + parent): **`0.8 h`**

- **Matched control**: Existing `hybrid_v3` parent 1 + its seen arm (seed 1) + its 3 held-out `zˤ` seeds (1, 2, 3) + its `sˤ`-held-out arm (seed 1), **only** after verifying bit-identical training script, parent seed, acquisition seeds, and preservation parity. (If any recipe detail changed, split `8 h` as `2.2 + 0.9 + 0.9 = 4.0 h` fresh control vs `4.0 h` pilot, accepting single-seed variance.)

- **Results that make me ABANDON this direction (pre-registered kill rules)**:
  1. **Marking collapse**: Mean held-out `zˤ` `R − FA` across the 3 seeds falls `> 0.15` below matched `hybrid_v3` (below `~0.55`, or paired `pilot − hybrid_v3` 95% CI strictly negative on `≥ 2/3` seeds), OR seen `zˤ` `R − FA` drops `> 0.05` (bounding starves real phonetic marking).
  2. **Zero identity/voicing gain**: Across the 3 held-out seeds, calibrated acoustic voicing shows no paired improvement over `hybrid_v3` (still yields seed-level acoustic devoicing) AND `marked & decoded as z` fails to beat matched `hybrid_v3` (paired CI spanning zero or negative on `≥ 2/3` seeds, still well below `hybrid seen`), OR the new parent still produces `> 5/150` `s`-decodings. That refutes norm-swamping as the cause and forces a move to directional disentanglement (contrastive/orthogonal supervision).

---

### 6. Over-reading loopholes in the Addendum's reading rules

1. **Unverified recogniser promoted to a training-gate verdict (`"Trade-off supported"`)**: The addendum labels the decoding `"HYPOTHESIS only: uncalibrated reading"`, then immediately uses `"raising 'marked and decoded as the base' (paired CI > 0) while keeping marked within 0.1 of default"` to declare **"Trade-off supported → design D"** without any acoustic voicing check or norm-matched untrained control. Because the recogniser lacks `zˤ`, weakening pharyngealisation (`α < 1`) almost guarantees higher `decoded as z`—allowing a `-0.09` real drop in pharyngeal marking plus a recogniser preference for plain `z` to pass as a "trade-off".
2. **Point-estimate loophole on `"within 0.1 of the default"`**: On a ~75-token report half (CI half-width `±0.10`), a true marked-rate drop of `−0.18` can easily yield a point estimate of `−0.09` and pass; the rule puts a CI on the gain (`marked & z`) but NO CI bound on the marking loss.
3. **Undefined selection rule + `"some strength"` multiplicity**: The rule says *"any 'best strength' is chosen on the selection half"* without fixing the selection objective (e.g., max `marked & z`? subject to what floor?), and then writes *"on the report half, **some strength** below 1..."*—which lets an analyst scan all three `α < 1` values (and both `ZXSW` and `ZXS3`) on the report half, nullifying the split.
4. **Circular, insufficient recogniser self-check**: Requiring `≥ 0.80` `z` on real `zˤ` (already known to be `0.87` in Table 2!) and `≤ 0.10` `z`-as-`s` on *real plain `z`/`s`* does NOT test `zˤ`-as-`s` confusion on **synthesised** pharyngealised audio. Passing it will be over-read as calibration for devoicing.
5. **Over-reading `"No trade-off"`**: Concluding *"the base loss is not caused by the lane's size"* from an inference-time OOD sweep on **seed 1** (which has `0` `s`-decodings and `0.75` vs `0.78` `z`) conflates OOD inference fragility and lack of baseline defect on seed 1 with a refutation of architectural norm-bounding.
6. **Vacuous `"Invalid"` gate**: Checking whether `"plain-twin cells move"` only detects a software bug (`x_pharyngeal = 0` on plain `z`, so `α` multiplies zero). Meanwhile **frame caps and duration blow-up** are merely reported, not gated—an `α` that causes heavy frame-capping can still pass as valid.
7. **Unruled cells (`ZXSEEN`, `ZXS3` vs `ZXSW` disagreement, `SXH` `0.5/1.5`)**: `ZXSEEN` has no pre-registered falsification rule! If `ZXSEEN` shows the exact same `α = 0.5` bump in `decoded as z` as `ZXSW`, that proves recogniser plain-`z` bias rather than held-out interference—yet nothing in the rules blocks over-reading `ZXSW`. Similarly, there is no rule for `ZXSW` negative + `ZXS3` positive (inviting post-hoc switching to seed 3).
8. **`sˤ` mechanism over-claim**: `"a drop in both = the same feature carries it in both, and the missing hybrid advantage on sˤ is not a difference of mechanism"` is false. `flat` dropping under feature removal is completely compatible with **1-bit nearest-neighbour interpolation from `131` `zˤ` tokens** (a different mechanism from `hybrid`'s cross-segment additive modifier, which only `XZS` separates). Also `"drop to the twin's false-alarm level"` is undefined statistically on 57 tokens.

---

### Three most valuable next experiments (in order)

1. **Calibrated acoustic voicing, copy-synthesis, and existing-audio audit (`~0.2 GPU-h`, immediate prerequisite)**
   - **0 GPU-h (CPU)**: Run the recogniser on existing day-queue audio for `hybrid seen` seeds 2–3, `flat held-out` seeds 2–3, all `sˤ`-held-out arms (checking whether `flat`/`shuffled` produce `z` instead of `s`), and real plain `z`/`s`/`sˤ`; score real `s` and `sˤ` on the `zˤ|z` probe; inspect `‖core‖`, `‖mod‖`, and `cos(modifier[pharyngeal], core(s) − core(z))` across seeds 1–3.
   - **~0.2 GPU-h**: Vocoder copy-synthesis of real `z, s, zˤ, sˤ`; calibrate the 3-feature acoustic voicing battery (`VFF`, `ΔE_low`, `r_max(F0)` + vowel F2) on real & copy-synthesised `zˤ` vs `sˤ`, and run it on all 3 held-out `zˤ` seeds, `hybrid seen`, and `seed 3 (α = 0)`. *Resolves whether devoicing is real or a recogniser artefact before spending training GPU-hours.*

2. **Untrained/norm-matched replacement & LayerNorm-compensated inference controls (`~0.7 GPU-h`, repairs tonight's sweep)**
   - On the `zˤ` panel: (a) `hybrid parent` at `α = 0` (checks if its `19` `s`-decodings vanish); (b) replace the pharyngeal modifier on held-out seeds 1 & 3 with the **untrained labialised row (`5.38`)** and with a **norm-matched random vector (replacement, not addition)** at `α ∈ {0.5, 1.0, 1.5}`; (c) **LayerNorm-compensated scaling** holding post-`front_norm` `core` amplitude constant at `α ∈ {0.5, 1.0}`. Score with probe, recogniser, and the calibrated acoustic voicing battery from Exp 1. *Directly separates `LayerNorm` norm-swamping from directional `sˤ`-voicelessness leakage.*

3. **Targeted disentanglement pilot (`~7.5 GPU-h`, gated on Exps 1–2 and tonight's `P2H`/`XZS`)**
   - **If Exp 2 implicates norm-swamping**: Run the single-variable **`hybrid_v3_bounded_mod`** pilot from §5 (`1` matched parent `2.2 h` + `1` seen `0.9 h` + `3` held-out `zˤ` seeds `2.7 h` + `1` held-out `sˤ` seed `0.9 h` + causal/voicing readouts `0.8 h`), judged against matched `hybrid_v3` parent 1 with the pre-registered kill rules.
   - **If Exp 2 refutes norm-swamping and implicates directional voicelessness leakage**: Skip the new parent and run **local-contrast / base-invariant modifier supervision** on the *existing* `hybrid_v3` parent across 3 seeds (`2.7 h`) plus a **downsampled-`zˤ` (42-token) `sˤ`-holdout control** (`1.8 h`, `hybrid` + `flat`) to close the `zˤ`/`sˤ` asymmetry cleanly.
