### 1. Audit of 13.7's Inference (Host-Specific Cliff → Backbone Identifiability)

**Split verdict:**
- **Validates:** The 2–4× inter-seed acoustic variance on identical encoder vectors proves the **backbone** is underdetermined at `zˤ` (input geometry alone cannot generate seed-dependent divergence from the same input).
- **Breaks:** The `zˤ` vs `ðˤ` cliff asymmetry (`110–117 → 4–36` vs `14–20 → 12–19`) does **not** prove semantic confounding ("emphatic = non-sibilant") nor exclude pure input-geometry dilution.

**Strongest alternative not excluded by existing data — *Prior-mode collapse + interior-vs-boundary geometry (compounded by low-power recogniser scoring and context-block rescue)*:**
1. **`ðˤ` IS the `+m` prior:** `ðˤ` supplies **65%** of all emphatic training tokens (`960 / 1466` vs `220 tˤ`, `286 rˤ`). Under fixed-norm scaling at `s > 1`, shrinking the base share pushes *every* host toward the pure `+m` direction, whose backbone marginal prior is `ðˤ`. `zˤ` collapses *out* of `z` into `ðˤ`; `ðˤ` collapses *into itself*. Even without prior dominance, `e(ð, 1.0)` sits inside a wide trained Voronoi basin while `e(z, 1.0)` sits on an OOD decision boundary, so radial extrapolation along `+m` crosses a boundary only for `zˤ`—no feature confounding required.
2. **Measurement & context confounds:** `ðˤ` has only `n = 27` tokens (95% binomial CI ≈ ±18 pp, ~±5 tokens), mediocre baseline recogniser recall (52–74%), and **no acoustic readout** across `s = 1 → 1.5`—a 25% acoustic erosion of `ðˤ` is invisible in `14–20 → 12–19`. Moreover, `ðˤ` appears in trained lexical/phonotactic contexts where the encoder's context blocks can rescue `ð` identity from neighbouring segments even when the `ðˤ` frame vector is degraded.

**Cheapest checks (ordered by cost):**
1. **Zero GPU (existing exports/audio):** Run `locus.py` acoustics on existing `ðˤ` audio at `s = 0, 1, 1.25, 1.5` to verify `ðˤ` is actually acoustically flat, **and** score the minority trained hosts **`tˤ` (220) and `rˤ` (286)** at `s = 1.0 → 1.25 → 1.5`. *Discriminative prediction:* under prior-mode collapse / dilution, `tˤ` (voiceless stop—shares neither voicing nor manner with `ðˤ`) and `rˤ` will also suffer base erosion at `s = 1.25–1.5`; under 13.7's held-out confound claim, they stay flat like `ðˤ`.
2. **Minutes of GPU (same checkpoints):** Feed pure `+m` (zero base) at the consonant slot to verify whether `+m`'s unconditional mode is `ðˤ`, and splice `ðˤ` into `zˤ` carrier sentences to rule out context-block rescue.

---

### 2. Geodesic Test: Soundness & Required Pre-Run Amendments

**Verdict:** **Not sound or sufficient as frozen.** The biggest structural flaw is **projection-nullspace asymmetry on `(c)`** plus **context-block mixing**: because `(c)` is orthogonal to the entire trained base-feature subspace and `m`, it lies in the low-singular-value tail of the conditioning projection / context blocks (`||W c|| ≪ ||W a||`), so `(c)` under-perturbs the backbone (and under LayerNorm/RMSNorm dilutes the base *less* than `(a)`), systematically inflating the apparent entanglement fraction.

**Amendments required BEFORE running:**
- **A1 (Context blocks & in-subspace control `(d)`):** Explicitly specify the primary intervention at the **per-phone encoder output (pre-context-block)**, AND add a fourth arm **(d) 5–8 in-subspace directions** drawn from the trained non-emphatic feature subspace (orthogonal to `z`'s sibilance/voicing axes and to `m`, matched in norm and angle). Log the effective perturbation norm and angle **after** the context blocks for `(a)–(d)` to verify matched dilution entering the backbone. Also run a small **post-context-block** injection arm (50 tokens, holding neighbouring frames fixed at `s = 0`) to separate context-block routing from backbone entanglement.
- **A2 (Bring `(b)` into the frozen decision rule):** `(b)` (`-m`) is generated but ignored by the rule. Add a **directional asymmetry gate**: backbone entanglement requires `ΔS(a) > ΔS(b)` (at least 2× at `s = 1.0` and `1.25`), `(b)` must not collapse to `ð`, and the following-vowel centroid must shift *oppositely* (or stay flat) on `(b)` relative to `(a)`. Symmetric collapse on `(a)` and `(b)` refutes directional entanglement in favour of OOD / norm-dilution failure.
- **A3 (Evaluate pre-cliff `s = 1.0` AND cliff `s = 1.25`, with a denominator floor):** At `s = 1.25`, `zˤ` is already near the sibilance floor in high-gain seeds (`ΔS = 0.34` out of `0.38`), distorting ratios via floor compression. Compute `extra_loss / total_loss` at **both `s = 1.0` (unsaturated) and `s = 1.25`**, against **both `(c)` and `(d)`**, gated on `ΔS(a) ≥ 0.08`. Report per-seed values as well as the 4-seed mean.
- **A4 (Fix `F(3,3)` variance-ratio & direction count):** On 4 seeds (`df = 3,3`), a `3×` variance ratio has a ~25% false-positive rate under the null (95% `F(3,3)` critical value is `9.28`); further, taking variance of the *mean* across 5 `(c)` directions artificially shrinks `Var(c)` by `5×`. Increase `(c)` to **8–10 orthogonal directions**, compute inter-seed variance **per direction first** then average across directions, and demote the variance ratio from a hard gate to a supporting diagnostic.
- **A5 (Break alignment circularity & quantify the `ð`-decode gate):** Do **not** extract consonant windows from each arm's own recogniser alignment—at `s = 1.25`, collapsed tokens lose or shift their `z` alignment. Anchor acoustic windows to the **`s = 0` alignment** (same utterance, same noise seed), reporting forced-aligned windows only as a secondary check. Replace "almost only on `(a)`" with a quantitative rule: `ð` decode rate on `(a)` ≥ `3× max((b), (c), (d))` and ≥ `10%` in ≥ `3/4` seeds. Log the vowel centroid on all arms to confirm `(c)/(d)` do not trigger the emphatic cue.
- **A6 (Trained-host calibration arm):** Run the exact same `(a)–(d)` test at `s = 1.0, 1.25` on **`tˤ` (~50 tokens) and `ðˤ` (27 tokens)** to establish baseline dilution sensitivity on trained hosts.

---

### 3. Pair-Coverage Criterion (13.8)

#### A. Is pair coverage the right sufficient condition?
No—it is an approximate **necessary** condition against pairwise confounds, **too weak** to be sufficient, and slightly **too strong** only for acoustically orthogonal features:
- **Too weak on 3-way+ interactions:** Articulatory/acoustic coupling is frequently ternary (`close × back × unrounded` for `ɯ`; `voicing × place × manner` for voiced velar/uvular stops; `height × rounding × nasality` for `ʊ̃`). All three pairs can be covered while the triple remains 100% confounded.
- **Too weak on frequency & host balance:** Binary pair presence (`≥ 1` host, or unbalanced `≥ 2` hosts like `960:220:286`) does not ensure identifiability. A pair seen on 1 host is still fully confounded with that host's remaining features. Require **effective host count `N_eff ≥ 2`** (inverse Simpson index across hosts sharing the pair) plus a minimum token floor per host.
- **Hosts vs languages are orthogonal requirements:** `≥ 2` hosts within one language breaks feature-feature confounds but keeps speaker/channel/allophonic rules confounded; `1` host across `≥ 2` languages breaks channel confounds but keeps the feature confound intact. Both are required, not interchangeable.
- **Misses syntagmatic (cross-segment) pairs:** Many features are cued across segment boundaries (emphatic → following vowel, stop place → CV/VC transitions, aspiration/VOT → sonorant context, coda devoicing/unreleased stops). Segment-internal pair coverage misses `(feature_t, context_{t±1})` confounds entirely.
- **Direction of the lost feature is asymmetric:** Pair coverage predicts "one member is lost", but loss systematically hits the feature with (i) lower marginal base rate / smaller encoder norm, (ii) narrower high-frequency bandwidth (sibilance, burst release, F3 rounding vs low-frequency voicing or F1), or (iii) shorter temporal locus (20–40 ms internal cue vs 80 ms spreading cue).
- **Too strong only when cues are acoustically disjoint:** Features operating in largely separate bands/timescales (e.g., tone, vowel duration, or low-frequency voicing bar `< 400 Hz` vs high-frequency frication `> 3 kHz`) can compose without exhaustive pair coverage unless negatively correlated in training.

#### B. Phonetic corrections to the registered ZS1 predictions
- **`ɯ` (Row 1 — MOVE OUT OF CLEAN COVERED):** Textbook **3-way confound** (`close + back + unrounded`). Because the anchor lacks front rounded (`y, ø`) and close central (`ɨ`), every trained close vowel obeys `back ↔ rounded` (`u, ʊ` vs `i, ɪ`). All pairs are covered (`u`, `i`, `ɑ/ʌ`), yet `ɯ` is fully confounded at order 3; its failure (`→ u` or `→ ɨ/i`) is a 3-way confound, **not** evidence of D1 snapping. Register `ɯ` separately as a 3-way probe.
- **`ʊ̃` & `ɜ` (Row 1 — caveat):** Nasalisation strongly shifts F1 on high vowels (`ʊ̃ → õ/ɔ̃` or denasalisation to `ʊ`, Beddor effect), and if `ə` is the only trained central vowel, `ɜ` inherits `ə`'s unstressed/short-duration prosodic confound.
- **`y, ø` (Row 2 — refine targets):** Acoustic averaging in formant space also yields **centralised compromises (`ʉ, ɵ, ə`)**, not just clean loss to `i/e` or `u/o`. Track F2 and F3 directly (`y` vs `i` is largely F3; `ø` vs `e` is F2).
- **`ɨ, ɵ, ɐ̃` (Row 3 — continuum caveat):** `central` is an ordered midpoint on the continuous F2 axis (front–central–back), not a binary feature; a smooth backbone can interpolate `ɨ` between `i` and `u` without `(central, close)` coverage. For `ɐ̃`, recognisers routinely merge `ɐ̃` with `ɑ̃`, creating false failures.
- **`β` (Row 4 — MAJOR CORRECTION):** Cross-linguistically, `β` is usually realised as a weak bilabial approximant `[β̞]`. Its true closest neighbours are **`v` and `w`/`β̞`** (not just `v/b`). Worse, the spectral difference between genuine `[β]` and `[v]` is tiny and non-contrastive in almost all languages, so a phone recogniser will decode *correctly synthesised* `[β]` as `v` or `w`. Exclude `β` from raw recogniser exact-match scoring unless calibrated on real `β`-vs-`v` speech.
- **`ç, ɕ` (Row 5 — MAJOR CORRECTION):** `ɕ` is **alveolo-palatal coronal** (closest neighbours **`ʃ, s`**, never stop `c`); `ç` is **dorsal palatal** (closest neighbours **`x, h, j̊, ʃ`**, not stop `c`—and verify whether `c` is even in the 7-language anchor; if not, snapping to `c` is impossible).
- **`kʼ, tʼ` (Row 6 — AUDIT INVENTORY/CODING):** If `ejective` is a trained value while `(ejective, stop)` is uncovered, then `ejective` in the anchor must occur **only on ejective affricates (`tsʼ, tʃʼ`) or fricatives (`sʼ`)** (cross-linguistically rare—check `pairs.py` for a stop/affricate coding split). If true, the primary confound failure is **affrication (`tʼ → tsʼ/tʃʼ`)** in addition to de-ejection (`t, k`), and scoring requires acoustic burst sharpness + glottal-lag (VOT) + creak measures, not recogniser labels alone.

#### C. Is the 0.25 rule a fair falsifier?
**No—broken on four counts:**
1. **Empty obstruent cell:** All 5 covered types (`ɯ, ɑ, ɜ, ʊ̃, ɑ̃`) are **vowels** (`0` covered obstruents). You cannot compare obstruents separately on ZS1.
2. **Severe underpowering (`n = 5 vs 5` vowels, `4 vs 5` after moving `ɯ`):** One misbehaving phone shifts the group mean by `0.20–0.25`.
3. **Uncalibrated recogniser exact-match bias:** Rare IPA phones (`ʊ̃, ɐ̃, ɵ, ɯ, β`) have vastly lower real-speech recogniser recall than `ɑ, y, ø`. Raw exact rates measure recogniser blindness unless normalised by each phone's **real-speech codec-roundtrip ceiling** (13.3 gate).
4. **No refutation bound / dead zone:** "No difference" is undefined (what is `Δ = 0.12`?), and feature distance ≠ acoustic distance across `n = 5`.
- **Minimal fix before scoring:** Declare ZS1 a **vowels-only** test (move `ɯ` to a separate 3-way row); normalise exact rate by real-speech codec recall (and pair with acoustic target-feature effect sizes); pre-register **REFUTED** if normalised `Δ ≤ 0.05`, **SUPPORTED** if `Δ ≥ 0.20` AND ≥ 4/5 uncovered types lose specifically the predicted uncovered feature.

---

### 4. First Training Proposal (`I9`: Effect-Consistency + Balanced Hosts)

#### A. Implementable Flow-Matching Loss
Assume conditional flow matching predicting velocity `v_θ(x_t, t, c)` on noisy latent `x_t = (1 - t) x_0 + t x_1` with target `u_t = x_1 - x_0`, standard `L_FM` on batch `B_sup`, and phone-frame masks `M_cons = [t_start, t_end]` (target consonant) and `M_post = [t_end, t_end + 80 ms]` (following vowel).

1. **Batch & inputs per step:**
   - **`B_sup` (supervised FM batch):** Sample emphatic hosts `{ðˤ, tˤ, rˤ}` **balanced 1:1:1** (preserving the recipe's overall emphatic share); keep plain utterances unchanged.
   - **`B_cf ⊂ B_sup` (consistency subset, size `r · |B_sup|`, e.g., `r = 0.25`, split 50/50 between plain trained-host counterparts `{ð, t, r}` balanced 1:1:1 and unlabeled plain sibilants `{z, s}` balanced 1:1):**
     For each `k ∈ B_cf` (with target plain consonant `h_k` at phone index `i`, filtered to flow times `t_k ∈ [0.1, 0.9]`):
     - **Pass 1 (reused from `B_sup`, `sg`):** `v_plain = sg(v_θ(x_t, t, c_plain))`.
     - **Pass 2 (with gradients):** `v_emph = v_θ(x_t, t, c_emph)` — toggle `emphatic: 0 → 1` on phone `i` ONLY, identical `(x_t, t)`, duration, and context.
     - **Pass 3 (`torch.no_grad()`):** `v_swap = sg(v_θ(x_t, t, c_{h'}))` — replace plain phone `i` with a randomly sampled other plain host `h' ∈ {ð, t, r} \ {h_k}`, identical `(x_t, t)`.
   - Define the counterfactual emphatic velocity shift `Δv_k = v_emph - v_plain` and unit host-swap axis on the consonant `û_k = (v_swap[M_cons] - v_plain[M_cons]) / (||v_swap[M_cons] - v_plain[M_cons]||_2 + 1e-6)`.

2. **Layer / output:** Apply directly on the **output velocity `v_θ`** (cannot be re-entangled downstream; optional `0.25×` mirror on the final DiT/transformer block only if conditioning gradients are weak).

3. **Loss terms & stop-gradients:**
   - **Post-consonant agreement (`L_agree` on `M_post`):** Let `δ_k^post = mean_{τ ∈ M_post(k)} Δv_k[τ]`. Maintain a stop-gradient EMA (decay `0.95`) per `t`-quartile bin (`[0.1,0.3), [0.3,0.5), [0.5,0.7), [0.7,0.9]`) of `δ_k^post` over the balanced trained hosts `{ð, t, r}`, denoted `μ_trained(bin(t))`:
     `L_agree = (1 / |B_cf|) Σ_{k ∈ B_cf} || δ_k^post - sg(μ_trained(bin(t_k))) ||_2^2`
     *(Stop-gradient on `v_plain` prevents corrupting plain consonants; stop-gradient on `μ_trained` prevents `Δv → 0` collapse on trained hosts.)*
   - **Host-subspace orthogonality (`L_orth` on `M_cons`):** Penalise velocity shift along the exact local host-swap direction `û_k` (squared scalar projection, avoiding cosine's `1/||Δv||` blow-up):
     `L_orth = (1 / |B_cf|) Σ_{k ∈ B_cf} ⟨ Δv_k[M_cons], sg(û_k) ⟩^2 / |M_cons|`
   - **Consonant norm hinge (`L_hinge` on `M_cons`, sibilants only):** Prevent sibilant consonant shift from exceeding the trained-host EMA RMS shift `ρ_trained(bin(t))`:
     `L_hinge = mean_{k ∈ {z,s}} max(0, ||Δv_k[M_cons]||_RMS - sg(ρ_trained(bin(t_k))))^2`
   - **Role of plain sibilants `{z, s}`:** Because `{ð, t, r}` are all non-sibilant, consistency among them alone still leaves `(emphatic, sibilant)` unidentifiable. Including unlabeled plain `{z, s}` in `B_cf` forces the backbone—with zero `zˤ/sˤ` audio—to (i) propagate the same post-consonant vowel shift from `{z, s}` (`L_agree`), and (ii) keep `Δv` on `{z, s}` orthogonal to the `z/s → {ð, t, r}` sibilance-destroying subspace (`L_orth`) and within trained-host consonant shift norms (`L_hinge`).

4. **Weight & schedule:**
   `L_total = L_FM + λ(step) · (L_agree + α · L_orth + β · L_hinge)` with `α = 1.0`, `β = 0.25`.
   - **Schedule (2,000-step fine-tune):** `λ = 0` for steps `0–250` (warm up `μ_trained`, `ρ_trained`, and `û_k`), linear ramp over steps `250–600` to target `λ`, constant thereafter.
   - **Calibration:** Set target `λ` (typically `0.1–0.2`, same velocity-MSE units as `L_FM`) so the total consistency term stays at **5–15% of `L_FM`** on the masked frames.

#### B. Extra Cost per Step
- `v_plain`: **0** extra cost (reused from `B_sup`).
- `v_emph`: `+r` full forward+backward passes.
- `v_swap`: `+0.33 r` (forward-only under `no_grad`).
- **Total:** `≈ 1 + 1.33 r` step time and `≈ 1 + r` activation memory. At `r = 0.25`, **+33% wall-clock time** (~2.0–2.7 GPU-hours for 3 seeds) and **+25% memory**.

#### C. The One Control Arm That Makes the Result Interpretable
**Host-balanced-only (`I9-bal`: `λ = 0`, identical 1:1:1 sampling of `ðˤ, tˤ, rˤ`, same 3 seeds and 2,000 steps).** Comparing `I9 + balanced` only against the 4 existing unbalanced seeds confounds host rebalancing (eliminating `ðˤ`'s 65% dominance of `+m`) with the consistency objective; `I9-bal` isolates `I9`'s causal gain cleanly.

#### D. Refutation Criterion
`I9` is **REFUTED** if: (1) the geodesic test first yields entanglement fraction `≤ 0.30`; OR (2) at matched real-emphatic vowel marking (`870–900 Hz`), `I9` fails to beat `I9-bal` or fails to reach sibilance share `≥ 0.33` and `≥ 85%` `z`-decodes up to `s = 1.25`; OR (3) it preserves sibilance only by under-realising the vowel cue (unable to reach `900 Hz` by `s = 1.25`); OR (4) it degrades trained emphatics (`ðˤ, tˤ, rˤ` vowel shift drops `> 30 Hz` or base decoding drops `> 5 pp`) or plain `{z, s}` sibilance (`> 0.03` drop).

#### E. Order Relative to a Pair-Balanced Data-Only Arm (Two Lines)
Run the data-only arm **first** (or in parallel as `I9`'s mandatory `I9-bal` control), because without adding forbidden `zˤ/sˤ` audio the only valid data-only deconfounding arm here is 1:1:1 balancing of `{ðˤ, tˤ, rˤ}` (plus any 4th non-sibilant emphatic like `dˤ` if in the corpus, with vowel-context-matched plain `{z, s}`). It costs the same ~1.5 GPU-hours with zero objective risk and immediately separates mere `ðˤ` prior-dominance from the irreducible `(emphatic, sibilant)` unidentifiability that justifies `I9`.
