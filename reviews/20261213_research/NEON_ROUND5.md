### 1. Is "salience enables transfer" the best account?

**No — it is incomplete and confounded.** In 13.13, flat and hybrid differ simultaneously in **three** quantities: (i) displacement norm (`cos 0.92–0.96`, chord `0.28–0.40` vs `cos 0.70–0.76`, chord `0.69–0.77`), (ii) directional host-invariance (`0.81–0.94` vs `0.97–0.99`), and (iii) **subspace geometry relative to plain phones**. Calling the mechanism "salience" pre-judges scalar magnitude over subspace geometry — and does not yet verify whether flat even matches hybrid on the *trained* emphatics (`ðˤ, tˤ, rˤ`).

**Strongest rival account — In-manifold entanglement + host-dependent rotation (readout geometry, not scalar norm).**
In the hybrid, an untrained random modifier vector is nearly **orthogonal to the entire plain-phone manifold** (`Δ ⊥ span{plain}`) and identical across hosts (`cos 0.97–0.99`). A single linear direction `u` in the backbone's input layer can therefore detect `+emphatic` with zero interference on plain phones and identical projection on unseen `z`.
In the flat MLP, the emphatic bit enters shared hidden units already committed to plain phones during anchor pretraining. Passing `+emphatic` through the plain-phone Jacobian `J_MLP(p)` causes two structural failures that norm alone does not capture:
1. **In-manifold entanglement:** `Δ_p` lies largely *inside* the plain-phone subspace, so any linear readout that detects `Δ_ð, Δ_t, Δ_r` misfires on plain phones. SGD is forced to learn a **nonlinear, host-gated detector** (`if host ∈ {ð, t, r} and Δ: emphatic`) — template lookup caused by interference, not smallness.
2. **Host-dependent rotation:** `J_MLP(z)` rotates `Δ_z` away from `Δ_ð` (65% of emphatic tokens) and `Δ_t, Δ_r` (already evidenced by `cos(Δ_ð, Δ_t) = 0.81`), so `Δ_z`'s component along the backbone's learned readout direction may be near zero even if `||Δ_z|| = 0.3`.

**How to separate them on the existing 10 seeds/weights (zero new generation):**
1. **Plain-manifold projection (encoder weights):** Compute `S_plain = span{e(p) − μ : p ∈ plain}` (top-`k` PCs covering 95% variance). Decompose `Δ_p = e(pˤ) − e(p)` (`p ∈ {ð, t, r, z}`) into in-manifold `Δ_p^∥` and orthogonal `Δ_p^⊥`, and compute `cos(Δ_z, Δ_ð)` and `||Proj_{span(Δ_ð,Δ_t,Δ_r)}(Δ_z)|| / ||Δ_z||`.
   - *Pure salience predicts:* flat has similar orthogonal fraction and trained-span alignment to hybrid, differing mainly in `||Δ_p||`.
   - *Rival predicts:* flat's `Δ_p` is predominantly in-manifold (`||Δ_p^∥|| ≫ ||Δ_p^⊥||`) and `Δ_z` projects poorly onto `Δ_ð` / trained emphatic span.
2. **Backbone input-layer readout (weights + single forward pass, no generation):** Compare `W_in Δ_p` and weight delta `ΔW_in Δ_p` (`W_in(ft) − W_in(parent)`) across `p ∈ {ð, t, r, z}` (and layer-1 activation shift `h_1(pˤ) − h_1(p)` on fixed sequences).
   - *Pure salience predicts:* `cos(ΔW_in Δ_z, ΔW_in Δ_ð)` stays high and `||ΔW_in Δ_z|| / ||ΔW_in Δ_ð|| ≈ ||Δ_z|| / ||Δ_ð||`.
   - *Rival predicts:* `ΔW_in` filters out `Δ_z` disproportionately (`||ΔW_in Δ_z|| / ||ΔW_in Δ_ð|| ≪ ||Δ_z|| / ||Δ_ð||`) or rotates it away (`cos(ΔW_in Δ_z, ΔW_in Δ_ð) ≪ cos(Δ_z, Δ_ð)`).
3. **Within-flat seed correlation (`PFZS1–4`: 15, 21, 27, 45 marked-and-z — a 3× spread!):** Rank-correlate the 4 flat seeds' `zˤ` scores against: (a) `||Δ_z||`, (b) `cos(Δ_z, Δ_ð)`, (c) `||Δ_z^⊥||`, and (d) **trained-host (`ðˤ, tˤ, rˤ`) acoustic scores from existing readouts** (essential check: if flat seeds are also weaker on `tˤ`/`rˤ`/`ðˤ`, part of the gap is slower MLP optimisation, not pure transfer failure).
4. **Plain-phone collision check:** Compute `||Δ_z|| / min_{q≠z} ||e(z) − e(q)||` and `max_{q≠z} cos(Δ_z, e(q) − e(z))`. If `Δ_z` points toward another plain phone (e.g., `s` or `ð`), flat fails by basin collision rather than small norm.

---

### 2. Airtight specification for the flat-arm DOSE test

A naive dose test (`e(z) + α Δ_self(z)`) can fool us in **three** ways: (a) violating the fixed-norm invariant, (b) failing because `Δ_self(z)` is mis-rotated rather than because the backbone is a lookup table, or (c) creating OOD acoustic mush at high `α` that lowers vowel spectral centre or trips an ASR while destroying `z`.

**A. Three exact perturbation vectors (on unseen `z`, all 4 flat seeds `PFZS1–4`, paired utterances & fixed diffusion noise seeds):**
Let `e(p)` be the post-fixed-norm-projection embedding on the sphere of radius `R` (`||e(p)||_2 = R`).
1. **Arm A (Own direction):** `v_A = e(zˤ) − e(z)`.
2. **Arm B (Transplanted trained direction — required separator):** `v_B = mean_{h ∈ {ð, t, r}} t̂_h` where `t̂_h` is the unit tangent shift of trained host `h` (plus a `t̂_ð`-only check since `ðˤ` is 65% of tokens). Without Arm B, a negative result on Arm A cannot distinguish "wrong direction" from "backbone cell-lookup".
3. **Arm C (OOD control direction):** random unit vector orthogonal to both `e(z)` and `span{Δ_ð, Δ_t, Δ_r, Δ_z}`, tested at matched angles (`α = 2, 3, 4`). Catches generic base-erasure / OOD low-centroid mush masquerading as emphatic.

**B. Norm handling & placement relative to context blocks:**
- Project each vector `v` onto the tangent space at `e(z)`: `t = v − (<v, e(z)>/R²) e(z)`, `t̂ = t / ||t||`.
- Let `θ_0 = arccos(<e(z), e(zˤ)>/R²)` be the flat encoder's native angle on `z` (`cos = 0.947 ⇒ θ_0 ≈ 18.7° ≈ 0.327 rad`).
- Apply exact **geodesic (slerp) stepping on the sphere of radius `R`**:
  `e_α(z) = R · (cos(α θ_0) ê(z) + sin(α θ_0) t̂)`
  at `α ∈ {0, 1, α_hyb, 2, 3, 4}` where `α_hyb = arccos(0.73) / θ_0 ≈ 2.3` matches the hybrid operating angle (`43°`; at `α = 4`, `θ ≈ 75° < 90°`, strictly before base-zeroing). Exact norm `||e_α(z)|| = R` at every `α`.
- **Context-block placement:**
  - If context blocks sit **after** the fixed-norm projection: inject `e_α(z)` at the fixed-norm output (before context blocks) on the target `z` token only, so context blocks propagate vowel coarticulation normally.
  - If context blocks sit **inside** the flat encoder (before the fixed-norm output): extract `e(z)` and `e(zˤ)` from **identical minimal-pair utterances** (flipping only `z`'s emphatic bit), inject `e_α(z)` at the fixed-norm output on the `z` token, AND measure neighbour leakage `||e(v_next | zˤ) − e(v_next | z)||`. If neighbour leakage is >10% of `||Δ_z||`, run a matched whole-utterance difference control so leakage isn't silently zeroed out.

**C. Trained-host control (mandatory):**
Run the exact same geodesic sweep `α ∈ {0, 0.5, 1, α_hyb, 2, 3, 4}` on trained hosts **`ð` (960 tokens)** and **`t` (220 tokens, voiceless obstruent)**. This verifies: (i) flat actually achieves real emphatic acoustics on trained hosts at `α = 1`, (ii) whether trained hosts saturate at `α = 1`, and (iii) whether the base-loss cliff occurs at the same angle on trained hosts vs unseen `z`.

**D. Read-outs (per seed, paired against `α = 0`):**
- **Primary (recogniser-independent):**
  1. Following-vowel spectral centre (Hz; target: monotonic drop into real emphatic `870–900 Hz`).
  2. Consonant energy share `> 4 kHz` (threshold `≥ 0.33`; tracks sibilance retention and cliff onset).
  3. Consonant voicing ratio (unchanged vs `α = 0`).
- **Diagnostic / secondary:** exploratory ASR `marked` & `marked-and-z` (cross-check only, never decisive); high-`α` failure taxonomy (distinguish *base collapse to noise* vs *capture into trained `ðˤ`*, i.e., `> 4 kHz < 0.33` while vowel hits `870–900 Hz`).

**E. Outcome table:**

| Outcome (per-seed pattern across `α = 1..4`) | Mechanism established | Immediate implication |
|---|---|---|
| **1. Arm A transfers cleanly** (vowel `→ 870–900 Hz`, `>4kHz ≥ 0.33`, voicing kept around `α ≈ 2–3`); **Arm C flat** | **Pure under-dosing (salience).** Flat's direction is usable; backbone transfers once angular dose reaches ~hybrid scale. | Strongly confirms **`I2'` first** (guarantee salience without norm theft). |
| **2. Arm A flat, Arm B (`Δ̄_trained`) transfers cleanly**; **Arm C flat** | **Directional host-invariance (`0.81` vs `0.98`) is decisive**, not norm alone. Flat rotated `Δ_z` out of the backbone's readout. | Refutes pure-norm story; confirms **`I2'` first** (interface must lock feature direction across hosts). |
| **3. Arm A & B both drop vowel ONLY after `>4kHz < 0.33` or voicing fails** (cliff before transfer); trained hosts keep base at same `α` | **Trained-cell attraction / base-erasure**, not composition (`z` becomes emphatic only by collapsing toward `ðˤ`). | Single-vector norm trade-off AND/OR backbone lookup; test **`I2'`** (removes norm theft), expect **`I9`/`I9-bal`** needed if cliff persists. |
| **4. Arm A & B both flat through `α = 4`**, while trained-host control hits `870–900 Hz` at `α = 1` | **Backbone cell-lookup / in-manifold gating.** Even a large, aligned vector on `z` is ignored by a flat-trained backbone. | Refutes inference-only salience; training-time orthogonal interface (**`I2'`**) and/or backbone objective (**`I9`/`I6'`**) required. |
| **5. Arm C (random) also drops vowel centroid or trips ASR at `α = 3–4`** | **OOD degradation artifact.** Apparent gains at that `α` are invalid unless Arm A/B beat Arm C with `>4kHz ≥ 0.33` & voicing intact. | Restrict dose interpretation strictly to `α` below Arm C breakdown. |
| **6. Trained-host control (`ð`/`t`) is weak at `α = 1` and rises at `α = 2–3`** | **Optimisation / under-convergence confound**, not a transfer-specific failure. | Re-check flat fine-tune LR/steps before attributing failure to representation. |

---

### 3. THE DECISION: Ranking the first training experiment for the UPB mission

**Ranking (1 = first to propose to the owner):**
1. **`I2'` (Separately normalised feature-group channels)** — **FIRST.**
   - Directly solves the **exact structural trade-off** established by 13.7 + 13.13: guarantees high salience and exact host-invariance (why hybrid beat flat) *without* stealing norm share from base features (why hybrid cliffs above trained strength).
   - **Mission-general:** applies to every phonetic dimension (place, manner, voicing, secondary articulations, prosody), not just Kabyle emphatic.
   - The anchor cost (`1.5 h` per 8,000-step parent) is small enough that patching a known-broken single-vector interface first is a false economy.
2. **`I9 + I9-bal` (Effect-consistency objective + balanced hosts)** — **SECOND (run AFTER `I2'`, on the `I2'` parent).**
   - Solves the orthogonal **backbone-side** problem (host imbalance `960:220:286` and nonlinear host-gated readouts).
   - **Explicit verdict on scheduling `I9`:** Run **`I9 + I9-bal` AFTER `I2'`, NOT first and NOT in parallel on the legacy hybrid.** Running `I9` first or in parallel tunes a backbone regulariser on an interface we already know has a baked-in norm-stealing cliff and relies on an unprincipled random-init accident; if `I2'` succeeds, those hybrid-parent runs are throwaway. Once the `I2'` anchor exists (`1.5–3 h`), `I9-bal` and `I9` stack directly on it for `25 min/seed`.
   - *Sole contingency to flip `I9` ahead of `I2'`:* if Q2 returns **Outcome 4** (transplanted trained direction completely ignored) **AND** the hybrid geodesic test shows the cliff persists even at constant base norm — proving the interface is secondary to a backbone-only failure.
3. **`I6'` (Leave-one-host-out episodes)** — **THIRD.**
   - Mission-general episodic training for unseen-host transfer, but with only 3 Kabyle emphatic hosts (`960/220/286`), holding one out leaves 2 highly skewed hosts per episode (high variance, fragile scheduling). Worth paying for only if `I2'` + `I9` leave a residual generalisation gap.
4. **`I1b` (Decomposed velocity guidance)** — **FOURTH.**
   - Inference-time controllability amplifier, not a representation fix. If the backbone fails to transfer (`v_mod − v_plain ≈ 0`, as in flat) or drifts toward `ðˤ`, guidance has nothing valid to amplify or amplifies the wrong consonant; it also multiplies NFE cost per feature group. Treat as a cheap *inference-only* probe after `I2'`, not a first training experiment.
5. **`I10` (Multiplicative modifiers)** — **FIFTH (reject for encoder interface).**
   - Directly contradicts 13.13: `Δ_p = (g(m) − 1) ⊙ e(p)` makes the modifier displacement **host-dependent by construction**, destroying directional invariance (`cos(Δ_ð, Δ_t)`) and risking zeroing out base dimensions. Host-specific acoustic coupling belongs inside the backbone, not in the encoder interface.

#### First choice specification: `I2'` (Separately Normalised Feature-Group Channels)

- **Concrete instantiation:** Use **concatenated separately L2-normalised feature-group channels** (NOT separate tokens per group, which multiply sequence length and confound compute/alignment). Total embedding dimension `D` equals the hybrid's `D`, partitioned into disjoint fixed-norm blocks (e.g., `[manner, place, laryngeal/voicing, secondary/modifier, prosody]`), each normalised to fixed group norm `R_g` (`∑ R_g² = R²`), with an explicit `UNMARKED` unit prototype in optional groups so norms are invariant whether a modifier is active or absent.
- **Exact arms (matched recipe, R1 uncapped replay pool, matched dim `D` and parameter count):**
  - **Treatment (`I2'`):**
    - Stage 1 (fast-fail gate): 1 `I2'` anchor (`8,000` steps) + 4 C1 fine-tune seeds (`2,000` steps each, Kabyle emphatic sibilants held out, R1 uncapped replay pool).
    - Stage 2 (if Stage 1 passes, matching 13.13's 2-parent standard): 2nd `I2'` anchor (`8,000` steps) + 2 C1 fine-tune seeds (`2,000` steps each).
  - **Comparable control (`HYB-CTRL`):**
    - Current single-vector fixed-norm hybrid at the **exact same R1 uncapped replay pool, step count, dim `D`, and fine-tune seeds**: 4 C1 fine-tunes (`2,000` steps each) from existing parent `PX` (or +1 fresh `8,000`-step `HYB-CTRL` anchor if the R1 uncapped pool changes the anchor training recipe).
  - **Zero-cost post-hoc probe on both arms:** strength sweep `α ∈ {0, 0.5, 1.0, 1.5, 2.0, 3.0}` on the modifier slot (interpolating between `UNMARKED` and `EMPHATIC`, then extrapolating its slot weight `R_mod` while leaving base slots untouched) to test gradedness and cliff elimination.
- **Compute cost (at 100 steps/min: `1.5 h` per 8k anchor, `25 min` per 2k fine-tune):**
  - **Stage 1 (reusing existing `PX` anchor for `HYB-CTRL`):** `1 × 1.5 h` (`I2'` anchor) + `4 × 25 min` (`I2'` C1) + `4 × 25 min` (`HYB-CTRL` C1) = **`4.8 h`** (`6.3 h` if `HYB-CTRL` requires a fresh 8k anchor under R1).
  - **Stage 2 confirmation (conditional on Stage 1 pass):** `1 × 1.5 h` + `2 × 25 min` = **`+2.3 h`** (total **`7.1–8.6 h`** for a 2-parent, 6-seed `I2'` result).
- **Measures & pass thresholds (per seed, recogniser-independent, held-out `zˤ` paired vs plain `z`):**
  1. **Following-vowel spectral centre:** reaches real emphatic **`870–900 Hz`** at `α = 1` in **4/4 seeds** (Stage 1) / **6/6 seeds** (full).
  2. **Consonant sibilance (`> 4 kHz` energy share):** **`≥ 0.33`** per seed at `α = 1`, **AND** remains **`≥ 0.33` at `α = 1.5–2.0`** (where `HYB-CTRL` hits the cliff).
  3. **Consonant voicing:** **unchanged** vs plain `z` (paired `|Δ voicing| ≤ 0.05` / non-inferior to `HYB-CTRL`) per seed.
  4. **Non-regression guards:** trained emphatics (`ðˤ, tˤ, rˤ`) match `HYB-CTRL` on vowel centre (`870–900 Hz`) and host identity; Swahili R1 anchor/replay PER stays at anchor level (`~0.21`, regression `< +0.015` vs `HYB-CTRL`).
- **Result that REFUTES `I2'`:**
  1. **Transfer regression:** ≥2 of 4 seeds miss any primary `zˤ` threshold at `α = 1` (`vowel > 900 Hz`, `>4kHz < 0.33`, or voicing drop) while `HYB-CTRL` passes.
  2. **Cliff NOT fixed (mechanistic refutation):** `I2'` matches `HYB-CTRL` at `α = 1` only, and suffers the **same** base-sibilance cliff (`>4kHz < 0.33`) at `α = 1.5–2.0` on held-out `zˤ` (while trained hosts do not) — proving the cliff is a backbone OOD/attractor issue rather than base-norm theft, and immediately routing us to `I9`/`I6'`.
  3. **Anchor degradation:** Swahili PER degrades meaningfully (`≥ +0.02`) relative to matched `HYB-CTRL`.

---

### 4. Implication for a UNIVERSAL encoder interface (all features)

**The lesson:** In a few-language training regime, unconstrained learned encoders (MLPs) optimise for *memorising attested cells*, not unseen combinations — shrinking rare features to small, host-entangled perturbations that work locally and fail zero-shot. Hybrid transferred only because an untrained random vector accidentally supplied three geometric invariants: **large salience, cross-host directional invariance, and near-orthogonality to base phones**. For a universal phonetic backbone, those invariants must be **enforced for every feature dimension by construction**, not hoped for from SGD or random-init luck.

**One concrete universal design: Block-Orthogonal Spherical Feature-Group Interface with Anchored Prototypes + Bounded Residuals (`I2'-Universal`).**
- **Partition** the IPA/articulatory specification into `G` disjoint orthogonal slots `e(phone) = [z_1, ..., z_G] ∈ ℝ^D` (e.g., `manner`, `primary place`, `laryngeal/phonation`, `nasality`, `secondary articulation` — with independent binary/small sub-slots for co-occurring modifiers so e.g. labialisation + pharyngealisation never compete — and `prosody/length/tone`). No shared cross-group MLP precedes this interface.
- **Within each slot `g`**, constrain `||z_g||_2 = R_g` (fixed per-group salience budget, `∑ R_g² = const`), with an explicit `UNMARKED` prototype `p_{g,0}` for optional tiers:
  `z_g(v) = R_g · normalize(p_{g,v} + δ_{g,v}),   ||δ_{g,v}||_2 ≤ ρ` (e.g. `ρ = 0.25`)
  where `{p_{g,v}}` are **frozen, well-separated prototypes** (orthogonal/equiangular simplex on `S^{d_g - 1}`, ensuring minimum angular separation even for unseen or 1-language features), and `δ_{g,v}` is a tightly norm-bounded learnable residual allowing mild within-group metric refinement (e.g., `dental` slightly nearer `alveolar` than `uvular`) without ever collapsing salience or merging categories.
- **Crucial one-layer-later guard:** Because an unconstrained backbone input projection `W_in = [W_1, ..., W_G]` can still zero out `||W_g||` for a rare group `g` (recreating flat's collapse one layer deeper), enforce **per-group projection norm bounds** (`||W_g||_F ≥ c_g`, or per-group RMSNorm after `W_g z_g`) on the backbone's entry projection.

**What this guarantees by construction:**
1. **Exact cross-group orthogonality & host-invariance (`cos = 1.00`):** Changing any feature in group `g` applies the exact same displacement vector across every host phone, trained or unseen, with zero Jacobian rotation from other features.
2. **Non-collapsible salience with zero norm-stealing:** Every active or newly introduced feature enters the backbone at a guaranteed minimum angular and Frobenius scale, and changing or scaling group `g` leaves the norm and direction of all other groups `g' ≠ g` strictly untouched (eliminating the single-vector cliff mechanism).
3. **Well-formed unseen combinations:** Any unattested tuple `(v_1, ..., v_G)` lies on the exact same product-of-spheres manifold `∏_g S^{d_g - 1}` with identical norm statistics to attested phones.

**What it STILL has to learn (cannot be built into the interface):**
1. **Factorised, host-generalising acoustic operators in the backbone:** The interface guarantees that `zˤ` and `ðˤ` present the exact same `+emphatic` signal; it cannot stop a high-capacity backbone from learning nonlinear host-gated lookup rules (`if host ∈ trained: apply emphatic`) or overfitting to skewed host frequencies (`ðˤ` dominating `tˤ, rˤ`). That still requires training-side pressure (host diversity, `I9-bal`/`I9`, or `I6'`).
2. **Lawful host-conditioned coarticulation & acoustic physics:** Real phonetic features are *not* acoustically additive (pharyngealisation shifts vowel F2 broadly, but modifies sibilant frication, stop bursts, and trills in physically distinct ways). The backbone must learn how each orthogonal feature slot modulates acoustics lawfully as a function of the other slots — and how to stay silent on physically impossible combinations.
