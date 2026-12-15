**Input confirmation:** `END OF INPUT` marker confirmed. **5 inlined files** read in full:
1. `PLAN_SECTION0_MISSION.md`
2. `ECOSYSTEM.md`
3. `R0_PARENT_RETENTION_20261215.md`
4. `NEON_T1_DESIGN_20261215.md`
5. `FINDINGS.md`

*(Read-only mode observed: no edits, runs, queues, or authorisations.)*

---

## 0. Evidence Audit & Attack on Current Weak Assumptions

### A. Boundary Check: Verified in Inlined Receipts vs. Asserted in Prompt Only
Before designing multi-hundred-GPU-h strategy, separate what is **verified in the 5 inlined files** from what is **asserted in the prompt summary but absent from these receipts**:

| Claim | Status in this bundle | Exact qualification |
|---|---|---|
| French EMA `500/2k/4k` PER `0.104–0.105 → 0.109 → 0.143–0.144` vs `W2` `0.351`, floor `0.178`; 4k degrades in both seeds | **MEASURED (PROVISIONAL)** | In `R0_PARENT_RETENTION` / `NEON_T1_DESIGN`. Speaking-rate ratio `10.8–10.9` vs `8.27` phones/active-s; RMS drifts `-27.1 → -23.4 dBFS`; codec/retention unclosed. |
| French `250`-step result, French `RAW` 4k degradation, Kabyle `4k` `q` `0.73–0.85`, parent-panel retention intact at `500` / mildly degraded at `4k`, `B1` currently training | **UNVERIFIED IN INLINED FILES** | Asserted in prompt context; `R0_PARENT_RETENTION` explicitly lists RAW continuations, `K0X@4k`, and current-contract parent retention as *"Not verified here"*. Treated below as **working premises** pending receipt inspection, not verified facts. |
| Kabyle `q\|k` calibrated cell: `W2` `0.121` → `K0L/K0Lb@2k` `0.576` (`k` FA `0.000–0.024`) | **MEASURED (PROVISIONAL)** | `R0_PARENT_RETENTION`; note unresolved `146 vs 292` item-count discrepancy across receipts. |
| G1 text audit: every consonant feature pair has effective hosts `1.0–1.8`, `0` valid held-out consonant cells, `20` valid held-out vowel cells | **VERIFIED COUNT** | `FINDINGS.md` (13 Dec). Predictive power for composition remains a **HYPOTHESIS**. |
| Probe P2: encoder `out` retains base linearly after modifier projection (`1.00` for `zˤ` in W2 and PXZS1–4) | **MEASURED (PROVISIONAL)** | `R0_PARENT_RETENTION`; CPU, RAW 2k, Kabyle `zˤ` only. Does not establish backbone preservation. |
| `FX3-500` `cfg=1.0`: `54/100` frame caps, PER `0.168`, total edits `+61%`, deletions `×2.58` vs `cfg=2.0` (`1/100`, PER `0.104`) | **MEASURED (PROVISIONAL)** | `R0_PARENT_RETENTION`. Establishes CFG is load-bearing for stopping on `FX3-500`. |
| Naive weight merge of two single-capability arms fails consolidation (loses both plain twins, degrades parents) | **MEASURED (NEGATIVE FOR TESTED FORM)** | `FINDINGS.md` §29.3. Directly constrains UPB100 merge assumptions. |
| Held-out `zˤ` joint marking+base fails replication across seeds (1 of 3 seeds at flat level) and collapses above strength `1.0` while trained `ðˤ` survives | **MEASURED / EXPLORATORY** | `FINDINGS.md` (12–13 Dec). |

### B. Four Weak Assumptions We Should Attack Immediately
1. **"Probe P2 proves encoder geometry is fine, so the fix is purely data/backbone." (Mechanistically incomplete.)**
   `FINDINGS.md` §33 records that in every trained hybrid checkpoint, the **modifier vector norm is `~1.75×` the core vector norm**. Even though linear projection in Probe P2 recovers `z` at `1.00`, the encoder still hands the backbone **one summed vector** $e = e_{\text{core}} + s\cdot \Delta_{\text{mod}}$. When $e$ passes through backbone LayerNorm/RMSNorm and cross-attention projections, core signal energy scales as $\frac{1}{1 + (1.75 s)^2}$: at $s=1.0$ the core is only `24.6%` of vector energy; at $s=1.5$ it drops to **`12.6%`**. A memorized trained host (`ðˤ`) survives because the backbone memorized its exact normalized direction; an unseen host (`zˤ`) collapses because its core signal is drowned out by norm dilution **plus** backbone host-confound. **Hypothesis to test:** downstream collapse is a *joint* failure of (i) backbone conditioning confound and (ii) single-summed-vector norm dilution.
2. **"French complete by 250–500 steps vs. Kabyle `q` consolidating at 2k–4k" reflects a single learning curve. (Wrong — it exposes a two-timescale mismatch.)**
   French segments mostly lie **inside G1's articulatory hull** (starting from `W2` PER `0.351`, fast phonetic routing/allophony, accelerated and masked by `cfg=2.0` and `25–30%` faster speaking rate). Kabyle `/q/` is **out-of-hull** (uvular stop, absent from G1). Running one constant-LR continual-learning recipe for both forces a lose-lose trade-off: `500` steps under-trains out-of-hull primitives while `4k` overcooks in-hull languages (loudness creep `-27.1 → -23.4 dBFS`, insertions `+47–62%`, parent erosion).
3. **"Modifier host coverage `>= 3` guarantees composition." (False.)**
   Three hosts that share the same orthogonal features (e.g., `{tˤ, dˤ, ðˤ}`, all coronal non-sibilants) give host count `3.0` while leaving `I(emphatic; sibilant)` completely confounded. Composition requires **orthogonal factor coverage (design-matrix rank across non-modifier axes)**, not raw host multiplicity.
4. **"CFG=2.0 hides an EOS nuisance we can patch later." (Dangerous architectural debt.)**
   A `54%` cap rate at `cfg=1.0` means Pocket TTS's unconditional/low-CFG velocity trajectory does not reliably enter the stop-head's firing basin. Every continuation (`FINDINGS.md` §29.4, §32) worsens caps. Scaling UPB to 20–100 languages or building a streaming S2S controller atop a CFG-dependent stopping mechanism will compound failure catastrophically.

---

## Q1. Anchor Investment: Continue `W2` vs. Train a New Anchor from the English Foundation

### Principle
Do **not** replace `W2` out of aesthetic dissatisfaction with G1's 7-language design, and do **not** keep patching `W2` if its backbone has already crystallized into opaque phone-ID templates. Decide by testing **four distinct failure modes** of `W2` before committing `>100 GPU-h` to a new anchor.

### The Four-Part Decision Battery (`~10–14 GPU-h` total; zero anchor retraining)
Run on `W2` + existing/B1 checkpoints:

1. **Test 1 — Causal Vowel-Cell Composition (`G-phone` + `G-ctl` on G1's 20 valid held-out vowel cells; `~2–3 GPU-h` inference-only on `W2` + flat parent):**
   - Pick `8–10` held-out vowel cells `(X, +m)` from G1's 20 valid cells (where host `X` and modifier `+m` have balanced support) and form **2×2 minimal-pair squares** `{(X,-m), (X,+m), (Y,-m), (Y,+m)}` plus a **dose-response sweep** $s \in \{0.0, 0.25, 0.5, 0.75, 1.0, 1.25\}$.
   - Measure **jointly**: calibrated `+m` recall, twin FA on `(X,-m)`, **host-identity preservation** (F1–F2–F3 acoustic invariance + calibrated STIT base identity), and monotonicity of the dose curve without base collapse at $s=1.0$.
   - *Why this is decisive:* If `W2` **cannot compose even on its 20 valid vowel cells**, then G1's backbone treated its own well-supported features as opaque phone IDs — data coverage alone will NOT save `W2`, and the bottleneck is architectural/objective (e.g., summed conditioning vector / flow-matching conditioning). If `W2` **does compose cleanly on vowels** (`joint >= 0.70`, `FA <= 0.05`, smooth dose curve), then the backbone *is* compositional when the training design has multi-host support, which strongly favors investing in a better-designed anchor rather than abandoning the architecture.

2. **Test 2 — Backbone Activation Patching & Norm-Ratio Intervention (`~2 GPU-h` inference-only on `W2` + `PXZS1–4`):**
   - **2a (Cross-block patching):** On held-out `zˤ` (at $s=1.0$ and $s=1.5$), patch `W2` vs `PXZS` activations block-by-block across early cross-attention, mid transformer blocks, and late flow-head blocks to localize *where* host `z` frication collapses.
   - **2b (Zero-training norm-ratio diagnostic):** Scale `e_core` up (or clamp $\|\Delta_{\text{mod}}\| / \|e_{\text{core}}\| \le 0.5$ at inference on `PXZS` / `W2` with held-out vowel cells and `zˤ`) to test whether LayerNorm core-energy dilution accounts for the $s>1.0$ cliff.
   - *Why this is decisive:* If collapse occurs in the **first conditioning/cross-attention layer** of `W2` (frozen/rigid lookup table inherited from 7-language pretraining), patching `W2` via continuations will fight entrenched weights. If collapse is localized to **late flow-matching blocks** or **norm dilution**, you can fix the conditioning interface before paying for a new anchor (otherwise a new anchor with the same broken interface will fail the same way!).

3. **Test 3 — Two-Hop Retention & Plasticity Ceiling (`B1` + `B2-A: W2 → FR → KAB`, plus 1 reverse/3rd-trait probe; already inside `B1/B2` budget):**
   - Measure per-language parent ΔPER (7 G1 languages), French retention after Kabyle, Kabyle `q|k` recall/FA, and EOS cap rate across `100/250/500/1k/2k` steps.

4. **Test 4 — Trait-Stratified Titration Cost Curves (`100 / 250 / 500 / 1k / 2k` steps; `~5–8 GPU-h`):**
   - Compare acquisition curves of **3 distinct trait classes** on `W2`:
     - **Class I (In-hull / re-routing):** French front-rounded & nasal vowels (high anchor host support).
     - **Class II (Supported modifier, unseen host):** A held-out vowel or consonant feature combination with partial host support (`effective hosts ~ 1.5–2.0`).
     - **Class III (Out-of-hull primitive):** Kabyle `/q/` (uvular stop, `0` uvular hosts in `W2`) or an ejective/implosive contrast (`0` glottalic hosts).
   - Fit the **steps-to-criterion** $T_{80}(c)$ (steps to reach `80%` of ceiling recall at `FA <= 0.05` and parent ΔPER `<= +0.015`).

### Hard Decision Matrix: Continue `W2` vs. New Anchor from English Foundation

| Trigger Criterion | **Continue `W2`** (Track S evolution + targeted fixes) | **Train New Anchor (`G2` from English foundation)** | **STOP & Fix Architecture First (Do NEITHER anchor yet)** |
|---|---|---|---|
| **20-Vowel-Cell Composition (`G-phone`, `G-ctl`)** | `>= 60%` of tested vowel cells pass joint host+modifier (`recall >= 0.70`, `FA <= 0.05`, smooth dose curve) | Same (`>= 60%` pass) — proving architecture *can* compose when hosts exist, so consonant failure is a G1 data-design flaw | **`< 30%` pass** even on valid vowel cells, OR flat parent equals hybrid everywhere → backbone ignores feature structure; re-anchoring wastes `>100 GPU-h` |
| **Backbone Patching / Host Collapse** | Collapse localized to acquired modifier weights / fixable by balanced replay or norm balancing | Collapse driven by rigid G1 consonant Voronoi partitions (effective hosts `1.0–1.8`), absent in vowels | Collapse caused by `1.75×` norm dilution / single-vector bottleneck across *both* vowels and consonants → redesign conditioning interface first |
| **Multi-Hop Retention Ceiling (`W2 → FR → KAB`)** | All calibrated G1 parents `ΔPER CI_upper <= +0.015`, FR retained `<= +0.015`, caps `<= 3%` at `t* <= 500` (in-hull) / `2k` (out-of-hull) | **Kill `W2` if:** `>= 2` G1 parents exceed `+0.020` ΔPER OR FR forgets `> +0.025` after Kabyle even under 50/50 balanced replay + LR decay | — |
| **Titration Cost Curve (`100/250/500` vs `2k–4k`)** | In-hull traits converge by `<= 500` steps; out-of-hull traits converge by `<= 2k` steps without EOS regression | **Kill `W2` if:** out-of-hull traits require `>= 4k` steps *and* `4k` unavoidably triggers parent/EOS degradation (`caps > 5%` or loudness/insertion drift) | If EOS/CFG (`54%` caps at `cfg=1`) fails in the *English foundation itself*, fix EOS training objective before training a new anchor |

### How to Estimate Marginal Acquisition Cost from Anchor Host Coverage BEFORE Paying for a New Anchor
Do not guess — **fit a predictive scaling law on `W2` first** using existing + micro-titration traits:
1. For any candidate target contrast $c = (f_{\text{core}}, f_{\text{mod}})$ in a new language, define two measurable anchor-coverage covariates from the anchor's training manifest (0 GPU-h):
   - **Feature-value support $S_1(c)$:** $\min_{v \in c} \log(1 + N_{\text{anchor}}(v))$ (minimum token count of any constituent feature value; `0` for Kabyle `/q/`'s uvular place).
   - **Orthogonal host diversity $H_{\perp}(c)$:** effective number of *distinct* anchor hosts carrying $f_{\text{mod}}$ weighted by their cosine/Hamming distance from $f_{\text{core}}$ along orthogonal feature axes (i.e., `0` if all hosts share a confounded axis like non-sibilant, `>= 3` only if hosts span orthogonal manners/voicings/places).
2. Measure actual titration cost $T_{80}(c)$ (steps to criterion) and collateral forgetting $\Delta_{\text{ret}}(c)$ on `6–8` contrasts spanning the `(S_1, H_perp)` plane on `W2` (using existing French/Kabyle + 2–3 tiny 500-step diagnostic probes, `~6 GPU-h`).
3. Fit the log-linear cost model:
   $$\log T_{80}(c) \approx \beta_0 - \beta_1 S_1(c) - \beta_2 H_{\perp}(c) + \beta_3 \mathbb{I}[\text{acoustic-nonlinear}(c)]$$
4. **Pre-Anchor ROI Calculation:** For a proposed `N`-language anchor (e.g., `10–12` languages chosen by Q2's objective, costing $C_{\text{anchor}} \approx 80\text{–}120$ GPU-h) and a target portfolio of `K` downstream languages (e.g., `30–100` languages), compute expected downstream acquisition GPU-h under `W2` vs under `G2`:
   $$\text{Net Savings} = \sum_{c \in \text{target}} \big(\hat{T}_{80}^{\text{W2}}(c) - \hat{T}_{80}^{\text{G2}}(c)\big) \cdot r_{\text{GPU}} - C_{\text{anchor}}$$
   **Rule:** Authorize a new anchor **only if** (a) Test 1 passes (confirming $\beta_2 > 0$, i.e., host diversity actually reduces cost / enables composition), (b) EOS/CFG stopping is fixed in the anchor recipe, and (c) predicted downstream savings + unlocked zero-shot `G-phone` cells strictly outweigh $C_{\text{anchor}}$.

---

## Q2. Marginal-Value Selection: Formalising Phonetic Information Over Volume

### Critique of Current Selection Intuition
1. **Why "hours/counts" fails:** Natural speech follows a steep Zipfian curve over phones and biphones (`~10` common phones take `60%+` of frames). More hours mostly add redundant gradient steps on high-frequency vowels/coronals — directly fueling the `FX3` 4k overexposure drift (`-27.1 → -23.4 dBFS`, bulk sub/del rise).
2. **Why naive "host coverage >= 3" is insufficient:** Counting distinct phones carrying modifier $m$ ignores (i) **feature collinearity** (3 coronal non-sibilant hosts still confound `emphatic` with `non-sibilant`), (ii) **phonotactic context collapse** (if `/q/` only appears word-initially before `/a/`, the model fails intervocalic `/iqi/`), (iii) **speaker confound** (if 1 speaker supplies 80% of `/zˤ/`, speaker identity entangles with pharyngealization), and (iv) **acoustic/STIT quality** (noisy/clipped/trailing-silence recordings poison EOS and flow matching).
3. **Why `FINDINGS.md` §32.3 saw no coverage-selection gain at 1h French (`-0.020` and `+0.001`):** French is largely *in-hull* for `W2`, and raw symbol-coverage selection maximizes rare-symbol counts without balancing orthogonal feature pairs, minimal pairs, or acoustic/tail cleanliness. That negative result falsifies *naive symbol coverage on an in-hull language*, not information-theoretic feature-design selection.

### Formal Objective: Submodular Marginal Phonetic Information (`MPI`)
Separate selection into **two coupled levels** — (1) **Language-Set Selection** (choosing the compact basis $\mathcal{L}$, e.g. `8–14` languages) and (2) **Sample/Micro-Pool Selection** (choosing utterances $S$ under an audio-duration budget $B$, e.g. `30–60 min/language`, inside STIT `stit.select`).

Let each utterance $u$ (after hard **STIT QC filtering**: clip-free, SNR above floor, valid speech bounds, trail `< 0.5 s`, clean IPA provenance) induce counts over:
- **Articulatory feature pairs & triples** $\mathcal{F}_2, \mathcal{F}_3$ (from `schema_v3`), specifically tracking for every modifier $m$ its **design matrix** $X_m$ over orthogonal base features (place, manner, voicing, sibilance, vowel height/backness);
- **Minimal/near-minimal contrast pairs** $\mathcal{M}$ (same speaker or same flanking context, differing in 1 feature — crucial to prevent plain-twin drift without repulsive losses);
- **Phonotactic contexts** $\mathcal{C}$ (biphone/triphone classes: onset/coda/intervocalic × flanking vowel height/backness);
- **Prosodic & duration buckets** $\mathcal{P}$ (utterance length quantiles, speech-rate buckets, utterance-final vs medial phone positions — critical for EOS generalization);
- **Speaker × Acoustic diversity** $\mathcal{A}$ (speaker ID × pitch/spectral-tilt cluster).

Define the **monotone submodular marginal-value objective** for a pool $S$ (subject to $\sum_{u \in S} d(u) \le B$):
$$J(S) = \underbrace{\lambda_1 \sum_{m} \log\det\!\big(I + \alpha X_m(S)^\top W_m(S) X_m(S)\big)}_{\text{D-optimal orthogonal host de-confounding}} + \underbrace{\lambda_2 \sum_{g \in \mathcal{F}_2 \cup \mathcal{M}} w_g \log\!\left(1 + \frac{N_g(S)}{\tau_g}\right)}_{\text{Feature-pair + minimal-pair saturation}} + \underbrace{\lambda_3 \sum_{c \in \mathcal{C} \cup \mathcal{P}} \log\!\left(1 + \frac{N_c(S)}{\tau_c}\right)}_{\text{Phonotactic + prosodic/EOS coverage}} + \underbrace{\lambda_4 \sum_{(f,a) \in \mathcal{F}_1 \times \mathcal{A}} \log\!\left(1 + \frac{N_{f,a}(S)}{\tau_a}\right)}_{\text{Cross-speaker feature disentanglement}} - \underbrace{\lambda_5 \cdot \text{KL}\!\big(p_{\text{anchor}}(S) \,\|\, u_{\text{target}}\big)}_{\text{Anti-Zipfian overexposure penalty}}$$

**Why this exact formulation works:**
- **First term ($\log\det$ D-optimality):** Directly solves the `zˤ` confound! Adding a 4th coronal non-sibilant host gives near-zero marginal $\log\det$ gain, whereas adding a single **sibilant** or **velar/labial** host with modifier $m$ creates a massive determinant jump. Naturally enforces **effective orthogonal rank $\ge 3$**, strictly stronger than `host count >= 3`.
- **Log-saturation ($\log(1 + N/\tau)$):** Diminishing returns automatically cap Zipfian common phones (preventing 4k overexposure) and prefer contrast-dense utterances.
- **Cross-speaker × feature term ($\mathcal{F}_1 \times \mathcal{A}$):** Directly attacks speaker-trait entanglement (`FINDINGS.md`: donor vs host voice gap `0.61–0.79` vs `0.26–0.47`).
- **Prosodic/length buckets + hard STIT trail filter:** Prevents EOS collapse caused by homogeneous utterance lengths or long trailing silences.
- **Greedy optimization:** Because the first four terms are monotone submodular (and cost-normalized greedy $\Delta J(u \mid S) / d(u)$ gives a $(1 - 1/e)$ approximation), it runs in seconds on CPU inside `stit.select`!

### Retrospective Validation on Existing G1 / Continuation Data (`0` training GPU-h)
Before running any new training, test whether the **marginal phonetic information features** actually predict observed UPB generalization/failure:
1. **On G1 (`W2` + flat parent) zero-shot 23-language panel (`ZS1`) & Kabyle holdouts:**
   - Compute per-phone / per-language predictors from G1's training texts: (a) naive symbol coverage, (b) raw token count, (c) `S_1` feature-value support, and (d) the **D-optimal orthogonal host score** $\Delta \log\det(X_m)$ and **phonotactic context overlap** $N_c$.
   - Correlate each predictor (rank correlation + out-of-fold regression, restricted strictly to the **15/23 calibrated language cells** and **validated acoustic/identity cells**, never uncalibrated CTC) against `W2`'s actual zero-shot error and `PXZS` held-out host collapse.
   - *Falsification rule:* If orthogonal host score fails to outperform raw token count / symbol coverage in predicting held-out phone realization on G1's calibrated cells (including the 20 vowel cells from Q1 Test 1), **reject the D-optimal term** and inspect whether acoustic similarity (not symbolic feature orthogonality) governs transfer.
2. **On `FX3` / `K0L` continuation pools:**
   - Measure the Zipfian concentration (effective entropy of phones and biphones) and speaker-concentration of `q` / `zˤ` / French contrasts in the existing training manifests; check whether the worst-regressing `FX3-4k` sentences (`fr__13634_14327_000098`) are outliers in length/prosody/trail relative to the French training pool.

### One Prospective Micro-Pool Experiment (`~12–16 GPU-h`, 2 seeds)
**`MP1-ORTHO-MICROPOOL` — Testing Contrast-Dense Orthogonal Micro-Pools vs. Volume on One Out-of-Hull + One Modifier Contrast:**
- **Parent:** `W2-HYBRID` (or winning `B1` recipe: 50/50 replay + cosine LR decay).
- **Target:** A **receipt-clean, MIT-frontend-audited** donor language (or paired micro-pool from Kabyle + 1 clean high-contrast language, e.g., an Arabic/Berber or Indo-Aryan/Uralic subset with calibrated STIT contrast cells where a modifier appears on `>= 3` orthogonal hosts, e.g., palatalization or pharyngealization or vowel rounding+length).
- **3 Matched Arms (identical steps `1,000`, identical replay, identical LR, 2 seeds):**
  1. `RAND-30M`: `30 min` random STIT-QC'd donor utterances.
  2. `MPI-30M`: `30 min` selected by the `MPI` objective above (D-optimal orthogonal hosts + minimal pairs + speaker/length balance).
  3. `RAND-3H` (ceiling comparator): `3 hours` random STIT-QC'd donor utterances (`6×` audio volume).
- **Evaluations:** Seen contrast recall + twin FA, **held-out host composition** (1 orthogonal host held out), **cross-voice access** (host vs donor prompt), parent retention (`7` G1 languages), and EOS cap rate.
- **Success / Falsification Criteria (pre-registered):**
  - **Pass:** `MPI-30M` beats `RAND-30M` on held-out host joint recall (`Δ >= +0.15`, `FA <= 0.05`) OR matches `RAND-3H` (`Δ >= -0.03`) with strictly lower parent/EOS drift at `1/6` the audio volume.
  - **Falsify:** If `MPI-30M` shows no advantage over `RAND-30M` (`95% CI` covers `0` on both seen contrasts and held-out host), then sample-level phonetic selection is not a primary lever at `30 min` scale — shift effort to **language-set selection** and **model conditioning**.

---

## Q3. UPB100 Pathway: Scaling Without Turning Into Mixed23

UPB100 must **not** become "100 sequential fine-tunes" (which destroys retention and EOS) nor "Mixed100" (which violates Section 0). The viable path is a **3-tier hierarchical architecture** governed by measured articulatory hull membership.

### Tier 0: Zero-Training In-Hull vs. Out-of-Hull Triage (`~0.15 GPU-h` per candidate language)
For any new candidate language $L$, run a **frozen-backbone diagnostic pass** on a `50–100` sentence STIT-QC'd panel (with both a donor-language prompt and 2 anchor-language prompts) and classify $L$ into one of **three operational regimes** using *measured* criteria (never inventory tables alone):

1. **Regime A — In-Hull Direct (`0` training, `0` profile):**
   - Calibrated PER within `+0.05` of codec floor, calibrated contrast recall `>= 0.75` (`FA <= 0.05`), EOS caps `<= 3%`, active-duration ratio `[0.80, 1.25]`.
   - *Action:* Ready immediately; add to evaluation registry only.
2. **Regime B — In-Hull Allophonic/Prosodic Mismatch (Candidate for Lightweight Language Profile):**
   - Every needed articulatory feature value has `S_1 > 0` in the backbone, **AND** a zero-training **narrow-IPA oracle probe** (manually/automatically mapping broad phonemes to narrow universal IPA coordinates, e.g., Spanish intervocalic `/b, d, g/ → [β, ð, ɣ]`, French `/r/ → [ʁ]`, English-like aspiration rules, vowel centralization, duration scaling) closes `>= 60%` of the PER/contrast gap with `0` weight updates.
   - *Action:* Build a **Lightweight Language Profile** — a declarative, versioned, MIT-licensed **frontend realization spec** (narrow-IPA allophonic rewrite rules + lexical stress/rhythm timing cues + optional phoneme-duration prior). **Zero neural weights, zero per-language adapters, zero per-language model forks.** (This strictly honors Section 0: the universal backbone holds the articulatory physics; the profile merely specifies *which universal articulatory coordinates* that language's broad orthography/phonology actually realizes.)
3. **Regime C — Out-of-Hull Primitive or Uncomposed Combination (Backbone Update Required):**
   - Narrow-IPA projection still leaves calibrated contrast recall `< 0.50` or high host collapse (e.g., uvular `/q/`, clicks, ejectives, tones, pharyngealized sibilants, complex consonant clusters unseen in phonotactics).
   - *Action:* Queue $L$'s **missing feature(s)** — NOT the whole language — into the next batched backbone consolidation wave.

### Cumulative Ordering, Consolidation, and Why Naive Task-Vector Merging Fails
- **Reject naive sequential chaining (`L1 → L2 → … → L20`) AND reject naive full-weight task-vector addition:**
  - `FINDINGS.md` §29.3 **already measured** that full-weight summing of two single-capability arms loses both plain twins and degrades parents.
  - Sequential chaining exhibits measured order effects (`FINDINGS.md` §29.1) and compounds EOS drift every hop.
- **Proposed Consolidation Architecture — "Hub-and-Spoke Periodic Consolidation with Timescale Separation":**
  1. **Curriculum ordering for the Backbone Basis (the `~12–18` languages that actually train the backbone):**
     - **Wave 1 (Foundational Orthogonal Basis, trained jointly as Anchor `G2`):** Choose `10–12` languages via Q2's `MPI` objective to cover the major articulatory axes with orthogonal host rank `>= 3` (place: labial/coronal/palatal/velar/uvular/pharyngeal/glottal; manner: stop/fricative/affricate/nasal/liquid/tap-trill; airstream/laryngeal: voicing/aspiration/ejective/implosive; vowel space: height/backness/rounding/nasality/length; tone/pitch accent).
     - **Wave 2+ (Rare Out-of-Hull Extensions — batched, never one-at-a-time):** Accumulate `3–5` newly discovered Regime-C out-of-hull primitives into a **single joint micro-consolidation** (`1k–2k` steps, `50%` balanced anchor replay + `50%` `MPI`-selected micro-pools across the `3–5` primitives, cosine LR decay) rather than `5` sequential hops.
  2. **Where task-vector patching *is* worth testing (strictly layer-selective, never full-model):**
     - Compute layer-wise $\Delta W = W_{\text{acq}} - W_{\text{parent}}$ on `FX3-500` and `K0L-2k` first (0 GPU-h).
     - Only test merging **strictly inside layers with low cross-task cosine overlap** (`|cos| < 0.10`, expected: encoder/conditioning projections), while **freezing or jointly re-calibrating the stop head and late flow blocks** with a tiny `100–200` step multi-donor stabilization pass. If even layer-selective merging loses plain twins, permanently drop weight merging in favor of batched joint micro-consolidation.

### What Breaks First at Scale (Ordered by Imminence)
1. **First to break (ALREADY BREAKING): EOS / Stop-Head & CFG Coupling across speakers and languages.**
   `FX3-500` already hits `54%` caps at `cfg=1.0`; `FINDINGS.md` shows `6–32` parent caps after every continuation (`en`, `sw` hit hardest; `M2b` shows `63/66` caps are `SILENT TAIL`). At `20+` languages with diverse utterance lengths, speech rates, and final-syllable acoustics, a single uncalibrated binary stop head coupled to CFG will fail silently on specific `(language, speaker-prompt)` cells. **Fix required before scaling:** decouple EOS from CFG (test `CFG-DeltaEOS`, train stop-head with explicit prompt-tail/silence-margin augmentation, or introduce an explicit duration/frame-budget head).
2. **Second to break: Speaker–Language Entanglement (Donor-Host Voice Collapse).**
   Already observed (`FINDINGS.md`: `q` recall `0.61–0.79` on donor voices vs `0.26–0.47` on host voices, currently `INCONCLUSIVE` pending probe calibration). As you add languages with only `5–20` speakers each, the backbone memorizes `(speaker timbre -> language accent)` shortcuts: prompting with an English voice suppresses Kabyle `/q/` or tone. **Fix:** enforce multi-speaker contrast support (`MPI` term 4) + speaker-disjoint prompt-swap evaluation as a hard promotion gate.
3. **Third to break: Conditioning-Vector Norm Crowding & Interference in the Single Summed Embedding.**
   When a phone combines 3–4 active modifiers (e.g., nasalized + long + high-tone + rounded vowel, or aspirated + labialized + uvular stop), summing large-norm modifier vectors (`1.75×` core norm) into one fixed-dimension token vector causes severe SNR loss of core identity after LayerNorm. **Fix:** bounded-norm orthogonal/subspace feature concatenation (projecting core, secondary articulation, laryngeal, and prosody into **disjoint subspaces** of the conditioning vector before linear mixing, rather than unconstrained additive sum!).
4. **Fourth to break: Evaluation Blindness (CTC Recognizer Collapse).**
   The current CTC evaluator is already blind to Xhosa clicks, fragile on codec-round-tripped `/q/`, and uncalibrated on `8/23` languages. You cannot scale to 100 languages if `40%` of cells are `INCONCLUSIVE`. **Fix:** replace flat-IPA CTC scoring with a **calibrated articulatory-feature phonetic recognizer** (see Q4!).

---

## Q4. Staged Vision Sanity-Check: `UPB → Multilingual Phonetic ASR → Temporal-Controller GRU → Composable Multilingual S2S`

*(Design analysis only; no implementation authorised.)*

### Architectural Sanity-Check vs. Alternatives

| Architecture | Core Mechanism | Strengths for UPB's Mission | Fatal / Principal Risks |
|---|---|---|---|
| **Proposed Pipeline:** `UPB → Phonetic ASR → Temporal GRU → UPB S2S` | Modular cascade: UPB defines universal phonetic ontology (+ optional synthetic data) → phonetic ASR encodes speech → GRU handles streaming timing/turn-taking → UPB renders speech | Explicit interpretability; strict separation of universal phonetics from language semantics; low-latency causal streaming ($O(1)$ per step); direct reuse of `schema_v3` across perception & generation | **1. Discrete bottleneck loss:** hard IPA/feature ASR strips emotion, paralinguistics, micro-timing, and overlap acoustics.<br>**2. Cascaded ASR error:** 25–40% PER on unseen languages catastrophically corrupts downstream S2S.<br>**3. Dual temporal-controller conflict:** GRU pacing fights Pocket TTS's internal attention alignment & CFG-brittle EOS head.<br>**4. Synthetic-data poisoning** if imperfect UPB audio trains ASR. |
| **Alternative 1:** Direct Continuous/Hybrid S2S with **Factored Phonetic + Acoustic Residual Bottleneck** (Moshi / Hibiki / dual-stream paradigm) | Shared audio encoder emits **two parallel streams**: (a) continuous/soft `schema_v3` articulatory-feature posteriors (interpretable, compositional), (b) low-bitrate continuous prosodic/paralinguistic residual (`~2–4 Hz` or RVQ residual). A compact streaming Transformer/SSM predicts next-step dual streams fed to UPB's flow-matching decoder. | Preserves voice, emotion, laughter, micro-prosody, and graceful uncertainty (soft posteriors, never hard IPA errors); single temporal clock; supports full duplex & barge-in natively | Harder to debug; requires joint audio-in/audio-out training data; risks acoustic residual bypassing the phonetic stream (shortcutting compositionality) unless information-bottlenecked (e.g., low bandwidth / speaker-invariant perturbation on residual) |
| **Alternative 2:** Diffusion / Flow-Matching or **LLM + Explicit Duration/Prosody Controller** (non-autoregressive or chunked-flow S2S) | Semantic LLM/SSM generates phonetic+prosodic chunks (`200–500 ms` lookahead); explicit duration predictor drives a streaming chunked flow-matching decoder (no binary EOS head!) | Eliminates binary EOS cap failure completely (explicit duration control); high semantic/dialogue capability; clean separation of planning vs acoustics | Higher latency (`250–600 ms` chunk lookahead) hurts natural fast barge-in; pure diffusion/flow controllers without recurrent state struggle with continuous full-duplex overlap |

### Concrete Architectural Critique & Recommended Revision of the Staged Vision
1. **Invert the `UPB → Phonetic ASR` arrow (or make it bidirectional with real speech first):**
   Do **NOT** train multilingual phonetic ASR primarily from UPB synthetic speech (`UPB → ASR`). Synthetic speech from an early backbone inherits UPB's own acoustic blind spots (speed bias, `cfg=2` hyper-articulation, partial `/q/`) and creates a self-confirming echo chamber.
   Instead, train an **Articulatory-Feature Multilingual Phonetic ASR** directly on **real, receipt-clean multilingual speech** mapped onto UPB's exact `schema_v3` multi-hot articulatory features (predicting continuous feature posteriors $p(f_k \mid x_{1:t})$, not flat IPA symbols!). Use UPB synthetic audio *at most* for controlled synthetic stress-testing or tiny rare-combination augmentation after UPB passes acoustic/codec gates.
   **Huge immediate payoff:** This articulatory-feature ASR simultaneously solves **STIT's evaluator blindness** (Stage 2 pays for itself immediately inside UPB research!) AND provides a soft, compositional perception frontend for S2S.
2. **Scope the Temporal-Controller GRU strictly — and kill the dual-clock conflict:**
   A GRU is **excellent** as a `50 Hz / 12.5 Hz` **streaming turn-taking, prosodic-pacing, and frame-emission controller** (sub-20ms duplex state, barge-in detection, pause/backchannel timing) — **NOT** as a semantic dialogue model. Keep semantic planning in a Transformer/SSM backbone, let the GRU own the **frame-level emission & stopping clock**, and **retire Pocket TTS's independent CFG-dependent binary EOS head** in favor of explicit controller-driven end-of-segment / end-of-turn signaling.
3. **Pass soft articulatory posteriors + a low-bitrate prosodic residual, never hard IPA strings alone:**
   That turns the brittle discrete cascade into **Alternative 1's dual-stream hybrid** while keeping UPB's compositional phonetic backbone at the center.

### Stage-by-Stage Gate Specification (Design Only)

| Stage | Measurable Entry Criteria (from prior stage / UPB) | Measurable Exit Criteria | Principal Risks |
|---|---|---|---|
| **Stage 1: Composable Universal Phonetic Backbone (`UPB`)** | Current `G1/W2` + pinned STIT `8b9631f` + receipt-clean `schema_v3` datasets | 1. **`G-ctl` & `G-phone` verified:** `>= 70%` of valid held-out vowel *and* multi-host consonant cells pass joint host+modifier (`recall >= 0.70`, `FA <= 0.05`, monotonic dose curve, no base collapse at `s=1.0`).<br>2. **Retention & multi-hop:** `>= 3` sequential/batched acquisitions with per-language parent ΔPER `CI_upper <= +0.015`.<br>3. **Cross-voice:** donor vs host prompt gap `<= 0.10` with *both* absolute rates `>= 0.70`.<br>4. **Stopping:** EOS caps `<= 2%` at `cfg=1.0` AND `cfg=2.0`, active-duration ratio `[0.85, 1.15]` vs real speech.<br>5. **MIT frontend** receipt-clean and acoustically parity-checked. | Backbone remains a phone-ID lookup table; CFG-dependent EOS never resolved; speaker-language shortcuts persist; dataset licensing gaps block release. |
| **Stage 2: Universal Articulatory-Feature Phonetic ASR** | Stage 1's frozen `schema_v3` feature ontology + STIT speaker-disjoint calibration harness (`stit.identity`) + receipt-clean real multilingual speech across the `MPI` basis languages | 1. **Per-feature calibration:** Speaker-disjoint AUC `>= 0.95` and balanced accuracy `>= 0.90` on real speech AND codec-round-tripped speech across `>= 90%` of active `schema_v3` features (including clicks, `/q/`, emphatics, tones).<br>2. **Zero-shot unseen-language generalization (`G-lang`):** Feature F1 `>= 0.80` on `>= 5` held-out languages.<br>3. **Streaming causality:** `< 80 ms` algorithmic lookahead with `< 2%` F1 drop vs offline. | Training on synthetic UPB audio causes calibration collapse; broad-to-narrow IPA transcription noise across corpora corrupts feature labels; codec artifacts fool feature heads. |
| **Stage 3: Streaming Temporal-Controller GRU (with explicit duration/turn clock)** | Stage 1 UPB modified to accept **explicit external frame/duration/EOS control** (no CFG-brittle internal stopping) + Stage 2 streaming feature-posterior emitter | 1. **Single-clock alignment:** Controller-driven synthesis matches or beats offline UPB on PER, active-duration ratio `[0.90, 1.10]`, and `<= 0.5%` runaway caps at `cfg=1.0–1.5`.<br>2. **Duplex turn-taking:** Barge-in stop latency `<= 150 ms`, false-interruption rate `<= 5%`, natural turn-gap distribution (KL / Wasserstein within human dialogue benchmark).<br>3. **Zero phonetic degradation:** Controlled streaming synthesis loses `<= 0.01` joint recall vs offline UPB. | **Dual-clock conflict** if Pocket TTS's internal attention/EOS still fights the GRU; GRU state drift on utterances `> 30 s`; inability to plan long prosodic contours without lookahead. |
| **Stage 4: Composable Multilingual S2S (`mynah-s2s` integration)** | Published versioned Stage 1 + Stage 2 + Stage 3 exports (strictly via `docs/RELEASE_POLICY.md`, never training trees) + semantic/dialogue LLM or SSM | 1. **Zero-shot unseen-language S2S (`G-lang`):** End-to-end speech-to-speech task completion & intelligibility on `>= 3` languages unseen by the phonetic backbone (with zero per-language fine-tuning).<br>2. **Cross-voice & prosody transfer:** Speaker consistency cosine `>= 0.75` and preserved paralinguistic/turn-taking naturalness in human listening evaluation.<br>3. **Real-time latency:** First-audio latency `<= 300 ms` on target runtime hardware. | Discrete bottleneck kills naturalness/emotion; acoustic residual (if added) shortcuts the phonetic bottleneck and breaks unseen-language composition; compound latency across ASR + LLM + GRU + flow-matching steps. |

---

## Q5. My Independent Agenda: Top 3 Highest-Information Experiments (Next Year) & What I Would Reject

### Current Directions I Judge Wrong (Reject / Retire)
1. **REJECT naive full-model weight merging / task-vector arithmetic for continual consolidation.** Already empirically negative (`FINDINGS.md` §29.3) for good mechanistic reasons (nonlinear shared velocity fields + globally coupled stop head). Only keep layer-wise $\Delta W$ as a *diagnostic microscope*, not a scaling recipe.
2. **REJECT continuing to chase consonant composition (`zˤ`, `sˤ`, `q`) on `W2` before testing G1's 20 valid vowel cells and fixing the `1.75×` norm-ratio conditioning bottleneck.** You are debugging composition in a regime (`1.0–1.8` effective hosts) that is already mathematically unidentifiable!
3. **REJECT building `UPB → Phonetic ASR` via UPB-generated synthetic speech, and REJECT building a streaming GRU controller on top of a CFG-dependent binary EOS head.** Fix EOS/duration controllability first, and train the articulatory-feature ASR on *real* speech first so it serves as both STIT's next-gen evaluator and S2S's frontend.
4. **REJECT constant-LR 4,000-step single-language continuations as a Track S template.** Replace with timescale-separated recipes (`250–500` steps + cosine decay for in-hull adjustments; batched multi-primitive micro-consolidation for out-of-hull primitives).

### The Three Highest-Information Experiments I Would Run Next Year

#### Experiment 1: `CAUSAL-DECONFOUND` — Orthogonal-Subspace Conditioning + Vowel-First Causal Composition Audit (`~18–25 GPU-h`)
- **Scientific question:** Is downstream host collapse caused by *(a)* G1's lack of orthogonal hosts (`1.0–1.8`), *(b)* the `1.75×` modifier-to-core norm dilution in the single summed embedding, or *(c)* conditional flow matching's intrinsic tendency to memorize joint trajectories rather than factored operators?
- **Design:**
  - *Phase A (`~3 GPU-h`, zero training):* Run the **20-vowel-cell 2×2 minimal-pair + dose-response causal audit** (`G-phone` + `G-ctl`) AND **backbone activation patching + inference norm-clamping** on `W2` and `PXZS1–4`.
  - *Phase B (`~15–22 GPU-h`, 2 seeds):* Controlled 3-arm architecture intervention on a compact **orthogonal synthetic-split mini-anchor** (4–5 receipt-clean languages chosen solely so that 2 modifiers each have orthogonal host rank `>= 3` with 2 orthogonal hosts strictly held out):
    1. `SUM-HYBRID` (current additive `core + modifier` single vector),
    2. `SUBSPACE-CONCAT` (core, secondary modifier, laryngeal, and prosody mapped to **disjoint, separately LayerNorm'd subspaces** of the conditioning vector — zero norm dilution by construction),
    3. `SUBSPACE-CONCAT + FACTOR-DROPOUT` (randomly dropping/perturbing orthogonal features or applying small contrastive host-invariance on the conditioning cross-attention keys, never a repulsive loss on plain twins!).
- **Falsification rules:**
  - If `SUM-HYBRID` already achieves `>= 0.75` joint held-out recall (`FA <= 0.05`, no base collapse at $s=1.25$) when orthogonal host rank `>= 3`, then **the norm-dilution / subspace hypothesis is falsified** — data design alone suffices and we keep the simpler encoder.
  - If `SUBSPACE-CONCAT` beats `SUM-HYBRID` by `>= +0.15` joint recall and eliminates the $s>1.0$ base cliff across both seeds, **adopt subspace-factored conditioning permanently** before paying for any large `G2` anchor.
  - If **all three arms** fail held-out orthogonal composition (`joint < 0.40`) despite orthogonal host rank `>= 3`, **falsify single-vector conditioning for flow-matching TTS** and pivot to multi-stream / cross-attention-per-feature conditioning.

#### Experiment 2: `STOP-AND-CLOCK` — Decoupling Stopping & Duration from CFG (`~15–20 GPU-h`)
- **Scientific question:** Can we eliminate the `54%` `cfg=1.0` frame-cap failure and continual-learning EOS regression permanently by replacing/decoupling the CFG-coupled binary stop head?
- **Design:**
  - *Phase A (`~2 GPU-h`, zero training):* Test **decoupled inference CFG** (`cfg_flow = 2.0`, `cfg_eos = 1.0`, and vice versa) + repaired `CFG-DeltaEOS` teacher-forced logit trajectories on `W2` and `FX3-500/4k` to localize whether CFG shifts the stop-head input latent or the stop-head decision boundary.
  - *Phase B (`~13–18 GPU-h`, 2 seeds):* Matched 3-arm comparison from the same parent on `FX3` + `K0L` continuation:
    1. `BASE-EOS` (current binary stop head),
    2. `DECOUPLED-MARGIN-EOS` (stop head trained with explicit target-tail-trimmed STIT bounds + CFG-dropout alignment + silence-margin calibration),
    3. `EXPLICIT-DURATION-CLOCK` (lightweight auxiliary phoneme-duration predictor producing a soft remaining-frames / progress-ratio conditioning signal fed to the stop head — directly creating the **clean external clock interface** needed for Stage 3's temporal GRU!).
- **Falsification rules:**
  - **Pass:** Caps `<= 2%` at **both** `cfg=1.0` and `cfg=2.0` across all 7 G1 parents + French + Kabyle, active-duration ratio `[0.85, 1.15]` vs real speech, zero PER/contrast penalty (`ΔPER <= +0.005`).
  - **Falsify:** If `DECOUPLED-MARGIN-EOS` already hits `<= 2%` caps at `cfg=1.0` without degrading timing, reject the added complexity of `EXPLICIT-DURATION-CLOCK` for Track S (reserve explicit clock strictly for Stage 3 streaming). If *neither* fixes `cfg=1.0` stopping, the defect lies in Pocket TTS's attention-alignment mechanism itself — triggering a foundation/architecture re-evaluation before `G2`.

#### Experiment 3: `G2-BASIS-VS-PROFILES` — The First True UPB100 Stress Test (`~110–140 GPU-h`, executed ONLY after Experiments 1 & 2 pass)
- **Scientific question:** Can a **10–12 language `MPI`-selected orthogonal basis anchor (`G2`)** + **zero-weight Lightweight Language Profiles** generalize zero-shot (`G-lang`) to `10` unseen languages (spanning `>= 6` language families) and acquire `2` genuinely out-of-hull primitives in `<= 1,000` steps with zero forgetting — beating a `23`-language Mixed baseline per unit of training language diversity?
- **Design:**
  - Select `10–12` receipt-clean, commercially clean-licensed languages using Q2's `MPI` D-optimal objective (strictly enforcing orthogonal host rank `>= 3` on every target modifier + balanced speaker/prosody micro-pools of `~1–2h` each, NOT raw 100h dumps).
  - Train `G2` from the English foundation using the winning conditioning interface (Exp 1) and winning stopping/clock mechanism (Exp 2).
  - Evaluate on **10 strictly unseen test languages** (5 predicted In-Hull, 5 partially Out-of-Hull) using:
    1. Zero-shot raw broad IPA (`G-lang`),
    2. Zero-weight **Lightweight Language Profiles** (narrow-IPA allophonic + prosodic rewrite rules, `0` gradient steps),
    3. Batched `500–1,000`-step `MPI` micro-consolidation for only the residual Regime-C out-of-hull contrasts,
    4. Parallel **Articulatory-Feature Phonetic ASR** (trained on real speech of the same `10–12` basis languages, `~25 GPU-h` included in envelope) as an independent calibrated evaluator of every contrast (`G-phone`, `G-ctl`, `G-lang`).
- **Falsification rules:**
  - **Success toward UPB100:** Zero-weight Profiles achieve calibrated intelligibility/contrast pass (`recall >= 0.75`, `FA <= 0.05`, caps `<= 2%`) on `>= 4/5` unseen In-Hull languages without a single weight update, AND `G2` achieves `>= 0.70` joint composition on held-out orthogonal consonant+vowel cells (`G-phone`), AND batched Regime-C acquisition preserves all basis languages within `+0.015` ΔPER.
  - **Falsification / Pivot:** If zero-weight Profiles fail on `>= 3/5` unseen In-Hull languages (gap cannot be closed by narrow-IPA realization, only by language-specific weight updates), then **language-level prosodic/coarticulatory priors cannot be factored out at the frontend alone** — forcing an explicit, honest revision of the UPB100 mechanism toward learned low-rank prosodic/phonotactic conditioning (while still rejecting per-language model forks).

---

## Scientific Verdict

**Verdict: `HOLD NEW ANCHOR & HOLD S2S STAGES; EXECUTE DIAGNOSTIC GATE-A (VOWEL COMPOSITION + NORM/PATCHING + EOS DECOUPLING) BEFORE INVESTING >100 GPU-H IN G2`.**

1. **Do NOT launch a new anchor yet** — `W2`'s consonant composition failure is confounded with G1's `1.0–1.8` host count *and* the `1.75×` modifier norm ratio, while its `20` valid vowel cells remain untested (`~3 GPU-h` resolves this cleanly).
2. **Do NOT scale sequential continuations or weight merges toward UPB100** — separate fast in-hull routing (Profiles / `<= 500` steps) from slow out-of-hull primitives (batched joint micro-consolidation), and fix the `54%` `cfg=1.0` EOS failure before any `G2` anchor investment.
3. **Revise the Staged Vision before implementing anything:** train an **articulatory-feature phonetic ASR on real speech** (not synthetic UPB audio) first so it immediately unblocks STIT calibration, replace Pocket TTS's CFG-coupled binary EOS with an explicit duration/clock interface so a streaming GRU never fights an internal stop head, and pass soft feature posteriors + a constrained prosodic residual rather than a brittle hard-IPA bottleneck.
