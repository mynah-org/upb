# UPB - Neon High co-investigator consultation #5 (2026-12-17, read-only)

You are an independent scientific co-investigator, NOT an approver. Propose/rank discriminating experiments with falsifiers. Read-only: no edits/commands/launches/GO. First line: confirm END OF INPUT marker + file count (6 files). Classify MEASURED vs HYPOTHESIS. Verdict per question.

Context: UPB one universal compositional phonetic backbone. NEW evidence since #3/#4: (1) Dose cross: FR donor R1(1h,24spk) PV caps 4/3 vs R3(3h,72spk) 10/13; DE R2(2h,48spk) caps 1/1 unchanged from R1(1h) 1/0. Corpus stats: durations/pause-proxies near-identical; FR utterances end in nasal vowels 16%; DE phones/s 12.8 vs FR 10.0. (2) SEQ W2->DE@500->ES@500: DE retention PER +0.0372 CI>0 (interference), ES acquired normally. Weight-delta cosines (EMA, vs W2): DE-delta vs ES-step-delta cosine +0.055 overall (+0.05..+0.10 per backbone band, projection +0.05) - directions NOT opposed; DE-vs-FR +0.141. (3) Graft locus: caps+FR both in backbone L0-17 (I2 early graft rescues caps, destroys FR +0.20; late graft neither). (4) T3 fragment donor: PV caps 3/2, frag caps 0/98 both seeds, full-FR PER cost +0.040 - donor-seconds confound (fragments expose ~1/3 seconds/step). (5) DE c-x cell QUOTABLE incl codec tier; DE acquired c (0.996 vs 0.314 ZS). Recovered below FILE1-4: your 2026-11-30 H4 gated capability packs + Direction 6 gradient-conflict/PCGrad, Fable's critique, and the Dec-12 O-LoRA import (ARCH-26) + null-space idea (ARCH-03).

QUESTIONS
Q1 (revive what?): Re-evaluate H4 gated LoRA packs (L12-20, rank4/8, AEAM soft gate - Fable: soft gate never exactly zero), PCGrad Phase A/B, null-space projection, O-LoRA orthogonal subspaces AGAINST the new evidence (locus L0-17 not L12-20; delta cosines positive-not-negative; interference is magnitude/subspace-sharing, not opposition). For each: revive / modify / keep dead, with the single cheapest discriminating experiment and falsifier. Note H4's bit-exact claim requires hard-zero gate - is a hard gate (language/capability token argmax) compatible with compositionality mission, or does it create per-language modules by the back door?
Q2 (SEQ preservation arms, ranked): Compare at matched budget/exposure vs existing SEQ control (which already had conventional replay): (a) contrastive replay (DE c/x contexts + regression-guided replay of measured-worst DE items), (b) phonetic-capability replay (segments newly acquired), (c) temporal/EOS replay, (d) gradient surgery (PCGrad/null-space), (e) O-LoRA folded updates, (f) selective distillation of DE parent behaviour on DE prompts. Rank by information/cost; give exact arm definitions (donor manifests, shares, steps), gates (DE retention Δ, ES gain, PV caps/macro, c-x cell), GPU-h. Which ONE runs first?
Q3 (T3 matched-seconds): Design the control(s) separating fragment structure from donor-seconds/rows/speaker exposure (complementary arms declared). Include the FR72/DE3H results-to-come logic: what pattern would prove content (nasal-final load) vs hours vs speakers?
Q4 (gradient audit): Is ARCH-02 Phase A (per-layer gradient cosine matrix on contrast batches) worth its GPU now, given weight-delta cosines are positive? What batches/layers, what decision does each outcome change?
Q5 (next language + anchors): PT (nasal vowels, valid floor) vs other candidates; and does anchor-set selection (coverage/density) measurably reduce later acquisition cost - cheapest test using existing atlas/transfer tools? Tamil alternative evaluation (probe-based, PER invalid) - viable or distraction?

Be numeric. End each with VERDICT: <one line>.


===== FILE 1 Neon H4 + H5 originals: NIMR lines 210-237 =====
### Hypothesis H3: Training-Only Continuous Articulatory Grounding (SPARC Auxiliary Head) to Induce Speaker-Invariant Phonetics (`HYPOTHESIS` / `SPECULATIVE`, High Originality)

**The Core Bottleneck:** Standard LSD flow loss supervises raw 32-D Mimi latents, where **>80% of frame variance is speaker identity, pitch, recording channel, and room acoustics**, not phonetic articulation. That is why speaker variation swamped `B01`, `B06`, `C07`, `C19`, and why small-data adaptation overfits speaker acoustics (`E03`).

**Proposed Mechanism (Zero Inference Cost):**
During training only, extract **speaker-independent continuous vocal-tract kinematics** using a pretrained frozen articulatory inversion model such as **SPARC** (Cho et al., `arXiv:2406.12998`: 12-D EMA tongue/lip/jaw kinematics + pitch + loudness at 50 Hz, downsampled/pooled to 12.5 Hz or predicted at 4 sub-frames per 80 ms frame) on the training audio. Attach a **single linear auxiliary head** $W_{\text{art}} : \mathbb{R}^{1024} \to \mathbb{R}^{4 \times 14}$ to an intermediate backbone layer (e.g., Layer 16):
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LSD}} + \lambda_{\text{eos}} \mathcal{L}_{\text{EOS}}^{\text{E4}} + \lambda_{\text{art}} \| W_{\text{art}} h^{(16)}_t - y^{\text{SPARC}}_t \|_2^2 + \lambda_{\text{align}} \mathcal{L}_{\text{AEAM}}$$
- **Why this is transformative:**
  1. It gives the backbone **dense, speaker-disentangled, continuous sub-frame (20 ms) supervision** of tongue tip, tongue dorsum, lip aperture, velum, and voicing *inside* each 80 ms Mimi frame—directly targeting the sub-80 ms acoustic bottleneck!
  2. Two different speakers saying `/r/` vs `/ɾ/` or `/t/` vs `/d/` have wildly different Mimi latents but **nearly identical SPARC articulatory trajectories**.
  3. At inference, $W_{\text{art}}$ is **deleted completely** — **0 extra parameters, 0 extra FLOPs, 0 runtime dependencies**!
- **Caveat to verify:** SPARC (`arXiv:2406.12998`) was trained primarily on English/multilingual articulatory priors; its accuracy on non-pulmonic sounds (clicks, ejectives) and trills must be calibrated on real audio before trusting it for those specific classes (where a multilingual SSL phone representation like wav2vec2-XLSR/MMS middle-layer features can serve as a complementary training-only teacher target!).

### Hypothesis H4: Mid-Layer Alignment-Gated Capability Packs + Contrastive Token-Level Preference Optimization (`HYPOTHESIS`)

For genuinely new phonetic capabilities (e.g., onboarding a language with clicks, ejectives, or repairing Spanish trill `r` without touching the 21 existing languages):
- **Wrong place:** Static additive vector on the frozen random LUT (`P3`/`F1`) or unguided perturbation to `flow_net` (`Phase 8/9`, `A03–A07`).
- **Right place:** **Mid-to-upper backbone layers (Layers 12–20)** via rank-4/8 LoRA or FiLM adapters, **soft-gated by the AEAM alignment readout** $g_c(t) = \sum_{j \in \text{text}} \bar{\alpha}_t(j) \cdot \mathbb{I}[\text{token } j \text{ has capability } c]$!
  - When $g_c(t) = 0$ (all tokens without capability $c$, or all other languages when language-gated), the adapter output is **strictly zero** → **bit-exact preservation of all existing languages and neighboring phones**!
  - Because the intervention enters *inside* the upper backbone (Layers 12–20) *before* `out_norm`, `out_eos`, and `flow_net`, both the acoustic plan `z_t` and the EOS head remain internally consistent!
  - **Storage per capability pack:** 8 layers × rank-4 LoRA on `linear1`/`linear2` or `in_proj`/`out_proj` ≈ **65K–130K params = 130–260 KB in FP16** (vs. 630 MB for a full 24L model—**2,400× smaller**!).
- **Right objective (replacing raw teacher-forced LSD alone):** Combine `E4`-padded LSD with **contrastive/targeted preference optimization** (inspired by **TKTO**, Kotoge & Sasaki, `arXiv:2510.05799`, and **AlignDPO**, Zhou et al., `arXiv:2609.12855`). Given real minimal pairs (or guided free-running rollouts scored by a calibrated phonetic detector/native labeler), directly upweight the likelihood/velocity of the *contrast-realizing* rollout (`perro` with trill) over the *contrast-collapsing* rollout (`perro` realized as tap `pero`) specifically on the alignment-localized frames $g_c(t) > \tau$. This delivers **~10–50× higher phonetic signal per GPU-hour** than whole-utterance teacher-forced LSD (where the target phone is <1% of frames!).

### Hypothesis H5: Voice-Prefix Accent Decoupling (`HYPOTHESIS`)

Verified findings (`HANDOFF-UPB-2026-11-28.md:41,79`, `phoneme-aware-training-research.md:134-179`) show the voice KV prefix acts as an unintended language/content prior, causing accent bleed and short-text prompt copying. Two minimal fixes:
1. **Eliminate same-clip fallback rows** from training (`21.9%` of Turkish Common Voice; `phoneme-aware-training-research.md:165-178`)—always draw prompts from a *different* utterance of the same speaker.
2. **Cross-lingual voice-prompt pairing** (using multilingual speakers or synthetic voice-converted prompts) **paired with explicit `E_lang`** during training, explicitly teaching the backbone: *take speaker timbre from the voice KV prefix, take phonetic realization from `(IPA + E_lang)`!*
===== FILE 2 Neon Direction 6 + Direction 4 originals: BP lines 118-129,158-199 =====
### Direction 4 — Shared Low-Rank Typological Basis for `E_lang` + Episodic Few-Shot Calibration `[HYPOTHESIS -> SPECULATIVE]`

#### Mathematical Formulation & Why It Beats Independent Per-Language FiLM at Scale
In Package 2 (`exp2_contextual_factorized_encoder/neon_cpe/encoder.py:67-95`), `LanguageFiLM` stores independent $(\gamma(\ell), \beta(\ell)) \in \mathbb{R}^{256} \times \mathbb{R}^{256}$ per language (512 params/lang). For 23 high-resource languages that is tiny (1 KB/lang), **but for onboarding language #24..100 with only 2–5 minutes of speech**, 512 unconstrained parameters easily overfit the single onboarding speaker's timbre/channel!

Factorize `LanguageFiLM` through a **shared universal typological realization basis** of rank $R \in \{12, 16\}$:
$$\gamma(\ell) = w(\ell)\, B_\gamma, \quad \beta(\ell) = w(\ell)\, B_\beta, \qquad w(\ell) \in \mathbb{R}^R, \; B_\gamma, B_\beta \in \mathbb{R}^{R \times d_{\text{enc}}}$$
with `w(0) = 0` structurally enforced for `<NULL / ZERO-SHOT>` and L2 regularization $\lambda_w \|w(\ell)\|_2^2$.
- **Why this works:** Across human languages, continuous phonetic realization varies along a **low-dimensional manifold** (aspiration/VOT setting, dental vs alveolar base of articulation, vowel-space dispersion/centralization, stress-timed vs syllable-timed rhythm, rhotic/sibilant realization). Learning $B_\gamma, B_\beta$ jointly across 23 languages extracts that shared manifold; onboarding a new language #24 optimizes **only $R = 16$ scalar coordinates** $w(\ell_{\text{new}}) \in \mathbb{R}^{16}$ (32 bytes in FP16!) with the entire 316M backbone AND CPE frozen!
- **Even stronger — Zero-Shot Typological Initialization:** For a zero-resource language with zero audio, initialize $w(\ell_{\text{new}}) = \sum_{j \in \text{neighbors}} \alpha_j w(\ell_j)$ from typological/URIEL/phylogenetic nearest neighbors (inspired by IMS-Toucan, Lux et al. 2024 `arXiv:2406.06403`), then refine $w(\ell_{\text{new}})$ if 2–5 min of audio arrives.
- **Minimal Falsification Experiment (~2 GPU-h, conditional on Package 2 H2C passing):** Hold out 2 languages (e.g. `cs`, `es`, or `xh`) from `LanguageFiLM` training across 21 languages; freeze backbone + CPE + $(B_\gamma, B_\beta)$; compare optimizing 16-D `w(l_new)` vs unconstrained 512-D FiLM vs `null_lang` on **3 minutes (1 speaker)** of held-out language audio, evaluated on **unseen speakers** of that language!
  - **Pass:** 16-D low-rank `w(l_new)` beats both `null_lang` and unconstrained 512-D FiLM on unseen-speaker CER & language-specific VOT/formants (proving resistance to 1-speaker overfitting).
...
### Direction 6 — Phonetic Gradient Conflict Analysis & Feature-Specific Cross-Language Interference Mitigation `[HYPOTHESIS -> SPECULATIVE]`

#### Scientific Problem
Why did Mixed23 still lose Spanish alveolar trill `/r/` (`7,984` uses) to Italian single `/r/` (`118,777` uses), and why do naive multilingual fine-tunes oscillate between EU and AFR performance? Beyond label collision, even with **distinct canonical IPA symbols**, fine-tuning a shared 24L backbone on imbalanced multilingual data creates **destructive gradient interference** ($\langle g_{\ell_1}, g_{\ell_2} \rangle < 0$) across languages and phonetic feature axes:
- **Hypothesis:** In Pocket's 24L backbone, **lower layers (0–7)** and **upper-mid acoustic layers (12–19)** exhibit *structured* gradient conflict:
  1. **Harmful conflict (spurious interference):** Majority-language common segments (vowels, frequent sonorants) produce huge gradients that overwrite rare phonetic capabilities (clicks, ejectives, `ř`, trills) in shared attention/FFN projections.
  2. **Healthy alignment (positive transfer):** Shared articulatory axes (`voicing`, `nasality`, `length`, `place`) across languages should exhibit *positive* gradient cosine ($\cos(g_{\text{cs length}}, g_{\text{lg length}}) > 0$) once the input is factorized (Package 2)!

#### Executable Diagnostic & Mitigation Strategy
1. **Phase A — Layer-Wise Phonetic Gradient Conflict Audit (~0.3 GPU-h, Zero Weight Updates):**
   - Compute per-layer gradient vectors $g_{c, \ell}^{(l)} = \nabla_{\theta^{(l)}} \mathcal{L}_{\text{LSD}}(\text{contrast } c, \text{lang } \ell)$ on held-in minimal-pair batches across languages (`es r/ɾ`, `it r/rː`, `cs ř/r`, `cs/lg vowel length`, `it/en stop voicing`).
   - Build the $M \times M$ cosine matrix $C^{(l)}_{ab} = \cos(g_a^{(l)}, g_b^{(l)})$ for every transformer block $l \in \{0,\dots,23\}$ AND separately for `conditioner`, `flow_net`, and `out_eos`.
   - **High-information diagnostic:** Directly reveals *which exact layers* are shared universal phonetic processors ($\cos > 0$ across languages for the same feature!) vs *language-conflicting bottlenecks* ($\cos < 0$ between e.g. `es` and `it`!).
2. **Phase B — Feature-Specific Gradient Surgery (PCGrad / CAGrad on Phonetic Feature Groups):**
   - During multilingual/targeted adaptation, group micro-batches by **(phonetic capability / rare-contrast batch vs general multilingual replay batch)**.
   - Whenever $\langle g_{\text{rare}}^{(l)}, g_{\text{replay}}^{(l)} \rangle < 0$ at layer $l$, project out the conflicting component **asymmetrically** (protecting replay stability while preserving rare-capability progress, or symmetric PCGrad):
     $$\tilde{g}_{\text{rare}}^{(l)} = g_{\text{rare}}^{(l)} - \frac{\langle g_{\text{rare}}^{(l)}, g_{\text{replay}}^{(l)} \rangle}{\|g_{\text{replay}}^{(l)}\|_2^2} g_{\text{replay}}^{(l)}$$
   - **Alternative vs LoRA isolation:** Why prefer gradient-conflict projection (or layer-selective thawing informed by $C^{(l)}$) over separate per-capability LoRA packs? Because separate LoRA packs cannot compose cleanly at runtime without gating overhead, whereas PCGrad/CAGrad produces **one compact shared weight matrix** with zero runtime branching!
- **Controls & Falsification (~1.5–2 GPU-h):** Compare `PCGrad(rare, replay)` vs `standard mixed sum` vs `uniform replay upweighting` at identical step budget on `(a) target rare contrast realization` AND `(b) 21-language retention WER/CER`. Falsified if $\cos(g_{\text{rare}}, g_{\text{replay}}) \ge 0$ everywhere (no conflict exists) or if PCGrad fails to improve the Pareto frontier of `(target gain vs retention loss)`.

---

### Direction 7 — Speaker-Invariant Phonetic Consistency Objectives (Preserving Voice Identity!) `[HYPOTHESIS -> SPECULATIVE]`

#### Scientific Problem
Raw LSD loss supervises 32-D Mimi latents where >80% of variance is speaker timbre, pitch register, and room acoustics. Naive speaker-invariance penalties (e.g. minimizing `||h(spk1, phone) - h(spk2, phone)||` directly on `z` or Mimi latents) **destroy voice cloning** because `z` *must* carry speaker identity into `flow_net`!

#### Mathematical Formulation (Subspace-Projected / Contrastive-Difference Consistency)
The key geometric insight is **orthogonal subspace separation** at a mid-backbone layer $h^{(L)} \in \mathbb{R}^{1024}$ (e.g., $L \in \{12, 16\}$) — **strictly training-only, deleted at inference (0 serving cost!)**:

1. **Option A — Linear Phonetic-Projection Consistency (Subspace Only, Never Full `h`):**
   Attach a low-rank training-only linear projector $P_{\text{phon}}: \mathbb{R}^{1024} \to \mathbb{R}^{d_p}$ ($d_p = 64$) and a frozen speaker-invariant multilingual phonetic SSL teacher $\phi_{\text{SSL}}(y)$ (e.g. XLS-R 300M layer 14, already locally validated on `cs ř` AUC `.999`, `yo` tone `.887`, `it` stress `.989` — NOT SPARC!). Train:
   $$\mathcal{L}_{\text{REPA-phon}} = 1 - \cos\!\big(P_{\text{phon}}(h^{(L)}_t),\; \text{stopgrad}(\tilde{\phi}_{\text{SSL}}(y)_t)\big)$$
   Because $P_{\text{phon}}$ has rank 64 inside a 1024-D hidden space, **960 orthogonal dimensions remain completely free to carry speaker timbre, F0, and voice cloning** while the 64-D phonetic subspace aligns across all speakers!
2. **Option B — Within-Speaker Counterfactual Difference Consistency (Zero External Teacher!):**
   Given minimal-pair utterances spoken by two different speakers $s_1, s_2$ (e.g. `perro` vs `pero` from speaker $s_1$ and from speaker $s_2$, or same-text synthesized with two different voice prompts in teacher-forcing):
   $$\Delta h^{(L)}(s) = h^{(L)}(\text{pos}, s) - h^{(L)}(\text{neg}, s)$$
   Because speaker timbre is **identical** in `pos` and `neg` for speaker $s$, **timbre cancels out in $\Delta h^{(L)}(s)$**! Minimizing:
   $$\mathcal{L}_{\text{diff-inv}} = 1 - \cos\!\big(\Delta h^{(L)}(s_1),\; \Delta h^{(L)}(s_2)\big)$$
   enforces that **the phonetic shift vector for a contrast is speaker-invariant**, while leaving absolute speaker embeddings $h^{(L)}(\cdot, s_1) \neq h^{(L)}(\cdot, s_2)$ 100% untouched!
- **Why Option B is scientifically remarkable:** Zero external SSL teacher, zero risk of destroying voice cloning (absolute speaker coordinates are unconstrained!), and directly tests DeepSeek's CFD hypothesis (whether phonetic contrasts form shared speaker-invariant directions across speakers and languages) as a differentiable training objective!
- **Controls & Falsification (~2–3 GPU-h):** Compare `LSD + L_REPA-phon` and `LSD + L_diff-inv` against `LSD + shuffled-target REPA` (same loss scale, mismatched SSL frame targets) and `LSD alone`. Measure BOTH **unseen-speaker phonetic contrast AUC** AND **speaker-cloning cosine similarity** (must stay `>= baseline - 0.01`).
===== FILE 3 Fable critique of H4: FNX lines 155-185 =====
  training data that covers many cross-products. Published work shows feature input lets a model approximate
  unseen phones; it does not show high-quality unseen sounds.
- **Independently trained modules composed afterwards** (two adapter packs trained apart, then both active).
  **[S]** There is no speech evidence for this and adapter composition is fragile in other domains. I would
  not build the roadmap on it. Neon's "bit-exact preservation when the gate is zero" also does not follow:
  a gate read from soft attention is not exactly zero without a hard threshold.
- **Genuinely new mechanisms** (the first click, the first ejective) need audio. No representation produces
  a sound the backbone has never generated. Agreement between the reviews.

### 3.5 Can a small universal representation be compiled into per-language tables over one backbone?

**Yes, by construction, and the stronger version removes language from the network altogether.**

- Any context-free embedding `e(phone, language)` is a table lookup. A contextual phone encoder cannot be
  tabulated but runs once per utterance in the prefix, so the decode loop is untouched either way.
  Compilation is not the constraint.
- **The design choice that matters is phonemic versus phonetic.** Both reviews added a language embedding.
  That makes the model *phonemic plus language*: every new language needs a trained embedding, so zero-shot
  onboarding is excluded in principle. **[S]** The alternative: the network sees only universal phones, and
  each language contributes a frontend table from its phonemes to phone bundles. The measured Spanish/Italian
  conflict is then a labelling fact, not a network deficiency: the Italian single /r/ and the Spanish trill
  were written with the same symbol although they are different sounds. Writing them differently costs no
  parameters. The published precedent is in recognition, where a universal phone layer is mapped to each
  language's phonemes through an allophone table.
- Gradient differences that symbols cannot express (exact vowel targets, voice onset timing) can be a
  low-rank per-language offset on the phone embedding, trained with dropout so the model also works without
  it. A language with no offset still speaks, with a neutral accent.
- **Unsolved by either review.** In the training data each speaker speaks one language, so the voice prompt
  predicts the language. A phonetic model must take timbre from the prompt and sounds from the symbols.
  Neon's proposal (no same-clip prompts, cross-lingual prompt pairing) is the right direction; it needs
  cross-lingual prompts that the corpora do not contain.
===== FILE 4 ARCH catalogue index: reviews/20261217_arch_recovery/PROPOSALS_INDEX.md =====
# UPB architectural separation proposals — index (recovered 2026-12-17)

One line per proposal. Full catalogue with verbatim quotes: `REPORT.md` in this folder.
Source shorthand: `NIMR` = `~/upb-independent-reviews/NEON_INDEPENDENT_ML_RESEARCH.md`;
`BP` = `~/upb-independent-reviews/neon-experiments/NEON_RESEARCH_BLUEPRINT.md`;
`NCX` = `~/upb-independent-reviews/NEON_CROSS_analysis_v2.md`;
`FSR` = `~/upb-independent-reviews/FABLE_SCIENTIFIC_REVIEW.md`;
`FNX` = `~/upb-independent-reviews/FABLE_NEON_CROSS_REVIEW.md`;
`DRD` = `~/upb-independent-reviews/DEEPSEEK_RESEARCH_DISCOVERY.md`;
`II` = `docs/IDEA_INVENTORY.md` in this repo. Paths outside this repo are the
originals on the development machine (see REPORT §1); the repo references them at
`docs/history/EXECUTION_RECOVERY_20261130.md:14`.

| id | proposer | date | source path:lines | status |
|---|---|---|---|---|
| ARCH-01 | Neon | 2026-11-30 | NIMR:223-231 (H4) | Shelved by Fable critique + Neon self-demotion; gated form never implemented/tested |
| ARCH-02 | Neon | 2026-11-30 | BP:158-176 (Dir. 6) | Smoke only (cosines ≤.03); PCGrad never implemented on GPU |
| ARCH-03 | Neon (2026-12-11 assessment) | 2026-12-11 | II:208-209 | Never tested; labelled SPECULATIVE |
| ARCH-04 | Fable | 2026-11-30 | FSR:188-193,267-275 (H1/E5) | Tested in encoder-only form; frozen-backbone claim weakened by Fable self-correction |
| ARCH-05 | Campaign C / owner (NEXT) | by 2026-12-04 | II:102,201,160 | Never run |
| ARCH-06 | Campaign (tested scopes) | Dec 2026 | II:160; FINDINGS.md:411 | Tested for q: worse than joint |
| ARCH-07 | Neon | 2026-11-30 | BP:28,109,112,233 (Pkg 1B) | Ungated LoRA tested (P4/R1); localised/z-anchored form partial, drifted |
| ARCH-08 | DeepSeek | 2026-11-30 | DRD:316,591-607 (E7) | Naive/layer merges tested REJECTED (config) / inconclusive; TIES graft form not run to decision |
| ARCH-09 | Campaign/Neon assessment lineage | by 2026-12-11, run 2026-12-16 | II:171; FINDINGS.md:402-406 | Tested (BB-INTERP): falsified, no Pareto knee |
| ARCH-10 | Neon (+R6 form) | 2026-11-30 / 2026-12-12 | BP:109,112; docs/OBJECTIVE_R6.md:38,85 | Function-space anchor INCONCLUSIVE (underpowered) |
| ARCH-11 | Neon | 2026-11-30 | BP:186-191 (Dir. 7-A) | XLS-R rank-64 form never implemented (Dec 6 audit); SPARC form contradicted |
| ARCH-12 | Neon | 2026-11-30 | BP:192-199 (Dir. 7-B) | Corrected form not implemented [NRA-07] |
| ARCH-13 | Neon | 2026-11-30 | NIMR:210-221 (H3) | SPARC teacher contradicted (Nyquist/coverage); shelved |
| ARCH-14 | DeepSeek | 2026-11-30 | DRD:314; deepseek-experiments/PROPOSALS.md:66-84 (E-SUB) | Diagnostic only; partial (feature directions) |
| ARCH-15 | Neon | 2026-11-30 | BP:118-129 (Dir. 4) | Code only, never run (E_lang) |
| ARCH-16 | Fable | 2026-11-30 | FNX:166-181,245-248 | Relabelling/table route tested in pieces; as a complete design, not run |
| ARCH-17 | DeepSeek | 2026-11-30 | DRD:331,744-758 (§7.4) | Never implemented/tested in this form |
| ARCH-18 | Neon | 2026-11-30 | BP:90-97 (Dir. 2, Fx 3B) | Perceiver resampler never implemented; diagnostic supported |
| ARCH-19 | Neon + Fable + DeepSeek | 2026-11-30 | NIMR:233-237 (H5); II:93 | VI-B/A31 tested configs FAIL; prompt-dropout arms inconclusive |
| ARCH-20 | Neon | 2026-11-30 | BP:294-297 (§6.3) | OPEN; never run |
| ARCH-21 | Neon | 2026-11-30 | BP:203-219 (Dir. 8) | Never implemented |
| ARCH-22 | DeepSeek | 2026-11-30 | DRD:339,522-557 (E5) | Never implemented/tested |
| ARCH-23 | Neon/DeepSeek/Campaign | 2026-11-30–12-04 | II:95,199-200 | Multi-donor (U7/A10) tested config rejected; clean form blocked on 2nd donor |
| ARCH-24 | Campaign (replay widens Fable/Neon) | Nov–Dec 2026 | II:47,107-110; DIRECTION:178-183 | Tested: replay-only itself harms; balanced replay insufficient at dose |
| ARCH-25 | Campaign | Dec 2026 | II:57; reviews/20261217_night2/RECEIPT.md:23-29 | SEQ DE→ES tested 2026-12-17: Δ+0.0372 interference |
| ARCH-26 | Neon (LATER, not Nov 30) | 2026-12-12 | reviews/20261212_nc1/review/NEON_DEEP_A.md:185-188,238 | O-LoRA literature import; never run (validates editing) |

===== FILE 5 night-2 receipt: reviews/20261217_night2/RECEIPT.md =====
# Night-2 receipt — 2026-12-16→17 (autonomous continuation)

Budget ≈142+ used / 380 (guard reads at queueing). Incident recovered:
dgx disk gate (373 GB free < 375 GB required) refused three trains;
25 GB of regenerable derived checkpoints (BBI α grid s11, gdose grafts)
moved dgx→dgx2 hash-verified to `exp/nc1/E1-DERIVED-moved-20261217/`
(receipts moved with them) — move-aside, no evidence deleted.

## Dose isolation (§33) — language-specific dose effect

| arm | donor | PV500 caps | target PER@500 |
|---|---|---|---|
| FR R3 (B3, night-1) | 722 rows/3 h | 10/13 | 0.105 |
| FR R1 (§33) | 238 rows/0.97 h | **4/3** | 0.132/0.140 |
| DE R1 (night-1) | 241 rows/1 h | 1/0 | 0.079/0.082 |
| DE R2 (§33) | 484 rows/2 h | **1/1** | 0.077/0.075 |

Same language FR: cutting unique donor hours 3→1 cuts caps 13→3-4.
Same language DE: doubling 1→2 h does not raise caps. Caps are not a
universal dose law — FR content/readers interact with dose. DE remains
the positive control (acquisition + retention at both doses).

## Sequential cumulative (§34 SEQ-DEES)

W2→DE@500→ES@500 (seed 11): ES PER 0.093 (direct-ES 0.087; vs ZS2
−0.043 CI<0) — second acquisition works. DE retention Δ **+0.0372**
CI [+0.027,+0.048] — past the §34 falsifier (+0.03): the second step
measurably erodes the first language (not erasure: 0.121 vs ZS 0.226).
PV macro +0.0169 caps 7. Cumulative building at this recipe interferes.

## Contrasts (CPU subagent, reviews/20261217_contrasts/)

- DE `ç|x`: Real→Real validated (AUC 0.956, recall 0.942, FA 0.038,
  CODEC tier not done). Applied: ç judged-positive **0.996/0.991 @500
  vs 0.314 zero-shot** — DE acquired the new segment.
- ES `ɾ|r` and lenition: INCONCLUSIVE on two instruments (missing:
  surface-realisation labels / continuancy probe). No ES phoneme claim.

## Tamil gate

Real floor PER **0.479 > 0.40 → INVALID_EVALUATOR** (coverage 1.000;
zero retroflex phones emitted). Tamil acquisition stays OFF until a
valid recogniser/instrument exists. (reviews/20261217_floor_late/)

## M1/M2 (boundary_gaps.py, Neon #4)

M2 shipped SHIP-WITH-FIXES → all blocking defects fixed + 9 regression
tests (fail on old revision), worker smokes re-run. Status Experimental;
generation-side gaps remain unquotable until human-fixture calibration
(CTC blank inflation vs data_N spillover — opposite signs, never pool).

## T3 fragment donor (§35)

Pre-check: B3@500 on FR-frag panel caps 8/98 (W2 1/98; full panel ~1/100).
T3 (frag donor, 704 rows sliced from R3 by data_N words[] + trough cuts,
receipted; two fail-closed recoveries: receipt fields, dev speaker
disjointness): **PV500 caps 3/2, FR-frag caps 0/98 both seeds** —
fragment donor training prevents caps. Costs: full-FR PER +0.040/+0.037
vs B3 (material → mechanism verdict INCONCLUSIVE per Neon guard), and a
donor-seconds confound (fragments expose ~1/3 seconds/step; FRA-R1 shows
dose alone also cuts caps). Late-stop falsifiers do not fire (FULL
trail>5s 1/100 vs B3 3/100; max-gap scale retained ≈1.0×).

## Not verified / next

- Codec tier for ç cell; ES contrast instruments; Tamil recogniser.
- T3 donor-seconds matched control (full-utterance donor at matched
  seconds/step) — the discriminating follow-up.
- DE promotion still blocked (s23 retention CI-upper +0.0236 > +0.015;
  codec tier pending) despite acquisition + ç measured.
- M1 human fixture (owner labelling) before any pause claim.

===== FILE 6 delta cosines (measured tonight): coordinator measurement 2026-12-17 =====
Weight-delta cosines (EMA checkpoints, vs W2/task vectors; bands by transformer layer groups):
DE_vs_ESstep: ALL cos +0.0555 proj +0.0525 |dDE|=4.978 |dESstep|=4.706; bb_L0-5 +0.052, bb_L6-11 +0.091, bb_L12-17 +0.093, bb_L18-23 +0.102, encoder_cpe +0.024, flow_net -0.019, eos_head +0.252 (tiny norms).
DE_vs_FR: ALL +0.1411 (bands +0.11..+0.19). ESstep_vs_FR: ALL +0.1055.
Interpretation offered (HYPOTHESIS): interference is shared-subspace magnitude drift, not directional opposition; PCGrad (fires only on negative cosine) would rarely trigger in weight space - gradient space unmeasured.

END OF INPUT
