# Recovered architectural separation proposals (late Nov – early Dec 2026)

Recovery date: 2026-12-17. Scope: original proposals by Neon, Fable, DeepSeek and
the campaign aimed at separating / isolating / preserving phonetic
capabilities so that learning a new language or capability does not destroy
previous ones. This is a catalogue, not a recommendation. Every mechanism below
is quoted or cited by `file:line`; nothing is summarised from memory.

## 1. Method and where the originals actually are

Searched: this repo (`reviews/*202611*`, `*neon*`, `*fable*`, `docs/`,
`docs/history/`), `git log --since=2026-11-25 --until=2026-12-10` (subjects and
bodies grepped for adapter/subspace/orthogonal/freeze/LoRA/modul*/rout*/
EWC/Fisher/isolat*/preserv*/interfer*/catastrophic/separate/partition/mask/
sparse/gating/expert/residual/anchor — only generic hits, e.g. commit
`1cb20247` on the hybrid interaction residual), and the reviewers' original
tree on the development machine.

**Key provenance finding.** The originals are *not* in this git repo. They live
at `~/upb-independent-reviews/` on the Mac and are referenced from the repo as
external paths, e.g.:

> "Long-term references preserved in full, including appendices:
> `~/upb-independent-reviews/neon-experiments/NEON_RESEARCH_BLUEPRINT.md`
> (including §§2.8, 6.2–6.4) and
> `~/upb-independent-reviews/deepseek-experiments/PROPOSALS.md`."
> — `docs/history/EXECUTION_RECOVERY_20261130.md:14`

> "Neon: `~/upb-independent-reviews/NEON_*`, `neon-experiments/`"
> — `docs/IDEA_INVENTORY.md:11`

Worker check (read-only ssh `ls`/`grep`, 2026-12-17): **neither worker has
`~/upb-independent-reviews/`**; the blueprint exists only on the Mac. So the
git history and the workers contain only summaries of these proposals
(`docs/IDEA_INVENTORY.md`, `reviews/20261205_overnight/PROPOSALS_RECOVERY.md`,
`reviews/20261206_neon_antigravity/NEON_INDEPENDENT_RESEARCH_REVIEW.md`).
All `~/upb-independent-reviews/...` citations below are those Mac originals
(dated 2026-11-30 by filename metadata and by the blueprint's own header,
`BP:4` "Date: 2026-11-30").

**Headline answer to the owner's memory:** the remembered Neon architectural
separation ideas *were* written down, verbatim, on 2026-11-30 — chiefly
Hypothesis H4 (alignment-gated LoRA capability packs claiming bit-exact
preservation), Blueprint Directions 4, 6, 7 and 8, and §6.3 multi-teacher
consolidation. They were then shelved, mostly in Fable's cross-review the same
day and in Neon's own cross-analysis and 2026-12-06 self-audit. None of the
hard-isolation forms was ever run. Details per proposal below.

## 2. Current-evidence reference points (for compatibility notes)

Cited here once; per-proposal notes refer back to these.

- **Locus L0–L17.** "Layer-subset grafts I2 (W2 L0–17 vs L18–23 into B3@500):
  early-band graft rescues caps (2/4) at FR +0.20; late-band neither (caps
  10/15, seam +0.0229). Drift and acquisition co-located in early/mid
  backbone." — `FINDINGS.md:407-409`
- **BB-INTERP collinearity.** "Backbone-only parent↔child interpolation
  (BB-INTERP α∈{0.25,0.5,0.75,1}, both seeds, §32): no Pareto knee — FR Δ
  +0.053…+0.230 at every α with caps failing at α=0.25 s23; FR acquisition is
  backbone-resident (α=1 FR ≈ zero-shot) and collinear with PV drift.
  Isotropic shrinkage refuted as rescue" — `FINDINGS.md:402-406`; receipt
  `reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md:449-455`.
- **SEQ interference.** "Sequential acquisition DE→ES (§34): second step
  degrades first-language retention Δ+0.037 CI>0 (PER 0.079→0.121) while
  acquiring ES normally — cumulative interference at this recipe, not
  erasure." — `FINDINGS.md:390-392`; receipt
  `reviews/20261217_night2/RECEIPT.md:25-29` ("DE retention Δ **+0.0372**
  CI [+0.027,+0.048] — past the §34 falsifier (+0.03)").
- **Dose cross (language-specific).** "Donor dose is language-specific for
  caps (§33): FR donor R1 (1 h) caps 4/3 vs R3 (3 h) 10/13 at 500 steps; DE
  donor R2 (2 h) caps 1/1 unchanged from R1 1/0. Dose reduction is not a
  universal cap law." — `FINDINGS.md:387-389`; receipt
  `reviews/20261217_night2/RECEIPT.md:18-21`.
- **T3 caps prevention.** "Fragment/self-split FR donor (T3, §35): PV500 caps
  3/2 and frag-panel caps 0/98 both seeds (B3: 10/13, 8/98) at full-FR PER
  cost +0.040 — caps prevented, tradeoff real; donor-seconds confound
  unresolved (mechanism INCONCLUSIVE per preregistered guard)."
  — `FINDINGS.md:393-396`; receipt `reviews/20261217_night2/RECEIPT.md:52-62`.

## 3. Catalogue (sorted by mechanism family)

### Family A — Inference-time gated packs (hard isolation by activation gating)

#### ARCH-01 — Neon H4: "Mid-Layer Alignment-Gated Capability Packs"
- **Proposer / date / source:** Neon, 2026-11-30,
  `~/upb-independent-reviews/NEON_INDEPENDENT_ML_RESEARCH.md:223-231`.
- **Verbatim mechanism:** "**Right place:** **Mid-to-upper backbone layers
  (Layers 12–20)** via rank-4/8 LoRA or FiLM adapters, **soft-gated by the
  AEAM alignment readout**
  $g_c(t) = \sum_{j \in \text{text}} \bar{\alpha}_t(j) \cdot
  \mathbb{I}[\text{token } j \text{ has capability } c]$!" (NIMR:227)
- **Component:** backbone subset L12–20 (`linear1`/`linear2` or
  `in_proj`/`out_proj`), *before* `out_norm`, `out_eos`, `flow_net`
  (NIMR:229: "both the acoustic plan `z_t` and the EOS head remain internally
  consistent").
- **Verifiable prediction (verbatim):** "When $g_c(t) = 0$ (all tokens without
  capability $c$, or all other languages when language-gated), the adapter
  output is **strictly zero** → **bit-exact preservation of all existing
  languages and neighboring phones**!" (NIMR:228). Storage claim:
  "8 layers × rank-4 LoRA … ≈ **65K–130K params = 130–260 KB in FP16**"
  (NIMR:230).
- **Experiments already run:** none in gated form. The ungated ancestor
  (LoRA+table acquisition) was run extensively — see ARCH-07. Fable's
  cross-review records the design flaw: "Neon's 'bit-exact preservation when
  the gate is zero' also does not follow: a gate read from soft attention is
  not exactly zero without a hard threshold."
  (`~/upb-independent-reviews/FABLE_NEON_CROSS_REVIEW.md:159-160`)
- **Why shelved (verbatim):** Fable: "I would not build the roadmap on it"
  (FNX:158-159); "What this deliberately omits: … per-capability adapter
  packs" (FNX:254-255). Neon conceded: "Demote both [AEAM dwell steering and
  soft-gated packs] from the primary architecture to contingency/diagnostic
  tools." (`~/upb-independent-reviews/NEON_CROSS_analysis_v2.md:44`;
  table: "KEEP AS CONTINGENCY", NCX:32). Dec 6 self-audit: "Premature
  advocacy of SPARC (`H3`), AEAM dwell steering (`H1`), and soft-gated LoRA
  packs (`H4`): Rightly dismantled by Fable's cross-review … and still
  unnecessary in the primary UPB-native path."
  (`reviews/20261206_neon_antigravity/NEON_INDEPENDENT_RESEARCH_REVIEW.md:149`)
- **Compatibility:** SEQ (§2) proves interference is real in the joint recipe,
  so the problem ARCH-01 targeted exists; but BB-INTERP collinearity (§2) is
  about ungated weight deltas — a correctly *hard*-gated pack is a different
  object (activation-space, not weight-space, isolation) and was never
  measured either way. Note the L12–20 site overlaps the measured L0–17
  drift locus (§2), so a pack there is not obviously outside the interference
  zone; and the gate depends on AEAM heads whose existence was later only
  partially supported (Dec 6 audit row 14, `…NEON_INDEPENDENT_RESEARCH_REVIEW.md:132`).

### Family B — Gradient surgery / conflict projection (training-time isolation, merged weights)

#### ARCH-02 — Neon Direction 6: gradient-conflict audit + PCGrad/CAGrad
- **Proposer / date / source:** Neon, 2026-11-30, Blueprint:158-176.
- **Verbatim mechanism:** "Phase B — Feature-Specific Gradient Surgery
  (PCGrad / CAGrad on Phonetic Feature Groups): … Whenever
  $\langle g_{\text{rare}}^{(l)}, g_{\text{replay}}^{(l)} \rangle < 0$ at
  layer $l$, project out the conflicting component **asymmetrically**"
  (BP:171-174, formula at BP:174). Phase A is a zero-update cosine audit
  $C^{(l)}_{ab}$ over all blocks plus `conditioner`, `flow_net`, `out_eos`
  (BP:167-170).
- **Component:** whichever transformer blocks show conflict (hypothesis:
  "lower layers (0–7) and upper-mid acoustic layers (12–19)", BP:162);
  alternative in the same text: "layer-selective thawing informed by
  $C^{(l)}$" (BP:175).
- **Assumptions (verbatim):** conflicts are structured, not noise: "Harmful
  conflict (spurious interference): Majority-language common segments …
  produce huge gradients that overwrite rare phonetic capabilities" vs
  "Healthy alignment … should exhibit *positive* gradient cosine …
  once the input is factorized (Package 2)!" (BP:163-164).
- **Prediction / falsifier:** "Falsified if
  $\cos(g_{\text{rare}}, g_{\text{replay}}) \ge 0$ everywhere (no conflict
  exists) or if PCGrad fails to improve the Pareto frontier of `(target gain
  vs retention loss)`." (BP:176)
- **Experiments already run:** smoke only. "Gradient conflict / PCGrad,
  selective scope | smoke only (cosines <= .03, previous backbone) |
  per-layer anatomy with noise reference queued (GC); data-scope arm A6
  conditional" (`docs/IDEA_INVENTORY.md:138`). Dec 6 audit: "`PCGrad`
  **Never implemented on GPU** | … `BC5` smoke `|cos| ≤ .03`"
  (`reviews/20261206_neon_antigravity/NEON_INDEPENDENT_RESEARCH_REVIEW.md:137`).
  Neon revived it on 2026-12-06 as "Asymmetric Conflict Projection"
  (same file:428,503) — still as a design, not a run.
- **Why shelved:** scope — the joint UPB-native track made sequential
  conflict moot: "Largely mooted by joint UPB-native training; keep
  asymmetric PCGrad only if sequential donor replay conflicts" (Dec 6
  audit:137). SEQ (§2) now supplies exactly that condition, in a new recipe.
- **Compatibility:** the smoke result (cosines ≈0, previous backbone) neither
  confirms BP:162-164 structure nor refutes it on the current backbone;
  BB-INTERP collinearity (§2) is a weight-space statement, not a gradient
  statement. The Phase A audit (~0.3 GPU-h, BP:167) remains the cheapest
  untested discriminator in this family.

#### ARCH-03 — Null-space projection of donor gradients (later descendant)
- **Proposer / date / source:** Neon research assessment, 2026-12-11,
  `docs/IDEA_INVENTORY.md:208-209`: "7. **Null-space projection of donor
  gradients** against a cached covariance of replay activations (retention
  under the joint scope). SPECULATIVE; after the anchor question is powered."
- **Status:** never tested. This is the covariance form of ARCH-02 (project
  donor gradients orthogonal to replay activation span rather than pairwise
  PCGrad). Compatibility: untested under BB-INTERP collinearity — if replay
  and donor directions are collinear in activation space too, the null space
  may be empty; that is measurable before any training.

### Family C — Selective freezing / thawing scopes

#### ARCH-04 — Fable H1/E5: freeze backbone, train only the new encoder (interface distillation)
- **Proposer / date / source:** Fable, 2026-11-30, FSR:188-193,267-275.
- **Verbatim mechanism:** "Mixed23's knowledge is kept by *interface
  distillation*: freeze the backbone and heads and train only the new encoder
  so that the teacher-forced `z` matches the teacher's" (FSR:192-193).
  Hypothesis restated at FSR:268-269.
- **Component:** encoder/interface only; backbone + `flow_net` + `out_eos`
  frozen.
- **Experiments already run:** in encoder-only form, yes — "Contextual
  factorised phonetic encoder on a frozen backbone, with shuffled / atomic
  controls | Neon H2, Fable E5" validated (`docs/IDEA_INVENTORY.md:29`), and
  access-first on an absent phone failed as designed: "Access-first
  realignment on unmodified Mixed23 for an absent phone (B7). A phone the
  backbone lacks cannot be reached by the interface." (II:84-85).
  But as an *acquisition-isolation* recipe for a genuinely new capability it
  cannot work by construction (the capability is exactly what is absent).
- **Why weakened (verbatim, Fable self-correction):** "I described it with a
  frozen backbone; given item 4 that is optimistic, since the frozen lower
  layers hold the old dictionary. Thawing the first few layers is the
  realistic version." (FNX:88-89); "H1 reset the text table and assumed a
  frozen backbone could read a new encoder; item 4 makes that doubtful."
  (FNX:225).
- **Compatibility:** consistent with §2: drift/acquisition co-located in
  L0–17 means freezing the backbone protects retention trivially but also
  blocks acquisition of missing capabilities; the I2 graft result is the
  post-hoc version of the same trade (caps rescued at FR +0.20).

#### ARCH-05 — Freeze speaker projection / early voice-sensitive layers during acquisition
- **Proposer / date / source:** Campaign C (NEXT), by 2026-12-04;
  `docs/IDEA_INVENTORY.md:102`: "Keep the speaker projection / early
  voice-sensitive layers frozen during acquisition | C (NEXT) | cheap variant
  of rank 1". Repeated 2026-12-11: "3. **Speaker projection frozen** during
  acquisition (an existing trainer option, never used)." (II:201) and
  "encoder + flow head + upper layers with the speaker projection frozen:
  never run [NRA-03]" (II:160).
- **Component:** `speaker_proj` (+ early voice-sensitive layers) frozen;
  rest trainable.
- **Status:** never run (II:160,201). No experiment, no receipt.
- **Compatibility:** VI-A localised the voice gate at layers 6–11
  (`reviews/20261205_overnight/PROPOSALS_RECOVERY.md:15`); freezing the
  projection does not freeze those layers' K/V use of the prefix, so the
  proposal as scoped may miss the measured locus. Untested either way.

#### ARCH-06 — Head-only / body-only training scopes (tested form)
- **Source / status:** `docs/IDEA_INVENTORY.md:160`: "Head-only / body-only
  scopes | worse than joint **for q**"; `FINDINGS.md:411`: "Head-only and
  body-only scopes: worse than joint FOR q; not measured for the emphatics
  on the corrected trainer."
- **Catalogue note:** this is the scope-family member that *was* tested; its
  negative is narrow (one contrast, q). It does not test ARCH-05's
  speaker-projection scope, which is a different subset.

### Family D — Mergeable low-rank deltas, weight merging, anchoring

#### ARCH-07 — Neon Package 1B: mergeable LoRA (L12–19) + localised z-anchor
- **Proposer / date / source:** Neon, 2026-11-30, BP:109,112,233; package
  summary BP:28 ("Mergeable LoRA On-Policy SFT / Continuous Flow-DPO").
- **Verbatim mechanism:** "Train the standard single-branch model (via
  mergeable LoRA on layers 12..19, or Package 2's `CPE + LanguageFiLM(es)`)
  on the grafted latents paired with the **canonical IPA** …, localized by
  `z_diff_norm` with non-target `z`-anchor and 50% multilingual replay!"
  (BP:109). Mode B: "minimize localized
  `||z_student(canonical, lang=es) - z_teacher(donor)||^2` strictly on target
  frames while anchoring non-target frames to `z_teacher(canonical)`!"
  (BP:112).
- **Experiments already run:** the ungated LoRA+table acquisition core was
  tested and is the historical acquisition recipe: "Acquisition needs
  backbone capacity: LoRA + table vs table-only vs replay-only | Fable P4 /
  R1" (II:30). The *localised* on-policy form drifted: "Selected-rollout
  distillation (G2) | no ɲ gain, losses on seen phones | No. Recipe drift
  (replay-only arm worst); the idea was not tested cleanly. Superseded by
  guidance distillation." (`docs/history/DIRECTION_20261203.md:67`; also
  DIRECTION:97). Dec 6 audit row 19 groups mergeable-LoRA with PCGrad
  (see ARCH-02/08).
- **Compatibility:** ungated LoRA deltas are exactly the objects BB-INTERP
  showed to be collinear with drift (§2) — but ARCH-07's localisation +
  non-target anchor is the part never cleanly run; BB-INTERP neither
  confirms nor refutes it.

#### ARCH-08 — DeepSeek E7: task-vector anatomy, top-k graft, TIES/DARE merge
- **Proposer / date / source:** DeepSeek, 2026-11-30, DRD:316,591-607.
- **Verbatim mechanism:** "Graft: copy the top-k coordinates (by |τ|) from a
  language-specific model into Mixed23; or add a scaled task vector; or
  TIES/DARE-merge; or interpolate." (DRD:600). Hypothesis H10 (DRD:595):
  "the lineage checkpoints contain identifiable task vectors for
  languages/contrasts; a small graft or TIES/DARE merge can transfer a
  target capability without retraining."
- **Falsifier (verbatim):** "If no graft/merge improves the target without
  retention loss, the capability is distributed and weight arithmetic is not
  the lever." (DRD:607)
- **Experiments already run:** naive/layer-selective forms were run and
  rejected for those configs: Dec 6 audit: "`C-MERGE/B25/B30*` **Rejected
  (specific config)**; `B-LAYER R2` **Tested inconclusive**" with "dev PER
  worse than base (`base .2468` vs. `LS .2882/NMS .2863/Sparse .3113`)"
  (`reviews/20261206_neon_antigravity/NEON_INDEPENDENT_RESEARCH_REVIEW.md:137`).
  Inventory note: "Task-vector merge / cumulative acquisition | blocked by
  production gates, **not refuted**" (II:126). B-LAYER *is* a selective-merge
  test; the top-k-coordinate TIES/DARE graft as designed at DRD:600 was not
  run to a decision.
- **Compatibility:** BB-INTERP (§2) is the single-coefficient version and
  falsified isotropic shrinkage; coordinate-selective (trimmed) merging is
  precisely the non-isotropic form BB-INTERP does not test. SEQ Δ+0.037
  (§2) shows sequential *training* interferes; it says nothing about
  post-hoc grafting.

#### ARCH-09 — Parent↔child weight interpolation (later tested descendant)
- **Lineage:** present by 2026-12-11 as an untested variant: "Weight
  interpolation parent → acquired | one path, one seed, ONE coefficient for
  encoder and backbone together" — corrected form "acquired encoder kept,
  backbone only interpolated: never run" (`docs/IDEA_INVENTORY.md:171`).
- **Run:** backbone-only BB-INTERP α∈{0.25,0.5,0.75,1}, both seeds — falsified:
  "No α passes caps≤4 + FR≤+0.01 jointly on both seeds … roughly collinear
  with PV drift in weight space. §32 falsifier fires: isotropic
  shrinkage/L2-SP closed as rescue."
  (`reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md:449-453`)
- **Catalogue note:** included because it is the tested descendant of the
  merge family; its negative scopes to isotropic, single-coefficient,
  post-hoc shrinkage (receipt:453-455: "dynamics ≠ shrinkage").

#### ARCH-10 — Function-space anchoring to a frozen parent (LwF-style z-anchor)
- **Proposer / date / source:** Neon BP:109,112 (above); formalised in the
  R6 objective: "the teacher is the existing frozen copy of the stage parent"
  (`docs/OBJECTIVE_R6.md:85`), θ₀ "the frozen model the stage starts from"
  (OBJECTIVE_R6:38).
- **Experiments already run:** "Function-space anchor on replay (it anchors
  the backbone state and the EOS logit, not the flow head's velocities),
  history noise, consistency term, donor and symmetric voice dropouts, 2,000
  steps. One-stage preservation deltas (−0.02 … +0.03) are the size of the
  raw / EMA measurement difference: these arms cannot be decided on one
  stage and one seed. Not funded now." (II:176-179); `FINDINGS.md:417-418`
  lists it INCONCLUSIVE (underpowered).
- **Compatibility:** underpowered ≠ negative; but the anchor as implemented
  does not anchor `flow_net` velocities (II:176), i.e. half the pathway by
  which drift becomes caps (§2 locus includes the flow path). T3 (§2) shows
  a *data-side* restriction can prevent caps at FR cost — an anchor is the
  loss-side analogue and remains undecided.

### Family E — Orthogonal subspace separation in representation space

#### ARCH-11 — Neon Direction 7-A: rank-64 phonetic projector (REPA-phon)
- **Proposer / date / source:** Neon, 2026-11-30, BP:186-191.
- **Verbatim mechanism:** "The key geometric insight is **orthogonal subspace
  separation** at a mid-backbone layer $h^{(L)} \in \mathbb{R}^{1024}$ (e.g.,
  $L \in \{12, 16\}$) — **strictly training-only, deleted at inference**"
  (BP:186); "Because $P_{\text{phon}}$ has rank 64 inside a 1024-D hidden
  space, **960 orthogonal dimensions remain completely free to carry speaker
  timbre, F0, and voice cloning** while the 64-D phonetic subspace aligns
  across all speakers!" (BP:191).
- **Experiments already run:** the SPARC-teacher ancestor was contradicted
  (ARCH-13); the XLS-R form: Dec 6 audit row 15 — "`XLS-R REPA` **Never
  implemented**" (`…NEON_INDEPENDENT_RESEARCH_REVIEW.md:133`). A later
  UPB-native REPA variant exists but with a defective baseline: "zero-weight
  baseline not bit-identical; read on seen-language error, where every
  encoder ties" (II:170) — i.e. INCONCLUSIVE for one implementation.
- **Compatibility:** no current evidence bears on a 64-D training-only
  projector; the L0–L17 locus (§2) is compatible with an L12/16 site.

#### ARCH-12 — Neon Direction 7-B: within-speaker Δh difference consistency
- **Proposer / date / source:** Neon, 2026-11-30, BP:192-199.
- **Verbatim mechanism:** "Because speaker timbre is **identical** in `pos`
  and `neg` for speaker $s$, **timbre cancels out in
  $\Delta h^{(L)}(s)$**! Minimizing
  $\mathcal{L}_{\text{diff-inv}} = 1 - \cos(\Delta h^{(L)}(s_1),
  \Delta h^{(L)}(s_2))$ enforces that **the phonetic shift vector for a
  contrast is speaker-invariant**, while leaving absolute speaker embeddings
  … 100% untouched!" (BP:195-197).
- **Experiments already run:** the A3/A4 cross-voice implementation was
  defective ("gradient into the encoder; donor audio teacher-forced after a
  host prompt; absolute states matched across speakers", II:168); the
  corrected form — "same-speaker counterfactual shift: z(host voice, marked
  text) − detached z(host voice, plain text) matched to the detached donor
  shift … **not implemented (new trainer revision)** [NRA-07]" (II:168).
  Neon re-proposed it 2026-12-06 as Δh-INV (Dec 6 audit:376-378,318) —
  still a proposal.
- **Compatibility:** targets voice-gating (VI-A L6–11), a measured locus
  distinct from the L0–17 drift locus (§2); the two interference phenomena
  (voice-gated acquisition, sequential drift) should not be conflated.

#### ARCH-13 — Neon H3: SPARC training-only articulatory head (deleted at inference)
- **Proposer / date / source:** Neon, 2026-11-30, NIMR:210-221.
- **Verbatim mechanism:** "Attach a **single linear auxiliary head**
  $W_{\text{art}} : \mathbb{R}^{1024} \to \mathbb{R}^{4 \times 14}$ to an
  intermediate backbone layer (e.g., Layer 16)" (NIMR:215); "At inference,
  $W_{\text{art}}$ is **deleted completely**" (NIMR:220).
- **Why shelved (verbatim):** Fable: "a trill at 25–30 Hz sits at the Nyquist
  limit of a 50 Hz track. Those are the contrasts UPB cares about."
  (FNX:132-134). Neon conceded: "Replace SPARC with multilingual SSL
  (XLS-R / MMS)" (NCX:28). Dec 6 audit row 15: "`SPARC` **Genuinely
  contradicted** (25 Hz Nyquist/coverage)" (Dec 6 audit:133).
- **Status:** never run in SPARC form; superseded by ARCH-11's XLS-R form.

#### ARCH-14 — DeepSeek representation factorization + E-SUB phone-identity subspace
- **Proposer / date / source:** DeepSeek, 2026-11-30, DRD:314:
  "Representation factorization. Learn a factorized latent: phone/content vs
  speaker/prosody vs language realization. Reuse the content subspace across
  languages; learn only a small language-realization map." Companion
  diagnostic E-SUB (`~/upb-independent-reviews/deepseek-experiments/PROPOSALS.md:66-84`):
  a "*linear* subspace that can be removed without destroying the neighbour
  frames" (PROPOSALS.md:69), tested by causal deletion vs random-subspace
  deletion (PROPOSALS.md:84).
- **Status:** diagnostic only; DIRECTION records "DeepSeek E-SUB |
  phone-identity subspace, causal deletion | PARTIAL (feature directions
  P5c / P5C3)" (`docs/history/DIRECTION_20261203.md:109`). As a *training*
  preservation mechanism it was never implemented.

### Family F — Language-realisation channel separation

#### ARCH-15 — Neon Direction 4: low-rank typological E_lang (R=16), frozen onboarding
- **Proposer / date / source:** Neon, 2026-11-30, BP:118-129.
- **Verbatim mechanism:** "Factorize `LanguageFiLM` through a **shared
  universal typological realization basis** of rank $R \in \{12, 16\}$"
  (BP:123); "onboarding a new language #24 optimizes **only $R = 16$ scalar
  coordinates** $w(\ell_{\text{new}}) \in \mathbb{R}^{16}$ (32 bytes in
  FP16!) with the entire 316M backbone AND CPE frozen!" (BP:126).
- **Prediction / falsifier:** BP:128-129 (hold out 2 languages; 16-D beats
  null and unconstrained 512-D on unseen speakers).
- **Status:** "Explicit language-realisation embedding with dropout | Neon
  E_lang (code only)" (II:61); Dec 6 audit row 20: "**Never implemented**"
  (Dec 6 audit:138); `reviews/20261205_overnight/PROPOSALS_RECOVERY.md:15`:
  "Neon **E_lang** (explicit language-realisation embedding with dropout;
  code exists, never run)".
- **Compatibility:** this is language-channel isolation, not capability
  isolation: it freezes the backbone by design, so it cannot acquire a
  missing capability (cf. ARCH-04). Current constraint in force:
  "One consolidated backbone: no per-language models, no mandatory inference
  adapters." (`docs/SUPERVISED_TRACK.md:15`) — ARCH-15 is prefix-only
  (0 FLOPs/frame, BP:231), so it does not violate that rule as written, but
  it also does not address SEQ interference (§2), which occurs inside the
  joint backbone update.

#### ARCH-16 — Fable counter-design: no language in the network; per-language frontend tables
- **Proposer / date / source:** Fable, 2026-11-30, FNX:166-181,245-248.
- **Verbatim mechanism:** "**The design choice that matters is phonemic
  versus phonetic.** … **[S]** The alternative: the network sees only
  universal phones, and each language contributes a frontend table from its
  phonemes to phone bundles." (FNX:171-175). Optional residue: "Gradient
  differences that symbols cannot express … can be a low-rank per-language
  offset on the phone embedding, trained with dropout so the model also
  works without it." (FNX:179-181).
- **Experiments already run:** the relabelling core was tested in pieces
  (e.g. Spanish trill via Italian geminate spelling is the FNX:194-196
  control; K2-family readouts in DIRECTION §1.3). As a complete design
  (frontend tables + no language input + optional offset) it was not run.
- **Compatibility:** separation here is at the *label* layer: it removes
  symbol-collision interference (a DIRECTION §1.4 cause) but, like ARCH-15,
  says nothing about backbone drift when a genuinely missing capability must
  be acquired (§2 SEQ/BB-INTERP phenomena are in the backbone, not labels).

#### ARCH-17 — DeepSeek §7.4 / §C6: shared backbone + 8–32-d language realization code
- **Proposer / date / source:** DeepSeek, 2026-11-30, DRD:744-758,331.
- **Verbatim mechanism:** "language id ──> realization code (8–32 d) ──>
  bilinear interaction" (DRD:749); "Factorize the phone embedding into
  language-agnostic features + a language-specific realization vector, with
  a bilinear interaction." (DRD:331). Own stated failure mode: "language
  code may leak speaker; shared symbols may still entangle" (DRD:758).
- **Status:** never implemented/tested in this form. ARCH-15 is the same
  idea with R=16 and a different parameterisation (FiLM basis vs bilinear);
  both are absent from the run history.

### Family G — Voice/speaker pathway separation

#### ARCH-18 — Neon Direction 2 / Package 3B: SpeakerPrefixResampler, 100% frozen backbone
- **Proposer / date / source:** Neon, 2026-11-30, BP:90-97.
- **Verbatim mechanism:** "Replaces variable-length `speaker_proj(voice_latents)`
  (`[B, Tv, 1024]`, `Tv ≈ 62–128`) with $K \in \{8, 16, 32\}$ learned query
  vectors … (with **NO positional embeddings** on the voice keys/values →
  **exact permutation invariance by construction!**)" (BP:91); "Training
  (**100% frozen backbone!**): Distill `z_student(K_tokens)` to
  `z_teacher(full_voice_prefix)`" (BP:93).
- **Experiments already run:** Phase-1 diagnostic supported voice-gating
  locality (VI-A L6–11; Dec 6 audit row 10, `…NEON_INDEPENDENT_RESEARCH_REVIEW.md:128`:
  "`Perceiver` `K=8–32` **Never implemented**"). DIRECTION:99: "resampler
  OPEN".
- **Compatibility:** addresses *voice-conditioned* interference (ARCH-12's
  phenomenon), not sequential backbone drift (§2). A resampler trained on a
  frozen backbone inherits ARCH-04's limitation for new capabilities.

#### ARCH-19 — Neon H5 / Fable E6-B / DeepSeek 7.4: disentangle speaker from language in acquisition
- **Proposer / date / source:** Neon NIMR:233-237; Fable/DeepSeek via
  `docs/IDEA_INVENTORY.md:93`: "Speaker vs language disentanglement in
  acquisition: X2 prompt decomposition, then cross-speaker margin / prompt
  dropout | Neon H5 / D4, Fable E6-B, DeepSeek 7.4".
- **Verbatim (Neon H5):** "**Cross-lingual voice-prompt pairing** … explicitly
  teaching the backbone: *take speaker timbre from the voice KV prefix, take
  phonetic realization from `(IPA + E_lang)`!*" (NIMR:237).
- **Experiments already run:** "VI-A localised voice prefix layers 6–11.
  VI-B, A31F and A31 FAIL for the tested configs." (`reviews/20261205_overnight/PROPOSALS_RECOVERY.md:15`);
  symmetric voice dropout's corrected form was superseded, and A5's dropout
  never reached the contrast pass (II:169). "Prompt dropout as
  voice-independence mechanism (VI-B VD) | inconclusive under contaminated
  prompts | queued as arm A5" (II:137).
- **Compatibility:** this family targets hour-0 voice binding of a *new*
  capability; SEQ (§2) is about erosion of a *previous* capability under a
  second acquisition. Different observables; neither result substitutes for
  the other.

### Family H — Consolidation without sequential training

#### ARCH-20 — Neon §6.3: multi-teacher consolidation into one student
- **Proposer / date / source:** Neon, 2026-11-30, BP:294-297.
- **Verbatim mechanism:** "route each training batch row of language $\ell$
  to its **strongest specialist teacher** $T_\ell$ …, distilling all
  specialists simultaneously into **one single 316M (or 6L/12L) student with
  shared `CPE + Low-Rank LanguageFiLM`**. Eliminates sequential catastrophic
  forgetting by construction." (BP:296)
- **Status:** "Neon 6.3 | multi-teacher consolidation into one encoder |
  OPEN → becomes relevant when a second backbone exists"
  (`docs/history/DIRECTION_20261203.md:105`); deferred again at
  DIRECTION:136-137. Never run — no second specialist backbone was ever
  staged for this purpose.
- **Compatibility:** by construction it avoids the SEQ setting (§2) rather
  than solving it; its untested premise is that specialists retain contrasts
  the merged model lost (BP:295). BB-INTERP (§2) is irrelevant to it.

#### ARCH-21 — Neon Direction 8: episodic compositional meta-training (frozen inner heads)
- **Proposer / date / source:** Neon, 2026-11-30, BP:203-219.
- **Isolation element (verbatim):** "apply episodic updates **strictly to CPE
  + lower layers `0..3`**, keeping `out_eos` and `flow_net` frozen during
  inner steps and updated/anchored on outer replay!" (BP:219).
- **Status:** "Episodic compositional meta-training | never implemented |
  conditional on the held-out-phone readouts" (II:144); Dec 6 audit row 20
  groups it as never implemented (Dec 6 audit:138). Its primary target is
  compositional generalisation (memorised conjunctions), with capability
  preservation as a side constraint — catalogued here for the frozen-head
  isolation element only.

### Family I — Post-hoc output isolation (frozen backbone, edit generated latents)

#### ARCH-22 — DeepSeek E5: on-policy latent editor / masked infilling
- **Proposer / date / source:** DeepSeek, 2026-11-30, DRD:522-557,339.
- **Verbatim mechanism:** "Keep Mixed23 frozen; edit generated latents with a
  small model trained on real prototypes or masked infilling.
  EOS/timing-invariant; cheap" (DRD:339); "It cannot change EOS or duration
  by construction, which removes the confound that defeated the
  timeline/residual family." (DRD:557). Hypothesis H8 (DRD:526).
- **Experiments already run:** none. Dec 6 audit row 18: "Oracle Latent
  Splice / Codec Ceiling & Output-Space Latent Editor … **Never
  implemented** (only `C15` 1-frame duplication ran)" (Dec 6 audit:136).
  The oracle-splice ceiling test that would gate it (DRD:79) also never ran.
- **Compatibility:** post-hoc isolation is orthogonal to all §2 phenomena
  (it never touches training); its untested premise is that the contrast is
  representable in the frozen model's latent trajectory — the exact ceiling
  BB-INTERP's α=1 reading ("FR acquisition is backbone-resident", §2)
  complicates but does not settle, since BB-INTERP probes weight space, not
  latent editability.

### Family J — Data-side separation (adjacent, not architectural)

Catalogued briefly because the Nov 30 reviewers proposed them *instead of*
architecture, and they are the forms most heavily tested since.

#### ARCH-23 — Multi-donor redundancy (≥2 donors per feature)
- **Sources:** II:95 (rank 3, Neon D3/DeepSeek E-XFER); II:199-200:
  "**Multi-donor acquisition** of one feature (Kabyle + Arabic q, ħ,
  emphatics). Blocked on an admitted second donor manifest".
- **Run:** U7/A10 tested config rejected: "U7G, A10: no host transfer for the
  tested mixtures" (`reviews/20261205_overnight/PROPOSALS_RECOVERY.md:17`);
  Dec 6 audit row 13 (Dec 6 audit:131).
- **Compatibility:** rejection scopes to the tested LoRA mixtures;
  II:142 notes the clean form is "blocked on a two-donor trainer and an
  admitted Arabic manifest". Dose-cross (§2) further shows donor *amount*
  effects are language-specific, confounding donor-*count* designs.

#### ARCH-24 — Balanced replay as preservation
- **Sources:** DIRECTION:178-183 (replay set design); II:47: "Prompt =
  target replay rows as the cause of preservation damage | C | **one cause
  only**: replay-only still fails completeness / content".
- **Run:** replay composition falsified at dose — "Replay composition was
  already falsified the same way (B1 D1)" (`FINDINGS.md:383-384` context);
  BAL vs CTRL both FAIL at 4k (II Dec-15 receipts via FINDINGS §B2B).
- **Compatibility:** T3 (§2) is the modern counterpoint: restricting the
  donor *form* (fragments) prevented caps where replay composition did not —
  but at FR cost, mechanism INCONCLUSIVE.

#### ARCH-25 — Cumulative sequential acquisition (seqR/seqN vs joint)
- **Sources:** II:57 ("Cumulative acquisition (CUM3 seqR / joint / seqN) |
  queued on worker B, conditional on PX").
- **Run:** SEQ DE→ES (§2): second acquisition succeeds, first erodes
  Δ+0.0372 — "cumulative interference at this recipe, not erasure"
  (FINDINGS:390-392; RECEIPT:27-29).
- **Catalogue note:** this is the direct measurement of the phenomenon the
  whole catalogue addresses. It is recipe-scoped (one seed, one order,
  joint-scope fine-tune); it does not test any isolation mechanism above.

### Later import (not a Nov 30 original)

#### ARCH-26 — O-LoRA orthogonal continual subspaces (2026-12-12)
- **Source:** `reviews/20261212_nc1/review/NEON_DEEP_A.md:185-188`:
  "constrains each sequential task's LoRA subspace $A_t$ to be orthogonal to
  prior tasks' subspaces ($A_i^\top A_t = 0$), reducing forgetting without
  replay; merged post-hoc into $W_0 + \sum_i B_i A_i$" and the hypothesis at
  :188 that it "satisfies UPB's zero-inference-module constraint strictly";
  fallback stated at :238 ("commit either to a permanent small phonetic
  replay buffer … or to reparameterised orthogonal low-rank backbone
  updates (O-LoRA folded into base weights at inference)").
- **Status:** literature import on 2026-12-12, *not* present in any Nov 30
  original (grep evidence §4). Never run. Catalogued because the owner's
  memory of "Neon orthogonal subspace" ideas may attach to this text — but
  its direct Nov 30 ancestor is ARCH-11 (representation subspace), not a
  weight-subspace LoRA scheme.

## 4. NOT FOUND (with search evidence)

Searched verbatim (`grep -ri`) across NIMR, BP, NCX, FSR, FNX, DRD and
`docs/IDEA_INVENTORY.md` for: `EWC`, `Fisher`, `mixture-of-experts`/`MoE`,
`expert rout*`, `hard mask`, `binary mask`. **Zero hits.**

- **EWC / Fisher-information penalties:** no proposer, no date, no text.
  The closest mechanisms are ARCH-02 (gradients), ARCH-03 (activations
  covariance, Dec 11) and ARCH-10 (function-space). Any memory of an
  EWC proposal is not in these sources.
- **Mixture-of-experts / learned routing:** not proposed by any reviewer in
  the searched window. Sparse *merging* exists (DARE, ARCH-08; B-LAYER
  "Sparse" variant, Dec 6 audit:137) — that is coordinate trimming of a
  delta, not expert routing at inference.
- **Hard binary parameter masks per capability** (packing-style): not found.
  ARCH-01 is the nearest (activation gate, soft as written; Fable FNX:160
  notes a hard threshold would be needed for exactness — i.e. the hard form
  was identified as missing, never specified or run).
- **"Separate backbone per language / per capability at inference":**
  explicitly excluded by the standing objective — "One consolidated
  backbone: no per-language models, no mandatory inference adapters."
  (`docs/SUPERVISED_TRACK.md:15`); DIRECTION:207: "no separate full backbone
  per language" (owner-restated objective, DIRECTION:199-208). No reviewer
  proposal in the window advocates it as the shipped form; ARCH-01's packs
  are the closest, and they were shelved (ARCH-01).

## 5. Never implemented / never tested (end-state list)

Forms with **no run in any form** as of 2026-12-17 (receipts above):
ARCH-01 (gated packs as designed), ARCH-03 (null-space projection),
ARCH-05 (speaker-projection freeze), ARCH-11 (XLS-R rank-64 projector as
written), ARCH-12 (corrected Δh form), ARCH-15 (low-rank E_lang onboarding),
ARCH-17 (DeepSeek realization code), ARCH-18 (Perceiver resampler),
ARCH-20 (multi-teacher consolidation), ARCH-21 (episodic meta-training),
ARCH-22 (latent editor / oracle splice), ARCH-26 (O-LoRA).

Forms tested only in a weakened/ungated ancestor, corrected form never run:
ARCH-02 (PCGrad — smoke cosines only), ARCH-07 (localised z-anchored LoRA),
ARCH-08 (top-k TIES/DARE graft), ARCH-10 (function-space anchor —
underpowered, flow velocities unanchored), ARCH-19 (cross-lingual prompt
pairing with E_lang).

Forms tested and rejected *for the tested configuration only*:
ARCH-06 (head/body scopes, q), ARCH-09 (isotropic interpolation),
ARCH-13 (SPARC teacher), ARCH-23 tested mixture (U7/A10), ARCH-24 (replay
composition at dose), ARCH-25 as a positive claim (SEQ interferes).

Not verified by this recovery: behaviour of any mechanism above on the
current UPB-native backbone; the GC per-layer anatomy queued at II:138 has
no receipt in this repo as of 2026-12-17 (grep found no GC receipt).
