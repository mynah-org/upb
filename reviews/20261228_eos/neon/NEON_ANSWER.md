END OF INPUT marker confirmed. File count: 5 inlined files (`reviews/20261227_night2/NIGHT2_RECEIPT.md`, `reviews/20261227_evening/EOS_DOMAINSHIFT_NOTES.md`, `reviews/20261223_mac_research/NEUTTS_AUDIT.md` [truncated mid-sentence at Q3], `reviews/20261223_mac_research/NEUTTS_DEEPENING.md` [truncated mid-sentence at §2.2], `reviews/20261228_temporal/SUPERVISION_AND_RHYTHM_AUDIT.md`).

---

## 1. Classification of Evidence: Measured Facts vs. Hypotheses vs. Unverified Gaps

### A. Measured Facts (from inlined receipts)
1. **Free-run linear readout vs. EOS logit (`NIGHT2_RECEIPT.md`, S74-05):** On `FREECAP27`, the best tested plan arm (`EOS-tap ridge`) achieved matched AUC **0.835** (lo95 **0.724** < 0.75; active **0.746** < 0.80), tying the raw EOS-logit baseline exactly (**margin = 0.0**). Preregistered G1 **FAIL**.
2. **Severe TF→free representation shift (`NIGHT2_RECEIPT.md`, S74-08):** The TF-trained EOS-ridge probe dropped to matched AUC **0.639** (lo95 **0.486**, crossing chance) on free-run states vs. **0.835** when trained on free-run states. G2b **FAIL**.
3. **Severe native `RT→GENflow` latent-geometry shift (`EOS_DOMAINSHIFT_NOTES.md`, `domshift_v1.json`, PT, speaker-disjoint, ±1-frame):** Broad-class probes trained on real Mimi latents (`RT→RT` = **0.868**) invert on native generated flow latents (`RT→GENflow` = **0.446**, CIs < 0.5), while `GENflow→GENflow` remains decodable (**0.828**). Diagonal renormalization does not recover transfer; `RT`-vs-`GENflow` domain classifier achieves **0.736** frame / **0.827** utterance.
4. **SSL-space REAL→GEN transfer holds (`EOS_DOMAINSHIFT_NOTES.md`):** On Tamil, external `wav2vec2-xlsr-53` h8 features (`ta_probe_extract.py`) verify generated phonetic identity at frozen REAL thresholds (stop recall **0.880@100 → 0.991@500** vs. FS0 0.35–0.37).
5. **Codec resolution & supervision inventory (`SUPERVISION_AND_RHYTHM_AUDIT.md`):** Frame rate is **12.5 fps (80 ms/frame)**; most phones are ≤ 1 frame. No phone-level timings exist locally; word-level timings (`words[]`) exist only on workers for anchor pools and have an unresolved **EN −2.67 s shift anomaly**. `STIT speech_bounds` is calibrated only for utterance bounds.
6. **Prompt path & descriptive duration/rhythm profile (`SUPERVISION_AND_RHYTHM_AUDIT.md`):** Prompt enters as ≤ 5.0 s Mimi latents (≈62 frames, head-truncated, no trim/norm), speaker-projected into causal prefix; training decorrelates prompt content from target by independent same-speaker assignment. On the 96-row pack, median gen/ref duration ratio is **0.91** overall (**0.70** AR, **1.21** SW, **1.17** YO); 24% of rows are < 0.8× ref duration. On `diag_internal` (**n=12, descriptive, 2 speakers dominated**): prompt→gen F0 median `r = 0.82`, pause total `r = 0.61` (ref→gen `0.70`), speaking rate `r = −0.19`, F0 range `r = −0.27`.
7. **NeuTTS Mini 1 code mechanics (`NEUTTS_AUDIT.md`, `NEUTTS_DEEPENING.md`, ideas-only):** ~37M causal transformer at 12.5 fps with **20 ms sub-frame grid** (`STEPS=4`), **3-branch CFG** (`c_`, `v_`, `t_`), orthographic word-group markers (`text_unit`, except ja/zh), **timed voice-reference transcript + event stream in prefill**, and discrete event tokens (`FRAME, EOS, START0..3, END0..3, DUR1..100`) governed by a hard FSM where `DUR` is committed *before* word frames and `END` is forced at the committed slot without revision.
8. **Operational / retention constraints (`NIGHT2_RECEIPT.md`):** **149.77 GPU-h** remaining (230.23 / 380 used). Track S retention gates are very tight (TAMIL1 R-AR failed its aggregate leg on **ΔPER = +0.0033**, median 0.0000).

### B. Measured Externally-to-Bundle or Conditional Facts
- **Causal EOS interventions (prompt summary; underlying §66–71b receipts not inlined):** `FREEZE50` shifts EOS by exactly 50 frames; `RATE_SLOW` fires at manipulated completion; `TRUNC_ONLY` suppresses firing despite silence. Treated as established behavioral constraints, though exact effect sizes/sample sizes/languages are not inlined here.
- **TF residual screen (`residual_pt_v1.json`, transcribed via `NIGHT_NOTES`):** `L20|ridge` = 1.000, `Z|ridge` = 0.928 (margin 0.072 < 0.15); `dur_prior` baseline absent. Raw JSON not verified on Mac.
- **GENmimi erasure (`GENmimi→GENmimi` = 0.527 < `GENmimi→GENflow` = 0.618):** **CONDITIONAL** on E2 Stage-0 frame-lag sweep (−5..+5). Crucial distinction: this paradox affects the *re-encoded waveform (`GENmimi`)* path, **not** the native `RT→GENflow` inversion (0.446) or S74-08 `TF→free` collapse (0.639).

### C. Hypotheses (NOT yet established)
1. **H_eos_exhausted:** That no internal representation in the backbone (e.g., IPA-prefix attention maps, mid-layer nonlinear features, failure-slice ensembles) carries completion/on-track information complementary to the raw scalar EOS logit.
2. **H_exposure_bias_primary:** That UPB's free-run EOS and temporal failures are driven primarily by the measured `RT→GENflow` covariate shift (exposure bias between TF training on real Mimi latents and free-run inference on flow latents) rather than lack of representational capacity to track linguistic progress.
3. **H_reorg:** That adding an auxiliary progress/boundary/event loss with gradients into the backbone reorganizes *free-running* temporal dynamics rather than sharpening TF-only shortcuts.
4. **H_tail_conflation:** That a substantial fraction of UPB's stopping errors stem from conflating linguistic completion (`t_speech_end`) with acoustic tail completion (`t_file_end`).
5. **H_no_rhythm_channel:** That the voice prefix carries zero usable rhythm signal (currently only descriptive `n=12`; awaits C-1 permutation battery).

### D. Unverified / Missing from Bundle
- `dur_prior` and `Z|ridge` baselines in `FREECAP27` (S74-05) are not reported in `NIGHT2_RECEIPT.md`; we cannot tell how much of the 0.835 AUC is simple duration/energy prior vs. true linguistic tracking.
- Effective held-out speaker/utterance count and Bayes ceiling of `EOSORACLE` labels in `FREECAP27` (note the wide CI: lo95 = 0.724 implies a half-width of ~0.111).
- Quantitative breakdown of UPB's actual free-run temporal failure modes (premature mid-utterance cut vs. final-phone clip vs. `hit_max` looping vs. intact-but-fast compression).
- Whether Pocket FlowLM taps transfer REAL→GEN (E2) and whether `NEUTTS_AUDIT`/`NEUTTS_DEEPENING` sections past the truncation points contain additional grammar/training caveats.

---

## 2. Two Core Critiques

### Critique A: Is the "EOS-tap-carries-completion" evidence strong enough to abandon readout approaches entirely?

**Verdict: NO.** S74-05 + S74-08 is decisive enough to **abandon naive linear-ridge probes on final-layer/EOS-tap hidden states and all TF-only-trained probes**. It is **not** strong enough to abandon readout approaches as a class, for five concrete reasons:

1. **The S74-08 vs. raw-EOS paradox actually reveals a probe-overfitting pathology, not absence of signal:** Notice that the *raw EOS logit* (itself trained only under TF!) retained **0.835** AUC on free-run states, whereas the *TF-trained EOS-tap ridge probe* collapsed to **0.639**. That means high-dimensional ridge regression on a small TF capture set latched onto high-SNR `RT`-specific directions that invert under `RT→GENflow` (0.446), failing to even preserve the already-present `w_eos` direction!
2. **Relational IPA-prefix attention features are invisible to a linear probe on `h_t`:** In a causal single-stream transformer with IPA prefix conditioning, the reading cursor ("which IPA token `i/L` is currently being articulated, and has attention reached token `L`?") lives in the **bilinear attention weights `Q_t K_prefix^T`**, not necessarily as a fixed linear projection of `h_t` across variable prefix lengths `L`. No attention-cursor readout has been tested.
3. **Unrealistic gate headroom & unmeasured Bayes ceiling:** Against a baseline of **0.835**, the preregistered `+0.15` margin gate required **AUC ≥ 0.985** on 80 ms quantized free-run speech with speaker-disjoint splits (and a CI half-width of ~0.11!). That gate was structurally unpassable even for a genuinely useful complementary signal; meanwhile, `dur_prior` and `Z` ceilings were unreported for S74-05.
4. **Global AUC hides failure-slice complementarity:** Two signals can both have global AUC ≈ 0.835 while failing on *different* utterances (e.g., raw EOS logit misfiring on internal pauses while an attention-cursor readout sees 40% of the IPA prefix untouched). Without testing **joint/conditional lift (`EOS_logit + readout`) specifically on premature-EOS and `hit_max` error episodes**, complementarity is untested.
5. **External SSL-space readouts remain explicitly open:** Tamil `wav2vec2-xlsr-53` h8 transfers REAL→GEN at frozen thresholds (0.991 recall), and E2 (FlowLM vs. SSL vs. Mimi after lag audit) has not yet been run.

**Actionable implication:** Spend ~0–0.2 GPU-h testing **IPA-prefix attention-cursor readouts + failure-slice complementarity** on existing free-run captures before declaring readouts dead.

---

### Critique B: What SINGLE experiment most distinguishes "backbone reorganises around induced progress loss" from "another probe that re-reads existing signal"?

**The Stop-Gradient Matched Twin with Head-Discarded Free-Run Evaluation + Orthogonal Steering (~2 GPU-h).**

Run **two strictly matched arms** from the exact same parent checkpoint, data order, seed, step count (e.g., 500 steps on one QA-clean anchor language with standard Track S replay), and optimizer schedule:
- **Arm A (Joint / Backbone-Adapted):** $\mathcal{L} = \mathcal{L}_{\text{flow}} + \mathcal{L}_{\text{eos}} + \lambda\,\mathcal{L}_{\text{aux}}(h)$ — gradients from $\mathcal{L}_{\text{aux}}$ flow into the backbone.
- **Arm B (Stop-Gradient Twin — decisive control):** $\mathcal{L} = \mathcal{L}_{\text{flow}} + \mathcal{L}_{\text{eos}} + \lambda\,\mathcal{L}_{\text{aux}}(\operatorname{sg}(h))$ — identical auxiliary head, target, loss, and $\mathcal{L}_{\text{flow}} + \mathcal{L}_{\text{eos}}$ updates, except $\mathcal{L}_{\text{aux}}$ cannot modify backbone weights.
*(Optional secondary check if Arm A wins: Arm C with time-shuffled/uninformative $\mathcal{L}_{\text{aux}}(h)$ to rule out generic gradient-noise regularization.)*

**Three head-independent discriminating readouts (all strictly on free-running generations, held-out speakers):**
1. **Primary behavioral test (discard $g_{\text{aux}}$ completely at inference):** Run ordinary native decoding (`flow + raw EOS`) on held-out speakers + stress tests (long utterances, internal pauses, repeated phrases, `FREEZE50`, `TRUNC_ONLY`).
   - Under *"re-reading existing signal"*: Arm A and Arm B must be statistically indistinguishable once $g_{\text{aux}}$ is removed.
   - Under *"backbone reorganization"*: Arm A improves over Arm B on native free-run premature-EOS / `hit_max` / skipped-word rate even with $g_{\text{aux}}$ deleted.
2. **Fresh cross-target free-run probe transfer:** Freeze both final backbones; train a brand-new linear probe on free-run states from A vs. B to predict an **untrained** temporal property (e.g., if $\mathcal{L}_{\text{aux}}$ supervised word boundaries, probe remaining-word fraction), and compare both (i) margin over raw EOS logit and (ii) the `TF→free` transfer gap. Reorganization should raise fresh-probe transfer and/or shrink the `TF→free` gap in A relative to B.
3. **Orthogonal causal steering (0.1 GPU-h confirmation):** Let $v_{\text{aux}}^{\perp} = v_{\text{aux}} - \operatorname{proj}_{w_{\text{eos}}}(v_{\text{aux}})$ be the auxiliary-head weight vector orthogonalized against the EOS logit vector. Inject $h_t \leftarrow h_t + \alpha v_{\text{aux}}^{\perp}$ during free-run decoding. Under reorganization, steering $v_{\text{aux}}^{\perp}$ causally shifts articulation progression / EOS latency in Arm A significantly more than in Arm B.

---

## 3. Candidate Families Ranked by Expected Information per GPU-Hour

| Rank | Candidate Family | Est. Screen Cost | Blocks Today? | Retention Risk | Primary Mechanistic Leverage |
|---:|---|---:|---|---|---|
| **1** | **#6 (Proposed): IPA-Prefix Attention-Cursor Diagnostics + Closed-Loop On-Manifold Exposure Training** | **0.1–0.2** (diag) + **~2** GPU-h | **None** | **Low** | Directly attacks measured `RT→GENflow` / `TF→free` shift; zero new inference modules; zero `words[]` dependency |
| **2** | **#5: Factorised Linguistic-Completion vs. Acoustic-Ending (`p_ling` / `p_tail` via `STIT speech_bounds`)** | **0** (taxonomy) + **~1.5** GPU-h | **None** (E2 for diag SSL) | **Low** (heads) / **High** (if external serving module) | Directly tests stopping-boundary conflation using calibrated `STIT speech_bounds` |
| **3** | **#1: Jointly Learned Progress + On-Track Aux Supervision w/ Backbone Adaptation** | **~2** GPU-h | **C-3 (`words[]` QA)** | **Moderate** | Cleanly falsifiable via Stop-Gradient Twin; zero inference cost if head discarded |
| **4** | **#4: Explicit Boundary/Event Prediction Coupled to Acoustic Generation** | **~2.5–3.5** GPU-h | **C-3 (`words[]` QA)** | **Moderate–High** | Strictly dominated by #1 until uncoupled free-run boundary prediction proves viable |
| **5** | **#3: Monotonic Soft-Alignment (3B) / NeuTTS-Style Interleaved `START-END-DUR` Events (3A)** | **~2** (3B) / **~6–15+** (3A) GPU-h | **C-3 + sub-frame align** | **Low–Mod (3B)** / **Very High (3A)** | 3A is high-surgery, lacks NeuTTS CFG & timed prompt, risks symbolic-vs-acoustic desync |
| **6** | **#2: Lightweight Recurrent Temporal State Integrated into Generation** | **~2.5–3** GPU-h | **None** | **Moderate–High** | Unmotivated by causal evidence; RNN state amplifies `RT→GENflow` drift rather than curing it |

---

### Rank 1 — Candidate 6 (Proposed): Native IPA-Prefix Attention-Cursor Diagnostics + Closed-Loop On-Manifold Exposure Training

- **Mechanism (materially distinct from #1–#5):** Targets the **only directly measured failure mechanism in the receipts** — training-inference covariate shift (`RT→GENflow` = 0.446, `TF→free` EOS-ridge = 0.639 vs. 0.835) — while exploiting the causal transformer's *existing* relational alignment over the IPA prefix, requiring **zero forced alignments** and **zero new inference modules**.
  - **Phase 0 (Attention-Cursor Diagnostic):** Extract per-layer/head causal attention weights $\alpha_t(1..L)$ over the IPA prefix during free-running generation; compute attention center-of-mass $\mu_t / L$, entropy, backward jumps, and final-token mass $\alpha_t(L)$.
  - **Phase 1 (On-Manifold Latent-Feedback Training):** During training, replace a scheduled fraction of context frames (e.g., 20–30% of frames or the utterance tail) with **single-step flow-generated latents** $\tilde{z}_t = \operatorname{sg}(\text{Flow}(h_{t-1}))$ (or matched-statistics noisy/self-rolled latents) while computing $\mathcal{L}_{\text{flow}}$ and $\mathcal{L}_{\text{eos}}$ downstream. Because single-step flow replacement stays temporally aligned to ground-truth frame $t$, it moves the transformer and EOS head onto the `GENflow` manifold **without temporal drift or alignment labels**. Optionally add a weak prefix-attention monotonicity/coverage regularizer *only* if Phase 0 shows attention tracks linguistic progress.
- **Cheap falsifier:**
  - Phase 0 falsified if IPA-prefix attention shows no monotonic tracking above `dur_prior` (and fails to shift under `FREEZE50`/`RATE_SLOW`) and adds zero error-slice lift on premature-EOS/`hit_max` cases.
  - Phase 1 falsified if on-manifold single-step flow-feedback training fails to narrow the `TF→free` gap (0.639 → ≥ 0.78) or fails to improve free-run premature-EOS / `hit_max` / duration-error rates vs. a matched TF continuation control.
- **Minimal LAN experiment:**
  - **6A (0.1–0.2 GPU-h):** Forward-pass attention capture on existing PT + AR free-run panels (including AR's 0.70× compression rows and `FREEZE50`/`TRUNC_ONLY` pairs). Compute attention-cursor AUC, `dur_prior` comparison, and complementarity with `eos_logit_raw`.
  - **6B (~2 GPU-h):** 2-arm matched 500-step continuation on PT+AR with Track S replay: Control = standard TF; Treatment = standard TF + 25% stop-grad flow-sampled context frames (plus EOS-tail weighting on flow-sampled contexts). Evaluate on held-out speakers (free-run EOS error rates, `TF→free` transfer, PER, and Track S retention).
- **Dominant confounders / identifiability:**
  - Phase 0: Attention-is-not-explanation (a head might track positional distance from BOS rather than IPA content; control using `RATE_SLOW`, `FREEZE50`, and `variant-a` wrong-plan runs).
  - Phase 1: If multi-step free rollouts are used prematurely, tempo drift misaligns ground-truth targets with rolled-out prefixes. **Mitigation:** Start strictly with *single-step* flow-predicted frame replacement (zero temporal drift), only escalating to short $k$-step tail rollouts if single-step fails to match the `GENflow` domain classifier distribution.
- **Retention risk for future acquisitions:** **LOW.** Preserves exact Pocket-TTS architecture, checkpoint format, and Track S replay recipe; no new modules, no word-alignment dependency for future languages.

---

### Rank 2 — Candidate 5: Factorised Linguistic-Completion vs. Acoustic-Ending Decisions (Internal Dual Heads; Serving FSM / SSL Verification Scoped Carefully)

- **Mechanism:** Decompose the single overloaded EOS head into two scalar heads: $p_{\text{ling}}(t)$ ("all IPA content linguistically realized") and $p_{\text{tail}}(t)$ ("acoustic decay/silence finished"), supervised by `STIT speech_bounds` (`t_speech_end` vs. `t_file_end`, already calibrated without needing `words[]`). At inference, gate hard termination on both conditions (e.g., enter tail state once $p_{\text{ling}}$ crosses threshold, then cut on $p_{\text{tail}}$ or bounded tail frames).
- **Critical architectural boundary:** Pairing a serving FSM with an **external `wav2vec2-xlsr-53` acoustic verifier violates UPB's binding objective** ("no additional inference-time modules"). Use SSL verification strictly as an **offline diagnostic oracle** (pending E2), never as a permanent serving crutch for a defective backbone.
- **Cheap falsifier:**
  - **Stage 0 (0 GPU-h, CPU):** Audit existing free-run failures across the 96-row pack + AR + `FREECAP`. Categorize every premature/late failure into (a) mid-utterance premature cut, (b) clipped final phone, (c) post-completion babble/`hit_max`, (d) intact-but-fast rate compression. Falsified cheaply if (b)+(c) boundary-tail conflations are a minor fraction (< 20–25%) of total temporal errors.
  - **Stage 1 (~1.5 GPU-h):** Falsified if $p_{\text{ling}}$ is collinear with $p_{\text{tail}}$ (fires on internal pauses or fails `TRUNC_ONLY`) or suffers the same `TF→free` collapse without improving free-run cut/clip rates over a single-EOS matched control.
- **Minimal LAN experiment:** Stage 0 CPU forensics first (0 GPU-h). If justified, matched 500-step continuation (~1.5 GPU-h) adding $p_{\text{ling}}$ (`t_speech_end`) + $p_{\text{tail}}$ (`t_file_end`) with standardized `STIT speech_bounds` across training languages (testing whether corpus trailing-silence heterogeneity drives AR 0.70× vs. SW 1.21×!).
- **Dominant confounders / identifiability:**
  - **VAD/energy shortcut:** Because `STIT speech_bounds` is energy-based, $p_{\text{ling}}$ can trivially learn "acoustic silence" rather than "linguistic completion" (directly falsifiable via `TRUNC_ONLY` and mid-utterance pauses!).
  - **TF exposure bias:** Without Candidate 6's on-manifold inputs, $p_{\text{ling}}$ remains exposed to `RT→GENflow` shift.
- **Retention risk for future acquisitions:** **LOW** for internal dual scalar heads (tiny parameter footprint, language-agnostic `STIT speech_bounds` extraction). **HIGH strategic risk** if an external serving verifier replaces backbone fixes.

---

### Rank 3 — Candidate 1: Jointly Learned Progress + On-Track Auxiliary Supervision WITH Backbone Adaptation

- **Mechanism:** Attach auxiliary training head(s) predicting normalized linguistic progress (remaining words/syllables) and/or on-track status, backpropagating gradients into the backbone during training, and discarding the head at inference.
- **Key identifiability flaws to fix before running:**
  1. **"On-track" is unidentifiable under pure teacher forcing:** In TF, every prefix frame is ground truth, so the model is 100% on-track — a classifier has zero negative examples unless you synthesize off-track rollouts/corruptions (wrong IPA prefix, dropped/looped frames, or self-rollouts).
  2. **`dur_prior` / `Z` shortcut:** In TF, `Z|ridge` already hits **0.928**. Naively regressing progress $t/T$ risks teaching the backbone a sharper elapsed-frame/acoustic-envelope clock rather than linguistic alignment.
- **Cheap falsifier:** The **Stop-Gradient Twin** experiment (Critique B, ~2 GPU-h): if Arm A (joint) fails to beat Arm B (`stop_gradient(h)`) when the aux head is discarded at inference — and fails to shrink the `TF→free` gap — backbone reorganization is falsified.
- **Minimal LAN experiment:** After closing C-3 on at least one anchor language (e.g., PT if its `words[]` passes QA independently of the EN −2.67 s bug), run the 2-arm Stop-Gradient Twin (500 steps, 1 seed, with Track S replay), predicting remaining-word fraction (conditioned/residualized against elapsed-frame prior, or word-boundary events per C-2) evaluated purely in free-run.
- **Dominant confounders:** `dur_prior` leakage (must pass `FREEZE50`/`RATE_SLOW` without degradation), TF-only reorganization that fails on `GENflow`, and C-3 `words[]` alignment noise.
- **Retention risk for future acquisitions:** **MODERATE.** Shared-backbone auxiliary gradients can nudge phonetic precision enough to trip tight Track S retention gates (cf. TAMIL1 +0.0033 ΔPER failure). Worse, future unaligned Track S languages trained without $\mathcal{L}_{\text{aux}}$ may overwrite the auxiliary-induced temporal subspace.

---

### Rank 4 — Candidate 4: Explicit Boundary/Event Prediction Coupled to Acoustic Generation

- **Mechanism:** Predict frame-synchronous linguistic boundary/event tokens (e.g., word/syllable `START`/`END`/`ADVANCE`) and feed predicted event embeddings back into the acoustic flow head and/or next transformer step.
- **Why ranked below #1:** Strictly adds risk without first proving the prerequisite! If an *uncoupled* boundary head (#1) cannot survive `RT→GENflow` shift in free-run, *coupling* its noisy discrete predictions $\hat{e}_t$ back into the flow head and autoregressive context introduces a **second exposure-bias loop** that can corrupt acoustics. Moreover, at **12.5 fps (80 ms/frame)**, short words/clitics collapse to ≤ 1 frame (`START` and `END` collide on the same frame), creating high label noise.
- **Cheap falsifier:**
  1. Gate on Candidate 1 / C-2 first: if uncoupled free-run boundary AUC fails to beat `Z + dur_prior`, do not couple.
  2. If uncoupled passes, run a ~2.5–3 GPU-h 3-arm test (baseline vs. uncoupled #1 vs. coupled #4 with zero-init residual injection), plus a teacher-fed $e_t$ vs. self-fed $\hat{e}_t$ diagnostic: falsified if self-fed $\hat{e}_t$ degrades PER or fails to outperform uncoupled #1.
- **Minimal LAN experiment:** One QA-clean anchor language, 500–1000 steps, binary/4-class frame-synchronous boundary head coupled via zero-initialized residual projection into flow conditioning + next step, matched directly against uncoupled #1.
- **Dominant confounders:** Energy-pause aliasing (boundaries learned as acoustic dips rather than lexical transitions), 80 ms frame quantization collisions, and cascading autoregressive errors from mispredicted $\hat{e}_t$.
- **Retention risk for future acquisitions:** **MODERATE–HIGH.** Once the flow head relies on boundary embeddings, cross-lingual morphological inconsistency (word granularity in agglutinative Tamil/Georgian/Swahili/Xhosa vs. Arabic clitics vs. English) and unaligned future Track S pools create a direct conditioning mismatch during continual acquisition.

---

### Rank 5 — Candidate 3: Monotonic Soft-Alignment / Segment-Event Supervision (NeuTTS-Inspired Ideas-Only)

**Critical split:** This family conflates two very different designs that have sharply different ROI:
- **3A — NeuTTS-style interleaved discrete event stream (`START(o) → DUR(d) → FRAME*k → END(o) → GAP/DUR`) + hard FSM:**
  - **Why poor info/GPU-h right now:** `NEUTTS_AUDIT.md` and `NEUTTS_DEEPENING.md` reveal that NeuTTS Mini 1 is not merely "a backbone with event tokens": it is trained from scratch with **20 ms sub-frame offsets**, **3-branch CFG**, explicit **`text_unit` orthographic word markers**, and a **timed reference-transcript + event stream in prefill** (which calibrates speaker speaking rate — something UPB's transcript-free voice prompt lacks!). Retrofitting interleaved non-frame event tokens into a pretrained Pocket-TTS causal transformer alters RoPE step semantics, requires reliable sub-frame cross-lingual alignments, demands large GPU-h to stabilize, and exposes UPB to **symbolic-completion failure** (because `DUR` is committed before word frames and `END` is grammar-forced, the FSM can report 100% completion while acoustics are truncated or slurred!).
- **3B — Lightweight Monotonic Soft-Alignment (no token interleaving, no pre-committed DUR FSM):**
  - E.g., monotonic cross-frame alignment / CTC-or-MAS-like alignment loss over IPA prefix tokens/syllables. Avoids RoPE/stream surgery and hard-FSM desync; shares much of Candidate 6's low-invasion profile (would rank ~#3 if decoupled from 3A).
- **Cheap falsifier (for 3A):**
  - **CPU/audit pre-check (0 GPU-h):** Measure word/syllable duration histograms across UPB's 12 languages on the 20 ms / 80 ms grid (agglutinative word overflow, sub-80 ms collisions).
  - **Minimal pilot (~5–8 GPU-h, only if #6 and #1 fail):** Single QA-clean anchor language with *reactive* `START`/`END` (no pre-committed `DUR` first!), gated strictly on **acoustic phonetic completeness (ASR/SSL PER)** — NOT FSM termination rate — plus Track S retention PER. Falsified if acoustic PER degrades, symbolic completion diverges from acoustic realization, or replay retention drops > +0.01 PER.
- **Dominant confounders:**
  1. **Symbolic-completion illusion:** A hard FSM drives premature-EOS and `hit_max` to 0% by construction even when words are skipped or truncated; any evaluation without acoustic-content verification is invalid.
  2. **CFG & timed-prompt confounding:** Attributing NeuTTS stability to its event grammar ignores its 3-branch CFG (`text`/`voice` guidance) and timed reference-transcript prefill.
- **Retention risk for future acquisitions:** **VERY HIGH (for 3A)** — breaks pretrained Pocket-TTS sequence geometry, compromises checkpoint lineage, and locks every future Track S language into sub-frame alignment preprocessing. **LOW–MODERATE (for 3B).**

---

### Rank 6 — Candidate 2: Lightweight Recurrent Temporal State Integrated into Generation

- **Mechanism:** Integrate a recurrent state module (GRU / gated linear recurrence / SSM cursor) across generation frames inside the causal backbone.
- **Why ranked LAST:**
  1. **Unmotivated by the measured evidence:** A causal transformer already attends directly to the entire IPA prefix and frame history; TF progress is already decodable at AUC **1.000**; and `FREEZE50` / `RATE_SLOW` / `TRUNC_ONLY` show the existing backbone already tracks completion causally. The measured bottleneck is `RT→GENflow` covariate shift (0.446; `TF→free` = 0.639), not lack of recurrent memory.
  2. **Exacerbates exposure bias:** Recurrent hidden states accumulate input distribution errors over time; feeding `GENflow` latents into a TF-trained RNN state typically *worsens* long-horizon drift relative to attention.
  3. **Architectural & continual-learning friction:** Introduces a second state cache alongside KV-cache, adds initialization/grafting fragility on pretrained Pocket-TTS weights, and degrades weight-space linearity (relevant to EMA/interpolation schemes tested in Track S).
- **Cheap falsifier:** Parameter-matched control (~2.5–3 GPU-h): graft a zero-initialized lightweight GRU state vs. a **parameter-matched stateless MLP adapter** under identical data/loss/steps. Falsified immediately if the stateless control matches the RNN (proving extra capacity, not recurrence, caused any gain) or if RNN drift worsens long-utterance (`>15 s`) stability.
- **Minimal LAN experiment:** Defer unless #6, #5, and #1 all fail specifically on **very long / repetitive utterances** (the sole regime where finite-depth self-attention could lose track of count/position). Then run the parameter-matched stateless-vs-recurrent test on long/repetitive stress prompts.
- **Dominant confounders:** Trainable-capacity confounding (must control with parameter-matched stateless block) and TF→free recurrent error accumulation.
- **Retention risk for future acquisitions:** **MODERATE–HIGH.** Recurrent transition weights easily overfit to the tempo/length distribution of the most recently acquired language, inducing cross-lingual duration/EOS drift and hurting replay retention.

---

## 4. Final Verdicts per Candidate

| Candidate | Verdict | Rationale & Precondition |
|---|---|---|
| **#6 (Proposed): IPA-Prefix Attention-Cursor Diag + On-Manifold Flow-Feedback Training** | **PURSUE FIRST** | Highest info/GPU-h; unblocked today (0 `words[]` dependency); directly tests both the unprobed attention-cursor readout (0.1–0.2 GPU-h) and the #1 measured pathology (`RT→GENflow` / `TF→free` shift, ~2 GPU-h); zero inference-time modules. |
| **#5: Factorised Linguistic-Completion vs. Acoustic-Ending** | **PURSUE SECOND (Stage-0 CPU First; Internal Heads Only)** | Run 0 GPU-h failure taxonomy immediately to quantify boundary/tail vs. mid-utterance errors. If boundary/tail errors are substantial, test dual scalar heads via `STIT speech_bounds` (~1.5 GPU-h, ideally combined with #6's on-manifold feedback). **REJECT** external SSL verifier as a *serving* module (keep diagnostic-only). |
| **#1: Joint Progress + On-Track Aux Supervision (Backbone-Adapted)** | **CONDITIONAL (After C-3 `words[]` QA)** | Run strictly as the **Stop-Gradient Twin** (~2 GPU-h) on one QA-clean anchor language with `dur_prior` controls and synthetic/rollout off-track negatives (since pure TF has no off-track class). Promote only if head-discarded free-run generation beats the stop-gradient twin without tripping Track S retention. |
| **#4: Explicit Boundary/Event Prediction Coupled to Acoustics** | **DEFER (Gated on #1)** | Do not couple boundary predictions into acoustics until uncoupled free-run boundary prediction (#1/C-2) beats `Z + dur_prior` and survives `RT→GENflow` shift; high quantization and cross-lingual segmentation risk at 12.5 fps. |
| **#3: Monotonic Soft-Alignment (3B) / NeuTTS-Style Interleaved Events (3A)** | **SPLIT: DEFER 3B; REJECT-FOR-NOW 3A** | **3A** (interleaved `START-END-DUR` + hard FSM) is high-cost, high-forgetting, missing NeuTTS's CFG/timed-prompt scaffolding, and vulnerable to symbolic-vs-acoustic desync — reject unless #6, #5, and #1 all fail. **3B** (lightweight monotonic soft-alignment without token interleaving) is a reasonable fallback if #6 Phase 0 shows weak/non-monotonic IPA-prefix attention. |
| **#2: Lightweight Recurrent Temporal State** | **REJECT-AS-SPECIFIED** | Unmotivated by causal evidence (`FREEZE50`/`RATE_SLOW`/`TRUNC_ONLY`), does not address `RT→GENflow` shift (likely amplifies it), and adds state/retention complexity. Revisit only if long/repetitive-utterance failures persist after exposure-bias mitigation, and only against a parameter-matched stateless control. |
