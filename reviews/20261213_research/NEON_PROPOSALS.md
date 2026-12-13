### 1. Diagnosis: Three Deep Structural Reasons This System Will Not Learn Compositional, Controllable Phonetic Representations

Even with trimmed targets, cosine LR decay, fixed-window EMA, clean transcripts, and larger panels, three structural mechanisms in the current architecture, objective, and data geometry prevent systematic composition and causal control.

1. **Hyperspherical Destruction of Linear Superposition + Backbone Voronoi Memorization (Objective–Representation Identifiability Gap)**
   Look at `upbn/encoder.py`: even though `hybrid_v3` has no per-symbol lookup table, its output passes through `front_norm` (`LayerNorm`), `lang_film`, two local convolutions (`ctx_blocks` of widths 3 and 5), `out_norm` (`LayerNorm`), `out_proj`, and finally **L2-projection onto a fixed-radius hypersphere**: `out / out.norm(...) * self.out_gain`. This has two fatal consequences:
   - *Linear superposition is destroyed before the vector enters the backbone.* When `mod_scale` ($\alpha$) is increased in `h = core + α * (gate @ modifier)`, `front_norm` and spherical projection force `h / ||h|| -> modifier / ||modifier||` as $\alpha$ grows—literally shrinking the base consonant's representation toward zero. That explains directly why `mod_scale > 1` destroys the base consonant across every seed.
   - *ERM over ~80–120 discrete feature vectors has no incentive to decode factorially.* Across seven languages, only ~100 unique phone vectors ever occur. Initialised from an English foundation whose text-prefix attention already treats input vectors as opaque discrete token IDs (graphemes/BPE), the transformer backbone (plus `ctx_blocks`, which hashes 3- and 5-phone n-grams before attention) can shatter ~100 points on a hypersphere into isolated Voronoi prototypes. Flow-matching velocity loss $\mathbb{E}[\|v_\theta(z_t,t\mid \mathbf{E},\mathbf{P})-(z_1-z_0)\|^2]$ is completely blind to whether the backbone computes a compositional function of `(place, manner, voicing)` or hashes the combined vector into a memorized template. Pharyngealisation (`zˤ`) survived this only because it is a *slow, multi-frame F1↑/F2↓ shift across adjacent vowels* that is approximately additive in 12.5 Hz codec space; core obstruent features (place × manner × voicing) are strongly nonlinear in waveform/codec space and fail under single-vector hashing.

2. **Prefix-Attention Alignment Entanglement Combined with the 12.5 Hz (80 ms) Latent Bottleneck**
   - *No local causal binding between segment features and audio frames.* Because phones are fed as an unaligned prefix to a single autoregressive transformer, the same attention layers must jointly infer monotonic alignment, speaking rate, coarticulation, and phonetic realization. On unseen phonotactic contexts or unseen feature bundles, attention blurs over adjacent prefix vectors or snaps to the closest English/training trajectory rather than binding frame $t$ causally to segment $i$'s feature vector.
   - *80 ms frames collapse orthogonal articulatory gestures into entangled latent tokens.* At 12.5 Hz, a stop closure (40–70 ms), burst (10–25 ms), VOT (15–45 ms), and CV formant transition are compressed into 1–2 continuous codec vectors optimized for English reconstruction. In that latent space, stop place, voicing, and manner are **not** orthogonal directions—whereas slow prosodic/spreading features (pharyngealisation, nasalization, vowel height) span 2–5 frames and remain linearly accessible. Thus the target representation itself privileges spreading modifiers over sub-segmental core contrasts (`q`'s 13% probe / 56% recogniser loss on real-speech codec round-trip is a symptom of this temporal mismatch).

3. **Prompt-Pathway Language/Channel Leakage Breaks `lang_dropout` and Creates Corpus Sub-Manifolds**
   Because training pairs an utterance with an audio prompt from the *same speaker, language, and corpus*, the prompt prefix $\mathbf{P}$ predicts language ID and recording channel with near-100% accuracy from the first few frames. Dropping `lang_film` 40% of the time does nothing: the backbone reads language/channel straight out of $\mathbf{P}$ and partitions its internal capacity into 7 prompt-indexed acoustic sub-manifolds (anchored by the English foundation prior). This causes two failure modes simultaneously: (a) on an unseen language with another speaker's prompt, the prompt locks the backbone into one of the 7 training acoustic regimes, overriding the phonetic features; (b) when two languages share a corpus/channel distribution (Kabyle and Swahili are both Common Voice), gradient updates for the new language overwrite the shared channel sub-manifold rather than updating shared phonetic axes—explaining why Swahili degrades despite having the largest replay share.

---

### 2. Seven Original, Concretely Implementable Ideas

*(Compute basis: 100 training steps/min on 1 GPU $\implies$ 8,000-step anchor $\approx 1.5\text{ h}$. All training comparisons assume a clean baseline with decaying LR and safe trims.)*

#### Idea 1: Factored Multi-Token Articulatory Streams + Geometry-Preserving Projections
- **Mechanism**: Delete `ctx_blocks`, `front_norm`, `out_norm`, and the final L2-normalization (`out / out.norm() * out_gain`) from the phone encoder. Replace the single vector per segment with a fixed tuple of $K=4$ **factor tokens** per segment in the text prefix—`[MANNER, PLACE, LARYNGEAL/PHONATION, SECONDARY/PROSODY]` (with vowels mapped onto `[HEIGHT, BACKNESS, ROUNDING, TONE/LENGTH]`). Each factor token is computed by a small linear projection of *only* its own feature subset plus a learned factor-type embedding, with zero cross-factor mixing before the backbone; all $K$ factor tokens of segment $i$ share the **same segment positional ID** (so RoPE/positional alignment treats them as one segment at position $i$), and inactive modifiers emit a zero vector (masked out of attention).
- **Why it produces composition / control / transfer**: An unseen interior phone `(Place_A, Manner_B, Voicing_C)` is represented as 4 tokens *every single one of which* was seen identically during training. Attention heads can specialize by factor type (e.g., voicing heads reading only `LARYNGEAL` tokens, formant heads reading `PLACE`/`SECONDARY`), and scaling or editing one factor token never shrinks the norm of the others.
- **Shortcut removed**: Eliminates hyperspherical norm competition, `ctx_blocks` n-gram hashing, and single-vector Voronoi lookup in the backbone's input projection.
- **Cheapest falsification experiment**: Train two 8,000-step anchors on the 7 languages with 2 strictly interior core phones held out from all training data (e.g. `ɡ` where `k, d, b` stay; `ʒ` where `ʃ, z` stay): Factored 4-token stream vs clean `hybrid_v3` control. Measure held-out G-phone (DSP acoustics + cross-speaker SSL-ABX) and G-ctl (flipping voicing/place independently, measuring target effect vs off-target drift). Falsified if Factored stream fails to beat `hybrid_v3` on held-out core-cell realization OR fails to reduce off-target leakage on single-feature flips.
- **Cost**: ~1.9 GPU-hours for the factored anchor (4× prefix length adds ~20–25% step time on short ~60-phone prefixes) + ~1.5 h control = **3.4 GPU-hours** (1 seed).
- **Risk**: English foundation pretraining used 1 token/subword; 4 tokens per segment may slow early alignment convergence unless shared segment positional IDs and a short 500-step encoder warmup are used.
- **External pretrained model**: None. Fully preserves the few-languages claim.

#### Idea 2: Feature-Wise Classifier-Free Guidance (Compositional Flow Matching)
- **Mechanism**: During flow-matching training, independently mask (zero out) each articulatory feature group $g \in \{\text{place}, \text{manner}, \text{voicing}, \text{secondary}, \text{vowel-qual}\}$ on a random 30% of segments per utterance with probability $p_g = 0.15$ (alongside standard 10% full-condition dropout). This trains the single velocity network $v_\theta(z_t, t \mid \mathbf{x})$ to estimate both the joint velocity field and the partial marginal velocity fields $v_\theta(z_t, t \mid \mathbf{x}_{\setminus g})$. At inference, control a single feature $g$ by compositional velocity guidance:
  $$v_{\text{cfg}}(z_t, t) = v_\theta(z_t, t \mid \mathbf{x}_{\setminus g}) + w_g \big(v_\theta(z_t, t \mid \mathbf{x}) - v_\theta(z_t, t \mid \mathbf{x}_{\setminus g})\big)$$
  and for an unseen combination of seen features $(a, b)$, sum conditional velocity deltas $v_\emptyset + w_a(v(a)-v_\emptyset) + w_b(v(b)-v_\emptyset)$ per ODE step (streaming-compatible via batched inference of batch size 2–3).
- **Why it produces composition / control / transfer**: Forces the backbone to learn the **marginal causal effect** $\Delta v_g$ of each feature group directly in acoustic latent space rather than memorizing complete feature tuples. Sweeping $w_g \in [0, 2]$ modulates feature $g$'s acoustic velocity directly while holding the base conditional field $v_\theta(\cdot \mid \mathbf{x}_{\setminus g})$ fixed—eliminating base-consonant destruction.
- **Shortcut removed**: Removes joint-code memorization (the network cannot rely on complete co-occurring feature signatures because partial specifications occur at every training step).
- **Cheapest falsification experiment**: Train 1 anchor (8,000 steps) with group-wise feature dropout vs clean anchor control on the same held-out interior core cells. Sweep $w_g \in \{0, 0.5, 1.0, 1.5, 2.0\}$ for voicing and secondary articulation (G-ctl) and compare composed velocity decoding vs standard decoding on held-out core cells (G-phone). Falsified if sweeping $w_g$ still degrades base-consonant acoustics or if compositional guidance gives no gain over standard decoding on held-out phones.
- **Cost**: **1.6 GPU-hours** (1 treatment anchor vs shared clean control; negligible training overhead).
- **Risk**: Additive velocity composition assumes approximate conditional independence in latent space; high $w_g$ on tightly coupled burst features can push latents off-manifold. Inference requires 2–3× batched NFE (low latency penalty on GPU at batch size 1).
- **External pretrained model**: None. Fully preserves the few-languages claim.

#### Idea 3: Prefix-Value Feature-LoRA with Orthogonal Subspaces (Streaming-Safe In-Backbone Composition)
- **Mechanism**: Directly solve the alignment hurdle of in-backbone feature adapters (`PLAN.md` 8.1) without needing frame-to-phone alignment at inference: inject feature-indexed low-rank adapters into the **Value projection of the text-prefix tokens** at every transformer layer $\ell$. For phone token $i$ with multi-hot feature vector $\mathbf{x}_i \in \{0,1\}^F$ and unmixed base feature projection $\mathbf{e}_i$, compute:
  $$V_i^{(\ell)} = W_V^{(\ell)} h_i^{(\ell)} + \sum_{f=1}^{F} x_{i,f}\, B_f^{(\ell)} A_f^{(\ell)} \mathbf{e}_i$$
  with rank $r=2$ per feature value (initialized near zero), while computing prefix Keys $K_i^{(\ell)}$ from broad phonological class + positional state only. Add an orthogonality penalty $\lambda_{\text{orth}} \sum_{g_1 \neq g_2} \|U_{g_1}^{(\ell)\top} U_{g_2}^{(\ell)}\|_F^2$ across feature groups (place vs manner vs voicing vs modifier) on the column spaces of $B_f^{(\ell)}$ so distinct articulatory dimensions write into orthogonal subspaces of the residual stream.
- **Why it produces composition / control / transfer**: Moves compositional additivity from the encoder's input (where early backbone layers can nonlinearly hash it) into every layer's residual stream, while decoupling *where to attend* (Keys) from *what acoustic delta to inject* (feature-additive Values). Because it operates on prefix tokens, it is 100% compatible with frame-by-frame streaming and incremental text.
- **Shortcut removed**: Removes early-layer nonlinear hashing of the input embedding and prevents cross-feature interference inside the backbone's residual stream.
- **Cheapest falsification experiment**: Train 1 anchor (8,000 steps) with Prefix-Value Feature-LoRA + orthogonality loss vs clean `hybrid_v3` control on the held-out interior core cells. Test G-phone and G-ctl (including scaling individual $B_f A_f$ gates from $0 \to 2$). Falsified if held-out core-cell NRR does not exceed `hybrid_v3` by $\ge 0.15$ or if scaling a single feature gate still collapses base-consonant identity.
- **Cost**: **2.0 GPU-hours** (1 anchor; batched Einsum over ~60 prefix tokens adds <15% compute overhead).
- **Risk**: Backbone audio-to-audio self-attention can still re-entangle subspaces across frames; requires monitoring whether layer-wise feature subspaces remain linearly readable at the output head.
- **External pretrained model**: None. Fully preserves the few-languages claim.

#### Idea 4: Prompt-Pathway Channel Decoupling + Adversarial Language Invariance + V-REx
- **Mechanism**: Delete `lang_film` entirely. To sever the prompt-as-language-ID shortcut (Diagnosis 3): (1) apply independent random spectral-tilt / 4-band parametric EQ / mild bandpass augmentation to the voice prompt $\mathbf{P}$ (without altering the target audio) during training so recording channel and corpus microphone signatures cannot match between prompt and target; (2) attach a 2-layer MLP language classifier with a **Gradient Reversal Layer** ($\lambda$ ramped $0 \to 0.2$ after step 1,000) to the mean-pooled prompt hidden states at layer $L/2$ and to the phone-encoder outputs; (3) replace mean flow loss across languages with **V-REx** ($\mathcal{L} = \frac{1}{M}\sum_l \mathcal{L}_l + \beta \operatorname{Var}_l(\mathcal{L}_l)$, $\beta \approx 0.5$) so the optimizer cannot reduce loss by specializing to individual language/corpus regimes.
- **Why it produces composition / control / transfer**: When the backbone cannot read language or corpus identity from either `lang_film` or the voice prompt, it is forced to decode phonetic features identically across all speakers and corpora—directly raising zero-shot cross-speaker transfer to unseen languages (G-lang) and reducing corpus-level interference (Common Voice Kabyle vs Swahili).
- **Shortcut removed**: Removes the prompt-pathway language/channel shortcut and corpus sub-manifold partitioning.
- **Cheapest falsification experiment**: First run a 0-training CPU linear probe on G1's layer-$L/2$ prompt states to verify language predictability ($>80\%$). Then train 1 anchor with EQ-decoupling + GRL + V-REx vs a no-`lang_film` control. Measure cross-speaker, cross-language-prompt G-lang on unseen languages (and verify speaker cosine similarity drops by $<0.03$ while prompt language-probe accuracy drops near chance $1/7$). Falsified if cross-language-prompt G-lang error does not improve over the no-`lang_film` control.
- **Cost**: **1.6 GPU-hours** (1 anchor vs no-`lang_film` control; EQ augmentation on CPU is negligible).
- **Risk**: Excessive GRL weight can suppress genuine speaker vocal-tract cues correlated with language (hurting voice cloning); cap $\lambda$ using held-out speaker similarity as a guard.
- **External pretrained model**: None for training. (Speaker-similarity guard uses an eval-only speaker encoder, which does not touch the model or the few-languages claim.)

#### Idea 5: Frame-Level Linear Articulatory + Pure-DSP Acoustic Inversion Grounding
- **Mechanism**: Attach two strictly **linear** auxiliary heads to intermediate audio-frame hidden states $h_t$ (at layers $L/2$ and $L-2$) of the flow-matching backbone: (1) an articulatory head $\hat{\mathbf{f}}_t = \sigma(W_{\text{art}} h_t)$ trained with BCE against the multi-hot articulatory features of the phone aligned to frame $t$ (ignoring 1 boundary frame per phone transition; alignment obtained offline via a classical monophone/triphone HMM-GMM / MFA trained *exclusively* on the 7 languages' 22 h); (2) an alignment-free **physical acoustic head** $\hat{\mathbf{a}}_t = W_{\text{ac}} h_t$ trained with Huber loss to predict 8 standardized pure-DSP frame observables computed directly from the target waveform (voicing probability, log-$f_0$, spectral centroid, F1, F2, F3, low-to-high energy ratio, ZCR), weighted at $\gamma \approx 0.05\text{–}0.10$.
- **Why it produces composition / control / transfer**: Forces the transformer's internal audio-frame representation at synthesis time to be **linearly factorized along universal articulatory and physical-acoustic axes**. An unseen combination `(place_A, voicing_B)` then drives hidden states along the linear intersection of the voicing and F2/centroid hyperplanes rather than falling into an untrained prototype cell, and frame-level feature supervision sharply improves phone-to-frame localization.
- **Shortcut removed**: Removes opaque, non-factorized trajectory storage inside the backbone's hidden layers and unaligned prefix blurring.
- **Cheapest falsification experiment**: Train 1 anchor with linear articulatory + pure-DSP auxiliary losses vs clean control on the held-out interior core cells. Evaluate held-out G-phone acoustics/SSL-ABX and G-ctl specificity. Falsified if linear probe accuracy rises in hidden space without improving actual generated acoustic realization on held-out core cells.
- **Cost**: **1.6 GPU-hours** training + ~0.5 CPU-hours offline DSP extraction & 7-language MFA alignment.
- **Risk**: 80 ms frame quantization makes short stop alignments noisy; down-weighting transition frames and leaning on the alignment-free DSP targets (which require zero phone alignment) mitigates this.
- **External pretrained model**: **None**, provided alignment uses a 7-language HMM-GMM/MFA fit strictly on the 22 h training set (using a pretrained multilingual CTC aligner like MMS would contaminate the "few languages" claim and should be avoided).

#### Idea 6: Episodic Feature-Holdout First-Order Meta-Learning (Compositional MLDG / MLC)
- **Mechanism**: Modify the training loop (zero architectural change) to optimize directly for compositional generalization. Pre-identify ~15–20 seen interior phones $p^*$ in the 7 languages whose feature values each appear on $\ge 3$ other phones. Each meta-episode samples a held-out phone $p^*$ (or 1 of the 7 languages $L^*$ with probability 0.25), draws a **support batch** $\mathcal{D}_s$ strictly excluding utterances containing $p^*$ (or $L^*$), and a **query batch** $\mathcal{D}_q$ consisting of utterances containing $p^*$ (with flow loss upweighted 3× on frames aligned to $p^*$, or uniform on $L^*$). Take $k=3$ inner SGD/Adam steps on $\mathcal{D}_s$ to get $\theta'$, compute the query gradient $\nabla_{\theta'}\mathcal{L}(\theta'; \mathcal{D}_q)$, and apply the first-order MLDG update $\theta \leftarrow \theta - \eta \big(\nabla_\theta \mathcal{L}(\theta; \mathcal{D}_s) + \alpha \nabla_{\theta'}\mathcal{L}(\theta'; \mathcal{D}_q)\big)$ with $\alpha \in [0.25, 0.5]$.
- **Why it produces composition / control / transfer**: Standard ERM gives zero gradient penalty to memorizing phone shortcuts. MLDG aligns the support and query gradients: any weight update that improves seen phones by memorizing phone-specific templates rather than shared feature rules hurts $\mathcal{D}_q$ and gets cancelled in the outer step. This mirrors Meta-Learning for Compositionality (Lake & Baroni), which achieves systematic compositional generalization in standard transformers.
- **Shortcut removed**: Removes the ERM optimization shortcut itself—directly penalizing non-compositional solutions in parameter space.
- **Cheapest falsification experiment**: Train 1 anchor with episodic leave-one-phone/language-out MLDG (matched wall-clock compute) vs standard ERM anchor, evaluating on a *strictly disjoint* meta-test set of 2 held-out interior core phones and 4 unseen languages. Falsified if MLDG fails to beat ERM on meta-test G-phone by $\ge 0.10$ SSL-ABX / NRR or meta-test G-lang by $\ge 0.03$.
- **Cost**: **2.2 GPU-hours** per anchor (~1.4× step cost for inner+query passes at equal optimizer updates).
- **Risk**: Query gradient noise if few utterances contain $p^*$, or meta-overfitting if the pool of episodic holdout phones is too small (<10). Mitigate by batching $\ge 16$ utterances containing $p^*$ per query and mixing phone-holdout with language-holdout episodes.
- **External pretrained model**: None. Exploits only the combinatorial structure inside the 7 languages.

#### Idea 7: Monotonic Progress-Conditioned Attention Heads + Deterministic Gestural Phase Tokens
- **Mechanism**: Combine two streaming-safe temporal fixes for Diagnosis 2: (1) Deterministically expand multi-phase obstruents and geminates in the input front-end using universal IPA manner rules into 1–2 **gestural phase tokens**—e.g. stops emit `[CLOSURE(place, voicing), RELEASE(place, aspiration/ejective)]`, affricates emit `[CLOSURE(place, voicing), FRICATION(place, voicing)]`—so each token maps cleanly onto ~1 frame at 12.5 Hz and affricates/aspirates become literal compositions of seen phases; (2) Supervise 2–4 designated attention heads in middle layers with a monotonic diagonal/expected-position loss $\|\sum_i i\,\alpha_{t,i} - \hat{i}(t)\|^2$ (using 7-language MFA or online Monotonic Alignment Search), compute the live expected progress $\bar{p}_t = \sum_i i\,\alpha_{t,i}$ and remaining-tokens scalar $r_t = N_{\text{seen}} - \bar{p}_t$ plus a streaming `end_of_text` bit, and feed $[r_t, \text{eot}, \alpha_{t, N}]$ directly into the stop head.
- **Why it produces composition / control / transfer**: Gestural decomposition makes sub-segmental manner×place×laryngeal combinations compositional at the 80 ms frame scale (turning unseen affricates/stops into seen closure+release/frication sequences). Monotonic head supervision prevents attention drift on unseen phonotactic clusters (G-ctx) and unseen languages (G-lang) while making runaway silent tails structurally near-impossible—all while keeping incremental streaming text intact ($N_{\text{seen}}$ grows as text arrives).
- **Shortcut removed**: Removes static monolithic phone coding (which hides temporal burst/closure structure) and unconstrained prefix attention drift / exposure-biased stopping.
- **Cheapest falsification experiment**: Hold out 1 affricate (`dʒ`, with `d, ʒ, tʃ` seen) and 1 stop (`ɡ`) plus unseen consonant clusters; train 1 anchor with gestural phases + monotonic progress heads vs clean trimmed/decaying-LR control. Measure held-out affricate/stop realization, unseen-cluster error (G-ctx), and stop caps/tails across 200 utterances (including Yoruba and unseen languages). Falsified if caps do not drop to $\le 1\%$ AND held-out stop/affricate/cluster accuracy does not improve over control.
- **Cost**: **1.9 GPU-hours** (1 anchor; ~1.3× sequence length adds ~20% step time).
- **Risk**: Overly rigid monotonic bias at inference can hurt fast speakers or long pauses; keep the inference window generous ($\pm 3$ tokens) and supervise only 2–4 heads so remaining heads handle prosody and coarticulation freely.
- **External pretrained model**: None (if using 7-language MFA or online MAS).

---

### 3. Language Selection: A Formal Pre-Training Transferability Criterion

Symbol coverage fails because seeing a symbol says nothing about whether its underlying articulatory features are **statistically identifiable**, **acoustically additive in the codec's latent space**, or **unconfounded with language/speaker**. A formal criterion computable strictly from text + real audio *before any TTS training* requires four measurable terms.

#### A. Formal Quantities (Computable on CPU + Frozen Codec Encoder)
For any candidate language subset $S$ from a development pool $\mathcal{U}_{\text{dev}}$ (with a family-disjoint test pool $\mathcal{U}_{\text{test}}$ held out before computation):

1. **Articulatory Design-Matrix Identifiability (Optimal Experimental Design)**:
   Let $\mathbf{X}_S \in \{0,1\}^{N_S \times F}$ be the binary feature matrix of phone types having $\ge \tau$ clean tokens (e.g. $\tau=100$ across $\ge 3$ speakers) in $S$, with log-frequency weights $\mathbf{W}_S = \operatorname{diag}(\log(1 + n_p))$. Define the regularized Fisher Information Matrix:
   $$\mathbf{M}(S) = \mathbf{X}_S^\top \mathbf{W}_S \mathbf{X}_S + \lambda \mathbf{I}$$
   For any held-out phone with feature vector $\mathbf{x}^*$, its **extrapolation leverage** is:
   $$h(\mathbf{x}^* \mid S) = (\mathbf{x}^*)^\top \mathbf{M}(S)^{-1} \mathbf{x}^*$$
   For each feature value $f$, define its **cross-host effective rank** $d_f(S) = \operatorname{erank}(\mathbf{X}_{S, f=1, \setminus f})$ (Shannon exponential entropy of singular values of the other features on phones carrying $f$) and its **cross-language entropy** $H_{\text{lang}}(f \mid S)$. A feature seen on only 1 host or 1 language has $d_f \approx 1$ or $H_{\text{lang}} = 0$ (identifiability failure).

2. **Codec-Space Acoustic Additivity $\rho_f(S)$ and Round-Trip Discriminability $\kappa_f$ (Audio, Pre-Training)**:
   Encode real speech of $S$ through the **frozen 12.5 Hz codec**, align phone segments (7-language/per-language MFA), and pool per-phone mean latent vectors $\mathbf{z}(p) \in \mathbb{R}^{d_c}$ (concatenating consonant center + transition delta).
   - For each feature $f$ appearing on multiple base hosts $b \in B_f(S)$, compute the leave-one-host-out cosine similarity between the true latent shift $\Delta \mathbf{z}_f(b) = \mathbf{z}(b \oplus f) - \mathbf{z}(b)$ and the mean shift across other hosts:
     $$\rho_f(S) = \frac{1}{|B_f|} \sum_{b \in B_f} \cos\!\Big(\Delta \mathbf{z}_f(b),\; \frac{1}{|B_f|-1}\sum_{b'\neq b} \Delta \mathbf{z}_f(b')\Big)$$
   - Compute the **codec round-trip discriminability** $\kappa_f \in [0, 1]$: linear Fisher AUC separating $(b \oplus f)$ from $b$ on codec-decoded real speech across speakers.

3. **Broad-Class Phonotactic Divergence & Realization Dispersion**:
   Map transcripts to broad articulatory classes $C \in \{\text{Stop, Fric, Affr, Nasal, Liq, Glide, Vowel, Bnd}\}$ and compute the trigram KL divergence $D_{\text{KL}}(P_L^{(3)} \,\|\, P_S^{(3)})$ to every language $L \in \mathcal{U}_{\text{dev}}$, plus the cross-language acoustic realization spread $\Sigma_{\text{ac}}(p \mid S)$ (covariance of standardized VOT / F1 / F2 / CoG across languages in $S$ sharing phone $p$).

#### B. Selection Objective & Held-Out Transfer Predictor
Select $k$ languages $S \subset \mathcal{U}_{\text{dev}}$ under hour/quality budget $B$ to maximize:
$$\mathcal{J}(S) = \log\det \mathbf{M}(S) + \alpha_1 \sum_{f=1}^F \min\!\Big(1, \frac{H_{\text{lang}}(f\mid S)}{\log 2}\Big) \min\!\Big(1, \frac{d_f(S)}{3}\Big) \rho_f(S) - \alpha_2\, \mathbb{E}_{L\in \mathcal{U}_{\text{dev}}}\!\big[D_{\text{KL}}(P_L^{(3)} \,\|\, P_S^{(3)})\big] + \alpha_3 \sum_{p \in \text{shared}} \log\big(1 + \operatorname{tr}\Sigma_{\text{ac}}(p\mid S)\big)$$
And for any specific held-out phone $\mathbf{x}^*$, predict its pre-training transferability score as:
$$T(\mathbf{x}^* \mid S) = \kappa(\mathbf{x}^*) \cdot \exp\!\big(-\gamma\, h(\mathbf{x}^* \mid S)\big) \cdot \min_{f \in \text{active}(\mathbf{x}^*)} \big(\max(0, \rho_f(S)) \cdot \mathbf{1}[d_f(S) \ge 2]\big)$$
For an unseen language $L^*$, its predicted transferability is $\mathbb{E}_{p \sim P_{L^*}}[T(\mathbf{x}_p \mid S)] \cdot \exp(-\eta\, D_{\text{KL}}(P_{L^*}^{(3)} \,\|\, P_S^{(3)}))$.

#### C. Testing the Criterion Against Existing Results & Prospective Falsification
- **Retrospective check on existing results**:
  - *Pharyngealised `zˤ` (C1 holdout)*: `uvular/pharyngealised` is present on other Kabyle hosts (`dˤ, tˤ, rˤ, lˤ`), so $h(\mathbf{x}_{z^\text{ˤ}} \mid S)$ is small, $d_{\text{phar}} \ge 3$, $\rho_{\text{phar}}$ is high (consistent F1↑/F2↓ shift across hosts), and $\kappa_{z^\text{ˤ}}$ is intact (M1: 0.577 → 0.569) $\implies$ **high $T$**, predicting transfer.
  - *Uvular `q` (held out)*: zero uvulars exist in $S$, so `uvular` is orthogonal to $\operatorname{span}(\mathbf{X}_S) \implies h(\mathbf{x}_q \mid S) = 1/\lambda \to \infty$ and $d_{\text{uvular}} = 0$, *and* $\kappa_q$ drops through the codec (M1: -13% probe) $\implies$ **$T = 0$**, predicting failure.
  - *Voiceless `sˤ` vs voiced `zˤ`*: Computing $\kappa_{s^\text{ˤ}}$ and $\rho_{\text{phar}}$ stratified by voicing tests directly whether voiceless frication masks pharyngealisation in the codec (explaining the probe's collapse on real `sˤ`).
- **Prospective falsification (zero training!)**: Compute $T(\mathbf{x}^* \mid S_{\text{G1}})$ and language-level $T(L^* \mid S_{\text{G1}})$ on CPU + frozen codec for all 16 unseen languages and all unseen phone types in the existing ZS1 panel. Correlate $T$ against G1's *measured* zero-shot SSL-ABX / acoustic errors on ZS1 (Spearman $\rho$ with cluster bootstrap). **Falsification rule**: If $T$ does not achieve Spearman $\rho \ge 0.55$ (and outperform plain symbol-coverage rate by $\Delta \rho \ge 0.15$) on ZS1 unseen phones/languages, the criterion is falsified and must be revised (e.g., adding nonlinear kernel ridge $\rho_f$ or higher-order interaction leverage) before using it to select a new anchor.

---

### 4. Recogniser-Independent Evaluation of Composition and Causal Control

Every metric below avoids fragile phone recognisers, uses **strictly cross-speaker (and cross-language) prompts** on $\ge 50$ sentences per contrast, and passes an explicit **real-speech + codec-round-trip calibration gate** before it is allowed to judge any model.

#### A. Calibration Protocol (Mandatory Validity Gate)
For every contrast $(A, B)$ or feature $f$ in a language, extract $\ge 50$ real-speech minimal or context-matched pairs across multiple speakers. Pass those real clips through the **frozen 12.5 Hz codec round trip**. Compute the metric on (i) raw real speech ($M_{\text{real}}$) and (ii) codec-round-tripped real speech ($M_{\text{codec}}$).
- **Validity Gate**: A metric is **VALID** for contrast $(A, B)$ iff its cross-speaker separability on codec-round-tripped real speech satisfies $\text{AUC}_{\text{codec}} \ge 0.80$ (or Cohen's $d_{\text{codec}} \ge 1.0$). If $\text{AUC}_{\text{real}} \ge 0.80$ but $\text{AUC}_{\text{codec}} < 0.80$, report **CODEC CEILING**; if $\text{AUC}_{\text{real}} < 0.80$, report **INSTRUMENT INVALID** (preventing another invalid `sˤ` probe).
- **Reporting Scale**: Report every model measurement as the **Codec-Normalized Realization Ratio** $\text{NRR} = \Delta_{\text{model}} / \Delta_{\text{codec}}$ (with speaker-and-sentence clustered bootstrap 95% CIs).

#### B. Three Independent Measurement Families

1. **Physical Acoustic / DSP Correlates (Zero ML Fragility, Zero Codec-Domain Shift)**
   Extracted on the target phone window (and $\pm 50$ ms CV transitions), speaker-normalized against the voice prompt's own acoustics:
   - *Voicing*: Low-frequency voice-bar energy ratio ($E_{<400\text{Hz}} / E_{\text{total}}$), periodic voicing probability (REAPER/pYIN), and stop VOT (burst-to-voicing-onset ms).
   - *Place of articulation*: Burst/frication Spectral Center of Gravity (CoG), spectral skewness, and F2/F3 transition locus into the adjacent vowel.
   - *Secondary articulation (pharyngealisation / palatalisation / labialisation)*: $\Delta F_1$ and $\Delta F_2$ measured *separately* on (a) the consonant interval and (b) the adjacent vowel midpoint (directly distinguishing local consonant realization from vowel-only spreading).
   - *Vowels*: Bark-scaled F1 (height), F2−F1 (backness), F3−F2 (rounding), z-scored per speaker using the prompt's vowel distribution (Lobanov normalization).
   - *Tone & Quantity*: Log-$f_0$ level/slope relative to prompt speaker median $f_0$; segment duration normalized by utterance speaking rate.

2. **Dual-Family Self-Supervised ABX & Compositional Vector Analogy (For G-phone, G-ctx, G-lang)**
   Use two architecturally distinct frozen SSL encoders as **eval-only** instruments (e.g., WavLM-Large and XLS-R / mHuBERT, intermediate phonetic layers 12–18), pooling frame embeddings over the target segment:
   - **Cross-Speaker Triplet ABX (ZeroSpeech protocol)**: For generated target phone $X$ (from held-out phone $p$, unseen context, or unseen language), measure $\text{ABX}(X; A_{\text{codec}}, B_{\text{codec}}) = \mathbb{P}(d_{\cos}(X, A_{\text{codec}}) < d_{\cos}(X, B_{\text{codec}}))$ against real codec-round-tripped tokens $A$ of target $p$ and $B$ of 1-feature minimal competitor $p'$ spoken by *other* speakers. Works identically for unseen languages, tones, and rare sounds with zero recogniser.
   - **Compositional Analogy Score (when no real audio of $b \oplus f$ exists)**: Construct the expected SSL vector $\hat{\mathbf{u}}(b \oplus f) = \mathbf{u}_{\text{codec}}(b) + \overline{\Delta \mathbf{u}}_f$ from real shifts of $f$ on other hosts, and measure cosine projection of $(u_{\text{gen}}(b \oplus f) - u_{\text{gen}}(b))$ onto $\overline{\Delta \mathbf{u}}_f$.

3. **Paired-Seed Counterfactual Intervention Suite (Operationalizing G-ctl)**
   Fix the carrier utterance, cross-speaker prompt, and **initial ODE/SDE noise seed $z_0$** across base and intervened generations (eliminating sampling variance). Apply single-feature intervention $\text{do}(x_{i,f} := v')$ at segment $i$ (and strength sweep $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.5\}$), measuring four orthogonal quantities:
   - **Target Causal Effect (TCE)**: $\Delta_{\text{target}, f} / \Delta_{\text{codec}, f}$ on the targeted acoustic/SSL axis at segment $i$.
   - **Off-Target Leakage (OTL)**: $\max_{f' \neq f} |\Delta_{f'}| / \Delta_{\text{codec}, f'}$ on non-targeted features of segment $i$ (e.g., does flipping pharyngealisation alter sibilant CoG or voicing?). Calibrated against real human minimal pairs to separate physical coarticulation from model collapse.
   - **Temporal Locality Profile**: Frame-wise SSL L2 delta $\|u_t^{\text{int}} - u_t^{\text{base}}\|_2$ indexed by phone offset $k \in \{-2,-1,0,+1,+2\}$ around segment $i$—quantifying exactly how much change occurs on the consonant ($k=0$) vs adjacent vowels ($k=\pm 1$).
   - **Dose-Response Monotonicity**: Spearman $\rho$ between $\alpha$ and target acoustic shift while OTL stays $\le 0.25$.

---

### 5. First Three Experiments Within 15 GPU-Hours (Ordered, Falsifiable, Branching)

Strict rule obeyed: **no new training runs before Experiment 1 (zero-training generation + CPU forensics) completes and passes its checks.**

#### Experiment 1 (Zero Training): Causal-Control Baseline, Prompt-Leakage Audit & Selection-Criterion Calibration
- **Cost**: **1.5 GPU-hours** (generation only) + CPU.
- **What runs**:
  1. *Calibrate Section 4 metrics* on real speech + codec round-trip for the 7 anchor languages + Kabyle + 4 unseen ZS1 languages; lock in only contrasts with $\text{AUC}_{\text{codec}} \ge 0.80$.
  2. *Paired-seed G-ctl on G1 (`hybrid_v3`) and `flat_v2` parent* (cross-speaker prompts): flip single core features (`k↔ɡ`, `s↔z`, `p↔t↔k`, `t↔s`, vowel rounding) and pharyngealisation (on C1 checkpoints), measuring TCE, OTL, Temporal Locality ($k=0$ vs $k=\pm 1$), and `hybrid_v3` with `inter=0` vs `inter` on, plus logging pre-/post-`out_norm` vector norms.
  3. *Prompt-language leakage probe (CPU)*: fit a linear classifier for language ID on G1's layer-$L/2$ prompt hidden states; generate G1 on trained & unseen languages with **cross-language speaker prompts** × `{true/nearest lang_id, null lang_id}`.
  4. *Selection-criterion test (CPU + frozen codec)*: compute $T(\mathbf{x}^* \mid S_{\text{G1}})$ for ZS1 unseen phones/languages and correlate against G1's actual ZS1 SSL-ABX errors.
- **Falsification & Next Action**:
  - If G1 with `inter=0` already achieves $\text{TCE} \ge 0.70$, $\text{OTL} \le 0.25$ on core-feature flips AND `flat_v2` matches it $\implies$ input-encoder shortcuts are **not** the primary bottleneck; drop encoder-only arms in Exp 2 and spend Exp 2 on Feature-CFG + Prompt Disentanglement + Meta-Learning.
  - If core-feature flips fail ($\text{TCE} < 0.45$ or $\text{OTL} > 0.35$) or `out_norm` destroys base identity under scaling $\implies$ Diagnosis 1 confirmed; proceed to Exp 2 as specified below.
  - If prompt language-probe accuracy $> 80\%$ AND cross-language prompts degrade G-lang by $> 0.06$ ABX $\implies$ Diagnosis 3 confirmed; bake Prompt EQ-decoupling + no `lang_film` into the clean recipe for Exp 2.
  - Exclude any candidate held-out phone with $\text{AUC}_{\text{codec}} < 0.80$ from Exp 2's test set.

#### Experiment 2 (Clean-Recipe Architectural & Compositional-Flow Shootout on True Interior Core Cells)
- **Cost**: **7.5 GPU-hours** (4 × 8,000-step anchors = 7.0 h + 0.5 h cross-speaker evaluation).
- **Setup**: Clean, unconfounded 7-language anchor recipe (cosine LR decay `--lr-min-ratio 0.05`, fixed-window EMA, alignment-checked safe trims, no `lang_film`, plus prompt EQ-decoupling if triggered by Exp 1). Strictly remove 3 **codec-verified interior core cells** from all training languages (e.g., `ɡ` [voiced velar stop], `ʒ` [voiced postalveolar fricative], and one interior vowel cell) plus 2 held-out consonant-cluster types; keep 4 unseen languages (2 same-family, 2 unseen-family) for G-lang.
- **Four Arms (1 seed each)**:
  - **Arm A (Control, 1.5 h)**: Clean `hybrid_v3`.
  - **Arm B (Idea 1, 1.9 h)**: Factored 4-token articulatory stream (no `ctx_blocks`, no spherical normalization).
  - **Arm C (Idea 3, 2.0 h)**: Prefix-Value Feature-LoRA (rank 2, cross-group subspace orthogonality).
  - **Arm D (Idea 2, 1.6 h)**: Clean backbone + Feature-Wise CFG (group-dropout $p=0.15$, compositional velocity decoding).
- **Falsification & Next Action**:
  - *Pass criterion for any arm over Control A*: Held-out interior core cells reach $\text{NRR} \ge 0.65$ and cross-speaker SSL-ABX gain $\ge +0.10$ over Arm A, AND G-ctl reaches $\text{TCE} \ge 0.70$, $\text{OTL} \le 0.25$ with monotonic dose-response up to $\alpha=1.5$, with $<0.02$ regression on seen languages.
  - *Branch 1 (B, C, or D clears the bar)* $\implies$ Go to **Exp 3A** (2-seed replication + combining winning architecture with Idea 5/2).
  - *Branch 2 (All of B, C, D fail on held-out core cells, $\text{NRR} < 0.45$)* $\implies$ **Falsifies architectural factorization alone under ERM**; pivot immediately to **Exp 3B** (objective-level composition: Meta-Learning + Acoustic Grounding).
  - *Branch 3 (Control A itself passes $\text{NRR} \ge 0.65$ once confounds and `q`-extrapolation are removed)* $\implies$ Pivot Exp 3 to testing the Section 3 D-optimal language selection + Idea 7 monotonic stopping.

#### Experiment 3 (Confirmatory Replication OR Objective-Level Escalation — Conditional on Exp 2)
- **Cost**: **6.0 GPU-hours** (Cumulative total: $1.5 + 7.5 + 6.0 = \mathbf{15.0\text{ GPU-hours}}$).
- **If Branch 1 (Exp 3A — Confirmatory + Grounding)**:
  - Run **2 new seeds** of `{Winning Exp 2 Architecture + Feature-CFG (if synergistic) + Frame-Level Pure-DSP/Articulatory Auxiliary Loss (Idea 5)}` ($2 \times 2.0\text{ h} = 4.0\text{ h}$) vs **1 replication seed of Control A** ($1.5\text{ h}$) + $0.5\text{ h}$ full evaluation (cross-speaker, cross-family G-lang, G-phone, G-ctx, G-ctl, stop reliability).
  - *Falsification*: Fails if the paired gain over Control A shrinks by $>50\%$ or flips sign across the 2 new seeds, or fails on unseen-family G-lang. If confirmed, this establishes a verified compositional mechanism; the next budget allocation runs the Section 3 D-optimal small-language anchor test and Idea 7 monotonic progress head.
- **If Branch 2 (Exp 3B — Objective-Level Pivot)**:
  - Test the two objective fixes on the cleanest Exp 2 base: **(i) Episodic Feature-Holdout FOMAML (Idea 6, 2.2 h)**, **(ii) Frame-Level Linear Articulatory + Pure-DSP Grounding + Monotonic Progress Heads (Ideas 5 + 7, 2.0 h)**, and **(iii) Gestural Phase Decomposition (Idea 7, 1.8 h)** on the exact same held-out interior cells.
  - *Falsification*: If neither meta-learning, frame-level acoustic grounding, nor gestural phase expansion lifts held-out core-cell NRR above $0.50$ (despite $\text{AUC}_{\text{codec}} \ge 0.85$), then the **12.5 Hz English-pretrained codec latent space itself** is non-compositional for core obstruents—justifying a foundational pivot away from this codec/foundation before spending any further GPU budget on TTS training recipes.
