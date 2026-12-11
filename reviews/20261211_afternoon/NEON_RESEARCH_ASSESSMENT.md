I can see the `END OF INPUT` marker and all 11 inlined files.

---

### 1. Overlooked Opportunities

#### A. Ideas dropped on evidence that does not reject them
1. **REPA / articulatory attribute supervision:** Dropped on two invalid grounds simultaneously: (i) the zero-weight wrapper shifted the encoder RNG stream (`ZEROCHECK = DIFFERENT`, `RECLASSIFICATION.md` §1), and (ii) it was read on **seen-language PER** (`+.008 [−.005, +.020]`), where *every* encoder arm ties (`.250–.254`). Seen-language PER is the wrong readout for a representation-shaping loss; the right readout is held-out composition or cross-voice reuse.
2. **Weight interpolation (parent → acquired):** Rejected on one path, one seed with a **single global $\alpha$**. In `acquire3.py`, `lr_encoder = 2e-4` (20× `lr_backbone = 1e-5`) and `lang_film.w` appends a new zero-initialized row. Interpolating `upb_encoder` and `flow_lm` together breaks the nonlinear encoder→backbone interface (`LayerNorm` + `ContextBlock` + `out_proj`). Holding the acquired encoder fixed ($\alpha_{\text{enc}}=1$) and interpolating *only* backbone transformer weights (or `flow_lm` minus `flow_net`) was never tested.
3. **Speaker-projection / early-layer freezing (`--freeze-modules`):** Already wired into `acquire3.py` (line 92) and listed in `IDEA_INVENTORY.md` (rank 10), yet never run. Meanwhile `voice_dropout` was broken in rev-2 (missed the contrast pass) and underpowered in rev-3 — and dropping the voice prompt only trains *unconditional* generation (collapsing to the donor-average timbre), not host-voice access.
4. **Function-space anchor (`anchor_terms`):** Underpowered on a 1-stage 1,000-step run where rev-3 preservation drift (`−0.02..+0.03`) is the same magnitude as raw-vs-EMA measurement noise (`sw .237/.261`). Moreover, `anchor_terms` in `objective3.py` anchors `z` and `out_eos`, **not `flow_net` velocities**, even though `RECLASSIFICATION.md` §5 identifies `flow_net` as a primary site of donor updates.
5. **Cross-voice reuse measurement itself (`H1`):** The reported "partial reuse of `q` (`0.26–0.47` host vs `0.61–0.79` donor)" is still uncalibrated on real host-condition speech (`access_gate.py` `drift` is empty). Part of the donor–host gap may be probe sensitivity shift under host voices rather than pure synthesis failure.

#### B. "Genuine negatives" I do NOT accept as genuine
1. **Symmetric margin (`q −0.33 [−0.47, −0.22]`):** Not a genuine refutation of bidirectional contrast supervision. Look at `contrast_terms3`: `gap = scale * (e_twin - e_true)`, and `twin = F.relu(margin - gap)`. Minimizing this **increases `e_twin` without bound** (up to `margin`) by pushing `z_twin` toward high-error garbage velocities. In the one-way form (`true = q, twin = k`), plain `k` is heavily protected by replay and main donor loss. In the symmetric form (`true = k, twin = q`), rare/unlearned `q` is pushed *away* from stop-like acoustics on abundant plain `k` utterances — worse still if run utterance-wide (`frame_frac = 0`). That rejects *unbounded utterance-wide repulsion of an unlearned rare class*, not frame-local, warmed-up, or bounded symmetric contrast (cf. L1 $\Delta$FM).
2. **Head-only and body-only scopes:** Not a genuine refutation of modular/surgical scopes. `RECLASSIFICATION.md` §2 directly shows hybrid A6 (body layers only, `flow_net` frozen) achieved **`zˤ .90/.02` and `ðˤ .93/.09`** while failing only on `q` (`.25/.00`). That falsifies "joint is universally required" and instead indicates **contrast-specific localization**: coarticulatory emphasis lives in the transformer body, whereas uvular stop burst/place `q` needs `flow_net`. Furthermore, both scopes used the joint `lr_backbone = 1e-5` (severe under-stepping for a small head-only module over 1,000 steps), and `grad_report` excluded `flow_net` and `input_linear` from selective-scope ranking. The natural surgical scope (`encoder + flow_net + top-K layers`, freezing early voice-sensitive layers and `speaker_proj_weight`) was never tested.
3. *(Minor, from `IDEA_INVENTORY.md`)* **Feature-analogy loss (P5b):** Rejected only on the *encoder table* (where `hybrid_v3` already enforces analogy architecturally). It does not refute enforcing equivariance/analogy **in backbone `z`-space**, where no architectural linearity exists.

#### C. Promising ideas absent from all 11 files
1. **Contrastive-Delta (`Δz` / `Δv`) Voice Invariance:** Every prior invariance attempt matched *absolute* states or velocities across voices, which conflicts directly with preserving speaker timbre. Matching only the **within-speaker counterfactual shift** `z(host, q) - detach(z(host, k))` to the detached donor shift `z(donor, q) - z(donor, k)` preserves 100% of host speaker identity and never teacher-forces donor audio after a host prompt (fully specified in Q4).
2. **Backbone-Side Compositional Equivariance + Core-Jitter Augmentation:** The analogy audit showed `hybrid_v3` *already* gives exact compositional offsets in encoder space at init; any composition failure lives in the nonlinear 24-layer backbone overfitting `modifier` to the exact coordinates of `{s, t, ð, r}`. Adding small isotropic Gaussian jitter to `core` (before `mod_gate`/`front_norm`) during acquisition of seen emphatics — and/or penalizing variance of the backbone's conditioning shift `Δz(X) = z(Xˤ) - z(X)` across the seen bases `X ∈ {s, t, ð, r}` — forces the backbone to decode `modifier` linearly across arbitrary bases with zero inference overhead.
3. **Orthogonal / Null-Space Gradient Projection for Retention (GPM-style):** Projecting donor gradients in `flow_lm` onto the approximate null space of a small cached covariance of replay `z`/layer activations (computed once from the parent on replay rows, CPU/GPU trivial) directly prevents preservation drift in `joint` scope without fighting plasticity along novel phonetic directions.

---

### 2. The Composition Claim

#### A. Is the two-new-parent design (`FULL` + `RELATIONAL`) right now, and is `relational_shuffle.py`'s reading table sound?
**Not as the immediate next step** — spending 7–8 GPU-hours (35–40% of your entire remaining budget) on two new 8K parents *before* verifying (i) `[z]` consonant identity on `R10-HYBRID-XZ`, (ii) modifier-zeroing causal ablation, and (iii) a 0.65 GPU-h `SCRAMBLED-ON-H` control is premature. And **the reading table in `relational_shuffle.py` has four concrete scientific loopholes**:

1. **Core convex-hull confound (`R` low ≠ "phonetic truth needed"):** `relational_shuffle.py` deranges cores as *whole symbols* within `consonant`/`vowel`. In `H`, `z` shares almost all core features with the seen emphatics `{s, ð, t, r}` (all coronal obstruents/liquids), so `mod_gate(core)` and `inter_in(x)` (`upbn/encoder.py` lines 169–171) **interpolate** smoothly inside that cluster. In `R`, `image(z)` can land on a distant consonant (e.g., a bilabial nasal `m`) far outside `{image(s), image(ð), image(t), image(r)}`. Thus `R` at the floor cannot separate "backbone phonetic priors about `[z]` are needed" from "encoder `core` proximity between held-out and seen bases is needed for `mod_gate`/`inter` to generalize."
2. **Probe-identity loophole (`R ≈ H` can be a false equivalence):** If the probe only scores "pharyngealised at expected position" (`NDR01` §4) without verifying voiced alveolar fricative `[z]` identity, `H` could produce `[zˤ]` while `R` produces `[ðˤ]` or `[sˤ]` and both score `0.73`. Every cell in the reading table MUST require **both** pharyngealisation recall/FA **and** base-consonant identity.
3. **Parent modifier-sparsity asymmetry in `FULL` mode (subtle design flaw in `relational_shuffle.py`):** Because `build_once` deranges across the *combined* parent + Kabyle inventory, in `full` mode the 5 Kabyle emphatics (`zˤ, sˤ, tˤ, ðˤ, rˤ`) are permuted with parent consonants — meaning **5 frequent parent-language consonants inherit the `pharyngealised` modifier bit during 8,000-step pretraining**, whereas `H` and `R` parents *never* see `pharyngealised` active during pretraining. That breaks parent-level parity of the modifier lane (acceptable if `F` matches parent PER and is only used to prove the floor, but it must be audited in the report, and **all** emphatic pairs—not just `zˤ|z`—must be passed via `--pair` so `check()` enforces `marked_keeps_its_modifier == False` on every emphatic).
4. **`n = 1` parent/map variance:** One `R` parent tests one random derangement. If `R` lands at `0.50` vs `H = 0.73`, you cannot tell phonetic truth from map/seed luck.

#### B. Cheaper designs — what each licenses and does NOT license
| Design | Cost | What it DOES license | What it DOES NOT license |
|---|---|---|---|
| **1. `SCRAMBLED-ON-H` (acquisition-only derangement of Kabyle emphatics on existing `W2-HYBRID`)** | ~0.65 GPU-h | If it drops to the floor (`<0.20`) while `H` stays `0.73`, **decisively proves** `H`'s held-out gain requires the compositional `base + modifier` link (ruling out prompt/context/probe artefacts and mere `W2-HYBRID` pretraining) — largely substituting for `F-8K` if budget is tight. | Cannot separate *phonetic truth* of cores from *arbitrary relational structure* (since `W2-HYBRID` has true cores). |
| **2. Encoder-only re-pretraining (`R` / `F` encoder on frozen `W2-HYBRID` backbone, 2K–3K steps)** | ~1.5 GPU-h each | Cleanly isolates **encoder core truth** while holding the backbone's acoustic space fixed. If `R-enc` ties `H` (after verifying parent PER parity!), proves the encoder's core features need only be relational. | Does NOT rule out reliance on the *backbone's* `H`-pretrained internal geometry (where `[z]` is already close to `[s, ð]`). If `R-enc` fails, could be an encoder-only realignment ceiling. |
| **3. Short matched parents (`H-4K` vs `R-4K` vs `F-4K`, or `2K`)** | ~3.5–5 GPU-h total *(if `W2-HYBRID` 4K ckpt exists — SPECULATIVE)* | **Full, confound-free 3-way causal comparison** (identical pretraining steps, no co-adaptation confound) at half the GPU cost — *provided* `H-4K` itself already reproduces held-out `zˤ` (check in 0.6 GPU-h first!). | Only fails if modifier mechanics haven't matured by 4K steps (immediately visible in the 0.6 GPU-h `H-4K` check before training `R-4K`/`F-4K`). |
| **4. Held-out modifier / reverse composition (`qː` = donor core `q` + parent modifier `mod_long`)** | ~0.65 GPU-h | Tests the **symmetric half of composition**: `[newly acquired core] + [parent-trained modifier]` (whereas `zˤ` tests `[parent core] + [donor modifier]`). Zero new parent needed. | Does NOT replace `F`/`R` for separating phonetic truth from relational coding; blocked on a valid duration/gemination probe (`IDEA_INVENTORY.md`). |
| **5. `CONSISTENT`/`SCRAMBLED` map extensions on `W2-SHUF` (`NDR01` §5)** | ~1.5 GPU-h each | Only a one-way positive (`CONSISTENT` high + `SCRAMBLED` low proves composition without compositional pretraining). | **Not worth it** now: `CONSISTENT` low is completely uninterpretable due to the non-compositional `W2-SHUF` parent. |

#### C. Most diagnostic additional base + modifier holdouts (grounded in `upbn/encoder.py`)
1. **`tˤ` (voiceless alveolar stop, 99 tokens) or `rˤ` (alveolar trill/tap, 155 tokens)** held out while training the fricative emphatics `{ðˤ, zˤ, sˤ}` (and the remaining non-fricative):
   - *Lane tested:* **Cross-manner generalization of `self.modifier` + `self.mod_gate(core)`**. Note why `sˤ` (currently planned in `NEXT_STAGE_PLAN.md`) is a **weak** second holdout: `sˤ` differs from `zˤ` by a single voicing bit, sits right inside `{ðˤ, zˤ}`, and has only 42 eval tokens (validated medially only). `tˤ` and `rˤ` test whether pharyngealisation composes across manner classes where `mod_gate(core)` and acoustic cues genuinely shift. *(Precondition: validated `tˤ|t` or `rˤ|r` probe — SPECULATIVE whether already built.)*
2. **`ʕ` (voiced pharyngeal fricative, 368 tokens) held out while training `ħ` (420 tokens)** — AND **`q` (uvular stop, 444 tokens) held out while training `χ, ʁ` + `k`**:
   - *Lane tested:* **Pure `self.additive` core lane (NO modifier lane involved)**. `ʕ` tests single-bit voicing composition (`[new place: pharyngeal] + [parent voicing]`); `q` tests `[uvular place] + [stop manner]`. Comparing `zˤ`/`tˤ` (modifier lane) against `ʕ`/`q` (core lane) directly answers whether composition is an artefact of the explicit modifier lane or holds across the whole factorised encoder. *(Precondition: validated `ʕ` probe — SPECULATIVE; `q` probe exists.)*
3. **`qː` (geminate uvular stop) or `ħː` held out while training singleton `q`/`ħ`:**
   - *Lane tested:* **Reverse composition (`[donor core in self.additive] + [parent-trained mod_long in self.modifier]`)** and whether `mod_gate(core)` stays open on unseen cores. *(Blocked on quantity/duration instrument.)*

---

### 3. The Encoder (`upbn/encoder.py`)

Five concrete issues in `upbn/encoder.py` directly impact composition and verifiability — **none add inference modules**:

1. **Bug: Missing inverted dropout scaling on `inter` (lines 171–173):**
   `inter = inter * keep[..., None]` drops `inter` with `p = 0.3` during training without dividing by `(1 - p) = 0.7`. At inference time (`eval()`), the non-compositional interaction residual is **1.43× larger** than its training expectation, actively amplifying memorization over the compositional `core + mod` path.
   - *Fix:* Scale by `1.0 / (1.0 - self.cfg.interaction_dropout)` during training; and during 1,000-step acquisition, **freeze `inter_in` and `inter_out`** (or set `interaction_dropout = 0.7`) so the 4 seen emphatics cannot bypass `self.modifier` via the rank-32 MLP.
2. **Init/scale mismatch between `core`, `modifier`, and shared `mod_scale` before `front_norm` (lines 114–122, 168–170):**
   `self.additive` uses default Kaiming init (~0.22 RMS for ~10 active bits), while `self.modifier` is initialized at `std = 0.5` (`× sigmoid(2.0) ≈ 0.44` RMS — **2× the core RMS**!). When an untouched modifier bit (`pharyngealised`) turns on at acquisition, passing `core + mod` into `front_norm` (`LayerNorm`) shrinks `core` by `1 / sqrt(1 + ||mod||²/||core||²)` — risking loss of base consonant identity (`[z]` swamped by emphasis). Meanwhile, a single scalar `self.mod_scale` couples parent-trained `mod_long` to newly acquired `pharyngealised`.
   - *Fix (for any new parent):* Normalize `core` before gating/addition (`core_n = self.core_norm(core)`), initialize `modifier` rows with smaller std (`0.25`) or unit-RMS normalized rows, and make `mod_scale` per-modifier `nn.Parameter(torch.full((self.n_mod,), 0.35))`.
3. **Unbounded `mod_gate(core)` overfitting seen emphatic cores (lines 116–118, 169):**
   Because `x[..., a:b] == 0` on plain segments, `mod_gate` only gets gradient for the `pharyngealised` column on the 4 seen emphatic cores `{s, t, ð, r}` and can close on out-of-class cores (`tˤ`, `rˤ`, `dˤ`).
   - *Fix:* During acquisition, **freeze `mod_gate`** (zero new parent needed, keeps `sigmoid(2.0) ≈ 0.88` open for all cores); for a new parent, bound the gate around 1 (`(1.0 + 0.5 * torch.tanh(self.mod_gate(core_n))) * x[..., a:b]`) so a core can modulate amplitude in `[0.5, 1.5]` without ever gating off an unseen base.
4. **Local n-gram shortcuts in `ContextBlock` (lines 67–77, 179–180):**
   Two ConvNeXt blocks (`k=3, 5`, receptive field 7 segments) can encode Kabyle phonotactic cues instead of per-segment features, hurting host-text transfer.
   - *Fix:* During acquisition, test **freezing `ctx_blocks`** (or adding residual dropout on `h * self.res_scale`) so acquisition must write into `additive`/`modifier`.

**What result justifies trying each & matched control:**
- Do **not** train a new parent just for encoder tweaks yet. First run the inference-only causal ablations on `R10-HYBRID-XZ` (`NEXT_STAGE_PLAN.md` step 1):
  - If zeroing `inter` improves held-out `zˤ` or cross-manner `tˤ`/`rˤ` (or `||inter|| / ||core||` is large on seen emphatics) → test **freezing `inter` + fixing `1/(1-p)`** during acquisition (no new parent!).
  - If `mod_gate(core)` drops on `tˤ`/`rˤ` vs `{s, ð, z}` → test **freezing `mod_gate`** during acquisition (no new parent!).
  - If held-out `zˤ` works in Kabyle carriers but collapses in host-language carriers → test **freezing `ctx_blocks`** during acquisition (no new parent!).
  - Only if consonant-identity audit shows `zˤ` loses `[z]` voicing/place because `modifier` swamps `core` → justify `core_norm` + per-modifier `mod_scale` in the next parent.
- **Matched control:** Identical `W2-HYBRID` parent, identical seed(s) and rev-3 recipe without the freeze/fix, read on seen `q`/emphatics, held-out `zˤ` + cross-manner `tˤ`/`rˤ` (recall, twin FA, consonant identity), and host-text carriers.

---

### 4. Cross-Voice / Cross-Language Access

#### A. Corrected Invariance Objective: Clean Same-Speaker Contrastive-Delta (`invariance_delta3`)
The fatal error of `A3`/`A4` was matching *absolute* representations across speakers and teacher-forcing donor audio after a host prompt. Absolute `z` and `v` *must* differ across speakers (pitch, formants, timbre). What should transfer across voices is the **counterfactual phonetic shift** `Δz` caused by editing `k → q` while holding the speaker and audio history fixed.

**Precise formulation against `objective3.py`:**
- **Inputs (zero cross-speaker teacher forcing):**
  1. `batch_d`, `twin_pack_d`: donor contrast batch containing marked phone `m` (e.g. `q`) and its plain twin `p` (`k`), with **genuine donor voice prompt and donor audio history**.
  2. `batch_h`, `marked_pack_h`: host replay batch containing plain phone `p` (`k`) in host-language recordings, and a counterfactual text pack replacing `p → m` (`k → q`), with **genuine host voice prompt and host audio history**.
- **Space & positions:** Backbone conditioning state `z` (`_backbone_z`), restricted to the top-fraction edited frames `sel_d`, `sel_h` selected by `frame_selection(z_m, z_p, mask, frame_frac)` (e.g. `frame_frac = 0.15`, activated after a 200-step warmup once `q` is localized so `sel_h` tracks the edited phone rather than noise).
- **Exact computation & detachments:**
  1. **No gradient into text encoder:** Compute `emb_d_m = enc(batch_d["pack"]).detach()`, `emb_d_p = enc(twin_pack_d).detach()` (under shared `rng_snapshot`/`rng_restore`), and similarly `emb_h_p = enc(batch_h["pack"]).detach()`, `emb_h_m = enc(marked_pack_h).detach()` (shared RNG).
  2. **Detached donor reference shift (no donor degradation):** Under `torch.no_grad()` and shared `body_rng`, run `assemble` + `_backbone_z` on `(batch_d, emb_d_m)` → `z_d_m` and `(batch_d, emb_d_p)` → `z_d_p` (same `donor_voice`, same `donor_history`). Compute `sel_d = frame_selection(z_d_m, z_d_p, mask_d, frame_frac)` and per-contrast-pair mean shift (smoothed across steps with an EMA buffer `decay = 0.9` to avoid mini-batch variance):
     $$\mu_{\Delta z}^{(c)} = \text{EMA}\!\left(\text{mean}_{(b,t) \in \text{sel}_d^{(c)}}\big(z_{d,m}[b,t] - z_{d,p}[b,t]\big)\right) \quad \text{(fully detached).}$$
  3. **Host counterfactual shift (protects host voice & plain `k`):** Under shared `body_rng`, run `assemble` + `_backbone_z` on `(batch_h, emb_h_p)` → `z_h_p` and `(batch_h, emb_h_m)` → `z_h_m` (same `host_voice`, same `host_history`, `keep_text = keep_voice = True`). Compute `sel_h = frame_selection(z_h_m, z_h_p, mask_h, frame_frac)`. **Detach `z_h_p`** so only the counterfactual marked branch moves:
     $$\Delta z_h[b,t] = z_{h,m}[b,t] - z_{h,p}[b,t].\text{detach}()$$
  4. **Loss (scale-normalized MSE in `z`-space, weight `w_inv` e.g. `0.2–0.5`):**
     $$\mathcal{L}_{\text{inv-}\Delta z} = \frac{1}{|\text{sel}_h|} \sum_{(b,t) \in \text{sel}_h} \frac{\|\Delta z_h[b,t] - \mu_{\Delta z}^{(c)}\|_2^2}{\|\mu_{\Delta z}^{(c)}\|_2^2 + 10^{-6}}$$
  5. **Optional velocity-space check (shared `noise, t`):** Because `z_h_p` is detached, `z_h_m` retains the host speaker's base state. If you also want gradient into `flow_net` on host timbres, add a small bounded hinge on `sel_h` using `target_h = normalized_h[sel_h]`, shared `noise = torch.randn_like(target_h)`, `t = model.flow.sample_t(target_h)`, via `flow_diag_frames`: `e_p = flow_diag_frames(model, z_h_p[sel_h].detach(), target_h, noise, t).detach()`, `e_m = flow_diag_frames(model, z_h_m[sel_h], target_h, noise, t)`, `L_v = F.relu(m_h - (e_m - e_p)).mean()` (only *together* with $\mathcal{L}_{\text{inv-}\Delta z}$ so `z_h_m` moves specifically toward uvular `q`, never toward garbage!).
  *(SPECULATIVE note on prefix ordering: if `assemble()` places `voice` before `text_emb`, the exact same detached-delta matching can also be applied at the edited text-token positions before audio history starts, giving exact token-to-token alignment with zero pooling error.)*
- **Matched control:** Identical parent, seed, and rev-3 recipe drawing the exact same `batch_h` (so replay/RNG streams are untouched, avoiding the rev-2 defect) with `w_inv = 0.0`, evaluated through `access_gate.py` (with real-speech `drift` calibration, speaker similarity gate, and reference donor check).

#### B. Comparison with (a) Local Symmetric Counterfactual Flow and (b) Timbre-Perturbed Donor Consolidation
| Criterion | `invariance_delta3` ($\Delta z$) | (a) Local Symmetric Counterfactual Flow (L1 $\Delta$FM / local `contrast_terms3`) | (b) Timbre-Perturbed Donor Data (matched-pair NANSY / probe-verified VC) |
|---|---|---|---|
| **Trains `flow_net` on non-donor timbres for `q`?** | Weakly / indirectly (only via `z`, unless combined with host-side `L_v`; no ground-truth host `q` latents) | **No** (both directions still supervise donor timbres; host-side `k→q` repulsion only says what `q` is *not*) | **Yes — directly!** Physically consistent `(perturbed_voice, kab_text) → perturbed_audio_with_q` trains `enc + backbone + flow_net` end-to-end |
| **Risk of speaker-similarity collapse** | Low (`z_h_p` detached; zero speaker mismatch) | None (never changes speaker) | Zero by construction (identical perturbation applied to prompt AND target) |
| **Risk of destroying `q` acoustics** | Low (donor side detached) | Low if localized (`frame_frac > 0`) & warmed up on `k→q` | Moderate if formant warp is too strong (>10–15%) — **must pre-screen with `q` probe + F2 check** |
| **Engineering risk** | Moderate (new trainer code + EMA buffer + host `k`-mining) | Low (small edit to `contrast_terms3`) | **Very low** (offline CPU audio augmentation + unmodified `acquire3.py`) |
| **Primary blind spot** | Assumes `Δz` is approximately linear/context-invariant across speakers | Solves contrast sharpness/FA, **not** cross-voice access | Pitch/formant/EQ perturbation may not span full prosodic/phonotactic distance to host languages |

#### C. Which to run FIRST with 2–3 GPU-hours, and what falsifies it
- **Run FIRST: (b) Matched-pair NANSY-style timbre-perturbed donor consolidation** (pitch shift ±2–4 semitones, mild formant warp ±6–8%, gentle spectral tilt/EQ applied *identically* to prompt and target, pre-screened so donor `q` probe recall drops `< 0.05` and F2 lowering stays intact) — **strictly AFTER computing `access_gate.py`'s real-speech `drift` and speaker-similarity baselines on CPU/inference**.
- **Why (b) first:** `RECLASSIFICATION.md` §5 indicates `q` relies heavily on `flow_net`, and (b) is the *only* method that gives `flow_net` genuine non-Kabyle-timbre `q` targets with zero new trainer bugs, costing ~1.5–2.0 GPU-h (1K arm + matched unperturbed rev-3 control + reuse/access-gate eval). Run (a) only if plain-twin false alarms become a bottleneck; run `invariance_delta3` if (b) fails.
- **Falsification criteria for (b):**
  1. *Pre-training (0 GPU-h):* Perturbed donor `q` probe recall falls `> 0.10` or F2 dip collapses (augmentation corrupts uvularity).
  2. *Post-training (`access_gate.py`):* Status is `DONOR_DEGRADED` (donor net drop `> 0.10`), `INCONCLUSIVE` (speaker similarity fails `to_host_prompt < 0.25` or margin `< 0.05`, or plain FA `> 0.20`), or remains `REDUCED` with paired host-voice `(recall − FA)` gain `<= +0.05` (95% CI covering 0) vs the unperturbed control. Falsification here proves narrow donor-timbre coverage in `flow_net` is *not* the bottleneck, shifting focus directly to `invariance_delta3` + `--freeze-modules speaker_proj_weight`.

---

### 5. Targeted 3–6 Line Proposals (and What NOT to Fund Now)

1. **Corrected REPA / sub-frame phonetic supervision (non-probe target, e.g. WavLM/XLS-R or articulatory BCE):**
   - *Hypothesis:* Supervising backbone layer-12 states to predict frozen SSL features (disjoint from OmniASR) or frame-aligned UPB articulatory attributes forces linearly disentangled phonetic axes, boosting held-out composition.
   - *Implementation & Control:* Add a training-only `nn.Linear(d_model, d_target)` head inside `native_loss3` (removed at inference) with RNG-parity fix (`ZEROCHECK = EQUAL` vs `repa_weight = 0.0` control on identical rev-3 acquisition).
   - *Acceptance & Failure:* Held-out `zˤ`/`tˤ` recall `>= +0.10` over control with twin FA `<= 0.06`, seen `q` net `>= -0.03`, preservation within `±0.02`. Null result means flow matching + `hybrid_v3` already captures sufficient phonetic geometry (or 80 ms frame alignment limits benefit).
   - *Cost & Verdict:* ~1.5–2.0 GPU-h (acquisition) / 4+ h (parent). **DO NOT SPEND BUDGET NOW** — premature before localizing the composition mechanism and already null on 2K seen PER.

2. **Multi-donor acquisition (Kabyle + Arabic for shared `q`, `ħ`, emphatics):**
   - *Hypothesis:* Jointly acquiring `q` and emphatics from two acoustically/typologically distinct donors breaks single-donor voice/phonotactic binding and raises host-voice access.
   - *Implementation & Control:* Register `ar` via `add_language`, mix `kab` + admitted `ar` 50/50 inside `--donor-manifest` at fixed 1,000 steps (`--donor-share 0.5`), matched against 1,000-step `kab`-only control, read via `access_gate.py`.
   - *Acceptance & Failure:* Host-voice `q` net improves `>= +0.15` over single-donor (or reaches `ACCESSIBLE`) with twin FA `<= 0.06`, donor drop `<= 0.10`, passing speaker similarity, preservation `<= +0.02`. Failure while succeeding on both `kab` and `ar` voices proves per-donor voice memorization rather than speaker invariance.
   - *Cost & Verdict:* ~1.5–2.0 GPU-h. **CONDITIONAL — DO NOT START until the admitted Arabic manifest exists** (`IDEA_INVENTORY.md` flags it as blocked); high priority once ready (and Arabic speech is needed immediately on CPU for `access_gate.py` `drift`).

3. **Function-space preservation (`anchor_terms`) & cumulative multi-language acquisition:**
   - *Hypothesis:* Anchoring replay `z` and `out_eos` (plus optional `flow_diag` velocity MSE on replay rows) prevents cumulative drift and EOS degradation across sequential acquisitions (`parent → kab → donor2`).
   - *Implementation & Control:* Run existing `--anchor-z-weight 0.5 --anchor-eos-weight 0.5` in `acquire3.py` (optionally +4-line replay velocity anchor) across 2 sequential stages vs unanchored (`0.0`) control.
   - *Acceptance & Failure:* Stage-1 `q`/`zˤ` net retains `>= 90%` (FA `<= 0.06`), stage-2 new contrast net `>= 0.50` (FA `<= 0.06`), parent preservation `<= +0.015`, no EOS cap rise. If stage-2 acquisition drops, anchor over-constrains shared subspaces; if preservation still drifts, drift sits in `flow_net` (needs velocity anchor).
   - *Cost & Verdict:* ~2.0–2.5 GPU-h. **DO NOT SPEND BUDGET NOW** — rev-3 1-stage drift is within noise (`−0.02..+0.03`), EOS refit is cheaper, and stage-2 awaits an admitted second donor.

4. **On-policy guidance distillation (single-pass CFG=2):**
   - *Hypothesis:* Distilling 2-branch CFG=2 velocity into a single conditional pass (`distill_cfg_coef=2.0`) recovers `cfg=2` recall and Xhosa completeness at 1× compute with zero extra modules.
   - *Implementation & Control:* 500–1,000 post-acquisition steps matching `v(z_cond)` to detached `v_uncond + 2(v_cond - v_uncond)` (shared `noise, t`) on replay + donor rows, vs the same checkpoint at `cfg=1` (floor) and `cfg=2` (ceiling).
   - *Acceptance & Failure:* At `cfg=1`, `q`/`zˤ` net within `−0.05` of `cfg=2` (FA `<= 0.06`), preservation (incl. Xhosa deletions) within `+0.015` of `cfg=2`, EOS caps `<= cfg=2`. Failure indicates exposure bias requiring on-policy free-running rollouts.
   - *Cost & Verdict:* ~1.5–2.0 GPU-h. **DO NOT SPEND BUDGET NOW** — pure serving optimization; defer until acquisition/composition/EOS recipes freeze.

5. **Minimal language calibration (training ONLY the 16-param `lang_film.w[new_id]` row):**
   - *Hypothesis:* Training only `lang_film.w[new_id]` adapts realization/prosody for a new language with *covered* phones at mathematically zero preservation cost (`add_language` leaves old rows bit-identical).
   - *Implementation & Control:* `enc.add_language(lang)` + `--scope encoder` freezing all tensors except `lang_film.w[new_id]` (`lang_dropout=0.0` on new rows, 500–1K steps, no replay needed) vs `lang_id=null` (0-shot) and full `--scope encoder`.
   - *Acceptance & Failure:* New-language PER drops `>= 0.03` vs `null` with exact `0.000` parent preservation delta (and non-degraded twin FA). Null gain indicates rank-16 FiLM at `front_norm` is under-utilized (likely due to `lang_dropout=0.4` in parent pretraining).
   - *Cost & Verdict:* ~0.5 GPU-h. **DO NOT SPEND BUDGET NOW** — irrelevant on Kabyle (new phones dominate, and language id was already measured irrelevant for `q`). Save for a covered-phone onboarding test later.

6. **EOS head refit (D1-style refit of the 1,025-param `out_eos` head on free-running states):**
   - *Hypothesis:* Post-continuation frame caps (occurring in replay-only too, with complete speech + non-speech tail) stem from `out_eos` calibration shift between teacher-forced and free-running `z` states, fixable without touching acoustics.
   - *Implementation & Control:* Dump free-running `z` trajectories + exact stop-rule labels (already prepared), refit only `out_eos` (`--scope selective --selective-modules out_eos`, zero transformer layers) on 2 arms vs pre-refit AND vs a 1-param threshold/bias shift (`threshold = -3` tuned on a disjoint split).
   - *Acceptance & Failure:* Frame caps drop `>= 75%` (to `<= 3%`), `eos/truncation_check.py` trailing deletions `<= +0.01`, `q`/`zˤ` recall & twin FA unchanged (`|Δ| <= 0.02`), preservation intact. Failure means the EOS cue is absent from `z`, implicating trimmed-target parents (`W2T`) or history noise.
   - *Cost & Verdict:* ~1.5–2.0 GPU-h. **YES — RUN NOW.** Highest-leverage infrastructure fix across every arm.

7. **Efficient shared-backbone inference (`2×4→3` schedule / step reduction):**
   - *Hypothesis:* Adaptive guidance/step schedules cut inference compute by 25–50% on rev-3 acquired backbones without hurting acquired short consonants (`q`, `zˤ`) or echo rate.
   - *Implementation & Control:* Inference-only sweep on an existing rev-3 acquired checkpoint vs full `cfg=2` schedule on identical eval seeds.
   - *Acceptance & Failure:* `>= 25%` latency/FLOP reduction with `q`/`zˤ` net within `−0.03` (FA `<= 0.06`), preservation within `+0.015`, no echo/cap regression. Failure shows sharp acquired bursts depend on late/guided steps (justifying CFG distillation later).
   - *Cost & Verdict:* ~0.5–0.8 GPU-h. **DO NOT SPEND BUDGET NOW** — engineering optimization, not a scientific gate.

**Summary — DO NOT spend budget now on:** (1) REPA/sub-frame supervision, (3) 1-stage anchor / premature cumulative chains, (4) CFG distillation, (5) minimal `lang_film` calibration on Kabyle, (7) inference-schedule sweeps — and defer (2) multi-donor until the admitted Arabic manifest is verified.

---

### 6. Priority Plan (~20 GPU-Hours: Tonight & Tomorrow)

*(Assumes today's running `H`/`flat`/`shuffled` seed 2–3 replications finish on existing budget; note atomic with analogical row is already measured at `0.27`, so we do not repeat it.)*

#### Phase 0 — Mandatory CPU Gates (TONIGHT, 0 GPU-h; run before launching new GPU jobs)
1. **Consonant identity + leak audit on existing `R10-HYBRID-XZ` audio** (`NEXT_STAGE_PLAN.md` step 0): confirm realised `zˤ` is a voiced alveolar fricative `[z]` (not `[ðˤ]`/`[sˤ]`/vowel backing) and check kept training audio for leaked emphatic `z`.
2. **`shuffle_audit.py audit`**: complete the NDR-01 table so running replications are reported cleanly.
3. **`access_gate.py` measurement prerequisites**: calibrate probe `drift` on real host-condition speech (e.g. real native Arabic `q`/`ħ` and host-language `k` — *SPECULATIVE whether real Arabic audio is already local*) and compute speaker-similarity baselines (`to_host_prompt` vs `to_donor_speakers`) on existing rev-3 `A4K`/`R10-HYBRID` generations.
4. **CPU pre-screen of matched-pair NANSY perturbation** (pitch ±2–4 st, formant ±6–8%, mild EQ) on Kabyle donor audio: verify `q` probe recall drop `< 0.05` and F2 dip intact.

#### Phase 1 — Cheap Causal Falsifiers + EOS Fix (TONIGHT, ~3.8 GPU-h across 2 GPUs)
- **Step 1 (Machine A, ~1.0 GPU-h): Inference-only causal ablations on `R10-HYBRID-XZ`** (zero modifier lane of `zˤ`, zero `inter`, inspect `mod_gate(z)` vs `{s, t, ð, r}`, pseudo-emphatics `dˤ`/`lˤ`, host-text carriers without other emphatics).
  - *Branch:* **If** zeroing the modifier lane does **NOT** collapse `zˤ` recall → **STOP** all composition parents/holdouts and diagnose the artefact. **Else** proceed to Step 2.
- **Step 2 (Machine A, ~1.3 GPU-h): Two 0.65 GPU-h arms on existing `W2-HYBRID` (zero new parents):**
  - **2a: `SCRAMBLED-ON-H`** (derange the 5 Kabyle emphatics away from their plain bases and pharyngeal bit on `W2-HYBRID`). *Branch:* **If** held-out `zˤ` stays `> 0.35` → **STOP** composition claim (leak/artefact). **If** it drops to floor (`< 0.20`) → compositional `base + modifier` dependence is confirmed!
  - **2b: Second diagnostic holdout** — **`ʕ` (core-lane voicing, 368 tokens, `ħ` trained)** or **`q` (core-lane place+manner, 444 tokens)** if `tˤ`/`rˤ` probes are not yet validated; or **`tˤ`/`rˤ` (cross-manner modifier lane)** if validated.
- **Step 3 (Machine B, ~1.5 GPU-h): EOS head refit** (D1-style `out_eos` refit on free-running states for 2 rev-3 arms, compared against a disjoint-split 1-param bias/threshold `-3` baseline, with `eos/truncation_check.py` + recall/preservation check).
  - *Branch:* **If** caps drop `>= 75%` cleanly → make EOS refit the standard final step of every arm. **Else** reserve 3.5 GPU-h in Phase 3 for `W2T` trimmed-target parent verification.

*(~16.2 GPU-h remaining after Phase 1.)*

#### Phase 2 — Decisive Composition Control & Cross-Voice Pilot (TOMORROW MORNING, ~7.5–11.5 GPU-h across 2 GPUs)
- **Step 4 (Machine A — Composition, conditional on Step 1, Step 2a, and today's `H` replications passing):**
  - *Check first:* Does a **4,000-step checkpoint of `W2-HYBRID`** exist? *(SPECULATIVE)*
    - **If YES:** Test `H-4K` held-out `zˤ` (0.6 GPU-h). If `H-4K >= 0.60`, train matched **`R-4K` + `F-4K`** (3.6 GPU-h) + seen/held-out arms & readouts (2.0 GPU-h) = **6.2 GPU-h total** for the complete 3-way proof (`H vs R vs F`)!
    - **If NO (must match 8K `W2-HYBRID`):** Train **`R-8K` (RELATIONAL parent, 3.5 GPU-h) + seen/held-out `zˤ` arms & readouts (1.3 GPU-h) = 4.8 GPU-h FIRST** (with `z` consonant-identity check!).
      - *Branch on `R-8K`:*
        - **If `R-8K` ≈ `H` (`>= 0.55`, `[z]` identity confirmed):** Spend **4.8 GPU-h** on **`F-8K` (FULL parent + arms)** to lock down the complete publication-grade 3-way proof (`H ≈ R >> F`).
        - **If `R-8K` is at the floor (`< 0.25`)** *(and Step 2a `SCRAMBLED-ON-H` was already at floor)*: **Do NOT spend 4.8 GPU-h on `F-8K`** (which is redundant once both `R-8K` and `SCRAMBLED-ON-H` are at floor); instead spend **~1.5 GPU-h** on an **encoder-only `R` realignment on frozen `W2-HYBRID` backbone** to separate `mod_gate`/core-cluster interpolation from backbone acoustic priors.
- **Step 5 (Machine B — Cross-Voice Access, ~3.0 GPU-h, gated by Phase 0 `access_gate.py` calibration):**
  - **5a (~1.5 GPU-h):** **Matched-pair NANSY timbre-perturbed donor consolidation** on `W2-HYBRID` (1K steps + reuse panel + `access_gate.py` readout, vs matched unperturbed rev-3 arm).
  - *Branch on 5a:*
    - **If** host-voice `q` net gains `>= +0.15` (passing speaker similarity & donor floor): Spend **1.5 GPU-h** replicating on seed 2 + testing `--freeze-modules speaker_proj_weight`.
    - **If** 5a is falsified (`REDUCED`, host gain `< +0.05` despite passing speaker similarity): Spend **1.5 GPU-h** running **5b: corrected `invariance_delta3` (`Δz` matching, detached `enc`/`z_h_p`/`μ_Δz`) + `--freeze-modules speaker_proj_weight`**.

#### Phase 3 — Targeted Follow-Through with Remaining Reserve (~4.5–8.5 GPU-h depending on Step 4 branch)
- **Step 6 (~1.5 GPU-h):** Whichever second holdout was NOT run in Step 2b (pair **cross-manner modifier `tˤ`/`rˤ`** with **core-lane `ʕ`/`q`**) on both `H` and `R`, establishing whether composition is modifier-lane-only or general.
- **Step 7 (~1.5–2.0 GPU-h):**
  - **If** Step 1 showed `inter`/`mod_gate`/`ctx_blocks` hurting held-out or host-text transfer → run the matched acquisition-time freeze + `1/(1-p)` fix on `W2-HYBRID`.
  - **If** the admitted Arabic manifest becomes ready and Step 5 still shows a donor–host gap → run **multi-donor `kab + ar` acquisition** (~1.8 GPU-h).
  - **If** Step 5a or 5b succeeded → replicate on a second seed + check `zˤ` cross-voice reuse (~1.5 GPU-h).

#### What to STOP doing immediately
1. **STOP running any cross-voice training variants** until `access_gate.py`'s real-speech `drift` calibration and speaker-similarity readout are computed.
2. **STOP training further arms or map extensions (`CONSISTENT`/`SCRAMBLED`) on the defective `W2-SHUF` parent** — `SCRAMBLED-ON-H` + `R` parent strictly supersede it.
3. **STOP running low-leverage sweeps:** seen-language PER comparisons, 1-stage anchor-only runs, history-noise/2,000-step/voice-dropout micro-variants, REPA on seen PER, CFG distillation, `2×4→3` inference sweeps, and `lang_film`-only calibration on Kabyle.
4. **STOP using `sˤ` as your decisive second holdout** when `tˤ`/`rˤ` (cross-manner) and `ʕ`/`q` (core-lane) are far more diagnostic and higher-powered.
5. **STOP using single-scalar global weight interpolation** across encoder + backbone simultaneously.
