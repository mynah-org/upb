I confirm I can see the `END OF INPUT` marker and all 3 inlined files (`reviews/20261223_mac_research/AVP_FSM_DESIGN.md`, `reviews/20261223_mac_research/avp_tracker.py`, `reviews/20261223_mac_research/NEUTTS_DEEPENING.md`).

**Review posture:** Independent, read-only scientific/design audit. **No GO granted** for training, latent-scorer building, or serving integration. Claims are tagged `MEASURED` (from inlined files/prompt context), `INFERENCE` (deduced directly from code/math), or `HYPOTHESIS` (empirical prediction requiring DGX measurement).

---

### Q1 — Design Attack (AVP-FSM vs Soft DP on Real Posteriors)

#### 1. Prototype audit: `avp_tracker.py` does not implement the design it claims
* **Not a DP cursor (`MEASURED` from `avp_tracker.py`):** Despite claiming "monotonic DP cursor / monotonic DP tracker," `track()` has zero dynamic programming. It is a greedy single-index (`j`) hysteresis counter with irreversible `j += 1`.
* **Fail-closed completion gates are vacuous (`MEASURED` from `avp_tracker.py`):**
  1. `llr_f += _logsumexp(list(logp.values()))` equals `0.0` for any normalized log-posterior (it is *not* an unconstrained free-decoding likelihood).
  2. The final contrastive gate `(llr_t - (llr_f - llr_t * 0)) > -1e18` is an unreachable no-op (`LOW_CONTRASTIVE_MARGIN` is effectively dead code).
  3. `cov >= cfg.c_min` is always true whenever `j >= L`, because `j` only increments immediately after `verified.append(cur)` (`cov == 1.0` identically).
  4. `cfg.tau_term` and `cfg.allow_skip` are declared in `TrackerConfig` and never used.
  5. `llr_t` accumulates `logp[target[j]]` on every non-frozen frame—including boundary-lag frames where `target[j-1]` is still sounding after `j` prematurely advanced on frame 2 of a 4-frame phone (`INFERENCE` from `track()`).
* **Toy synthetic validation (`MEASURED` from `avp_tracker.py`):** The 9 scenarios use an 8-class alphabet (`6 phones + blank + sil`), 320 ms/phone (`per_phone=4`), `p=0.905` (`margin = 3.8` nats), zero coarticulation, zero fast phones, zero CTC blanks, and zero allophonic variation. Passing 9/9 verifies Python control flow, not tracking semantics.

#### 2. Where AVP-FSM deadlocks or false-completes on REAL posteriors (`INFERENCE` / `HYPOTHESIS`)
* **Deadlock A — Short-phone starvation (`confirm_frames=2` = 160 ms):** At 12.5 fps (80 ms/frame), stops, flaps (`/ɾ/` 20–40 ms), unstressed vowels (`/ə, ɪ/` 40–70 ms), and fast consonant clusters occupy 0.3–1.2 frames. Requiring 2 consecutive positive-margin frames guarantees `STALLED_AT` on healthy normal/fast speech. Even with `confirm_frames=1`, a phone straddling a frame boundary splits probability mass across two phones and fails `margin > tau_adv`.
* **Deadlock B — Canonical IPA vs natural allophony/reduction:** A target-blind acoustic scorer truthfully predicts the *realized* phone (flap, glottal stop, nasalized vowel, elided schwa), not the canonical IPA target. With hard exact-key lookup `logp.get(cur)` and no skip/confusion model, one reduced consonant deadlocks the rest of the utterance.
* **Deadlock C — `blank` exclusion breaks CTC posteriors:** `rival_k` excludes `"blank"` and `frozen` ignores `"blank"`. On CTC-like spiky posteriors where `p(blank)=0.96`, entropy is *low* (`< h_max`), so frames are not frozen: either every blank frame increments `stall_run` into false `STALLED_AT`, or residual noise (`p(cur)=0.01` vs `p(rival)=0.005`, `margin=0.69 > 0.5`) triggers **false advance on pure blank frames** because absolute posterior `p(cur)` is never checked!
* **Deadlock/Hang D — `frozen` resets `stall_run` and `repeat_run` to 0:**
  * If a model emits intermittent high-entropy garble (`ent > h_max` every 3–4 frames), `stall_run` repeatedly resets to 0 and never triggers `SUSPECT_OMISSION`—hanging until `CAP_TRUNCATED`.
  * If a model truncates the last 2 phones and emits trailing silence, `frozen` keeps the tracker in `PAUSE_INTERNAL` indefinitely (`SUSPECT_OMISSION` never fires). If serving suppresses EOS until `TERMINAL_VERIFIED`, every unrecoverable truncation runs all the way to `max_frames`.
* **False-complete A — Blindness to post-terminal hallucination (`pv` late stops):** Once `j >= L`, `track()` hits `if j >= L: emit("TERMINAL_VERIFIED"); continue` and ignores all remaining frames. A model that finishes the text and then hallucinates 10 seconds of garble or repeats the last word still gets `COMPLETE`.
* **False-complete B — Adjacent identical phones / sustained vowels:** If `target[j] == target[j-1]` (geminates, cross-word sandhi), 4 frames of a single sustained phone satisfy `confirm_frames=2` twice, advancing through two units on one acoustic segment.

#### 3. Hard evidence-gated FSM vs Soft DP (forward filter) + Bayes decision
* **Verdict (`INFERENCE`):** Separate greedy stall/repeat budgets are the **wrong** uncertainty semantics. They force irreversible point commitments (`j += 1`), couple 7 fragile thresholds (`tau_adv, tau_sil, h_max, w_stall, w_repeat, confirm_frames, c_min`) nonlinearly across speaking rates, and fail catastrophically on a single missed/short phone.
* **Superior formulation — Causal Soft DP (HMM forward filter) + competing free loop:**
  * Maintain posterior $\alpha_t(s) = P(S_t = s \mid y_{1:t}, \text{target})$ over states $s \in \{\text{emit}_j, \text{sil}_j\}_{j=0}^{L-1} \cup \{s_{\text{term\_sil}}, s_{\text{post\_extra}}\}$, with calibrated stay, step-1, and penalized step-2 (skip) transitions.
  * Run a parallel unconstrained **free phone-loop** (or bigram) forward pass to get the true competing log-evidence $\log P(y_{1:t} \mid \mathcal{H}_{\text{free}})$.
  * **Completion as thresholded Bayes decision:** Trigger `COMPLETE` iff:
    1. $P(S_t = s_{\text{term\_sil}} \mid y_{1:t}) \ge 1 - \delta$ (notice: post-terminal babble moves mass into $s_{\text{post\_extra}}$, preventing `pv` false-completes!),
    2. Speech-normalized Bayes factor $\frac{1}{T_{\text{speech}}}(\log P(y_{1:t} \mid \mathcal{H}_{\text{target}}) - \log P(y_{1:t} \mid \mathcal{H}_{\text{free}})) > \tau_{\text{LLR}}$, and
    3. Expected skip fraction $\mathbb{E}[\#\text{skips} \mid y_{1:t}] / L \le \epsilon_{\text{skip}}$.
  * Stall/repeat/anomaly remain clean online diagnostics derived from $\mathbb{E}[j_t]$ velocity, mass persistence on $\text{emit}_{j-1}$, and local LLR drop—without breaking the alignment state.
* **Cost comparison at 12.5 fps (`INFERENCE`):**
  * **Greedy AVP-FSM:** ~10 scalars/stream; $O(V)$ per frame for entropy + rival max (~500 FLOPs for $V=120$).
  * **Soft DP:** For max 30 s utterance ($L \approx 450$ phones, $2L = 900$ states; or $L \approx 80$ nuclei): memory is **0.6–3.6 KB/stream**; per-frame compute with 3–4 transitions/state is $\sim 10L \approx 4.5\text{ kFLOPs/frame}$ ($56\text{ kFLOPs/s}$, microseconds on CPU).
  * Compare against a small latent classifier (~50–150 kFLOPs/frame) and Pocket-TTS's 100M-param backbone (~200 MFLOPs/frame). Soft DP is **<0.003% of backbone compute**. There is zero computational reason to sacrifice probabilistic alignment for a greedy FSM.

---

### Q2 — Granularity & Minimum Temporal Resolution

* **Is phone-level verification identifiable at 12.5 fps (80 ms/frame)? (`INFERENCE` / `HYPOTHESIS`)**
  * **As a 1-phone-per-frame classifier at 12.5 fps: NO.** Normal speech runs 10–15 phones/s (67–100 ms/phone); fast speech runs 15–20 phones/s (50–67 ms/phone). Short stops, flaps, and consonant clusters span 20–60 ms (0.25–0.75 frames). A 1-of-$V$ categorical head at 12.5 fps is strictly **under-sampled**: CTC cannot even emit $M$ phones in $<M$ frames, nor consecutive identical phones in $<2$ frames, and frame-straddling phones dilute posterior margins.
  * **Does the information exist in Mimi latents? (`HYPOTHESIS`, testable):** Mimi's 32-dim @ 12.5 fps latents *do* reconstruct intelligible rapid stops and clusters through Mimi's decoder, meaning sub-frame phonetic information is encoded across adjacent latent vectors—it simply cannot be read out cleanly as a single 1-of-$V$ phone label per 80 ms frame.
* **Does `AVP_FSM_DESIGN.md` silently degrade to word-level?**
  * Partly—more precisely, at 12.5 fps without upsampling, it degrades to **salient-landmark (syllable-nucleus + strong continuant) tracking**, NOT flat word-level (`INFERENCE`).
  * **Crucial distinction:** Syllable-nucleus tracking *does* catch multi-syllable truncation and dropped final words/syllables (like UPB's `MEASURED` `pt` median `-13.9 frames` $\approx 1.11\text{ s}$), which is strictly sharper than word-level alone. However, it is **blind to dropped final coda consonants** (e.g., `/s, t, d/` in plural/past-tense morphology) unless coda obstruents are tracked at higher temporal resolution.
  * Also note: `avp_tracker.py` does *not* implement the hierarchical word+nucleus cursor recommended in `AVP_FSM_DESIGN.md`; it implements a flat phone cursor (`MEASURED`).
* **Quantified minimum temporal resolution by task (`INFERENCE` / `HYPOTHESIS`):**
  1. **Syllable-nucleus / coarse word-completion verification:** **12.5 fps (80 ms)** directly on causal windows of 32-dim Mimi latents is sufficient (syllables run 4–7 Hz, 140–250 ms = 1.8–3.1 frames).
  2. **Broad phonetic manner / landmark verification (nuclei + sibilants + nasals + stops):** **25 fps (40 ms)** — achievable via a 2× temporal upsampling head on causal 32-dim latent windows (predicting 2 sub-frame distributions per Mimi step, zero Mimi waveform decoding needed).
  3. **Full phone-level verification & accurate phone boundaries:** **50 fps (20 ms)** minimum (standard for MFA/HuBERT/WavLM CTC aligners, and matching NeuTTS Mini 1's own `RES = 0.02 s` grid, `MEASURED-from-code`). Achievable either via a **4× causal latent-to-50Hz upsampling head** (cheap, causal, ~1-frame = 80 ms Mimi-encoder lag) or decoded-audio ASR encoder features (expensive, adds Mimi decoder + ASR lookahead latency, unsuitable for tight online serving).

---

### Q3 — NeuTTS Transfer Boundary (Declared DUR vs Verification vs Hybrid)

* **What Mini 1 actually buys and pays (`MEASURED-from-code` in `NEUTTS_DEEPENING.md`):**
  * Mini 1 samples `DUR(d)` in `STRESS` *before any word frame* and commits `end = start + d*RES` irreversibly; `END` is forced at that slot, and `EOS` is mask-blocked until `done == n_units` (§1.2–1.3, §4.4).
  * This structurally prevents symbolic early EOS and guarantees termination within frame/stream caps, **at the cost of total acoustic blindness**: silence, omissions, repetitions, or garbage inside a slot still trigger forced `END` with `violations = 0` and pollute the KV cache (§4.1–4.4).
* **Attack on the "Declared DUR + online acoustic DUR-revision" hybrid (`INFERENCE` / `HYPOTHESIS`):**
  * **KV-cache OOD poisoning:** In an interleaved event-token stream, `DUR(25)` in the KV cache tells the backbone "exactly ~6 frames remain before `END`." If an external acoustic verifier detects a stall and overrides the grammar to keep generating frames 7, 8, 9 without revising the KV cache, the backbone enters an **out-of-distribution state** never seen in aligned training—likely inducing silence or collapse.
  * Conversely, rewinding the KV cache to `START` to resample a larger `DUR` breaks streaming latency and multiplies compute; adding a `REVISE_DUR` token requires synthetic failure-recovery training data and complicates the objective.
  * **Exposure bias from early commitment (`HYPOTHESIS`, high prior):** Committing a discrete word duration *before* generating any acoustics forces the flow head to stretch/compress speech to fit sampling errors, injecting timing-error exposure directly into the shared KV cache.
  * **Architectural mismatch with UPB:** UPB already tracks content-plan completion internally under teacher forcing (`MEASURED`, sec.71b: insertions/warp tracked exactly; missing terminal content suppresses EOS by ~`-10` logits) without event tokens, operates on universal IPA rather than whitespace words, and under Track S forbids adding modules/losses without a matched baseline win.
* **Verdict on Q3:** **Pure acoustic verification (no declared DUR tokens in the stream) is strictly better for UPB** than a Mini-1-style declared-DUR hybrid. If native training is ever justified by the autopsy (see Q4), the clean hybrid is **auxiliary non-binding progress supervision** (predicting normalized progress / remaining landmarks from hidden states without injecting committed DUR tokens into the autoregressive input stream), paired with an independent target-blind acoustic verifier.

---

### Q4 — Retrofit vs Native Identifiability & When NOT to Build AVP

Because Part A free-run failure decomposition is currently invalid/blocked (`MEASURED`), the premature stops in `pt` (`-13.9 frames` vs GT clock) and late stops in `pv` are **unidentified** across four distinct mechanisms (`HYPOTHESIS`):
* **Type 1 (`EARLY_EOS_RECOVERABLE`):** Prefix is clean; EOS fired early; suppressing EOS causes the frozen backbone to cleanly synthesize the missing suffix.
* **Type 2 (`EARLY_SILENCE_UNRECOVERABLE`):** Backbone prematurely exited its internal content plan into silence/end-acoustics; suppressing EOS only produces silence or hallucination.
* **Type 3 (`GARBLE_OR_LOOP`):** Acoustic trajectory drifted mid-utterance (H-rate/garble/loops); early or late EOS is a downstream symptom.
* **Type 4 (`FAST_SPEECH_COMPLETE`):** Utterance ended `-13.9 frames` early relative to GT clock merely because it spoke faster; all phones were realized.

#### 1. Identifiability conditions for Retrofit (frozen checkpoint + EOS gate)
A retrofit EOS gate can **only** suppress premature EOS or force late EOS; it cannot repair a collapsed trajectory.
* **Before prototyping AVP on real latents, two measurements must pass:**
  1. **Calibrated Part A autopsy (fixed measurer, per-language validated):** Shows genuine truncations (not Type 4 fast speech) and clean-prefix stops (not Type 3 garble) account for a large share of `pt` failures, and/or clean post-terminal tails (not mid-utterance loops) account for `pv` late stops.
  2. **Oracle EOS-suppression & Oracle forced-EOS counterfactuals (the causal upper bound):** On the same frozen checkpoints and matched seeds, suppress EOS on truncated `pt` utterances (and cut at true acoustic completion on `pv` utterances).
     * Measure **oracle recovery rate $R_{\text{oracle}}$** (fraction of truncated utterances where suppressing EOS yields the missing terminal phones cleanly without garble) and **collateral harm $H_{\text{oracle}}$**.
     * **Gate:** Any causal verifier's benefit is bounded above by $R_{\text{oracle}}$. Prototype retrofit on real latents **only if** $R_{\text{oracle}}$ is substantial (e.g., $\ge 40\text{–}50\%$ of truncated `pt` cases recover cleanly) OR `pv` late-stop harm is predominantly removable via oracle forced-EOS.
* **Attribution condition for evaluating retrofit:** Matched-seed 4-way comparison: `(1) frozen baseline` vs `(2) frozen + simple EOS bias / duration-ratio guard` vs `(3) frozen + AVP-gated EOS` vs `(4) frozen + oracle EOS gate`. If `(2)` captures most of `(4) - (1)`, acoustic verification adds no attributable value.

#### 2. Identifiability conditions for Native Training Supervision (P3)
* **Pre-condition:** Autopsy + oracle test show **Type 2 (unrecoverable early plan exit) or Type 3 (free-run cursor/trajectory drift)** dominates—meaning $R_{\text{oracle}}$ is low despite healthy teacher-forced EOS (`sec.71b`). That specifically implicates free-run exposure bias / internal cursor drift, which retrofit *cannot* fix.
* **Attribution condition (mandatory matched control):** Same parent checkpoint, data mixture, step budget, and seed comparing:
  * **Arm 0:** Plain flow-matching + EOS continuation (controls for extra steps/data).
  * **Arm 1:** Identical + auxiliary progress supervision.
  * Require measurable improvement in free-run completion *at matched speaking rate and acoustic quality (PER/H-rate)* with zero Track S anchor retention regression.

#### 3. Strongest reasons to NOT build AVP at all
1. **Autopsy shows H-rate / garble / mid-utterance drift dominates (Type 3):** An EOS verifier cannot cure a diverging flow trajectory; effort belongs in trajectory stability / exposure-bias reduction.
2. **Oracle EOS-suppression fails ($R_{\text{oracle}} \approx 0$, Type 2) AND `pv` late tails aren't clean:** Even a perfect verifier cannot rescue premature stops online (only flag them for full-utterance retry, which offline QC already does).
3. **Fast speech dominates `-13.9 frames` (Type 4) OR a trivial Tier-0 guard captures the gain:** No complex verifier is justified.
4. **P1-2 latent scorer fails calibration across held-out speakers/languages:** A noisy verifier will cause more false stalls and cap-truncations than the failures it fixes.

---

### Q5 — Simpler Alternatives & Minimal UPB Version

#### Complexity ladder (test bottom-up; do not skip Tier 0)
1. **Tier 0 — Zero-param Inference Guard (20–40 lines, 0 trained params):**
   * **Minimum expected duration floor:** Estimate $\hat{T}(\text{IPA})$ from coarse IPA class duration priors (vowel / consonant / pause). Suppress or penalize EOS while $t < \alpha_{\min}\hat{T}(\text{IPA})$ (e.g., $\alpha_{\min} \approx 0.45\text{–}0.55$).
   * **EOS hysteresis + energy gate:** Require EOS logit $> \tau$ for $k=2$ consecutive frames *and* low acoustic energy / non-voiced latent frame (blocks single-frame mid-word EOS spikes).
   * **Late-stop / loop backstop:** Sliding-window cosine self-similarity on 32-dim Mimi latents $\cos(z_t, z_{t-\Delta}) > \theta$ (catches periodic loops) + trailing-silence cap after $t > \alpha_{\max}\hat{T}(\text{IPA})$ (catches `pv` silence hangs).
   * **What kills Tier 0:** (a) Fast speakers finishing cleanly before $\alpha_{\min}\hat{T}$ suffer forced post-terminal babble/hallucination; (b) slow speakers or utterances with internal pauses reach $\alpha_{\min}\hat{T}$ *before* the last words and still truncate (`TRUNC_ONLY` recall fails).

2. **Tier 1 — Minimal UPB Acoustic Verifier (recommended minimal design if Tier 0 fails):**
   * **No event-token stream (~111 classes), no grammar masks, no 8-state brittle FSM, no 120-phone flat classifier.**
   * **Scorer:** A tiny target-blind causal **universal articulatory / broad-class scorer** (~10–16 classes: `sil`, 4–5 vowel zones, nasal, liquid/glide, sibilant, non-sibilant fricative, voiced/voiceless stop — directly aligned with UPB's universal phonetic features!) over a short causal window of 32-dim Mimi latents (~50k–100k params, 12.5 fps or 2× upsampled to 25 fps). Language-universal by construction—no OOV IPA failure on new languages.
   * **Tracker:** ~30 lines of exact **causal Soft Forward DP** over the target's broad-class/nucleus landmark sequence + `s_term_sil` + `s_post_extra` + competing free-loop LLR.
   * **Controller:** Just two bounded actions—suppress EOS (up to max slack $+\Delta T_{\max}$) when $P(s_{\text{term\_sil}}) < p_{\text{lo}}$; force EOS / flag late stop when $P(s_{\text{term\_sil}}) > p_{\text{hi}}$ or post-terminal extra-speech/silence persists.
   * **What experiment kills Tier 1:**
     1. Matched benchmark where **Tier 0** achieves within 2–3 pp of Tier 1's recovery rate with equal fast-speech safety.
     2. **Wrong-target / suffix-swap / `TRUNC_ONLY` calibration gate:** If broad-class landmarks cannot hit recall $\ge 0.90$, false-complete $\le 0.10$, and wrong-target/suffix-swap false-complete $\le 0.05$ on held-out speakers/languages, then broad classes are either too coarse (need 50 Hz phone upsampling) or latent scoring fails P1-2.
     3. Low $R_{\text{oracle}}$ in the oracle EOS-suppression test (kills both Tier 0 and Tier 1 as online EOS gates).

---

### Q6 — Timings Honesty

* **Legitimate claims — three strictly separate tiers:**
  1. **Declared timings (NeuTTS Mini 1):** Self-consistent schedule commitments; zero acoustic verification.
  2. **Causal online verified timings (AVP / Soft Forward DP):** Legitimately claimable only as **"causal acoustic-detection timestamps (with calibrated lag bias)"** or **"online progress markers."** At 12.5 fps (80 ms/frame), quantization alone imposes $\pm 40\text{ ms}$ half-frame error (20 ms MAE theoretical floor), plus Mimi encoder group delay, plus confirmation/posterior lag (in `avp_tracker.py`, `confirm_frames=2` adds +80–160 ms bias and marks an arbitrary *mid-phone confirmation instant*, not onset or offset!).
     * **Word / syllable-nucleus timings & pause spans ($\ge 160\text{ ms}$):** Legitimately claimable *only after* empirical lag-offset subtraction (cf. NeuTTS `voice_make.cpp`'s hardcoded `ATTN_START = 0.122 s, ATTN_END = 0.099 s`, `MEASURED-from-code`) and with reported error bars (~50–100 ms MAE expected at 12.5 fps, `HYPOTHESIS`).
     * **Phone-level boundaries at 12.5 fps:** **NOT legitimately claimable** (frame step exceeds stop/tap duration). Requires $\ge 50\text{ fps}$ (20 ms) temporal resolution and/or small-lookahead Viterbi smoothing (e.g., 160–240 ms lag-bounded smoothing).
  3. **Post-hoc forced-aligned timings:** Offline bidirectional Viterbi/forward-backward over full utterance; strictly higher boundary precision and the only legitimate source for fine phone boundaries unless a 50 Hz causal aligner is validated.
* **Validation protocol (per-language, fail-closed):**
  * **References:** Human-annotated phone/word boundaries (gold standard, where available) + an *independent* high-res waveform forced aligner (MFA / calibrated 50 Hz CTC/Omni aligner, explicitly tagged as *silver reference* with its own measured error vs human). Never evaluate solely against the same aligner that trained the scorer.
  * **Required metrics (per language, per speaking-rate tercile, stratified by word onset/offset, pause span, vowel nucleus, and phone class—separating stops from vowels):**
    * Signed bias (median/mean $\hat{t} - t_{\text{ref}}$) measured on dev, verified out-of-sample on test;
    * MAE, P50/P90/P95 absolute boundary error (ms), and `@20 / @40 / @80 / @160 ms` accuracy alongside the 12.5 fps quantization floor;
    * **Acoustic-omission honesty test (mandatory to justify "verified vs declared"):** On `TRUNC_ONLY` and muted-word audio, verify that the tracker *withholds* timestamps for omitted words (false-timestamp rate $\le 5\%$), directly contrasting against declared-DUR systems that emit phantom spans.

---

### Ranked Recommendation

| Route | Recommendation | Rationale & Gate |
|---|---|---|
| **1. Part A Calibrated Autopsy + Oracle EOS-Suppression / Oracle Forced-EOS** | **MEASURE-FIRST (Immediate)** | Zero training cost; directly identifies failure types (1–4) and measures the hard causal upper bound $R_{\text{oracle}}$ before any verifier or training work. |
| **2. Tier-0 Inference Guard (duration floor + EOS hysteresis/energy + latent loop/silence backstop)** | **BUILD-IF-GATED** (only if autopsy shows Type 1 `EARLY_EOS_RECOVERABLE` or clean `pv` tails) | Cheapest falsifiable baseline (0 trained params); mandatory control before building any learned acoustic scorer. |
| **3. Tier-1 Minimal Acoustic Verifier (universal broad-class latent scorer @ 12.5–25 fps + Causal Soft Forward DP + true free-loop LLR)** | **MEASURE-FIRST → BUILD-IF-GATED** (only if $R_{\text{oracle}}$ high AND Tier 0 fails fast-speech/truncation tradeoff AND P1-2 calibration passes) | Fixes all structural defects of greedy AVP-FSM at negligible compute (<0.003% of backbone) and aligns with UPB's universal phonetic features. |
| **4. Native Auxiliary Progress Supervision (P3, non-binding hidden supervision, no DUR tokens)** | **MEASURE-FIRST** (only if autopsy shows Type 2/3 free-run drift and $R_{\text{oracle}}$ is low) | Requires matched plain-baseline continuation control (Arm 0 vs Arm 1) to attribute gains. |
| **5. Current Greedy `avp_tracker.py` Hard-Margin 8-State Phone FSM** | **ABANDON (as designed)** | Structurally broken on real 12.5 fps posteriors (short-phone starvation, blank/entropy bugs, post-terminal blindness, vacuous LLR/coverage gates); strictly dominated by Soft Forward DP. |
| **6. NeuTTS-style Declared-DUR Event-Token Interleaving / Online DUR Revision** | **ABANDON (for UPB)** | KV-cache OOD poisoning on revision, timing-error exposure bias, acoustic blindness, word-bound granularity mismatch with UPB's universal IPA backbone. |

---

### Single Most Informative Next Experiment

**Experiment: Calibrated Part A Free-Run Autopsy + Matched-Seed Oracle EOS Counterfactuals (frozen UPB checkpoints, `pt` and `pv`).**
1. Run the **fixed, per-language calibrated acoustic measurer** on existing frozen `pt` (early-stop) and `pv` (late-stop) free-run outputs to decompose failures into Type 1/2 (true truncation with clean prefix), Type 3 (garble/H-rate/loops), Type 4 (fast complete speech), and `pv` clean post-terminal tails vs mid-utterance loops.
2. On the true-truncated `pt` subset, run **matched-seed oracle EOS suppression** (mask EOS for $+5, +10, +20, +40$ frames past the original stop) and measure $R_{\text{oracle}}$ (clean recovery of missing terminal phones) and $H_{\text{oracle}}$ (silence/garble collateral harm). On `pv`, measure intelligibility/cleanliness at oracle completion cut.
3. **Pre-registered decision rule:**
   * Type 3 (garble) dominates → **stop AVP track**; diagnose flow trajectory / exposure bias.
   * Type 4 (fast complete speech) dominates → **stop premature-stop track**; fix clock-based diagnostics.
   * Type 2 dominates ($R_{\text{oracle}} < 30\%$) with healthy teacher-forced EOS → **abandon retrofit EOS gating**; investigate native exposure-bias/progress training (with matched Arm 0).
   * Type 1 dominates ($R_{\text{oracle}} \ge 50\%$) or clean `pv` tails dominate → **test Tier-0 guard first**, then P1-2 broad-class latent scorer + Soft Forward DP only if Tier 0 fails.

---

### OVERCLAIMED Items in the Inlined Design

1. **"Monotonic DP cursor / monotonic DP tracker (prototype core)" (`AVP_FSM_DESIGN.md`, `avp_tracker.py`):** False. `avp_tracker.py` has zero DP—it is a greedy single-pointer threshold counter.
2. **"COMPLETE requires terminal reach + coverage + contrastive win + clean termination (fail-closed)" (`AVP_FSM_DESIGN.md`, `avp_tracker.py`):** Overclaimed/broken in prototype. `llr_f` uses `logsumexp(logp)` ($\equiv 0$ for normalized posteriors), the LLR threshold `-1e18` is vacuous, `cov >= c_min` is vacuously `1.0` whenever `j >= L`, `tau_term` and `allow_skip` are dead config fields, and post-terminal frames are ignored (`COMPLETE` even on post-terminal garble).
3. **"Prototype validates contracts/logic (9/9 scenarios)" (`AVP_FSM_DESIGN.md`):** Overclaimed. Toy 8-class, 320 ms/phone, `p=0.905` synthetic streams do not test real 12.5 fps identifiability, short phones, blanks, or allophony—and the code tests a flat phone cursor, not the document's recommended hierarchical word+nucleus cursor.
4. **"No indefinite blocking by design" (`AVP_FSM_DESIGN.md`):** Overclaimed. Resetting `stall_run` and `repeat_run` on `frozen` (silence or high-entropy frames) allows intermittent garble or post-truncation silence to hang until `CAP_TRUNCATED` without ever emitting `SUSPECT_OMISSION`.
5. **"Verified advance frames give phone/nucleus/word boundaries causally... MEASURED timings" (`AVP_FSM_DESIGN.md`):** Overclaimed. Uncorrected causal confirmation frames at 12.5 fps with `confirm_frames=2` carry +80–160 ms lag + ±40 ms quantization error (marking mid-phone confirmation, not boundaries), and phone boundaries are unidentifiable at 12.5 fps without upsampling and lag calibration.
6. **"Multilingual via shared phone inventory of the latent classifier" (`AVP_FSM_DESIGN.md`):** Understated scope risk. No latent phone classifier exists yet (`MEASURED`), and cross-lingual flat-IPA transfer from 32-dim Mimi latents is unverified; universal articulatory/broad classes are far safer than a flat phone inventory.

*(Note: `NEUTTS_DEEPENING.md` has no material overclaims—its code-vs-inference-vs-unverified epistemic hygiene is exemplary.)*
