`END OF INPUT` marker confirmed; file count = **6** (`S71B_READOUT_RECEIPT.md`, `excerpt_measurer_3.md`, `NEUTTS_AUDIT.md`, `excerpt_duplex_9.md`, `PROGRESS_TRACKING_DESIGN.md`, `DATASET_TIMING_AUDIT.md`). Read-only scientific review; no GO granted.

---

### Q1. Measurer recovery order, gates, and the K-surrender causality audit

**Recommended order (strictly staged on real speech before any generated-audio scoring):**
1. **D0 (worker CPU, minutes — hard prerequisite):** SHA-256 deployment identity check on `stit/ctc_tail.py` + all four consumer scripts, synthetic sustained-posterior bug-liveness probe, lv60 `vocab.json` PT-nasal inventory dump, and 20-utterance forward timing probe. *(MEASURED gap: worker liveness of the `2j+1` bug and wall-times are not yet verified on DGX.)*
2. **D1 (bug-fix-only §69c sweep) + real-PT pool enrichment in the same compute wave, strictly separated in reporting:**
   - Run the exact §69c split first (pure bug-attribution autopsy), AND run the pre-registered enriched real-PT split (blind to generated cells, targeting `n ≥ 30` held nasals per audited vowel pair) because the current ~16 total held nasals make §69c's per-pair gate vacuous *(MEASURED, `excerpt_measurer_3.md` §3.2)*.
   - **Cache lv60 logits + hidden layers `{6,8,10,12,16,18,20}` once** during D1 so D2 (`F-A`, `F-B`) incurs near-zero extra NN forward cost—while preserving a strict **hierarchical selection lock** (if D1 locks on the pre-registered rule, stop; inspect D2 only if D1 fails to lock, preventing multi-arm shopping).
3. **In parallel with D1 (independent CPU job, mandatory prerequisite for Q2–Q6): bug-fixed Part A (`freerun_decomp71b.py`, `s == L-1`) + real-speech truncation calibration.**
   - Do **not** score `EOSDUMP-S71` free-run wavs with fixed Part A until you calibrate the fixed completeness classifier on **complete vs `TRUNC_ONLY` (-25 frames) real/TF speech** (require e.g. complete-recall ≥ 0.90 on full utterances AND false-complete ≤ 0.10 on `TRUNC_ONLY`). Fixing `s == L-1` alone is insufficient: standard forced Viterbi *always* ends at state `L-1`, so without a calibrated posterior/margin/energy check, fixing the index bug can flip Part A from `0% complete` to `100% vacuously complete` *(INFERENCE)*.
4. **D2 (`F-A peakwin` vs `F-B fbweight` vs `F-C dsp`) only if D1 fails to lock.** Note a subtle coupling: `F-C` uses `F-A`'s peak windows, so if lv60's PT-nasal vocab gap misplaces the peak onto a consonant/murmur, `F-C` inherits that alignment error *(INFERENCE)*. Log LPC voicing/F1-reliability rates inside `F-A` windows; if `F-A..C` fail, escalate to `F-D ipa-swap` (XLSR-53 eSpeak-IPA + STIT `phonetics.calibrate` USABLE gate).
5. **Blind human A/B (§4):** Build the 90-wav integrity-checked pack (`stit.audio`, SHA-256, no level hiding) cheaply in P0, but keep **full 5–10 rater blind A/B** as fallback measurer of record if §69d fails to lock (or as an explicit post-lock perceptual confirmation). At `n=15` pairs, human A/B has low power (`≥12/15` sign gate, wide bootstrap CI—*MEASURED* in §4.4), so it should not preempt a ~hour CPU D1/D2 recovery.

**Is a single fixed rerun (D1) enough to distinguish bug vs peakiness vs representation?**
- **No on AUC alone; partially yes only when paired with span/posterior diagnostics; still cannot separate peakiness from representation if spans remain peaky *(INFERENCE)*:**
  - *Bug was sufficient:* D1 locks (`AUC ≥ 0.80` overall and `≥ 0.70` per powered pair) with healthy spans and low empty rate.
  - *Peakiness still binding (not separated from representation):* D1 `AUC < 0.80` with median `span_len` 1–2 frames and high blank fraction → only **D2 (`F-A`/`F-B`)** separates peakiness from lv60 representation quality.
  - *Representation/vocab problem:* D1 `AUC ≈ 0.55` *despite* healthy spans (median `≥ 4`) and low empty rate → peakiness is ruled out; **F-C (`dsp`)** and **F-D (`ipa-swap`)** separate representation vs vocab/alignment misplacement.

**Hard gates before ANY generated-audio scoring:**
1. Real-speech speaker-disjoint `AUC ≥ 0.80` overall AND `≥ 0.70` per pair with achieved `n ≥ 30` held nasals per gated pair (no vacuous passes).
2. Health diagnostics pass (`empty_rate < 5%` for `j < L/2`, non-degenerate `span_len`/`γ` mass; F1 validity reported for `F-C`).
3. **Context-isolation check** (below).
4. Gate-0B clean-anchor calibration (`G_ac > 0`, sign `≥ 75%`, anchor medians within real 1.5×IQR).
5. Anti-artifact controls (`lowpass4k < 0.15·G_ac`, non-target oral `|ΔM| < 0.15·G_ac`, host-seq/mod-seq dual alignment; random-vector cell required for `SUPPORTED`, else descriptive cap).

**Should Duplex's W146 K-surrender causality audit gate the bidirectional wav2vec2 front-end?**
- **Separate the two roles—do NOT conflate them:**
  - **Offline acoustic measurer (§69d): NO to strict K=0 streaming causality; YES to an offline *context-isolation* analogue *(INFERENCE)*.** An offline measurer does not need streaming causality, so failing W146 K=0 is expected and irrelevant. What *does* threaten §69d from wav2vec2 bidirectionality (especially L12–L20) is **left/right lexical and coarticulatory bleed**: a deep bidirectional layer can read nasality from surrounding word identity or a following nasal consonant rather than the vowel itself. Crucially, on **A2 steered audio** (`base` side, oral context, steered at target vowel), surrounding oral context can pull a strongly contextual upper-layer probe toward "oral", causing a **false negative**! Gate §69d with a **flanking-masking / local-window ablation**: replace audio outside `[span − Δ, span + Δ]` (e.g. `Δ ∈ {0, 40, 80} ms`) with silence/noise (or cross-splice) and verify real-speech AUC does not collapse when distant word context (>80 ms) is removed.
  - **Causal online progress verifier or streaming-teacher distillation: YES—W146 K-surrender + W114 prefix-truncation cosine MUST be a hard gate** (and bidirectional lv60 fails it by construction, disqualifying it as a causal runtime verifier).

---

### Q2. Progress mechanism choice: (i) vs (ii) vs (iii)

**Precondition (currently NOT-VERIFIED):** Under TF, D3A3000 is already exact (`RATE_SLOW d_manip = 0` on 100/100 `pt` and 149/159 `pv`, `TRUNC_ONLY Δlogit ≈ −9 to −11`; *MEASURED*, `S71B_READOUT_RECEIPT.md`). On free-run dumps, we only know `pt` median `fr_offset = -13.9 frames` (~−1.1 s) and `pv` `+3.8 frames` with `tail_lag = 0.0 s` (*MEASURED*, descriptive). Because Part A is INVALID, **three hypotheses remain unseparated**:
- `H-rate`: PT simply speaks faster than human GT and completes all phones cleanly.
- `H-omission`: Genuine premature stops omit terminal phones under free-run exposure bias.
- `H-garble`: Acoustic frames drift/collapse while the internal cursor advances.

**Ranking by information-per-cost for UPB's failure mode:**

1. **Rank 1 — (iii) Diagnostic-first (prefix-attention / activation probes passing `RATE_SLOW` + `TRUNC_ONLY`, immediately evaluated on FREE-RUN dumps).**
   - *Why #1:* Near-zero cost (CPU + one small capture on frozen D3A3000; zero training/architecture change) and highest diagnostic leverage. Don't stop at TF manipulation tests: once a probe (starting with **frame-to-prefix attention center-of-mass / terminal-token mass**, inspired by Mini 1's 2-head alignment finding in `NEUTTS_AUDIT.md` Q4) passes `RATE_SLOW` + `TRUNC_ONLY`, apply it directly to **free-run `pt` early stops and `pv` late stops**. That splits the mechanism cleanly:
     - Internal cursor reaches 1.0 on early stops while audio omits phones → **plan-acoustic decoupling** (needs acoustic verification or exposure-bias fix).
     - Internal cursor is `< 1.0` when EOS fires → **EOS head misfire / acoustic shortcut** despite intact plan.
     - Internal cursor degrades/stalls on free-run → **attention/state drift under self-generated latents**.
   - *Gate to justify (ii):* (a) Fixed+calibrated Part A (plus ~20-item human spot-audit) confirms genuine omissions or late loops exist at actionable rate (refuting pure `H-rate`), AND (b) (iii) shows the internal plan variable either decouples from realised acoustics or fails to track under free-run (showing an *independent acoustic* check is actually needed).

2. **Rank 2 — (ii) Retrofit causal verifier (target-blind Mimi-latent phone classifier + evidence-gated monotonic DP + wrong-target controls) on frozen checkpoints.**
   - *Why #2:* Moderate cost (CPU + one Mimi-encode pass if real-pool latents aren't cached), strictly separated from backbone universality claims, and yields a reusable on-manifold latent phonetic instrument (bypassing the codec+lv60 gap).
   - *Key technical risk (HYPOTHESIS):* Mimi latents are **12.5 fps (80 ms/frame)**—at or coarser than typical phone duration (60–100 ms; stops/flaps 20–50 ms). Single-frame phone classification may suffer multi-phone blending; syllable-nucleus/vowel-anchor or word-level DP (using a short causal temporal MLP/GRU, per Duplex §9c #3's `.549 linear` vs `.366 GRU` lesson) should be tested alongside strict phone-level DP.
   - *Gate to justify (i) or P3/P4:* (a) Verifier passes all Q3 anti-leak controls on real speech; (b) detects genuine free-run premature/late stops; AND (c) **oracle EOS-suppression test** (blocking premature EOS on frozen D3A3000) shows whether suppressing EOS recovers missing phones (retrofit guard works) OR yields silence/garble because the frozen backbone already thinks it finished (proving training-side / architectural change is required).

3. **Rank 3 — (i) NeuTTS-style native event tokens + Grammar FSM over UPB phonetic units.**
   - *Why last:* Highest cost (new vocab/head, interleaved stream supervision, full continual/re-training, irreversible architecture fork, violates Track S baseline-first discipline) and worst risk-reward right now.
   - **Strongest argument that (i) solves a problem UPB does not have while inheriting Mini 1's unverified-plan risk:**
     1. *Wrong problem:* Mini 1's FSM prevents *symbolic* skips, repeats, and early EOS (`done < n_units`). Under TF, UPB **already enforces content-plan completion** without any event tokens or FSM (`RATE_SLOW` 100/100 exact on `pt`, `TRUNC_ONLY` −10 logit suppression; *MEASURED*). UPB's open problem is free-run closed-loop divergence, not absence of symbolic plan tracking.
     2. *Unverified-plan risk gets worse, not better:* As `NEUTTS_AUDIT.md` Q3/Q7.8 proved (*MEASURED-from-code*), Mini 1's `Grammar` forces `END` at `start + d·20ms` and increments `done++` **purely on symbolic arithmetic with zero acoustic verification**. If the flow head under exposure bias slurs or drops a phone during its committed `DUR`, the FSM **blindly certifies it done** (`words_placed == words`, `violations == 0`), converting an observable early-EOS error into a **silent unverified omission**.
     3. *Unit-scale mismatch:* Mini 1 operates on **word units** (~2–4/s). Applying `START/DUR/END` to **phonetic units** (~10–15/s) adds ~30–45 event tokens/s on top of 12.5 acoustic frames/s—3–4× longer autoregressive sequences and KV caches—while forcing discrete duration commitments across coarticulated sub-80 ms phone boundaries *(INFERENCE)*.

---

### Q3. Leak-safe verifier design and acceptance rule

**Core anti-leak principle — structural target-blindness of the acoustic model:**
- The acoustic phone scorer `P(c | x_{≤t})` MUST consume **only causal generated Mimi latents `x_{≤t}`** (never target IPA, never `z_pre_eos` or backbone hidden states, which already contain target-prefix attention!). Otherwise the verifier can simply echo the backbone's unverified internal plan *(INFERENCE)*.

**Evidence-gated monotonic DP with competing background/free-phone hypothesis:**
- Let the target-blind acoustic model emit calibrated causal log-posteriors `log p_t(c)` over `V ∪ {SIL, BLANK}` (receptive field strictly causal, verified by W146 K=0 audit).
- Define **per-frame evidence margin** for target phone `y_j` against its strongest non-target rival:
  `m_t(j) = log p_t(y_j) − max_{c ∈ V \ {y_j}} log p_t(c)` (strict rival; also log a competing unconstrained free-phone / garbage log-likelihood `L_free(1..t)`).
- **Advance & stall semantics:**
  - *Silence/uncertainty freeze:* If `p_t(SIL) > τ_sil` or normalized entropy `H(p_t) > H_max`, cursor `j` **must stay** (accumulates pause frames, zero progress advance).
  - *Evidence-gated advance:* Transition `j → j+1` requires `m_t(j+1) > τ_adv` (or positive cumulative LLR over a causal window `w ∈ {1,2}` frames against `L_free`), where `τ_adv` is calibrated on real held-out speakers (never on generated dumps).
  - *No silent skips:* Strict step-1 (`j → j` or `j → j+1`) by default. If 80 ms frame rate forces multi-phone skips on fast real speech, either track at **vowel-nucleus / word-unit** granularity or permit step-2 *only* with an explicit `SKIPPED(j+1)` flag that counts against realisation coverage.
  - *Explicit `STALL` state:* If `≥ W_stall` consecutive *non-silence* frames (e.g. `W_stall = 5` frames = 400 ms, calibrated on real speech) fail to advance `j` while `L_free` detects high-confidence rival phones, emit `STALLED_AT(j)`.

**Mandatory anti-leak control battery (pre-registered gates on real/TF held-out speakers before any generated-audio gating):**
1. **Silence / noise / frozen-latent control** (`2×Tend`): advance rate = 0%, false-complete = 0%.
2. **Length-matched wrong-target control** (different utterance, same language, `|L_wrong − L_true| ≤ 1`): false-complete `≤ 5%`, contrastive `LLR(true) − LLR(wrong) > 0` on `≥ 95%` of items.
3. **Scrambled-target control** (same phone multiset, permuted order: both global shuffle and word-order reversal): blocks bag-of-phones leakage; false-complete `≤ 5–10%`, loses to true target on `≥ 95%`.
4. **Prefix-matched / suffix-swapped control (critical for EOS!):** First 75–85% of target IPA identical, final 2–4 phones (or final word) replaced with phonetically distinct phones of equal length. Tests whether prefix momentum carries the cursor past the finish line: tracker MUST advance through the intact prefix and **stall on the swapped suffix** (false-complete `≤ 5–10%`).
5. **§71b-family acoustic manipulations:** `TRUNC_ONLY` (-25 frames + silence) → false-complete `≤ 5%`; `RATE_SLOW` (1.25×) → completes at `d_manip ≈ 0` (not `Tend_orig`); `FREEZE/SILENCE` (+25/+50) → holds during insertion and completes at `Tend_orig + K`.
6. **Deletion–insertion asymmetry checks (on controlled spliced real speech):**
   - *Mid-utterance deletion* (cut 1 word / 3–5 phones from audio, keep full IPA): must stall or flag explicit coverage gap (`false-complete ≤ 10%`).
   - *Mid-utterance insertion* (duplicate or splice 3–5 extra non-target speech phones): must hold/flag `off_plan_speech` via `L_target − L_free` drop without prematurely advancing cursor past upcoming phones (`premature-advance ≤ 10%`). Report both rates jointly so `τ_adv` cannot game one at the expense of the other.

**Fail-closed acceptance rule for `CONTENT_COMPLETE` at frame `t`:**
Certify `CONTENT_COMPLETE` iff **all four** hold:
1. **Terminal reach:** cursor reached final unit `j = L − 1` with terminal acoustic margin `m(L − 1) ≥ τ_term`.
2. **Realisation coverage:** verified-margin unit coverage `≥ C_min` (calibrated on real speech, e.g. `≥ 0.85`), **including mandatory verification of the terminal word / last 2–3 phones** (no unverified tail).
3. **Contrastive win:** cumulative `LLR(target) − LLR(suffix_foil) > δ_cal` AND `LLR(target) − LLR(free_or_bg) > δ_bg` (especially over the terminal window).
4. **Clean termination state:** not in `STALL`, and post-onset unmatched speech frames below calibrated bound.

Otherwise return typed status (`INCOMPLETE_PREFIX(j/L)`, `STALLED_AT(j)`, `LOW_CONTRASTIVE_MARGIN`, `CAP_TRUNCATED`).

---

### Q4. Track C connection: causal isolation of the internal content-plan variable

**Can it be isolated causally with Track C machinery?**
- **Yes (HYPOTHESIS, directly testable):** Because Pocket-TTS/UPB has **no separate cross-attention module** (single causal KV-cached stream `[voice_prompt | phonetic_prefix P_0..P_{L-1} | latent_frames X_0..X_t]`), generation steps `X_t` can read remaining phonetic content *only* via self-attention onto cached prefix KVs `P_0..P_{L-1}` (or via information previously written into the autoregressive acoustic KV history `X_{0..t}`). Track C's anchored locus-specificity machinery (A2's ~16× site effect; *MEASURED* in `excerpt_duplex_9.md` §9b) maps directly onto prefix-position KV interventions.

**One discriminating experiment: Prefix-End KV Necessity/Sufficiency under `BASE` and `RATE_SLOW` TF streams**
- **Step 0 (observational head scan, disjoint calibration split):** Extract generation-to-prefix attention `A^{(l,h)}(t, i)` on `BASE`, `RATE_SLOW`, and `TRUNC_ONLY`. Identify any candidate monotonic/alignment heads `H_align` whose attention center-of-mass tracks `RATE_SLOW` (`d_manip = 0`) and stalls on `TRUNC_ONLY`.
- **Step 1 (Necessity — `ABL-TERM`):** On held-out `BASE` and `RATE_SLOW` items, *during generation steps `X_t` only* (leaving prefix prefill untouched), mask attention from `X_t` to the **terminal prefix tokens** `{P_{L-k}..P_{L-1}}` (testing final phone vs end-of-prefix separator separately), and in a sub-arm mask only `H_align` heads.
  - *Matched controls:* (a) `ABL-EARLY`: mask an equal count `k` of **already-consumed early prefix tokens** `{P_0..P_{k-1}}` during the terminal window `t ≥ 0.7·Tend`; (b) `ABL-RAND-HEAD`: mask `|H_align|` entropy/norm-matched non-alignment heads on terminal tokens.
- **Step 2 (Sufficiency / Causal Shift — `SHIFT-END`):** At mid-utterance `t_0 ≈ 0.75·Tend_manip` on `RATE_SLOW` (with a matched brief pause/silence window right after `t_0`, mirroring `TRUNC_ONLY` acoustics), **mask all unconsumed future prefix tokens `P_{j(t_0)+1..L-1}`** from `X_t` onward (making `P_{j(t_0)}` the effective end of the visible prefix, and optionally grafting the end-of-prefix boundary KV onto `P_{j(t_0)}`).
  - *Matched control (`SHIFT-CTRL`):* Mask the same count of *already-consumed* tokens `P_{0..m}` at `t_0`.
- **Joint readout:** Record both `Δlogit_EOS(t)` (and firing offset `d_manip`) AND the P1 progress-probe trajectory `p̂(t)` across both `BASE` and `RATE_SLOW`.

**What localises vs falsifies localisation:**
- **Localisation SUPPORTED:**
  1. `ABL-TERM` (and ideally `H_align`-only `ABL-TERM`) reproduces `TRUNC_ONLY`-scale EOS suppression (`Δlogit_EOS ≤ −5`, firing suppressed/delayed) on **both** `BASE` and `RATE_SLOW`, while `ABL-EARLY` and `ABL-RAND-HEAD` remain near zero (`|Δlogit| < 1.0`, ≥5× specificity).
  2. `SHIFT-END` rescues/triggers EOS at `t_0` (converting `TRUNC_ONLY`-like suppression at `0.75·Tend` into firing) while `SHIFT-CTRL` stays suppressed, AND moves `p̂(t)` to ~1.0 in lockstep.
  3. The same prefix/head locus operates at `Tend_orig` in `BASE` and `1.25·Tend_orig` in `RATE_SLOW` (ruling out a RoPE/elapsed-position artifact).
- **Localisation FALSIFIED (distributed or recurrently cached plan):**
  1. `ABL-TERM` produces negligible suppression (`|Δlogit| < 1.5`) or no specificity over `ABL-EARLY` / random heads (requiring >30–50% of heads/layers to disrupt EOS).
  2. `SHIFT-END` fails to trigger EOS when future prefix KVs are hidden—indicating the remaining-content plan is already integrated/distributed in the autoregressive acoustic KV history `X_{0..t}` rather than read online from terminal prefix tokens.
  3. *Bonus diagnostic:* If `ABL-TERM` kills EOS while a late-layer activation probe `p̂(t)` still hits 1.0 (or vice versa), that falsifies `p̂(t)` as the causal EOS variable.

---

### Q5. Training supervision (matched 3-arm design vs exposure-bias mitigation)

**Assessment of the matched 3-arm design (Arm 0 baseline / Arm 1 aux-progress-only / Arm 2 aux + zero-init EOS gate):**
- **Design discipline:** Clean, reversible (`w=0` bit-exact parent), Track-S compliant.
- **Why a TF scalar aux-progress loss on `z_t` is UNLIKELY to fix free-run stopping *(INFERENCE)*:**
  1. **TF tracking is already solved:** On `pt`, TF `RATE_SLOW` already hits `100/100` exact (`d_manip = 0`), and `TRUNC_ONLY` suppresses EOS by `−9 to −11` logits (*MEASURED*). Teaching the model a TF progress signal it already uses under TF does not address the train-vs-free-run distribution gap (off-manifold self-generated latents `x̂_t`).
  2. **Clock-shortcut risk on scalar targets:** Both UPB E6 (`partial dR² ≤ 0` on `z`) and Duplex W214b (`clock R² 0.719 > z R² 0.526` after dead-tail masking; *MEASURED*) show that scalar fractional progress is heavily confounded with elapsed clock/duration. Supervising a scalar `p_t ∈ [0,1]` derived from `words[]` (which carries Omni CTC jitter + uniform within-word error) risks training a clock surrogate and injecting noisy gradients into `z_t`.
  3. **Adaptation if P3 is ever run:** Supervise **prefix-attention alignment** (guided-attention / span cross-entropy over selected prefix-attention heads using `words[]` word spans) rather than a scalar `p_t` on `z_t`. Attention alignment is content-indexed by construction and harder to cheat with elapsed time.
  4. **Exposure-bias implication:** If free-run stops fail because self-generated latents drift off-manifold, then **neither Arm 1 nor Arm 2 trained purely on GT latents** will see the failure distribution; fixing it requires exposure-bias training (noisy-context / scheduled-sampling / short self-rollout training) rather than TF aux loss *(HYPOTHESIS)*.

**The SINGLE measurement that decides whether to spend training budget on P3 (aux progress supervision) vs exposure-bias mitigation:**
- **Free-run failing-item autopsy + prefix-attention cursor readout on `EOSDUMP-S71` (`pt` early stops `fr_offset < -10` and `pv` late stops) paired with TF-on-GT baselines:**
  1. First verify acoustic ground truth of those free-run stops (fixed+calibrated Part A + 20-item human spot check):
     - If `≥ 80%` of `pt` early stops **actually realise all terminal phones cleanly** (`H-rate`: PT just speaks faster than GT) → spend **zero** budget on either P3 progress loss or EOS exposure-bias; investigate speaking-rate/duration calibration instead.
  2. If genuine omissions / late loops exist, measure on the **exact same failing items** (a) acoustic quality / latent drift before the stop and (b) the **prefix-attention cursor `j_attn(t)`** at the moment free-run EOS fires:
     - **Decision → Exposure-bias mitigation** if on failing free-run items `j_attn(t)` drifts/jumps/collapses alongside degraded self-generated latents while remaining clean on `TF-GT` (proving the mechanism works on-manifold and breaks under rollout drift).
     - **Decision → P2 gate / P3 attention-gated EOS** if on failing free-run items acoustics before the stop are clean AND `j_attn(t)` is still mid-utterance (`< L − 1`) when EOS fires prematurely (proving the plan cursor stayed intact while the EOS head fired spuriously).
     - **Decision → P3 guided prefix-attention supervision** only if `j_attn(t)` is weak/unaligned *even on `TF-GT`* (contradicting a clean internal cursor).

---

### Q6. Roadmap critique, missing experiments, literature, top-3 next experiments, and OVERCLAIMED audit

**Attack on the draft roadmap (`P0 → P1 → P2 → P3 → P4`):**
- **Over-weighted / premature:**
  - `P0-1` (`words[]` re-join coverage) is a P3 dependency placed in P0 before we know whether free-run failures are even omissions vs speaking-rate differences (cheap, so harmless if <15 min CPU, but do not let it gate P0 diagnostics).
  - `P1-2` jumps straight to a **phone-level** latent classifier + monotonic DP prototype on 80 ms Mimi latents without first checking whether 80 ms latents separate phones/vowels at all (and risking single-frame linear under-read vs temporal causal GRU—Duplex §9c #3).
  - `P2` (retrofit guard) assumes suppressing premature EOS on a frozen checkpoint rescues missing phones—an **untested assumption**!
- **Under-weighted / MISSING cheap experiments (high ROI):**
  1. **Free-run failure autopsy (`EOSDUMP-S71`):** Fixed + `TRUNC_ONLY`-calibrated Part A + ~20-item diagnostic human spot-listen of worst `pt` early stops and `pv` late stops. Without this, the entire P1–P3 program lacks a verified failure mode.
  2. **Oracle EOS-suppression upper-bound test (GPU, ~5 min on 20 failing `pt` items):** Force `logit_EOS = −∞` for +20 frames past the premature stop on frozen D3A3000. Does the model emit the missing phones (P2 retrofit guard has headroom) or silence/noise/garble (P2 retrofit guard is dead on arrival)?
  3. **Upgrade `P0-2` from "2–3 item capture feasibility" to a full head-by-head prefix-attention scan** on `BASE`, `RATE_SLOW`, `TRUNC_ONLY`, and free-run failing items (directly informs Q2(iii), Q4, and Q5 in one pass).
  4. **Flanking-masking context-isolation ablation** on lv60 for §69d (offline analogue of W146) + real-PT pool enrichment for `n ≥ 30` per pair.

**Key papers / mechanisms to read before building:**
1. **Monotonic attention & robust TTS alignment:** Raffel et al. (2017) *Online and Linear-Time Attention by Enforcing Monotonic Alignments*; Chiu & Raffel (2018) *MoChA*; He et al. (2019) *Stepwise Monotonic Attention for Neural TTS*; Battenberg et al. (2020) *Location-Relative Attention Mechanisms for Robust Long-Form Speech Synthesis* (why content attention skips/loops in free-run); Tachibana et al. (2018) *DC-TTS* (guided-attention loss) and Badlani et al. (2022) *RAD-TTS* (forward-sum monotonic alignment without external aligners).
2. **CTC peakiness & alignment pooling:** Zeyer et al. (2021) *Why Does CTC Result in Peak Behavior?* (informs `F-A` vs `F-B` forward-backward occupancy and blank mass handling).
3. **Causal E2E endpointing:** Chang et al. (2019) / Li et al. (2020) *Joint Endpointing and Decoding with End-to-End Models* (decoupling acoustic-silence endpointing from lexical/phonetic completion; calibrating early-cut vs latency curves).
4. **Exposure bias in continuous autoregressive latent TTS:** Scheduled sampling / noisy-context conditioning in continuous-latent AR/flow TTS (e.g. MELLE / Voicebox / F5-TTS-adjacent latent-noise injection) — priority reading if the free-run autopsy implicates rollout drift.

---

### Ranked Top-3 Next Experiments

1. **#1 — D0 + D1 (bug-fixed §69c on original + enriched real-PT split, caching lv60 states for D2) + Context-Isolation Check (CPU, workers).**
   - *Why first:* Unblocks the entire §69/A2 acoustic leg with zero GPU cost, tests whether the `2j+1` bug alone restores a calibrated measurer, fixes the vacuous `n≈16` per-pair power defect, and caches activations so D2 (`F-A`/`F-B`/`F-C`) is nearly free if D1 fails to lock.
   - *Stop/branch:* D1 locks (`AUC ≥ 0.80` overall, `≥ 0.70` per powered pair, context-isolation passes) → anchor calibration → score A2. Else → D2 (`F-A`/`F-B`/`F-C`) on cached states → if still no lock, `F-D` or blind human A/B.
2. **#2 — Free-run Failure Autopsy: Bug-fixed + `TRUNC_ONLY`-calibrated Part A on `EOSDUMP-S71` + 20-item diagnostic spot-listen + Oracle EOS-suppression test (CPU + ~5 min GPU).**
   - *Why second:* Resolves the single biggest blind spot in the progress-tracking roadmap (`H-rate` vs `H-omission` vs `H-garble`) and immediately bounds whether a P2 retrofit EOS guard can even work on frozen D3A3000.
   - *Stop/branch:* If `pt` early stops are mostly intact faster speech (`H-rate`), pause P2/P3 progress-verifier builds and redirect to speaking-rate/duration calibration. If genuine omissions occur and oracle EOS suppression yields silence/garble, skip P2 retrofit gating and investigate exposure bias.
3. **#3 — Prefix-Attention Head Scan (`BASE` / `RATE_SLOW` / `TRUNC_ONLY` / Free-Run failing items) → Track C `ABL-TERM` / `SHIFT-END` Causal Intervention (light GPU capture + CPU analysis).**
   - *Why third:* Directly answers Q2(iii), Q4, and Q5 in one unified experiment without training any probe or classifier first. Identifies whether Pocket-TTS/UPB has Mini 1-style monotonic alignment heads, tests whether those heads causally drive EOS on `RATE_SLOW`, and shows whether free-run failures stem from cursor drift vs EOS-head decoupling.
   - *Stop/branch:* Clean monotonic heads that survive `ABL-TERM`/`SHIFT-END` give a zero-parameter internal cursor and isolate the exact Q5 training branch; absence of localised heads justifies moving to Family D (causal Mimi-latent phonetic classifier with Q3 anti-leak controls).

---

### OVERCLAIMED / STALE items in the 6 inlined receipts

1. **`S71B_READOUT_RECEIPT.md` (Part A section) — OVERCLAIMED:** *"the TF evidence above (content-plan tracking already present) removes the urgency in any case."* Conflates TF capacity with free-run reliability; `pt fr_offset = -13.9` frames remains undiagnosed while Part A is INVALID.
2. **`S71B_READOUT_RECEIPT.md` (Joint mechanism reading) — OVERCLAIMED precision:** *"with no measurable pure elapsed-time component."* Contradicted two sentences earlier by the `FREEZE_TRUNC` vs `TRUNC_ONLY` contrast (*"total consumed stream length and content completeness gate jointly"*). Accurate statement: pure elapsed timer is rejected and pure progress×silence is rejected, while consumed stream length still interacts with missing terminal content.
3. **`NEUTTS_AUDIT.md` (Q5 Termination verdict & Q7 #3) — OVERCLAIMED (internally inconsistent with Q3 & Q7 #8):** Claims *"runaway/repetition past the text end is structurally impossible"* and *"turn 'did it say everything, in order?' into a checkable runtime invariant."* False acoustically: Mini 1 checks *symbolic event arithmetic only*, so acoustic omissions/repetitions inside forced `DUR`/`END` windows pass with `violations == 0` and `words_placed == words`.
4. **`NEUTTS_AUDIT.md` (Q7 #5) — FACTUALLY INACCURATE for UPB:** *"from Pocket's own cross-attention the same way."* Pocket-TTS/UPB has **no cross-attention module** (single causal prefix stream); the analogue is frame-to-prefix self-attention, and monotonic heads in Pocket-TTS are currently *HYPOTHESIS / NOT-VERIFIED*.
5. **`excerpt_duplex_9.md` (§9a #1 & §9b) — OVERCLAIMED / STALE:** §9a #1 claims W214b dead-tail masking *"would have caught the lv60 'complete 0/23' collapse mode earlier"* (in fact caused by the `2*(L-1)+1` index bug, not dead tails). §9b cites *"median aligned vowel span = 1 frame... 1,816 empty-span abstentions"* as the diagnosed §69c root cause—now **SUPERSEDED / CONFOUNDED** by the encoding bug until D1 reruns.
6. **`excerpt_measurer_3.md` (§3.1 `F-A`) — OVERCLAIMED (`HYPOTHESIS` stated as fact):** *"Blank-excluded by construction (window forced around the phone peak, blanks inside the window are vowel acoustics, not silence)."* A fixed 100 ms (`±2` frame) window can spill into adjacent consonants/silence on short vowels or misplaced peaks.
7. **`PROGRESS_TRACKING_DESIGN.md` (Family D) — INTERNAL TENSION / HYPOTHESIS stated as fact:** Claims 80 ms/frame is *"adequate for progress (not for fine phonetics)"* and two paragraphs later *"Also serves §69d (acoustic leg) if it calibrates."* Both adequacy for phone-level progress and suitability for §69d nasalisation are unverified hypotheses at 12.5 fps.
8. **`DATASET_TIMING_AUDIT.md` (Supervision option #1) — OVERCLAIMED:** *"at word level the spans are long enough that boundary jitter ~1–3 frames is a small fraction."* Not true for short function words (common in PT/EN/FR/ES, 3–7 frames at 20 ms), where 1–3 frames is 30–100% of word duration, and Omni PT nasal accuracy is explicitly `NOT-VERIFIED`.

---

### Verdict

**HOLD on building new verifiers, FSMs, or P3 training arms; EXECUTE measurement & diagnosis first (`D0/D1` measurer recovery + calibrated `Part A` free-run autopsy + prefix-attention head scan).** The inlined evidence establishes exact TF content-plan tracking (*MEASURED*) and rules out adopting NeuTTS Mini 1's unverified symbolic FSM (*MEASURED-from-code*), but leaves both the §69 acoustic leg and the actual cause of free-run `pt`/`pv` stopping offsets **unverified** due to the `2j+1` encoding bug. Resolving those two diagnostic gates first maximizes information-per-cost and prevents building a progress mechanism for a failure mode (e.g., speaking-rate mismatch or exposure-bias latent drift) that it cannot fix.
