Confirmed: `END OF INPUT` marker received; 5 files read (`acquisition/SHORTLIST.md` [note: duplicated `=== FILE 1` header], `expressive/EXPRESSIVE_PATH.md`, `eos/EOS_PREP.md`, `battery/REGRESSION_BATTERY.md`, `gallery/GALLERY_LAN_PREP.md`).

---

## Separation of Measured Facts vs. Hypotheses / Unverified Assumptions

### Measured facts (coordinator-verified or directly observed in local receipts/code)
- **Architecture (`EXPRESSIVE_PATH.md`, coordinator fact (a)):** Voice conditioning is a per-frame linear map (`speaker_proj_weight`) on 12.5 fps (80 ms/frame) Mimi latents producing `Tv ≈ 62` sequential prefix tokens with no pooling; training (`train_cpe_distill.py`) and serving (`batch.py`) both hard-truncate prompts at `[0, 5.0 s)` without silence trim or pre-Mimi loudness normalization; training decorrelates prompt and target utterances (`assign_independent_prompts`). Gallery loudness gains (+10.01 dB, +13.01 dB on the IT rows) are playback-only.
- **Lineage & experiments (coordinator facts (b)–(e), `SHORTLIST.md`):**
  - TAMIL1 inherited a zero-AR replay pool (builder-proved); its Tamil stop probe is `JOINT_CALIBRATED` (.880/.940/.991 vs FS0 .350/.316/.368), while Tamil PER floor (.479) is invalid.
  - Georgian (`ka`) labial ejective acquisition is confirmed (FS0→D500 +0.271, →D1000 +0.427); velar is inconclusive-power (39 tokens / 3 clusters, coverage 0.578, CI includes 0).
  - PLAST selective freezing (L3) met ES-NI on 2/2 seeds and DE superiority on 1/2 seeds (S23 −0.0209; S11 −0.0040, CI incl. 0); L1 encoder-only failed acquisition on both seeds; step-size / update-norm audit is owed.
  - PT Mimi-latent domain shift: `RT→RT = .868`, `RT→GENmimi = .511`, `GENmimi→GENmimi = .527 < GENmimi→GENflow = .618`.
  - D3A3000 parent carries baseline EOS pathology (`caps8 = 2.26% > 2.0%`).
- **Local Mac verification (`EOS_PREP.md`, `GALLERY_LAN_PREP.md`):** `genmimi_lag_sweep.py` recovers synthetic planted lags (+2/−3/+5) and passes 16 unit tests, with synthetic shuffled-null `mean_auc_macro = 0.5547` (`best_auc_macro = 0.5712`); `dur_prior` is verified absent from `residual_head_screen.py`. `pack_final3/manifest.json` SHA (`4b126fd1…9651e4`) matches `preview2`'s `source_manifest_sha256` with 78/78 `used_ipa` equality across handoff files; 7/7 `cs` rows lack text (3 distinct items); 78/78 rows lack `frontend_id`/`ipa_route`; 2 genuine same-voice/different-text pairs exist (`it`, `pt`, prompt-SHA verified); all IT rows have `prompt_speaker = null`, `prompt_text = null`.

### Hypotheses, unverified assumptions, and estimates
- **Hypotheses:** `H-pool` (training-induced bag-of-frames pooling inside Stage D) vs. `H-pre` / `H-prior`; `H-loc` vs. `H-size` for PLAST L3; Hindi-reuse explaining Tamil's fast 100-step curve; constant frame-lag causing the `.527` `GENmimi` anomaly; `ka` velar ejective transfer across place.
- **Unverified / worker-held dependencies:** All GPU-h cost bands (precedent estimates only); KAVEL Stage-0 ICC/coverage breakdown, exact checkpoint identities, and disjoint `ka` sentence supply; Tamil as-run `config.json`, AR panel floor, and enlarged `q` panel existence; PLAST ×6 `config.json`, telemetry, and @100/@250 checkpoint presence; Mimi latent width, transformer context window, and IT `prompt_speaker` identities; worker `FREECAP`/TF/GENmimi layouts and oracle coverage; speaker-ID availability for `yo` CV/FLEURS rows (flagged missing in `GALLERY_LAN_PREP.md` §2).

---

## Q1 — Acquisition Shortlist (`acquisition/SHORTLIST.md`)

### 1. Is the ranking by information gain sound?
**Partially — the top-3 family is right, but the ordering and internal coupling are flawed:**
- **Zero-GPU leverage is under-ranked:** PLAST Stage-0 (`plast_update_audit.py` + WiSE-FT interpolation) costs **0 GPU-h** and prices every future training run across the remaining ~152 GPU-h. Ranking it #3 behind two GPU-consuming items inverts information-gain-per-GPU-h.
- **C2 (Tamil Gate 1) has lower decision value than claimed and contradicts File 4:** TAMIL1 is already builder-proved zero-AR and permanently excluded as a lineage parent (`SHORTLIST.md` §1.1 acknowledges any future anchor must be retrained on `replay_plusar.jsonl`). Spending 0.6–1.0 GPU-h to confirm a prior-expected S72-07 repeat on a dead-end checkpoint yields much less decision value than testing **A0 (parent D3A3000 zero-shot on Tamil + calibrated Hindi)**, which directly informs whether Tamil even needs a new donor recipe vs. Hindi-reuse. Worse, `SHORTLIST.md` folds **C7/A0 behind C2 Gate 1 PASS** — coupling an evaluation of the *parent* (D3A3000) to the retention survival of a *doomed zero-AR child* (TAMIL1).
- **Direct contradiction with `REGRESSION_BATTERY.md`:** File 4's Gate 0 stop rule halts *before GPU* when any critical language has 0 replay rows. Under that rule, TAMIL1 fails Gate 0 immediately and cannot enter Gate 1 without an explicit diagnostic waiver.

### 2. Which candidate's measurer/blocker analysis is weakest?
Two stand out, at different levels:
- **Weakest overall in the table — C8 (`yo` tone F0 instrument → Igbo):** Marked `READY-FOR-LAN (yo instrument CPU)` with no listed blockers for the `yo` build, yet it misses three serious blockers documented elsewhere in this very bundle: (i) `GALLERY_LAN_PREP.md` §2 notes speaker IDs are unknown for CV/FLEURS `yo` rows (blocking speaker-disjoint calibration); (ii) `yo` has a severe EOS failure rate (`19/60` caps) and unmarked mid-tone (`M|L = .59`), plus 12.5 fps (80 ms) codec attenuation of fast tonal contours (`EXPRESSIVE_PATH.md` Stage B); (iii) assuming one `yo` F0 build "decides two languages" ignores cross-language tone-system differences (Igbo downstep/terracing) and Igbo's completely unmeasured nasal vowels and `k͡p`.
- **Most dangerous hidden measurer weakness among the top rows — C7 (Hindi retroflexes) and C1 (KAVEL-V1):**
  - **C7** assumes the Tamil retroflex probe recipe transfers cleanly to Hindi `ʈ|t` and `ɖ|d`, overlooking that Hindi has a **4-way laryngeal contrast** (`ʈ / ʈʰ / ɖ / ɖʱ` vs. `t / tʰ / d / dʱ`) whereas Tamil stops lack phonemic aspiration/breathiness. Without controlling for aspiration/breathiness hard negatives, Hindi retroflex probing risks repeating the exact Georgian aspiration-shortcut defect (#5 on the do-not-repeat list).
  - **C1** treats the velar measurer as fully calibrated and frames the KABIG failure purely as sample size (`n=39`). Yet KABIG yielded only 39 selected tokens from ~270 expected (coverage `0.578`). If forced-alignment/selection failure is non-random with respect to velar ejective realization (MNAR), simply increasing sentence count will not reach the `≥ 0.74` coverage gate and will leave Manski bounds wide by ~0.42.

### 3. Hidden dependencies blocking proposed "READY-FOR-LAN" items
Every single `READY-FOR-LAN` entry has an unacknowledged or under-weighted blocker:
- **C1 (KAVEL-V1):** The 110–130 (or 150 if ρ > 0.3) KABIG-disjoint velar `ka` sentences **do not exist yet**, and C5 in the same table reveals that `ka_ge` lacks `speaker_id`, CV22 `ka` terms are unpinned, and `ka` has **no receipted IPA route** — raising serious doubt that 120–150 licence- and route-clean disjoint velar sentences exist without first solving C5's pool/route blockers. Checkpoint identities (FS0/D500/D1000) are also unverified.
- **C2 (Tamil Gate 1):** Blocked by File 4's Gate 0 stop rule (0 AR rows); enlarged AR `q` panel existence and AR PER floor are unverified; `ʕ|ħ` probe calibration is unverified (and C6 explicitly states `ħ` identity probe is `NONE`).
- **C3 (PLAST L4-LRA) — critical matched-control defect:** PLAST's parent is **`DEACQ-S{11,23}@500`** (DE→ES, pre-AR). Yet §2.3 mandates an **AR-inclusive replay pool (`replay_plusar.jsonl`)** for L4-LRA while comparing it against historical L3 and L4 (which trained on the DEACQ-era replay pool). Changing the replay pool breaks matched-control validity (same parent, recipe, seed, panel) and makes L4-LRA uninterpretable against L3/L4. Also, whether intermediate `@100/@250` checkpoints exist for the Stage-0 Pareto check is unverified.
- **C7 / C8:** G1 Hindi census is absent; `yo` speaker-ID mapping for speaker-disjoint calibration is absent.

### 4. Single most informative experiment for the next LAN window (~152 GPU-h remaining)
- **PLAST Stage-0 (0 GPU-h update-norm audit + WiSE-FT interpolation) followed, if earned, by matched-pool L4-LRA (~0.7–1.4 GPU-h).**
- *Why:* With ~152 GPU-h left, the highest-leverage unknown is the **training/freezing recipe that prices every subsequent acquisition**. Stage-0 can falsify L3 on Pareto grounds for 0 GPU-h; if L4-LRA is earned, its parent (`DEACQ-S{11,23}`), calibrated panels (`de`/`es` floors `.109`), and readout machinery already exist on the worker without panel-construction or measurer-calibration risk. (As a cheap parallel eval-only runner-up, **A0 parent D3A3000 zero-shot on Tamil + Hindi** and **KAVEL-V1** — strictly *after* Stage-0 diagnoses the 0.578 coverage loss and verifies disjoint `ka` sentence supply — are high-yield.)

- **Single most important correction (Q1):** Fix the two structural design breaks in the top-3 before LAN queueing: (a) **keep PLAST L4-LRA on the exact as-run PLAST-L3/L4 replay manifest** (do not inject `replay_plusar.jsonl` into a `DEACQ` matched control), and (b) **decouple C7/A0 (parent D3A3000 evaluation) from TAMIL1 Gate 1** while reconciling TAMIL1's zero-AR status with Battery Gate 0.

---

## Q2 — Expressive Fidelity (`expressive/EXPRESSIVE_PATH.md`, cross-checked with `gallery/GALLERY_LAN_PREP.md`)

### 1. Does the proposed causal battery isolate content vs. style transfer?
**No.** While the code trace in §§1–2 is sharp (ruling out explicit pooling and exposing the `[0, 5.0 s)` raw-audio vs. full-file normalised-gallery mismatch), the §3–§4 intervention battery fails to isolate content from style or sequence from pooled statistics.

### 2. Remaining confounders
1. **Prompt length in tokens (`Tv`) & 5.0 s hard-window content drift confound every style manipulation:**
   - Because voice conditioning is an unpooled prefix of `Tv` frames capped at `[0, 5.0 s)`, stripping pauses or compressing duration (`×0.8`) either **shrinks `Tv`** (changing prefix length and voice-to-text attention mass if cropped first) or **pulls entirely new words from `> 5.0 s` into the 5.0 s window** (if manipulated before cropping, since both IT prompts are > 10 s). Stretching pauses (`×2`) or slowing speech (`×1.25`) pushes active speech out of the 5.0 s window, altering speech-to-silence ratio.
2. **Resample-based time-stretch and F0-shift destroy the `H-pool` discriminator by shifting formants/timbre:**
   - Resampling audio (`×0.8/×1.25`, `×0.85/×1.18`) shifts **all spectral formants** (apparent vocal tract length / speaker identity) alongside pitch and duration. Because `H-pool` predicts sensitivity to pooled spectral/F0 statistics, a resample-based "time-stretch" will move the output *even if `H-pool` is 100% true*, falsely rejecting `H-pool`.
3. **Same-seed determinism (`seed 11` + only 1 extra seed `12`) across `n=2` texts severely overstates stability and underpowers variance:**
   - Fixing the flow-matching noise trajectory (`temp=0.3`) makes perturbations look artificially flat inside one basin or discontinuously jumpy across a pause/EOS bifurcation. Without a **multi-seed baseline (e.g., ≥ 5–8 seeds)** on the unperturbed prompt, you cannot separate prompt effects from Monte Carlo seed variance; with only 2 IT texts, findings cannot distinguish general mechanism from 2-sentence artefacts.
4. **Uncalibrated measures miss the actual owner complaint ("tenser / more aggressive"):**
   - `stit.speech_bounds` and `level_stats` track duration/pauses/RMS, not vocal tension, spectral tilt, HNR, or voice quality. F0 contour correlation is uncalibrated/unbuilt; `stit.acoustic` is experimental; `speaker_leakage.py` is calibrated on real speech (not Mimi-decoded generated speech, where `RT→GEN` shift applies). There is also no **Mimi encode→decode codec-ceiling check** on the IT references/prompts to test whether Mimi itself introduces perceived tension/harshness.
5. **The 2×2 crossing (`same/diff words` × `same/diff speaker`) is both under-identified and likely unbuildable as specified:**
   - Same words + same speaker without duplicating the target recording requires two independent recordings of the exact same sentence by the same speaker; same words + different speaker requires parallel multi-speaker IT recordings of those two LibriVox/MLS sentences. Neither is verified to exist. Worse, crossing content × speaker still leaves **style unmanipulated** (there is no verified same-speaker calm-vs-tense prompt pair).
6. **Unverified speaker identity:** `GALLERY_LAN_PREP.md` and `EXPRESSIVE_PATH.md` confirm `prompt_speaker = null` and `prompt_text = null` on all IT rows; same-speaker cells are unexecutable until worker metadata resolves true speaker identity.

### 3. Unnecessary vs. decisive missing cells
- **Drop / replace (confounded or unbuildable):**
  - Drop **resample-speed time-stretch** and **resample F0-shift** (formant-coupled). If DSP rate manipulation is needed later, use pitch/formant-preserving WSOLA/PSOLA with fixed post-crop speech duration.
  - Drop **same-words / different-speaker** unless parallel IT sentences are verified to exist on the worker.
  - For **P6 (silence/zero-length voice)**, do not risk invalid zero-frame shapes when the serving code already implements the exact unconditional prefix `[bos_before_voice]` (CFG uncond path) — compare that alongside a fixed-`Tv` low-level silence prompt.
- **Decisive missing cells:**
  1. **Fixed-`Tv` voice-latent frame permutation / temporal reversal (the killer test of `H-pool`):** Randomly permute or time-reverse the `Tv ≈ 62` Mimi voice-latent frames *after* Mimi encode and *before* `speaker_proj`. This preserves `Tv`, exact frame set, marginal spectrum, timbre, mean F0, energy, and silence fraction identically while destroying all temporal order, rhythm, pause placement, and F0 contour. If output prosody stays within the multi-seed noise floor, **`H-pool` is directly proved at Stage D** with zero audio-DSP confounders.
  2. **Stage-A window-slice & pre-Mimi gain control:** Test `[0, 5s)` raw vs. `[0, 5s)` gain-matched (+10/+13 dB pre-Mimi) vs. `[5s, 10s)` of the same 11 s IT prompt file, plus a **Mimi encode→decode codec-ceiling pass** on the IT reference. This directly tests the exact Stage-A anomalies uncovered in §1A (low raw loudness and 5 s truncation) against the owner's listening report.

- **Single most important correction (Q2):** Replace the formant- and `Tv`-confounded resample manipulations with a **fixed-`Tv` post-Mimi latent-frame permutation/reversal intervention** (a mathematically pure test of `H-pool`), paired with a **Stage-A window-slice + pre-Mimi gain control** and a **multi-seed noise floor (≥ 5 seeds across ≥ 6–8 verified-speaker texts)**.

---

## Q3 — EOS Prep (`eos/EOS_PREP.md`)

### 1. Are E1's negative controls sufficient to distinguish clock, VAD, and text-leakage?
**No — there are three substantive control gaps and one false statistical premise in §7:**
1. **False premise on `clock_t_lsym` (§7):** §7 claims `clock_t_raw`, `clock_t_lsym`, and `clock_t_lsym|mlp` are *"≈ 0.50 elapsed-matched by construction."* That is true only for `clock_t_raw` (which depends solely on elapsed time `t`). If matching is on `t` alone, **`Lsym` and `t/Lsym` are strongly predictive of remaining phones** (at fixed `t = 2 s`, short sentences are near the end while long sentences have ≥ 6 phones left), so `clock_t_lsym` will NOT be ≈ 0.50! Conversely, if the screen matched jointly on `(t, Lsym)`, §4/§7 never states this, and the contrast would only measure speaking-rate variance. This ambiguity must be resolved before reading any margin.
2. **Missing additive/interaction baseline (`Z/VAD + clock_t_lsym/dur_prior`) and missing phoneme-weighted `dur_prior`:**
   - `EOS_PREP.md` rightly flags `dur_prior` as absent/blocking. Importantly, `dur_prior` must be **phoneme-weighted** (expected duration from phone identities/boundaries, not just total symbol count `Lsym`), because FlowLM `L12/L20` attends to the full text prefix and can compute a static phoneme-duration prior even without tracking acoustic progress.
   - Even with separate `clock_t_lsym`, `dur_prior`, `vad_energy_clock`, and `Z` baselines, a FlowLM tap could pass G1 (`margin ≥ 0.15` over the best *single* baseline) simply by combining **static text length (`Lsym`/`dur_prior`) + coarse acoustic rate/pause history (`Z`/`VAD`)** — without tracking phone-by-phone residual content. A **joint `(Z + VAD + dur_prior + clock)` baseline** is required to rule out this additive shortcut.
3. **Missing counterfactual text-leakage control in E1, ambiguous `(b) ≪ (a)` diagnosis, and truncation selection bias:**
   - `Wrong-plan` is only placed in E2 (iii), not E1 — yet E1 is where a plan tap reading static text prefix could mimic remaining-content tracking.
   - In §4's sign-corrected table, `(b) ≪ (a)` (TF-trained head scoring much lower on free-run than a free-run-trained head) is read as *"TF-specific leakage."* That conflates **TF leakage** with **TF→free-run domain shift** (the exact shift E2 investigates!). Distinguishing the two requires checking the reverse direction (free-run-trained head tested on TF) or counterfactual/wrong-plan inputs.
   - Finally, excluding `coverage < 0.999` items (§6) restricts evaluation to clean, non-truncated generations — leaving untested whether the residual head works on the **premature-EOS / runaway-cap failure cases** it is meant to monitor at serving time.

### 2. Is the `-5..+5` lag sweep the right first diagnostic for the `.527` anomaly, or could alignment/span pooling dominate it?
**A global `-5..+5` probe lag sweep alone is NOT sufficient and risks a false negative ("phonetic erasure"):**
- Look closely at coordinator fact (e): **`GENmimi→GENmimi (.527) < GENmimi→GENflow (.618)`**.
  - A simple constant frame lag `L` in `GENmimi` does **not** cleanly explain why a probe trained on `GENmimi` scores **higher** when tested on `GENflow` than on its own `GENmimi` test set!
  - Three mechanisms fit `.527 < .618` much better — and **two of them will look completely flat on a global lag sweep**:
    1. **Per-utterance variable lag or frame-count mismatch between `GENmimi` and `GENflow`:** Mimi encode→decode framing/chunking can alter utterance length by ±1–2 frames per item. If `GENmimi` has item-varying offset (or cumulative drift across concatenated utterances), a single global lag `L` averages misaligned items and stays flat near chance.
    2. **Alignment jitter + 80 ms frame quantization (where span pooling dominates):** At 12.5 fps (80 ms/frame), short consonants last ≤ 1 frame. Forced-alignment (`nat_align`) jitter of even ±1 frame on generated speech corrupts frame-level consonant labels severely; meanwhile `GENflow` latents may be temporally smoother than re-encoded `GENmimi` latents. Evaluating **phone-span pooling** or **long-vowel interior frames (spans ≥ 3 frames)** isolates boundary jitter from true phonetic erasure, yet §3 defers span pooling as unbuilt.
    3. **Representation/normalization mismatch or codec SNR loss:** As `EXPRESSIVE_PATH.md` Stage E notes, `GENflow` operates in `(emb_mean, emb_std)`-normalized space while `mimi.encode_to_latent` outputs raw Mimi latents; moreover, waveform re-encoding adds acoustic noise (classic train-noisy / test-clean effect where clean `GENflow` beats noisy `GENmimi`).
- **The decisive diagnostic that is completely missing before probing:** `GENflow` and `GENmimi` exist for the **exact same 100 generated utterances in the exact same Mimi latent space**. A **label-free per-utterance paired comparison** — checking per-item frame-count delta `len(GENflow[i]) − len(GENmimi[i])`, per-channel mean/std (catching any `emb_mean/emb_std` bug), and per-utterance cross-correlation `cos_sim(GENflow[i][t], GENmimi[i][t+L])` across `L ∈ [-5..+5]` — separates constant lag, variable per-item drift, normalization error, and genuine Mimi re-encode distortion cleanly **before** any noisy forced-aligned labels `y` enter.
- Also flag a minor calibration concern in §0: the lag tool's synthetic shuffled-label null gave `mean_auc_macro = 0.5547` (`best = 0.5712`), well above 0.50; if small-fold/multi-class upward bias puts the null around `.55`, the real `.527` reading is indistinguishable from chance, and the null baseline's upward bias should be understood before using `null_shuffle` as a gate.

- **Single most important correction (Q3):** Add a **label-free per-utterance paired `GENflow[i]` vs. `GENmimi[i]` alignment/normalization diagnostic** (frame-count delta, channel scale/mean, per-utterance lag cross-correlation) alongside **span-interior / span-pooled probing** before interpreting any flat global lag sweep — and in E1, fix the misstated `clock_t_lsym` elapsed-match assumption and add a **joint `(Z/VAD + phoneme-weighted dur_prior)` interaction baseline**.

---

## Q4 — Regression Battery (`battery/REGRESSION_BATTERY.md`)

### 1. Are the tier gates statistically sound?
**Directionally solid, with three concrete statistical gaps:**
- **Strengths:** Paired per-item deltas, non-inferiority (NI) upper-bound gating (`CI-hi ≤ +.015`), Manski bounds on probe legs, fail-fast SCREEN→FULL structure, and explicit `INCONCLUSIVE-by-construction` for uncalibrated measurers.
- **Statistical gaps:**
  1. **Unspecified CI confidence level and `S-EOS` numerical gate:** §3 never specifies whether `CI-hi ≤ +.015` is a 95% two-sided CI (97.5% one-sided NI) or 90% two-sided CI (95% one-sided NI; note `SHORTLIST.md` uses 90% for PLAST equivalence). Worse, `S-EOS` has **no numerical threshold or test statistic** at all ("paired-vs-parent STOP-harm") — on `n=100`, a single noisy cap (+1%) has huge sampling variance.
  2. **Inconsistent paired-PER estimators and an unhandled provisional-rule gap:** §1 allows either `paired_recognition.py` or `plast_paired_delta.py` (which can differ between corpus-aggregate vs. sentence-mean PER); `DE/ES/PT` do not specify whether `point` is median, mean, or aggregate; and the provisional escalation rule (`point ∈ (0, +.015]` and `CI-hi > +.015` → escalate to `n=500`) leaves **`point ≤ 0` with `CI-hi > +.015`** unhandled (hard-failing a leg whose point estimate improved!).
  3. **Uncontrolled family-wise false-block rate under conjunctive gating at `n=100`:** Observed PLAST paired-PER CI half-widths at `n=100` are ~±0.010 (`SHORTLIST.md` §2.3), so even a true zero-regression model frequently crosses `CI-hi > +.015` on at least one of 4–5 conjunctive lineage legs, triggering routine escalations or false blocks.

### 2. Where could the battery still PASS a bad acquisition?
1. **Gate 0 checks only `> 0 rows` instead of replay-minima (`m_c` / expected draws):** Under §4 step 1, a replay pool containing **1 single Arabic row** out of 3,500 passes Gate 0 cleanly, despite being functionally identical to the zero-AR S72-07 failure mode.
2. **SCREEN `S-DONOR` gates only `donor vs FS0`, not `donor vs parent` (or `FS0 vs parent`):** If continuation drift causes `FS0` to drop sharply relative to `parent`, a donor checkpoint that merely preserves parent performance (`donor ≈ parent ≫ FS0`) can achieve `Δ(donor − FS0) ≥ +.30` and pass SCREEN with zero true acquisition.
3. **No collateral intelligibility / speaker-preservation check on the donor language in SCREEN:** On PER-invalid languages (`ta`, `ka`, `hi`, `am`), SCREEN relies solely on the target-segment probe + EOS. A checkpoint that collapses carrier-phoneme intelligibility or voice timbre while triggering the target probe will pass SCREEN.
4. **Unmonitored lineage languages (`en`, `fr`, `it`, `cs`, `yo`):** FULL gates only `AR, DE, ES, PT, HI`. Severe degradation on `en/fr/it` or catastrophic EOS collapse on fragile `yo` (`19/60` baseline caps) goes completely undetected by the conjunctive battery.
5. **Multi-dose selection bias (`100/250/500`) in `F-COST`:** Although `S-DONOR` forbids post-hoc re-gating, selecting the earliest passing save across 3 doses without a pre-specified primary dose or sequential adjustment inflates false-pass rates on noisy `n=100` panels.

### 3. Where could the battery BLOCK a good acquisition?
1. **Guaranteed permanent block today via conjunctive `INCONCLUSIVE = FAIL` on unbuilt legs:** §2/§3 make FULL conjunctive over all listed legs, and §8 explicitly records that `F-VOICE`, `F-GEN-CONTEXT`, and `F-RET-HI` are **BLOCKED / unbuilt (`INCONCLUSIVE-by-construction`)**. Literally **no acquisition can pass FULL** until all three are built and calibrated — directly contradicting Track S's separation from Track C (generalization/compositional legs should scope claims, not block supervised Track-S promotion when unbuilt).
2. **Unquantified `S-EOS` gate and `point ≤ 0, CI-hi > +.015` gap:** A single stochastic `hit_max_frames` event at `n=100` or wide variance on a zero-regression leg can trigger a hard STOP/FAIL.
3. **Underpowered single-seed `n=100` NI gates compounded across 4–5 conjunctive legs** (as above), plus hard-failing when a low-resource shared-symbol leg has an uncalibrated probe.

- **Single most important correction (Q4):** **Split the battery into (a) hard, fully specified Track-S promotion gates** — enforcing **per-language minimum expected replay draws (`≥ m_c`, not `> 0 rows`) in Gate 0**, adding **`donor vs parent`** alongside `donor vs FS0` in SCREEN, pinning a **single paired-PER estimator, explicit CI level, `point ≤ +.015` provisional rule, and numeric paired `S-EOS` threshold**, plus a lightweight `en/fr/it` canary — **versus (b) Track-C / capability-scoping legs (`F-GEN-CONTEXT`, `F-VOICE`, uncalibrated `F-RET-HI`)** whose `INCONCLUSIVE` caps the claim scope instead of permanently blocking promotion.

---

## Brief Cross-Document Note on File 5 (`gallery/GALLERY_LAN_PREP.md`)
File 5 is the cleanest document of the five: it properly verifies `pack_final3` as the local source pack (`4b126fd1…9651e4`), refuses to fabricate Czech orthography or IPA routes from language defaults, and identifies 2 genuine same-voice/different-text pairs (`it`, `pt`). Its main cross-cutting value is surfacing two worker-side blockers that Files 1 and 2 under-stated: missing speaker-ID maps for CV/FLEURS `yo` rows (affecting Q1 C8) and absent `prompt_speaker`/`prompt_text` metadata on IT rows (affecting Q2).

---

## Verdicts

| Question | Verdict | Decisive Rationale |
|---|---|---|
| **Q1 (Acquisition Shortlist)** | **REVISE** | Sound candidate universe, but PLAST L4-LRA breaks matched-control validity by swapping the replay pool, C7/A0 parent evaluation is wrongly gated behind doomed zero-AR TAMIL1 Gate 1 (which itself conflicts with Battery Gate 0), and C1/C7/C8 hide severe pool/measurer blockers. |
| **Q2 (Expressive Fidelity)** | **REVISE** | Excellent code trace (`H-pool` hypothesis is well motivated), but the causal battery's resample and pause manipulations confound `Tv` length, 5 s window content, and spectral formants, run on only 2 texts × 2 seeds, and omit the decisive fixed-`Tv` latent-frame permutation test and Stage-A gain/window controls. |
| **Q3 (EOS Prep)** | **REVISE** | Good engineering hygiene on the lag tool and honest `dur_prior` flagging, but a global probe lag sweep cannot distinguish constant lag from per-utterance length/alignment drift or normalization/codec SNR mismatch (needing a direct label-free `GENflow` vs. `GENmimi` paired check + span-interior pooling), and E1 misstates `clock_t_lsym` elapsed-matching while omitting a joint `(Z/VAD + dur_prior)` baseline. |
| **Q4 (Regression Battery)** | **REVISE** | Right fail-fast architecture and strong reuse of existing tooling, but Gate 0 (`>0 rows`) and SCREEN (no `donor vs parent`) can pass bad acquisitions, while unspecified `S-EOS`/CI rules and conjunctive `INCONCLUSIVE = FAIL` on currently unbuilt scoping legs guarantee blocking good ones. |
| **OVERALL** | **REVISE** | **Do not execute as currently specified.** All five documents show strong fail-closed discipline and honest local-vs-worker provenance tracking, but each of Q1–Q4 carries a load-bearing methodological or gating flaw that can be corrected cleanly on paper before spending LAN GPU-hours. |
