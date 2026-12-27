Confirmed `END OF INPUT` marker; 8 files received (`FILE 1: tamil/TAMIL_TRANSFER.md` [note duplicate header line], `FILE 2: tamil/RETENTION_PANEL_PREREG.md`, `FILE 3: tamil/REPLAY_AUDIT.md`, `FILE 4: plasticity/PLASTICITY_AUDIT.md`, `FILE 5: EOS_DOMAINSHIFT_NOTES.md`, `FILE 6: KAVEL_V1_PREREG.md`, `FILE 7: CURRICULUM_UPDATE.md`, `FILE 8: pipeline/PIPELINE_AUDIT.md`).

---

## Global Separation: Measured Facts vs. Hypotheses / Unverified Claims

### Measured facts (verified in the supplied receipts/code audits)
- **Tamil screen (`TAMIL1`, seed 23, 1,667 FLEURS `ta_in` rows, 200-row retroflex-bearing dev panel, 1 prompt voice, h8 frozen REAL thresholds):** Intervocalic voiceless-letter `ʈ` (`JOINT_CALIBRATED`, perm-null `0/1000`): donor recall `.880 / .940 / .991` (BA `.939 / .968 / .994`) at `100 / 250 / 500` steps vs. FS0 `.350 / .316 / .368` (BA `.672` @100). Approximant is capped `MARKING_LEVEL_MAX` (`.833 / .889 / .889` vs. `.778 / .639 / .667`); lateral `ɭ` and nasal `ɳ` are `FAIL_REAL` (measurer-blocked); Tamil PER floor `.479` is `INVALID_EVALUATOR`.
- **Replay inheritance (builder-code proof):** `ta_screen_entries.py` clones `SA-E1-DGX-KAEJ1-TRAIN2` / `KAEJ1FS02-TRAIN` and never overrides `UPB_REPLAY_MANIFEST` or `--replay-languages`. KAEJ1's replay manifest is `replay_pvdeespt_trim.jsonl` (3,021 rows, 10 languages, `0` AR rows), whereas KAEJ2AR2's AR-protected manifest is `replay_plusar.jsonl` (3,381 rows, `+360` AR rows). In KAEJ1 (S72-07), zero-AR replay caused dose-dependent AR median ΔPER `+.022 / +.042 / +.062` (FS0 `0.000`, `+306` errors), eliminated by `+360` AR rows (`0.0000` median).
- **Plasticity matrix (`DE→ES`, 500 steps, seeds 11 & 23, n=100 panels):**
  - `L4` (joint): ES `.0889 / .0890`, DE `.1113 / .1202`.
  - `L3` (selective: layers `0, 13–23` + `out_eos`; freezes layers `1–12`, `flow_net`, `input_linear`, `out_norm`, `speaker_proj`, `bos_*`, `z_proj`, `conditioner.*`): ES `.0881 / .0922`, DE `.1060 / .0978`. Paired `L3 − L4`: ES `-0.0026 / +0.0056` (seed 23 CI-hi hits `+.0150`); DE `-0.0040` (CI crosses 0) / `-0.0209 [-0.0312, -0.0112]` — DE superiority met in `1/2` seeds only.
  - `L1` (encoder-only): ES `.1287 / .1281` (insufficient both seeds), DE `.0835 / .0843`.
  - Trainer code (`acquire3.py`): encoder always trains (`lr=2e-4`, `wd=0`, clip `1.0`); backbone group uses `lr=1e-5`, `wd=0`, separate clip `1.0`, AdamW `betas=(0.9, 0.95)`, linear warmup 100 then constant LR; frozen parameters are omitted from optimizer and EMA (no silent decay); RNG batch order is scope-invariant.
- **PT domain shift (speaker-disjoint, Mimi latents ±1-frame windows, 6 broad classes) & residual screen:** `RT→RT .868`, `RT→GENflow .446` (inversions; diagonal renorm fails; domain classifier `.736` frame / `.827` utt), `RT→GENmimi .511`, `GENflow→GENflow .828`, `GENmimi→GENmimi .527`, `GENflow→GENmimi .517`, `GENmimi→GENflow .618`. Residual screen (transcribed from `NIGHT_NOTES`): `L20|ridge` primary matched AUC `1.000` vs. `Z|ridge` `0.928` (margin `0.072 < 0.15`, G1 FAIL).
- **Supporting audits (Files 6–8):** KABIG lab ejective CONFIRMED (`+.271 / +.427`), velar INCONCLUSIVE-power (`39` tokens / `3` clusters); `qdryrun.py` / `cmdrender.py` / `panel_validate.py` pure tests pass (`15/15`), while deployed worker lineages (`scripts/` v3 vs. `standalone/` v2) and ledger counts (`428` deployed vs. `464` repo) remain diverged.

### Hypotheses & unverified claims (must not be treated as facts)
- Whether D3A3000 actually possesses *learned* Hindi retroflex competence (G1 `hi` retroflex token/draw census is `BLOCKED-absent`; no calibrated Hindi retroflex cell has ever been run; `hi` PER floor `.547` is uninformative).
- Whether `TAMIL1`'s `.880/.940/.991` reflects Hindi-carried reuse, Tamil-specific allophonic learning, or single-voice / unmeasured generated-twin-FA / alignment-coverage artifacts.
- Whether the worker actually executed `ta_screen_entries.json` unmodified with `0` AR rows (checklist L1–L4 `BLOCKED-absent`) and what AR/DE/ES/PT/HI retention `TAMIL1` actually exhibits.
- Whether PLAST worker entries kept `acquire3.py` defaults, what the measured `‖Δ_backbone‖₂` and `progress.jsonl` trajectories are, and whether Seed 23's `-0.0209` DE edge is localization (`H-loc`), backbone dose (`H-size`), or single-seed variance.
- Whether Tamil `h8` uses the same encoder/backbone family as Pocket-TTS `L12` (`EOS_DOMAINSHIFT_NOTES.md` explicitly flags this as unverified on Mac), and whether `GENmimi→GENmimi = .527` reflects true latent-space loss vs. a capture/alignment/frame-shift defect.

---

## Q1 — Tamil Retroflex Transfer

**Verdict: REVISE**

### Assessment
1. **The Hindi-only arm (`A3`) is conceptually asymmetric and confounded on an already-Hindi parent.**
   - **If A3 passes on Tamil**, it is informative: boosting Hindi retroflex exposure transfers cross-lingually to Tamil (showing shared machinery is active and *not* saturated in D3A3000).
   - **If A3 fails on Tamil**, it does **not** rule out Hindi reuse in `A2` and does **not** prove acquisition-from-zero, for three independent reasons:
     1. *Parent already has Hindi*: D3A3000 already trained on 1,518 `hi` rows in G1 plus `hi` in the replay pool across DE→ES→PT→AR. Adding *more* Hindi tests marginal Hindi-dose transfer, not whether *pre-existing* G1 Hindi enabled `A2`'s 100-step speed.
     2. *`lang_film` conditioning confound (cross-checked against File 4 §1)*: `acquire3.py:537-544` allocates and trains a new `lang_film.w` row for `ta` in `A2`, whereas `A0` and `A3` have no trained `ta` FiLM row. Testing `A0`/`A3` on Tamil without explicitly controlling the inference language-ID (e.g., comparing default/unk vs. `hi` FiLM conditioning) confounds phonetic representation with missing language-ID conditioning.
     3. *Severe allophonic/label mismatch (`ட → ʈ`)*: File 1 §2 notes that Tamil `ta_donor_prep.py` maps letter `ட` to `ʈ` unconditionally (`ɖ` = 0 tokens), yet phonetically **intervocalic singleton Tamil `ட` surfaces voiced/flapped `[ɖ / ɽ]`** (contrasted with intervocalic dental `த [ð]`), whereas Hindi `ʈ` is **voiceless `[ʈ]`** and voiced retroflex is labelled `ɖ`. Thus `A3` trains voiceless `[ʈ]` on symbol `ʈ` (and voiced `[ɖ]` on `ɖ`), while the Tamil intervocalic probe — calibrated on Tamil letter-route labels — tests **voiced/flapped `[ɖ/ɽ]`** on symbol `ʈ` (potentially mixing manner `[stop/flap vs fricative]` with place!). That mismatch alone can make `A3` fail on Tamil even if the retroflex place feature is genuinely shared.
2. **Not the minimal discriminating design.**
   - **Zero-train-GPU diagnostics are missing before `A3`:**
     - `A0` (parent zero-shot) on Tamil (tested with both default and `hi` `lang_film`) + calibrated Hindi `ʈ|t` and `ɖ|d` cells.
     - **Reverse-transfer readout of existing `TAMIL1@500` on Hindi `ʈ|t` and `ɖ|d` (0 train GPU):** If `TAMIL1@500` moves Hindi `ɖ|d` (voiced) more than `ʈ|t` (voiceless) — or degrades Hindi `ʈ` — you immediately diagnose both shared-representation coupling and the intervocalic voicing mismatch without training a single step.
     - `A5` context holdout on existing `TAMIL1@500` — specifically prioritizing **geminate `ʈː` vs. `tː`** (both genuinely voiceless stops, stripping out the intervocalic `[ɖ/ɽ]` vs. `[ð]` voicing/manner confound) alongside initial/final contexts.
   - **Arm `A4` (host-holdout: train on `ɳ/ɭ/ɻ`, test on `ʈ`) is currently premature/invalid:** Every non-stop retroflex host in Tamil is either `FAIL_REAL` (`ɭ`, `ɳ`) or `MARKING_LEVEL_MAX` (`ɻ`), so `A4` cannot satisfy the design's own donor-floor rule ("gap uninterpretable if donor not acquired"). Moreover, dropping every sentence containing `ட` (8,913 tokens in 1,667 rows) creates a severe text/speaker selection bias.
3. **Remaining confounders that threaten even the baseline `.880/.940/.991` reading:**
   - **Unmeasured generated-domain twin FA and alignment coverage/Manski bounds** on generated plain-`t` Tamil sentences (File 1 §3.3.4).
   - **Single prompt voice (`n_voices = 1`)** and single seed (23).
   - **FLEURS cross-lingual parallel sentence overlap:** `hi_in` train and `ta_in` dev share parallel source sentence IDs (with Sanskrit/tatsama cognates and proper nouns); filtering by exact FLEURS sentence ID plus text/IPA n-grams is mandatory.

- **Single most important correction:** Defer `A3` and `A4` until the 0-train-GPU disambiguators finish (`A0` on Tamil with `unk` vs. `hi` `lang_film` + calibrated Hindi `ʈ|t` & `ɖ|d`, reverse-transfer of existing `TAMIL1@500` on Hindi `ʈ|t` & `ɖ|d`, generated plain-`t` twin FA + multi-voice panel + FLEURS sentence-ID overlap + voiceless geminate/non-intervocalic `A5`), and re-frame `A3` explicitly as *marginal Hindi-dose transfer* (accounting for the `ʈ`/`ɖ` allophony and `lang_film` mismatches) rather than a falsifier of pre-existing G1 Hindi reuse.

---

## Q2 — Zero-AR Replay Inheritance & Tamil Retention

**Verdict: REVISE**

### Assessment
1. **Research-only status:** **Yes, unequivocally.** Treat `TAMIL1` checkpoints as strictly research-only (non-promotable, never a lineage parent) until worker L1–L4 and AR retention are measured — and if L1 confirms `0` AR rows as proved in the builder, `TAMIL1` should remain permanently research-only (do not promote a zero-AR, single-seed, single-voice, `CANDIDATE_RULE_EXECUTION_CLEAN` screen checkpoint; retrain with `replay_plusar.jsonl` if a lineage anchor is desired).
2. **Ordering and gating of the retention panel (`RETENTION_PANEL_PREREG.md`):**
   - **Make execution fail-fast instead of running all 4 language legs at once:**
     1. *Gate 0 (0 GPU-h):* Run `REPLAY_AUDIT.md` §4 L0–L3 (confirm as-run manifest/AR count and worker AR real-speech PER floor).
     2. *Gate 1 (fail-fast):* Run **`R-AR` + paired `R-EOS`** first on `TAMIL1@500` and `TAMIL1FS0@500` (reusing hash-identical `D3A3000` AR generations if already present on the worker). Under S72-07 (`+.042` at 500 steps), `R-AR` has a high prior of failing; if it fails, **stop before spending GPU on DE/ES/PT** (optionally read `TAMIL1@100` on AR only if you want to know whether the 100-step `.880` save escaped AR damage).
     3. *Gate 2 (conditional on Gate 1 PASS):* Run `R-PT` (highest EOS fragility), `R-DE`, `R-ES`, **`R-HI` (currently missing!)**, and multi-voice `R-TA` v2.
   - **Four specific gate defects in `RETENTION_PANEL_PREREG.md` §2 to fix before commit:**
     1. *Missing `R-HI` leg:* Hindi is the only parent language sharing `ʈ/ɳ/ʂ` symbol IDs with Tamil, and Tamil's intervocalic `ட→ʈ` is voiced/flapped whereas Hindi `ʈ` is voiceless. Direct phonetic interference on Hindi `ʈ|t` and `ɖ|d` probes is a first-order retention risk omitted from the prereg.
     2. *Self-contradictory `R-EOS` gate:* §2 triggers STOP-harm at `caps8 > 2.0%`, yet §1 notes the parent `D3A3000` is *already* at `2.26% > 2.0%`. Write `R-EOS` as a **paired delta vs. parent** (while keeping absolute `≤ 2.0%` as a separate promotion blocker).
     3. *Over-strict `R-AR` aggregate gate:* Requiring `aggregate error delta ≤ 0` on 100 items gives ~50% false failure under pure zero-effect sampling noise. Use a pre-registered paired NI margin on both median and aggregate ΔPER (e.g., `≤ +.010`, CI-hi `≤ +.015`) plus explicit NI margins for both `q|k` and `ʕ|ħ`.
     4. *Underpowered n=100 point-only NI gate on DE/ES/PT:* Point `≤ +.015` with ±0.010–0.015 CI halfwidth admits true regressions up to ~`+.030` PER (~27% relative on DE/ES). Either require `CI-hi ≤ +.015` (with a pre-registered n=500 escalation band if point ∈ `(0, +.015]`) or explicitly cap n=100 PASS as `RETENTION_SCREEN_PROVISIONAL`.
3. **Consequence for the 100-step `.880` acquisition claim itself:**
   - **Limited, bounded caveat — does NOT invalidate `.880` as a measured screen result, but scopes it:** Donor share stayed `0.25`, so Tamil donor draws were unchanged; however, omitting 360 AR rows shifted replay composition (`3381/3021 = +11.9%` more draws for the 10 remaining replay languages, including `hi`, and zero gradient contention from Arabic uvular/pharyngeal targets). The `.880` curve is therefore **MEASURED for the zero-AR recipe**, and must be re-confirmed (not assumed identical) under `replay_plusar.jsonl`. The *much larger* threats to `.880` remain single prompt voice, unreceipted generated twin-FA/Manski bounds, and intervocalic `[ɖ/ɽ]`-vs-`[ð]` allophony (Q1).

- **Single most important correction:** Convert `RETENTION_PANEL_PREREG.md` to a **fail-fast sequential gate (L0–L3 → `R-AR` + paired `R-EOS` before DE/ES/PT)**, fix the self-contradictory `R-EOS` (`>2.0%` already breached by D3A) and noisy `R-AR` (`≤0` errors) / point-only n=100 NI criteria, and add a calibrated **`R-HI` retroflex probe leg** to catch direct `ʈ` interference.

---

## Q3 — Plasticity (`L3` vs. `L4` Step-Size Confounder)

**Verdict: REVISE**

### Assessment
1. **Is `L4-LRA` the right minimal control vs. post-hoc weight interpolation?**
   - **Code audit (`PLASTICITY_AUDIT.md` §§1–4) is solid:** Freezing does not alter per-parameter AdamW step size on shared layers (`lr=1e-5`, separate per-group clipping, frozen tensors excluded from optimizer/EMA); it reduces total backbone displacement `‖Δ_backbone‖₂` and eliminates updates in layers `1–12` **and `flow_net`** (plus `input_linear`, `out_norm`, `speaker_proj`, `z_proj`, `bos_*`).
   - **Post-hoc interpolation (`θ_backbone(α_s) = θ_0 + α_s Δ_L4`, keeping `L4` encoder, plus full-model interpolation) and existing `L4@250` are NOT replacements for `L4-LRA`, but they ARE a strictly cheaper 0-train-GPU screening stage that must precede `L4-LRA`:**
     - *Advantage of post-hoc interpolation:* Zero training GPU, exact `‖Δ_backbone‖₂` match (0% dose error; avoids AdamW/clip nonlinearity and dose-invalidity risk). If interpolated `L4` (WiSE-FT) or `L4@250` *already* matches `L3` on both ES and DE, selective freezing is **immediately falsified on practical Pareto grounds** without training `L4-LRA`.
     - *Limitation of post-hoc interpolation:* Pulling back only the backbone after training breaks encoder–backbone co-adaptation and can degrade ES artificially. So if interpolation fails ES noninferiority while recovering DE, it does *not* prove `H-loc` — *that* is when online `L4-LRA` earns its ~0.7 GPU-h (because `L4-LRA` lets the encoder co-adapt online to the `α`-scaled backbone).
   - **Additional caveat on `H-loc` attribution:** Because `L3` freezes both layers `1–12` and `flow_net`, even a clean `L4-LRA` win for `L3` establishes *subset-freezing localization* (`{layers 1–12 + flow_net + proj}`), not specifically middle-transformer-layer localization.
2. **Two major statistical/design defects in `PLASTICITY_AUDIT.md` §7:**
   - **Rule-1 violation in the `H-size` decision rule:** Calling `H-size` supported when `ΔDE(L4-LRA, L3)` has "point within `±0.015` with CI including 0 at both seeds" mistakes a noisy/underpowered interval crossing zero (`±0.010–0.015` halfwidth at n=100) for statistical equivalence. Frame the outcome asymmetrically (**`H-loc` NOT supported / `L3` fails superiority over dose-matched `L4`**), or require the *entire* 90%/95% CI to fall inside `[-0.015, +0.015]` to claim equivalence.
   - **Testing a 1-of-2-seed effect on the same 2 seeds:** In the original matrix, Seed 11 showed **no `L3` DE advantage over full `L4`** (`-0.0040`, CI crosses 0, ES `-0.0026`), while Seed 23 showed DE `-0.0209` paired with slightly worse ES (`+0.0056`, CI-hi `+.0150` — right at the NI boundary). That cross-seed pattern is consistent with Seed 23 `L3` simply sitting slightly earlier along the same ES–DE Pareto tradeoff (or Seed 23 `L4` taking a noisier/larger step). Inspecting `progress.jsonl` (`donor_dev` vs. `replay_dev`) and `plast_update_audit.py` across seeds 11 and 23 (0 GPU-h) should happen *before* committing GPU to `L4-LRA`.
3. **What falsifies "selective freezing helps" here?**
   - (a) Post-hoc backbone interpolation of `L4` (WiSE-FT) or an earlier `L4` save (`L4@250`) matches or dominates `L3` on `(ES, DE)` at 0 training cost;
   - (b) Online `L4-LRA` achieves `ΔDE(L4-LRA, L3) ≤ 0` (or fails `H-loc` superiority `CI-lo > 0` on Seed 23 / shows negative point on Seed 11) while staying ES-noninferior to `L4`;
   - (c) A third seed (or larger n=500 DE/ES eval) fails to reproduce `L3`'s DE edge over full `L4`, showing the Seed 23 `-0.0209` was seed/sample variance;
   - (d) `plast_update_audit.py` shows `L4` had an anomalous Seed-23-only norm/clip spike relative to Seed 11.

- **Single most important correction:** Sequence **0-train-GPU worker diagnostics first** (`config.json`, `progress.jsonl`, `plast_update_audit.py`, `L4@250`, and post-hoc backbone interpolation `θ_0 + α_s Δ_L4` — gating `L4-LRA` only if interpolation breaks ES co-adaptation), and **remove the "CI includes 0 = H-size supported" equivalence fallacy** from the §7 decision rule.

---

## Q4 — EOS Residual-Content & Domain Shift

**Verdict: REVISE**

### Assessment
1. **Is the representation-space hypothesis the right reading? Not yet — a glaring anomaly in the measured table contradicts a pure representation-space reading.**
   - Look closely at the PT Mimi-latent table in `EOS_DOMAINSHIFT_NOTES.md`:
     - `RT → RT = 0.868`
     - `GENflow → GENflow = 0.828`
     - **`GENmimi → GENmimi = 0.527` (near chance!)**
     - **`GENmimi → GENflow = 0.618` (higher than `GENmimi → GENmimi`!)**
   - **Why this challenges the representation-space narrative:** If real speech is strongly separable in Mimi space (`0.868`) and generated native latents are strongly separable (`GENflow → GENflow = 0.828`) and generated PT audio is intelligible (PER near floor `.223`), then re-encoding that intelligible audio with Mimi (`GENmimi`) **should not collapse within-domain `GENmimi → GENmimi` broad-class AUC to `0.527`!** Worse, a linear probe trained on `GENmimi` scoring `0.618` on `GENflow` vs. `0.527` on `GENmimi` itself is a classic signature of **frame-alignment / Mimi encode-decode latency shift / ±1-frame window misalignment (or scale/resample corruption) in the `GENmimi` capture path** — not intrinsic phonetic erasure by Mimi! Similarly, a 1-frame causal lag in `GENflow` (or mean/sign shift) could contribute to `RT → GENflow = 0.446` inversions.
   - **Second gap — unverified Tamil `h8` vs. Pocket-TTS `L12` equivalence:** File 5 cites Tamil `h8` transfer from generated waveforms as evidence for *backbone-tap* (`L12`) transfer, yet explicitly records in `NOT verified` that it did not verify whether the Tamil `h8` extractor is even the same model family as Pocket-TTS FlowLM `L12`! If Tamil `h8` is an external waveform SSL encoder (e.g., HuBERT/WavLM/MMS hidden layer 8) rather than Pocket-TTS's autoregressive transformer, equating Tamil `h8` with Pocket-TTS `L12` is a category error.
2. **Do E1 and E2 as specified decide it? Not without three targeted fixes — several alternative explanations survive:**
   - **Confounder 1 in E2 (Text-conditioning leakage in `L12`):** Pocket-TTS `L12` is conditioned on the **text/IPA plan**, whereas Mimi latents are acoustic-only. A high `RT → GEN` AUC in `L12` can arise purely from the text/IPA conditioning token stream rather than acoustic realization of the generated waveform! E2 must include a **text-ablated or wrong-plan (variant-a) control** to verify `L12` is reading acoustics rather than echoing the text plan.
   - **Confounder 2 in E2 (Asymmetric capture paths):** E2 compares **native free-run** `FREECAP L12` against **decode→re-encoded** `GENmimi` — conflating *space* (`L12` vs. Mimi) with *path* (native generation vs. decode→re-encode, where native `GENflow → GENflow` was already `0.828`!). E2 must compare matched paths: native (`GENflow` vs. native `FREECAP L12`) AND waveform-re-encoded (`GENmimi` vs. re-encoded `L12` and, if distinct, the actual Tamil `h8` SSL extractor), preceded by a **frame-lag sweep (`-5..+5` frames) and phone-span pooling check on `GENmimi`**.
   - **Confounder 3 & sign error in E1:**
     1. *Missing `dur_prior` baseline:* File 5 notes `dur_prior` was absent from the TF screen, yet omits `dur_prior` (elapsed frames, text/IPA length, expected remaining duration) from E1's explicit baseline list alongside `Z|ridge` and `eos_logit_raw`. Without `dur_prior`, `L20` beating `Z` can reflect trivial position/duration tracking rather than remaining-content verification.
     2. *Inverted decision-rule sign:* File 5 writes `"(b) ≫ (a) would indicate TF-specific leakage inflating the original screen"` where `(a)` = trained on free-run, `(b)` = TF-trained carried to the **same free-run test set**. TF-specific leakage that fails in deployment causes `(b)` to **collapse** on free-run (`(b) ≪ (a)` or both failing), not `(b) ≫ (a)`!

- **Single most important correction:** Before interpreting PT collapse as a "Mimi vs. backbone representation-space" effect, **audit the `GENmimi → GENmimi = 0.527` vs. `GENflow → GENflow = 0.828` paradox (frame-lag/alignment/span-pooling check) and verify Tamil `h8`'s actual extractor**; then revise E2 to match native vs. re-encoded paths and control for text-plan leakage in `L12`, and revise E1 to include `dur_prior` and fix the inverted `(b) ≫ (a)` sign.

---

## Summary Verdicts

| Question | Verdict | Single Most Important Correction |
|---|---|---|
| **Q1 (Tamil transfer)** | **REVISE** | Defer `A3`/`A4`; run 0-train-GPU disambiguators first (`A0` with `unk` vs. `hi` `lang_film` + calibrated Hindi `ʈ\|t`/`ɖ\|d`, reverse-transfer of existing `TAMIL1@500` on Hindi, generated plain-`t` twin FA, multi-voice + FLEURS ID overlap + voiceless geminate `A5`), and account for the `ட→ʈ` intervocalic voicing/allophony and `lang_film` confounds before any Hindi-arm attribution. |
| **Q2 (Zero-AR inheritance)** | **REVISE** | Keep `TAMIL1` strictly research-only; gate `RETENTION_PANEL_PREREG.md` sequentially fail-fast (`L0–L3` → `R-AR` + paired `R-EOS` before DE/ES/PT), fix the self-contradictory `R-EOS` (`>2.0%` already failed by D3A) and noisy `R-AR` (`≤0`) / point-only n=100 NI gates, and add an `R-HI` retroflex probe leg. |
| **Q3 (Plasticity)** | **REVISE** | Run 0-train-GPU worker audits (`config.json`, `progress.jsonl`, `plast_update_audit.py`, `L4@250`, and post-hoc backbone interpolation `θ_0 + α_s Δ_L4`) before training `L4-LRA`, and remove the Rule-1 equivalence fallacy ("CI includes 0 = H-size supported") from the §7 decision rule. |
| **Q4 (EOS / domain shift)** | **REVISE** | Audit the `GENmimi→GENmimi = 0.527` vs. `GENflow→GENflow = 0.828` alignment/codec-latency paradox and verify Tamil `h8`'s extractor identity first; control for `L12` text-conditioning leakage and path asymmetry in E2, and add `dur_prior` + fix the inverted `(b) ≫ (a)` sign in E1. |

### Overall Verdict: **REVISE BEFORE EXECUTION**
The eight documents show strong scientific discipline in separating local proofs from `BLOCKED-absent` worker facts (Files 3, 6, 7, and 8 are largely sound operationally, with `KAVEL_V1_PREREG.md` ready for its Stage-0 dump audit). However, every one of the four focal experimental designs (Q1–Q4) contains a specific methodological, statistical, or mechanistic confound that can either misattribute a result or waste GPU before cheaper 0-train-GPU checks settle the question. Incorporate the four targeted revisions above before freezing preregistrations or queueing new GPU training arms.
