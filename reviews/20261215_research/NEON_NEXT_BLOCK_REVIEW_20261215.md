Confirmed: I can see the `END OF INPUT` marker and all **6** inlined files (`CPU_AUDITS_20261215.md`, `PROSODY_AND_DURATION.md`, `CAUSAL_EMA_RESULTS_20261215.md`, `G1_MIT_IPA_COMPARISON.md`, `NEON_PROPOSALS.md`, `NEON_RESEARCH_PROPOSALS.md`).

> **Scope & authorization notice:** This is a read-only scientific design review. No training, queueing, checkpoint modification, upload, or budget change is authorized.

---

## MEASURED

All items below are strictly classified by evidence class (`MEASURED`, `EXPLORATORY`, `INCONCLUSIVE`, `HYPOTHESIS`) and evidence level (`Exploration`, `Confirmation`, `Publishable`).

### Track 1 — Prosody, duration, and EOS (`Exploration` / CPU forensics)
- **MEASURED (CPU forensics on saved A1 EMA artifacts, `CPU_AUDITS_20261215.md`, `CAUSAL_EMA_RESULTS_20261215.md`):**
  - Seed 11 has **0/127** frame caps and exact byte/field identity (`waveform SHA-256`, frames, duration, cap flag, filename) against the existing A1 EMA baseline across all 127 rows (`seed11_identity_pass=true`).
  - Seed 29 has **10/127** caps (`1 cs, 2 xh, 7 yo`); seed 47 has **8/127** caps (`1 cs, 1 en, 2 xh, 4 yo`). **15/18 (83%)** cap hits occur in Yoruba (`11`) and Xhosa (`4`).
  - Every cap row terminates at exactly **240 frames / 19.2 s** with 25–80 text segments; the EOS logit trace **never crosses `-1.0`** (seed-29 maxima `-3.733` to `-2.008`; seed-47 maxima `-3.713` to `-1.524`; final logits also `< -1.0`).
  - Across all 127 rows, seeds 29/47 shift mean duration by `+0.77–0.83 s` relative to seed 11.
- **MEASURED (G1 training recipe receipt, `PROSODY_AND_DURATION.md`):**
  - G1 (`hybrid_v3`, Pocket TTS English 24-layer foundation): 11,412 rows, 22.2547203 target-audio hours, 8,000 steps, batch 8, 1.9014766 h trainer wall-clock GPU time, 707,650 segments, **0 punctuation rows**, 9,325 stress rows, 1,441 tone rows, **11,012/11,412 (96.5%) `self_prompt=true`**. `UPB_TRIM_SILENCE` defaults off and is not persisted in receipts.
- **EXPLORATORY (A1 EMA causal readout, `CAUSAL_EMA_RESULTS_20261215.md`):**
  - Typed boundary channel is causally active at seed 11 (0/206 identity-control diffs across no-op/no-event controls). On 18 internal-event rows, uncalibrated RMS boundary hit rate drops from `0.6389` to `0.1389` (`null_known_true`) and `0.1944` (`unknown_boundary`), with 1 cap hit in `null_known_true`. Position shift does **not** relocate pauses (distance to shifted target `0.1024` vs baseline `0.0933`, interaction `-0.0584` on `n=11`); type-swap is unidentifiable/placebo-like.
  - Exploratory CFG readout on G1: `cfg=2` shortens speech span and removes internal pauses relative to `cfg=1` while reducing cap hits.
- **INCONCLUSIVE:** Mechanism of seed-29/47 caps; completeness/naturalness of A1 or G1 (20-row completion calibration accepts wrong-final and babble-tail controls; STIT RMS has `calibrated_vad=false`, `word_alignment=false`).

### Track 2 — MIT G1.1 IPA comparison (`CPU_ONLY_PROVISIONAL`, `Exploration`)
- **MEASURED (Deterministic two-build CPU audit, `same_build == []`, `G1_MIT_IPA_COMPARISON.md`, `CPU_AUDITS_20261215.md`):**
  - `data/r9pool7s/train.jsonl` joins 11,412/11,412 rows with zero conflicts/misses to historical `pilot_xhsn/data_N/train_ipa.jsonl` (`transcript == ipa_full` for all 11,412 rows).
  - Route breakdown: **3,464** `CANDIDATE_RULE_EXECUTION_CLEAN` (`sw 1,959`, `xh 229`, `yo 1,276`), **9** `TRANSFORM_NON_IDENTITY` (`sw 9`), **612** `UNSAFE_TRANSFORM` (`sw 32`, `xh 119`, `yo 461`), **2** `WORD_ALIGNMENT_MISMATCH` (`yo 2`: 31 orthographic/MIT words vs 30 historical full-IPA/source words, split 7 prompt / 23 target), **7,325** `NO_MIT_TABLE` (`cs 1,991`, `en 1,816`, `hi 1,518`, `it 2,000`).
  - Unsafe row-level causes: `sw` (32: edge punct 31, norm-word 32, hyphen 14); `xh` (119: edge punct 117, norm-word 119, hyphen 110); `yo` (461: edge punct 460, norm-word 461, pre-rewrite 434, hyphen 106, **unmapped 184**).
  - Event counts (non-row): 243 unmapped passthroughs, 75–77 dropped combining marks, 54 diacritic-base fallbacks, 21 schema-unknown characters, 362 lossy hyphen removals, 115 punctuation passthrough cleanups, 72 word-count changes, 56 unexpected edge-punctuation events, 26 apostrophe strippings, 4 non-ASCII whitespace events.
  - On `CANDIDATE_RULE_EXECUTION_CLEAN` target slices, core IPA equality with historical labels is **1,902/1,959 (97.1%)** in `sw` (but stress drops `14,810 -> 0` and syllabics double `246 -> 453`), **26/229 (11.4%)** in `xh`, and **120/1,276 (9.4%)** in `yo` (segment-grid equality `365/1,276 = 28.6%`, while bearer-anchored tone totals match `21,278/21,278`).
- **INCONCLUSIVE:** Whether MIT labels are acoustically superior or even faithful to real G1 audio; upstream licence/lineage of candidate MIT tables; `c3c7bd7+review-fixes` is a dirty descriptive label, not an immutable commit.

### Track 3 — Main UPB compositional backbone (`Exploration` / `HYPOTHESIS`)
- **MEASURED (prior reports cited in `NEON_PROPOSALS.md`):**
  - Codec round-trip preserves slow pharyngealisation (`zˤ` M1 `0.577 -> 0.569`) but degrades uvular `q` (`-13%` probe / `-56%` recogniser loss on real-speech codec round-trip). `mod_scale > 1` degrades base-consonant identity across seeds. Real-speech `sˤ` probe is invalid.
- **HYPOTHESIS (unverified causally):** Mechanisms M1–M5 and Diagnoses 1–3 (hyperspherical `out_norm`/L2 collapse + `ctx_blocks` n-gram Voronoi hashing; 12.5 Hz 80 ms frame bottleneck + unaligned prefix attention; prompt-pathway language/channel leakage bypassing `lang_dropout`). Old C1 greedy counts are **not** valid compositional evidence.

---

## DIAGNOSIS

### 1. Prosody / EOS: what the cap forensics rule out and what remains
**Ruled out:**
1. *Seed-11 staging or checkpoint mismatch:* disproved by exact 127/127 waveform and metadata identity.
2. *Threshold-chatter / post-stop tail near `-1.0`:* disproved because cap-row EOS maxima lie between `-3.733` and `-1.524` (and final logits stay `< -1.0`). Lowering the EOS threshold is **invalid**—setting a threshold below `-3.73` would cause massive premature truncation on normal utterances without fixing the underlying failure to reach an EOS state.
3. *Simple deterministic length overflow:* disproved because cap rows have 25–80 segments (easily fitting inside 19.2 s) and terminate cleanly at seed 11.

**What remains confounded (four hypotheses):**
1. **Decoder stochasticity + autoregressive exposure bias (H4/H5):** Different initial noise / sampling paths at seeds 29 and 47 push latent rollouts off the training manifold into a babble, repetition loop, or low-energy stall where the stop head never sees a terminal acoustic/attention pattern.
2. **Stop-head / text-to-EOS coupling weakness (H5 + M1 alignment drift):** Because EOS is supervised only on terminal frames (without remaining-segment progress or punctuation/final-silence supervision), if cross-attention drifts or stalls mid-utterance, the stop head receives no completion cue. The **83% concentration in `yo` (11/18) and `xh` (4/18)**—the smallest (`xh`, 348 rows) and densest tone-marked (`yo`) subsets—strongly points to alignment fragility or corpus-specific EOS weakness rather than pure isotropic noise.
3. **Prompt-rate / channel / continuation bias (H2 + Diagnosis 3):** 96.5% `self_prompt=true` continuation training couples prompt acoustics tightly to speaking rate and language/channel regime; a mismatch or slow/noisy prompt can stretch or stall generation.
4. **Target/data or A1-boundary defect (H1/H3):** Mid-sentence training cuts, unlogged trimming, or an unintended interaction introduced by the A1 typed-boundary representation (note: 1 cap hit also occurred in `null_known_true` at seed 11). Critically, we do not yet know *what is acoustically inside* the 18 cap waveforms (post-text silence, repetition loop, stretched speech, or babble).

**Smallest discriminating probe (zero artificial silence):**
- First, **CPU-only forensic inspection of the existing 18 cap waveforms + seed-11 twins** (frame-level periodicity/spectral flux, dual-family SSL self-recurrence matrix to separate loop vs babble vs stall vs post-text silence, forced alignment on validated cells, plus a 100% listening/spectrogram audit of all 18 files—fast and definitive).
- Second, **teacher-forced EOS logit & attention-cursor tomography** comparing (a) real ground-truth audio latents, (b) seed-11 clean generated latents, and (c) seed-29/47 cap generated latents on those exact 18 rows.
  - *Discriminates cleanly:* Weak teacher-forced EOS on *real* `yo/xh` latents $\Rightarrow$ stop-head/target-data defect; strong teacher-forced EOS on real/seed-11 latents + stalled attention cursor on seed 29/47 $\Rightarrow$ alignment drift (M1) + exposure bias; strong EOS on real latents + drifting latent trajectory with normal cursor $\Rightarrow$ decoder stochasticity/flow drift.
- Third, a **tiny generation-only factorial check** on the unique cap-prone rows + matched non-cap controls across `{G1 vs A1}`, `{deterministic/low-temp vs default sampling}`, `{EMA vs raw}`, `{cfg 1.0/1.5/2.0}`, and `{slower vs faster consented prompts}` across 5 seeds (`11, 29, 47, 73, 101`).

### 2. MIT G1.1: are the 612 unsafe rows mostly harmless orthography repairs?
**No — treating all 612 rows as deterministic orthography/Unicode cleanup would silently corrupt Yoruba phonemics.** The stratification reveals two sharply different failure regimes:
- **`sw` (32 unsafe) and `xh` (119 unsafe):** Dominated by edge punctuation (`31/32`, `117/119`) and hyphens (`14/32`, `110/119`), with zero alignment failures. A large fraction here is *potentially* deterministic punctuation/Unicode cleanup, **except** lossy hyphen removal (`362` events across the pool) can merge/split phonological words or alter morphophonemic boundaries and cannot be assumed phonetically invariant without proof.
- **`yo` (461 unsafe + 2 alignment fails):** Contains **184 rows with unmapped characters**, plus across routed rows **75–77 dropped combining marks**, **54 diacritic-base fallbacks**, and **21 schema-unknown outputs**. In Yoruba, combining marks and subdots encode **lexical tone (`H/M/L`) and vowel quality (`e/ẹ`, `o/ọ`)**—dropping a combining mark or falling back to a base character changes the phonemic sequence.
- **Even the "clean" stratum is unvalidated:** On `CANDIDATE_RULE_EXECUTION_CLEAN`, MIT disagrees with historical core IPA on **88.6% of Xhosa rows (`203/229`)** and **90.6% of Yoruba rows (`1,156/1,276`)**, and strips all `14,810` Swahili stress marks while nearly doubling Swahili syllabic marks (`246 -> 453`). Because historical Yoruba used rules (not eSpeak), this is not even an eSpeak-vs-MIT comparison.

**What may be repaired without changing the phonetic sequence:**
- *Permitted (only with deterministic invariance proof):* Explicit NFC/NFD canonicalization *prior* to table matching (to prevent decomposed tone+subdot sequences from falling through), non-ASCII whitespace normalization, and allowlisted outer-edge punctuation stripping—**admitted only if** zero combining marks are dropped, zero diacritic-base fallbacks occur, zero unmapped/schema-unknown symbols appear, word count is unchanged, and the resulting phone/tone/modifier sequence is provably identical to an uncorrupted reference parse.
- *Forbidden as silent repair:* Unmapped passthroughs, dropped combining marks, diacritic-base fallbacks, apostrophe stripping, schema-unknown outputs, and lossy hyphen deletion (each requires an explicitly reviewed language rule or fail-closed quarantine).

**Handling the two Yoruba word-count mismatches (31 vs 30 words):**
- Fail-closed quarantine (`S5_ALIGNMENT_MISMATCH`, excluded from training; 2/1,739 = 0.11% of `yo`). Perform a read-only diff of those exact two utterances solely to verify whether a systematic tokenizer discrepancy (e.g., hyphen/space/apostrophe splitting) could be silently hidden in other rows with compensating count changes. Do not force-merge them into the clean pool.

### 3. Main UPB science: the slow-modifier vs fast-core-feature gap
The central unresolved scientific question of UPB is **why slow secondary articulation (`zˤ`) shows controllable/compositional transfer while fast sub-segmental core contrasts (`place × manner × voicing`) do not yet**. There are three nested bottlenecks that must be separated *before* training:
1. **Codec ceiling (bottom layer, M4):** At 12.5 Hz (80 ms/frame), slow pharyngealisation spans 2–5 frames (F1↑/F2↓ on adjacent vowels) and stays approximately additive in codec space (`κ` intact). Fast stop closures (40–70 ms), bursts (10–25 ms), and VOT (15–45 ms) compress into 1–2 frames (`q` loses 13% probe / 56% recogniser on real-speech codec round-trip). Any fast core contrast with `AUC_codec < 0.80` is a **codec ceiling**, not a backbone failure, and must be excluded from backbone composition tests.
2. **Encoder geometry & prompt shortcut (input layer, M3 & Diagnosis 3):** `front_norm`, `lang_film`, `ctx_blocks` (3/5-phone n-gram hashing), `out_norm`, and fixed-radius L2 hyperspherical projection destroy additive superposition under `mod_scale` and invite Voronoi lookup over ~100 seen phones. Simultaneously, same-speaker/same-corpus prompts leak language/channel ID straight through the prompt prefix, bypassing `lang_dropout`.
3. **Alignment / flow shear / ERM memorization (backbone layer, M1/M2/M5):** Even with a clean linear input, ERM over discrete phone vectors has no gradient incentive to decode factorially; unaligned prefix attention can drift on novel feature bundles (M1), and flow velocity averaging can shear high-frequency frication/bursts (M2).

Promoting old C1 greedy counts would hide all three bottlenecks behind an uncalibrated recogniser. The next CPU/generation block must measure **codec separability/additivity**, **paired-seed geodesic `G-ctl` (TCE + OTL + temporal locality)**, and **layer/flow/encoder tomography** on *both* slow modifiers and fast core contrasts in one unified pass.

---

## CPU/GENERATION BLOCK

**Evidence level:** `Exploration` (producing calibrated instruments and frozen gates required before `Confirmation` training).
**Budget:** **0 training GPU-hours**; **~2.2 total generation/tomography GPU-hours** split across both DGX workers (~1.1 h wall-clock in parallel) + CPU-only audits via `$STAGE/cpu.sh`.

| Track | Work Package | Worker Allocation | Est. Cost | Output & Fail-Closed Gate |
|---|---|---|---:|---|
| **T1 (EOS)** | **W1a — Cap Waveform & Alignment Forensics (CPU):** Analyze all 18 cap rows (10 seed-29, 8 seed-47) + seed-11 twins + 18 internal-event rows: spectral flux/periodicity, dual-family SSL self-recurrence (loop vs babble vs silence vs stall), forced alignment on validated cells, 18-file human spectrogram/listening sheet. | `dgx2` CPU (`$STAGE/cpu.sh`) | 0 GPU-h (~0.3 CPU-h) | Classifies every cap into `{post_text_silence, loop, babble, slow_stretch, alignment_stall}`. |
| **T1 (EOS)** | **W1b — Teacher-Forced EOS & Factorial Generation Probe:** Teacher-forced EOS logits + attention-cursor position on real vs seed-11 vs seed-29/47 latents for the 18 cap rows. Then 30-row panel (unique cap rows + matched controls) across `{G1 vs A1}` × `{low-temp/det vs stochastic}` × `{EMA vs raw}` × `{cfg 1.0/1.5/2.0}` × `{slow vs fast consented prompts}` on 5 seeds (`11, 29, 47, 73, 101`). | `dgx2` GPU | **0.6 GPU-h** | Identifies primary cap driver (`stochastic_drift` vs `stop_head_weakness` vs `prompt_bias` vs `A1_regression`). |
| **T2 (MIT)** | **W2a — Fail-Closed Stratification & Two-Row Diff (CPU):** Partition all 11,412 rows into 7 receipted strata (`S0` clean-match, `S1` clean-divergent, `S2` safe NFC/edge-punct invariant, `S3` hyphen/apostrophe/word-count, `S4` lossy/unmapped/dropped-mark quarantine, `S5` 2 `yo` alignment fails, `S6` 7,325 `NO_MIT_TABLE`). Audit the 2 `yo` diffs & reconcile 75 vs 77 combining-mark count. | `dgx1` CPU (`$STAGE/cpu.sh`) | 0 GPU-h (~0.2 CPU-h) | Deterministic receipted strata; zero silent repairs; licence/lineage checklist still open. |
| **T2 (MIT)** | **W2b — Minimal Acoustic Adjudication on Real G1 Audio (CPU + frozen SSL):** Sample `n=40` `S1_CLEAN_DIVERGENT` items per language (`xh`, `yo`, `sw`; 120 total) + `n=20` `S4` diagnostics. Evaluate real G1 audio via (i) 7-lang HMM-GMM/MFA acoustic log-likelihood ratio (`Hist` vs `MIT`), (ii) pure-DSP correlates (`yo` F1/F2 & log-F0 tone; `xh` VOT/burst/CoG; `sw` stress duration/F0 & syllabic nasal energy), (iii) calibrated dual-family SSL-ABX (`AUC_real >= 0.80`), (iv) `n=15/lang` blinded phonetician/human spot-check. | `dgx1` CPU + frozen SSL | **0.2 GPU-h** | **MIT Gate:** PASS only if `MIT >= Hist` on acoustic likelihood & calibrated DSP/ABX with zero tone/vowel/click regressions + upstream MIT table lineage verified. |
| **T3 (UPB)** | **W3a — Codec Calibration & Additivity Atlas (E4) + `T(x*|S)` Test:** Compute `AUC_real`, `AUC_codec`, `d_codec`, and leave-one-host-out codec additivity `ρ_f` (separately at `k=0` consonant center and `k=±1` vowel transitions) on real speech of 7 anchors + Kabyle + 4 unseen ZS1 languages for slow modifiers AND fast core features (`voicing`, `stop place`, `fric place`, `manner/affricate`, `vowel`). Correlate pre-training `T(x*|S_G1)` against G1 ZS1 SSL-ABX errors. | `dgx1` GPU (frozen codec + WavLM-Large + XLS-R) | **0.6 GPU-h** | **Instrument Gate:** Lock ONLY cells with `AUC_codec >= 0.80`, `d_codec >= 1.0`. Classify failures as `CODEC_CEILING` vs `INSTRUMENT_INVALID`. Falsify `T` if `Spearman ρ < 0.55` or `Δρ < +0.15` vs coverage. |
| **T3 (UPB)** | **W3b — Paired-Seed Geodesic `G-ctl` + M1–M5 Tomography:** On existing `G1 (hybrid_v3)`, `flat_v2`, and C1 checkpoint, using **cross-speaker/cross-language prompts** and **paired initial noise `z_0`**, flip validated fast core features (`k↔ɡ`, `s↔z`, `p↔t↔k`, `t↔s`, `ʃ↔ʒ`) vs slow features along both additive (`mod_scale`) and hyperspherical-geodesic paths (`α ∈ {0..1.5}`). Measure `NRR`, `TCE`, `OTL` (twin false alarm calibrated on real pairs), temporal locality (`k ∈ {-2..+2}`: M000-centre vs own-centre vs local-peak), encoder stage-by-stage geometry (`front_norm`→`L2-sphere`, `inter=0/on`), layer/flow-time tomography, and layer-`L/2` prompt-language probe. | `dgx2` GPU | **0.8 GPU-h** | Discriminates M1–M5 & Diagnoses 1–3; selects exact minimal mechanism for GO training block. |

**Mandatory reporting contract on every W1–W3 readout:** paired common-sample CIs (speaker+sentence cluster bootstrap), `missing=attempted`, missing-sample worst-case bounds, recall/TCE **and** twin false alarm/OTL reported together, and script SHA-256 verification on both workers prior to execution.

---

## TRAINING BLOCK FOR GO

**Authorization status:** **HELD — REQUIRES OWNER GO** after the CPU/Generation Block above completes and its gates are reconciled.
**Evidence level target:** Stage 1 = controlled `Exploration -> pre-Confirmation` mechanism discrimination; Stage 2 = `Confirmation` (2-seed replication + isolation ablation). `Publishable` evidence requires a subsequent independent-anchor + cross-family + blinded-listening cycle after Confirmation.

### Why one clean Track C compositional anchor block (not bundled with MIT or prosody)
- MIT G1.1 is **NO-GO** until table lineage and W2b acoustic adjudication pass. Mixing MIT relabelling with architecture/objective changes would confound both tracks.
- Prosody/boundary training (A0 vs A1) should not run until W1a/W1b explains why A1 EMA had 18/254 caps on seeds 29/47.
- A single **clean-recipe compositional anchor shootout** directly attacks UPB's non-negotiable core objective (fast core-feature composition + causal control from 7 languages) while *also* cleanly fixing shared baseline hygiene (cosine LR decay, fixed-window EMA, explicit `UPB_TRIM_SILENCE` receipt, removing `lang_film`, prompt channel decoupling).

### Lineage, Immutability, and Controls
- **Immutable preserved artifacts:** `G1-original` checkpoint and `data/r9pool7s/train.jsonl` (`SHA-256 44005561...`) are never edited or overwritten.
- **Foundation parent:** Pocket TTS English 24-layer foundation (pinned receipt SHA-256).
- **Versioned data derivation (`G1-clean-holdout-v1`, deterministic STIT two-build receipt):** Derived from `data/r9pool7s/train.jsonl` with historical IPA frozen (zero unverified MIT labels). Strictly removes **2–3 codec-verified (`AUC_codec >= 0.80`) interior core phones** (selected by W3a, e.g., `ɡ`, `ʒ`, plus 1 interior vowel/affricate) and 2 unseen consonant clusters from all 7 training languages; retains 4 unseen ZS1 languages (2 same-family, 2 unseen-family) for `G-lang`. Explicit `UPB_TRIM_SILENCE` persisted in receipt.
- **Matched hyperparameters across all arms:** same foundation, same `G1-clean-holdout-v1` split, 8,000 steps, batch 8, cosine LR decay (`--lr-min-ratio 0.05`), fixed-window EMA, identical `seed_train=1` (Stage 1), identical eval panel across seeds `{11, 29, 47}` with cross-speaker and cross-language prompts.

### Parallel DGX Allocation & Budget Ceiling (**Total Ceiling: 9.6 GPU-hours**, hard-gated at **4.8 GPU-hours**)

**Pre-gate (both machines, ~0.2 GPU-h):** 6-step smoke validation of each new wrapper/recipe (reading output receipts, loss finiteness, gradient norms, checkpoint equivalence) before releasing 8,000-step entries.

#### Stage 1 — Minimal Mechanism Shootout (Parallel, **4.6 GPU-h**; Cumulative **4.8 GPU-h** — HARD STOP FOR READOUT)
- **`dgx1` — Arm C0 (Matched Clean Control, 2.2 GPU-h: 1.9 h train + 0.3 h readout):**
  Plain `hybrid_v3` (no `lang_film`, clean LR/EMA/trim recipe) on `G1-clean-holdout-v1`.
- **`dgx2` — Arm T1 (Minimal Mechanism Bundle `P1`, 2.4 GPU-h: 2.0 h train + 0.4 h readout):**
  Zero extra inference-time modules. Applies *only* the components justified by W3b diagnostics:
  1. **`PF-Mask` (Compositional Flow Matching / Feature-CFG):** Segment-level independent feature-group masking (`p_g = 0.15` on 30% of segments + 10% full dropout) during flow-matching training, enabling feature-wise CFG decoding without base-consonant collapse.
  2. **`XPrompt` (Prompt-Channel Decoupling, if W3b prompt language probe > 80%):** Random 4-band EQ / spectral-tilt augmentation on prompt `P` only + same-speaker cross-utterance prompt pairing where available (also directly tests Prosody H2 without changing the text contract).
  3. **`Axis-Floor / No-Sphere-Collapse` (only if W3b confirms M3 norm competition):** Replace fixed-radius L2 hyperspherical normalization (`out / ||out|| * out_gain`) and `ctx_blocks` with geometry-preserving linear projections + minimal variance/axis floor. *(Do NOT add Factored 4-token streams, Feature-LoRA, or KV-Scale in Stage 1 unless W3b specifically proves encoder collapse persists without L2-norm.)*

#### Stage 2 — Conditional Confirmatory Replication OR Pivot (Parallel, **4.8 GPU-h**; Cumulative Ceiling **9.6 GPU-h**)
Released **only** after Stage 1 readout passes independent Neon High reconciliation:
- **If Branch A (T1 passes):** `dgx1` runs **Single-Factor Ablation (`T1_ablate`)** removing the largest structural piece (`PF-Mask` or `No-Sphere-Collapse`, 2.3 h) while `dgx2` runs **Seed-2 Confirmatory Replication of `T1`** (`seed_train=2`, 2.5 h).
- **If Branch C (T1 fails under ERM despite `AUC_codec >= 0.85`):** `dgx1` runs **Frame-Level Linear Articulatory + Pure-DSP Grounding** (7-lang MFA only, zero external pretrained aligners, 2.3 h) while `dgx2` runs **Episodic Feature-Holdout MLDG** *or* **Factored 4-Token Stream** (selected strictly by W3b tomography: M5 ERM collapse vs M3 input hashing, 2.5 h).

### Promotion & Readout Gates (Fail-Closed)
Every metric must be reported with paired common-sample 95% CIs, `missing=attempted`, and missing-sample bounds on `AUC_codec >= 0.80` cells only:
1. **Held-out core composition (`G-phone`):** `NRR >= 0.65` (DSP + dual-family SSL-ABX) AND `>= +0.10` cross-speaker SSL-ABX gain over `C0`.
2. **Causal control (`G-ctl`):** `TCE >= 0.70`, `OTL <= 0.25` (twin false alarm), monotonic dose-response (`Spearman ρ >= 0.80` up to `α=1.5` while `OTL <= 0.25`), and consonant-centered locality (`k=0` response verified under own-centre alignment).
3. **Transfer & preservation:** Zero regression (`< 0.02` ABX) on the 7 seen languages; non-negative cross-speaker, cross-language-prompt `G-lang` on 4 unseen ZS1 languages (with speaker cosine similarity drop `< 0.03`).
4. **Stopping safety:** Multi-seed (`11, 29, 47`) cap rate `<= C0` and `<= 2%` (no EOS regression).

---

## DECISION TREE

```text
[CPU/GENERATION BLOCK: W1 (EOS) + W2 (MIT) + W3 (UPB Codec/G-ctl/Tomography)]
  │
  ├── Track 3 Codec Gate (W3a): Are fast core obstruents AUC_codec >= 0.80?
  │     ├── NO (all fast core cells < 0.80 despite AUC_real >= 0.80)
  │     │     └── HARD STOP on TTS training recipes -> Diagnose 12.5 Hz codec/foundation ceiling first.
  │     └── YES (≥ 2 interior core cells validated, AUC_codec >= 0.80)
  │           └── Configure minimal T1 from W3b (M3/Prompt/M2 diagnostics) -> Request OWNER GO for Stage 1 (4.8 GPU-h).
  │
  ├── Track 1 EOS Gate (W1a/W1b) [independent decision]:
  │     ├── Caps vanish under low-temp/det or G1 (absent in G1, present in A1)
  │     │     └── Fix decoder sampling/A1 boundary bug first; NO prosody training yet.
  │     ├── Teacher-forced EOS weak on real yo/xh latents OR prompt-swap drives duration/caps
  │     │     └── XPrompt already tested inside T1; defer A0-vs-A1 boundary training until completion fixture is calibrated.
  │     └── Attention cursor stalls on cap rows (M1) -> Log as priority for monotonic/progress-head follow-up (Idea 7).
  │
  └── Track 2 MIT Gate (W2a/W2b) [independent decision]:
        ├── Licence unverified OR MIT < Historical on S1_CLEAN_DIVERGENT acoustics
        │     └── Remain NO-GO / HOLD; keep historical IPA frozen.
        └── Licence verified AND MIT >= Historical on acoustics AND S4/S5 == 0
              └── Queue separate matched data-only H0 vs H0-nostress vs M1 proposal for a FUTURE owner GO (never merged into Stage 1).

[IF OWNER GRANTS GO -> STAGE 1 TRAINING (4.8 GPU-h: C0 on dgx1, T1 on dgx2)]
  │
  └── READOUT GATE #1 (Hard Stop before Stage 2):
        ├── Branch A — T1 clears G-phone (NRR >= 0.65, +0.10 ABX vs C0), G-ctl (TCE >= 0.70, OTL <= 0.25), seen/EOS gates:
        │     └── Run STAGE 2A (4.8 GPU-h): T1_ablate (dgx1) + T1 seed-2 replication (dgx2) -> Confirmation.
        ├── Branch B — C0 itself clears NRR >= 0.65 & G-ctl once confounds/q-extrapolation are removed:
        │     └── STOP compositional architecture search; keep clean C0 recipe and prepare separate Track S (EOS/MIT) GO proposal.
        ├── Branch C — Both C0 and T1 fail (NRR < 0.45) on validated AUC_codec >= 0.85 core cells, seen & EOS healthy:
        │     └── Run STAGE 2C (4.8 GPU-h): Objective/structural pivot (Idea 5 Pure-DSP/Artic Grounding on dgx1; MLDG or Factored-4Tok on dgx2).
        └── Branch D — Seen-language regression > 0.03 ABX OR cap rate > 5% OR Stage 2C also < 0.50 NRR:
              └── HARD STOP (do not spend remaining budget); escalate codec/foundation or training-stability root cause.
```

---

## RISKS

1. **Codec bottleneck masking backbone progress (High):** If 12.5 Hz (80 ms) latents non-linearly entangle stop place, burst, and VOT across speakers, *no* encoder or ERM tweak will reach `NRR >= 0.65` on fast core obstruents. **Mitigation:** W3a `AUC_codec >= 0.80` + `ρ_f` additivity gate runs *before* any training GO.
2. **Confounding tracks under one training run (High):** Combining MIT relabelling, typed boundaries, and compositional objectives in one run makes failure unattributable. **Mitigation:** Strict track isolation—Stage 1 freezes historical IPA and omits uncalibrated typed boundaries.
3. **Silent Yoruba phonemic corruption in MIT repair (High):** Treating `yo` unsafe rows (184 unmapped, 75–77 dropped combining marks, 54 diacritic-base fallbacks) as "orthography cleanup" would silently destroy lexical tone and subdot vowels. **Mitigation:** Fail-closed strata `S0–S6`; zero combining-mark drops or fallbacks permitted in any admitted stratum; acoustic adjudication mandatory on `S1_CLEAN_DIVERGENT`.
4. **Feature-CFG / `XPrompt` side effects (Medium):** Excessive prompt EQ augmentation can degrade speaker identity; high CFG scale `w_g` can push stop bursts off-manifold or alter EOS behavior. **Mitigation:** Speaker cosine similarity guard (`drop < 0.03`), OTL ceiling (`<= 0.25`), and multi-seed EOS cap gate (`<= 2%`).
5. **External pretrained model contamination of "few languages" claim (Medium):** Using a multilingual pretrained aligner (e.g., MMS) during Stage 2C training would violate UPB's core scientific claim. **Mitigation:** Any training-time alignment uses only 7-language HMM-GMM/MFA fit strictly on the 22 h pool; frozen SSL encoders (WavLM-Large, XLS-R) are strictly eval-only.
6. **Script/deployment drift on workers (Medium):** `CAUSAL_EMA_RESULTS_20261215.md` already logged one `NO_RESULT` operational failure from a stale worker script. **Mitigation:** Mandatory pre-run SHA-256 verification of every deployed script against local approved revisions on both `dgx1` and `dgx2`.

---

## NOT VERIFIED

The following items are **not** established by the 6 supplied files and must not be assumed:
1. **Acoustic content of the 18 seed-29/47 cap waveforms:** Whether they contain post-text silence, repetition loops, babble, or stretched speech is completely uninspected.
2. **A1 EMA checkpoint lineage vs G1:** `CAUSAL_EMA_RESULTS_20261215.md` evaluates an existing "A1 EMA baseline", while `PROSODY_AND_DURATION.md` describes `A0 vs A1` as held for GO; the exact training receipt and whether G1 (non-A1) shows the same 18/254 seed-29/47 cap rate on those exact 127 rows are not verified in the supplied excerpt.
3. **Minor audit discrepancies to reconcile on CPU:**
   - Two different EOS audit script hashes appear across `CPU_AUDITS_20261215.md` (`5eed9d26...`) and `CAUSAL_EMA_RESULTS_20261215.md` (`97f90231...`)—likely two sequential scripts, unverified without source inspection.
   - Dropped combining marks are reported as `75` in `CPU_AUDITS_20261215.md` vs `77` in `G1_MIT_IPA_COMPARISON.md`—needs explicit row-scope reconciliation.
4. **MIT upstream table lineage, commit cleanliness, and acoustic quality:** `c3c7bd7+review-fixes` is a dirty label; upstream MIT licence/attribution of `sw.csv`, `xh.csv`, `yo.csv` is unverified; zero acoustic adjudication exists for the 89–91% core divergence in `xh/yo` or stress removal in `sw`.
5. **Live source code & tests:** No repository source files (`upbn/encoder.py`, `acquire3.py`, `run_causal_readout.py`), test suites, worker queue states, disk space, or current GPU-hour budget ledger were inlined or executed in this read-only review.
6. **Calibrated completeness / human prosody / fast-core `AUC_codec`:** The 20-row completion fixture is not calibrated; STIT RMS is uncalibrated; fast obstruent codec separability (`AUC_codec`) and `T(x* | S_G1)` correlation against ZS1 have not yet been measured.

---

**VERDICT:** **HOLD TRAINING (NO-GO YET) / APPROVE ZERO-TRAINING CPU+GENERATION BLOCK (~2.2 GPU-h) FIRST.**
Proceed immediately with the parallel CPU + generation diagnostic block (`W1` EOS forensics, `W2` MIT stratification + real-audio acoustic adjudication, `W3` codec calibration + paired-seed geodesic `G-ctl` + M1–M5 tomography). Keep MIT G1.1 and A0/A1 prosody training strictly **NO-GO** pending their respective CPU/acoustic gates. Once `W3` locks codec-verified interior core cells and isolates the active bottleneck, submit **Stage 1 of the Clean Compositional Anchor Block (`C0` vs minimal `T1`, 4.8 GPU-h gate / 9.6 GPU-h total ceiling)** for Owner GO.
