Confirmed: `END OF INPUT` marker visible; 8 files inlined (`R49_PREREG`, `QUEUE_FACTORIAL`, `RUN_FACTORIAL`, `EOS_FACTORIAL_GEN`, `BUILD_FACTORIAL`, `BUDGET_GUARD`, `QUEUE_WORKER`, `STAGE0_AUDIO`).

*Tag legend used throughout: `[MEASURED FACT]` = directly observed in the 8 inlined files (no commands executed, no external files read); `[HYPOTHESIS]` = scientific/operational inference not yet empirically verified; `[RECOMMENDATION]` = concrete corrective action or alternative.*

---

## 1. Scientific Discrimination and Separation from Release Promotion, MIT Training, and E3

### Separation of tracks and governance
- `[MEASURED FACT]` `R49_PREREG` explicitly excludes E3/stop-head refitting, new anchors, MIT training, and uploads, forbids promoting exploratory results to release claims, and keeps release, G1.1-MIT, and research milestones separate.
- `[MEASURED FACT]` E1 explicitly prohibits threshold or checkpoint selection, and M explicitly forbids interpreting serving gates (`zero crashes/unknowns`, `cap-rate delta <= 1 pp`) as evidence that MIT labels are superior.
- `[RECOMMENDATION]` Add an explicit non-promotion clause to `E2-heldout` stating that passing `E2-heldout` validates an inference-side prompt preprocessing candidate only and does not itself alter the G1 serving contract or promote a release without separate release-gate verification.

### Phase-by-phase scientific discrimination and script mismatch
- `[MEASURED FACT]` **E0 vs `STAGE0_AUDIO`:** `STAGE0_AUDIO` computes only 20 ms RMS energy above `max(0.05 * rms.max(), 1e-4)` on `row["audio"]`, hardcodes `"status": "EXPLORATORY"` and `"vad_ground_truth": False`, and has no reference timestamps, MAE calculation, trailing-silence false-alarm calculation, or loop/babble detector.
- `[HYPOTHESIS]` Even if an acoustic speech-end detector meets `MAE <= 50 ms` and `trailing-silence FA <= 5%`, it will still fail to separate *valid target-speech completion* from *post-completion loops or babble*, because loops and babble contain vocal energy up to the frame cap. Moreover, peak-relative thresholding (`0.05 * rms.max()`) can clip quiet final obstruents/nasals on files with loud transients while triggering trailing-silence false alarms on high-noise-floor files.
- `[MEASURED FACT]` **E1 vs `EOS_FACTORIAL_GEN` and `BUILD_FACTORIAL`:** `R49_PREREG` E1 specifies *"teacher-forced real-target, seed-11 and seed-29/47 cap trajectories"*. However, `EOS_FACTORIAL_GEN` implements only free-running autoregressive decoding (`x_lat = latent[:, None, :]`, no teacher-forcing mode), `QUEUE_FACTORIAL` hardcodes seeds `(11, 29, 3, 5, 7, 13, 17, 23)` (omitting seed `47`), and `BUILD_FACTORIAL` constructs a 12-text × 16-prompt crossing rather than a real-target teacher-forced vs seed-11 vs seed-29/47 diagnostic panel.
- `[MEASURED FACT]` **CFG blind spot in `EOS_FACTORIAL_GEN`:** `EOS_FACTORIAL_GEN` computes `z = z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])` and evaluates `flow_lm.out_eos(z)` only on guided `z`, while capturing attention only on row `0` (`q[0]`, `k[0]`) and saving only guided `z`.
- `[HYPOTHESIS]` Without logging `out_eos(z_cond)` and `out_eos(z_uncond)` separately, E1 cannot distinguish conditional stop-head weakness from CFG-amplified unconditional drift suppressing EOS.
- `[MEASURED FACT]` **E2 vs `BUILD_FACTORIAL`:** `R49_PREREG` E2 specifies *"raw, deterministic lead-trim and supported prompt controls (within-speaker and cross-speaker strata separately)"* and warns *"Speaker changes are never interpreted as prompt-tail causality"*. `BUILD_FACTORIAL` has no trimming transform, no raw-vs-trim factor, and no within-speaker different-utterance stratum (non-`own` prompts come from other recordings without speaker stratification).
- `[HYPOTHESIS]` `R49_PREREG` contains an internal ambiguity between **"lead-trim"** (leading silence) and **"prompt-tail causality"** (trailing silence), and trimming alters prompt latent length (`n_v`), confounding silence removal with prompt-length reduction unless a duration-matched control is included.
- `[MEASURED FACT]` **M (MIT compatibility/adjudication):** No executable script for M-CPU or M-GPU is inlined or hash-pinned. `R49_PREREG` runs MIT labels inference-only through `G1/A0` (trained on historical IPA).
- `[HYPOTHESIS]` On an inference-only `G1/A0` checkpoint, a cap-rate or phonetic drop under MIT IPA conflates *MIT frontend/table defects* with *symbol/convention distribution shift relative to G1's training IPA* unless an IPA-diff and CPE-token coverage audit is run first. Additionally, `RUN_FACTORIAL` explicitly documents that the wav2vec2 scorer fails its real-speech floor on Yoruba (`yo`), so M cannot rely on wav2vec2 phonetic deltas for `yo` (and potentially `xh`).
- `[MEASURED FACT]` **U-0 (compositional calibration):** No executable script is inlined or hash-pinned. `R49_PREREG` combines codec separability calibration and paired-seed G-ctl/geodesic/tomography into a single `1.5 GPU-h` phase.
- `[HYPOTHESIS]` Combining calibration and downstream mechanism runs into one ungated stage risks spending GPU-h on cells that fail codec calibration (`CODEC_CEILING`).

---

## 2. Coherence of Thresholds, `missing=attempted`, and Paired Controls

- `[MEASURED FACT]` `R49_PREREG` requires `missing=attempted` bounds and paired common-sample results in the *Required readout*, but none of the five phase decision rules define how missing/invalid/unaligned rows enter the pass/fail inequalities.
- `[HYPOTHESIS]` In **E2**, if raw prompts cap more often than trimmed prompts and capping rows fail alignment/scoring, comparing only valid rows creates selection bias, while comparing common-sample rows alone ignores newly recovered utterances. Both paired common-sample deltas and `missing=attempted` worst-case/best-case bounds must be wired directly into the gate.
- `[MEASURED FACT]` **E0 gate (`MAE <= 50 ms`, `trailing-silence FA <= 5%`):** Neither sample size $N$, stratum quotas, ground-truth annotation protocol, nor the definition of a trailing-silence event (e.g., duration threshold) is specified; `STAGE0_AUDIO` already has a `"valid": False` return path whose accounting in E0 is unspecified.
- `[HYPOTHESIS]` If the manual E0 audit has small $N$ (e.g., 20–30 items), `<= 5%` corresponds to at most 1 item, giving poor precision; and `"valid": False` rows must count as failures in the denominator under `missing=attempted`.
- `[MEASURED FACT]` **E2 gate (`caps reduced >= 3 pp OR >= 40% relative`, `premature truncation <= +0.5 pp`, `does not worsen calibrated phonetic/intelligibility readouts`):** No sample size $N$, operational definition of premature truncation, target metric, or non-inferiority margin is specified.
- `[HYPOTHESIS]` Three statistical incoherences exist here:
  1. `+0.5 pp` requires at least $N \ge 400$ paired generations per arm to resolve even 2 events (at $N \le 200$, a single event is $\ge 0.5\text{–}1.0\text{ pp}$).
  2. Using `OR` (`>= 3 pp OR >= 40% relative`) lets a clinically negligible 3 pp drop on a 60% cap stratum pass.
  3. Requiring zero point-estimate worsening (`<= 0`) with no non-inferiority margin gives ~50% false-failure under a true null effect.
- `[MEASURED FACT]` **M gate (`zero crashes/unknowns`, `cap-rate delta within 1 point`, 150 rows/language):** `R49_PREREG` simultaneously requires retaining all `unsafe`/`alignment`/`no-table` strata and does not state seed multiplicity.
- `[HYPOTHESIS]` At 1 seed × 150 rows/language, 1 row is `0.67 pp` and 2 rows are `1.33 pp`, so a `1 pp` per-language cap-rate gate is narrower than single-seed discrete variance. Furthermore, "zero unknowns" conflicts with retaining `no-table`/`unsafe` strata unless "zero crashes and zero *untagged* unknowns on clean-executable rows" is explicitly distinguished from fail-closed tagged non-authoritative strata.
- `[MEASURED FACT]` **U-0 gate (`AUC_codec >= 0.80`, `d_codec >= 1.0`, `TCE >= 0.70`, `OTL <= 0.25`):** Exact formulas (e.g., whether `d_codec` is Cohen's $d$ on codec-reconstructed vs raw audio or latent probes; exact definitions of `TCE` and `OTL`), minimum pair counts, alignment-coverage floor, and twin false-alarm threshold are not specified.
- `[HYPOTHESIS]` `AUC_codec` and `d_codec` alone do not guarantee low operating-point twin false-alarm rate; omitting alignment coverage and `missing=attempted` bounds risks locking cells with high alignment dropout.

---

## 3. Queue Dependency, Budget, and Integrity Assertions — Silent Violations in Existing Scripts

### Budget guard violations (`BUDGET_GUARD` vs `QUEUE_FACTORIAL` / `RUN_FACTORIAL`)
- `[MEASURED FACT]` `BUDGET_GUARD` (`uncounted()`) refuses any standalone queue (`standalone.json`, local or peer) containing an entry whose `id` does not start with `"SA-"`, and passes prefix filter `"R10,SA"` to `experiments/r9/v3/budget_guard.py`.
- `[MEASURED FACT]` `QUEUE_FACTORIAL` emits entry IDs prefixed with `"R9b-EOSFACT-..."`.
- `[MEASURED FACT]` `BUDGET_GUARD` skips `uncounted()` on `UPB_CAMPAIGN_QUEUE` (`if q != env["UPB_CAMPAIGN_QUEUE"]: uncounted(entries, q)`).
- `[MEASURED FACT]` Therefore: queueing `QUEUE_FACTORIAL` entries into `standalone.json` will cause `BUDGET_GUARD` to fail-closed and block subsequent stages; queueing them into `UPB_CAMPAIGN_QUEUE` will allow their GPU-hours to run **silently uncounted** against the 180 GPU-h global ceiling.
- `[MEASURED FACT]` Neither `QUEUE_FACTORIAL` nor `RUN_FACTORIAL` invokes `BUDGET_GUARD` in `preflight` or carries a stage GPU-h estimate, and `BUDGET_GUARD` only checks the global `UPB_BUDGET_CEILING` (180 GPU-h), not R49's `4.9 GPU-h` sub-ceiling or per-phase ceilings.
- `[MEASURED FACT]` `BUDGET_GUARD` hardcodes `cat ~/upb-runtime/queues/standalone.json` over SSH on `UPB_PEER_SSH` rather than reading a configured peer runtime path.

### Queue dependency and artifact-contract violations (`QUEUE_WORKER` vs `QUEUE_FACTORIAL` / `RUN_FACTORIAL`)
- `[MEASURED FACT]` In `QUEUE_WORKER`, `DEFAULT_ALLOW` includes `"FAIL"` and `"INCONCLUSIVE"`. Any gated R49 entry (such as `E1`/`E2` gated on `E0 PASS`, or `E2-heldout` gated on `E2 PASS`) that uses `depends` without explicitly setting `"allow_dependency_status": ["PASS"]` will **silently run even if its upstream gate failed or was inconclusive**.
- `[MEASURED FACT]` `QUEUE_FACTORIAL` omits `"expect"`. In `QUEUE_WORKER`, an entry without `"expect"` finishes with `artifact_state = "UNVERIFIED"`, which causes any downstream consumer specifying `requires: [{"id": ..., "artifact_state": "READY"}]` to become `BLOCKED` (unless it pins `run_id` manually).
- `[MEASURED FACT]` `QUEUE_FACTORIAL` `STAGES` mode generates `S1`, `S2`, `S3` with empty `depends: []` (shallow-copied from `base`), so `S2` and `S3` do not depend on `S1`/`S2`.
- `[MEASURED FACT]` In `QUEUE_WORKER`, `reconcile_dependencies()` only propagates and auto-unblocks `depends` (local queue only), not `requires`. A consumer blocked by `admission()` via `requires` has no `blocked_origin = "dependency"` and will not auto-unblock after producer retry. Cross-queue `requires` (`"queue": path`) requires a local file path and silently `"WAIT"`s indefinitely if unreadable, so cross-worker dependencies (`dgx` E0 → `dgx2` U-0) are not natively synchronized.
- `[MEASURED FACT]` `RUN_FACTORIAL` violates R49's stage-separable `generation → scoring → readout` retry design by bundling manifest build, GPU generation, recognition input prep, and GPU CTC scoring into one monolithic entry.
- `[MEASURED FACT]` **Critical silent-pass bug in `RUN_FACTORIAL`:** `score_recognition.py` is wrapped in `set +e ... rc=$? ... set -e`, and `RUN_FACTORIAL` still writes `"status": "COMPLETE"` and exits `0` regardless of `rc` (even on CUDA OOM, crash, or missing output, setting `SCORER=NO_RECOGNITION`). Because `QUEUE_FACTORIAL` sets `"pass_statuses": ["COMPLETE"]`, `QUEUE_WORKER` classifies a crashed scoring stage as `PASS`.
- `[MEASURED FACT]` `RUN_FACTORIAL` checks recording completeness via `find "$OUT/diag" -name '*.npz' | wc -l` vs `n_gen`, which counts any pre-existing/stale `.npz` files in `$OUT/diag` (especially across `STABLE_ID` reuse) rather than checking exact 1-to-1 key correspondence.

### Instrumentation and data-integrity defects (`EOS_FACTORIAL_GEN`)
- `[MEASURED FACT]` `EOS_FACTORIAL_GEN` maps `(str(Path(r["prompt_audio"]).resolve()), r["ipa"]) -> r["filename"]`. Any two manifest rows sharing the same resolved prompt audio and IPA string silently collide, overwriting `.npz` diagnostic files.
- `[MEASURED FACT]` `EOS_FACTORIAL_GEN` relies on monkeypatching `serving.PhonemeBatchTTS.voice_latents` to track `CAPTURE["prompt"]`, and skips `.npz` saving during the 60-frame parity probe (`max_frames > 60`).
- `[HYPOTHESIS]` If `eval_upb_native.py` (not inlined) caches voice latents across rows sharing a prompt path, `CAPTURE["prompt"]` will remain stale and silently misattribute or drop `.npz` diagnostics, without failing the 60-frame parity probe.
- `[MEASURED FACT]` `install_attention_capture` executes `s.masked_fill(~attn_mask[0, :, -1:], float("-inf"))`, assuming boolean `attn_mask` and identical Q/K head counts (non-GQA).

---

## 4. Handling of Known `dgx2` Hash Drift (Fail-Closed Audit)

- `[MEASURED FACT]` `dgx2` hash drift is **NOT** handled fail-closed by the current scripts; in fact, the pinned scripts actively contradict the preregistered mitigation:
  1. `R49_PREREG` requires that a stale `dgx2` copy be *"copied to a new immutable staging path, never silently accepted"*. Yet `QUEUE_FACTORIAL` hardcodes `R9 = "/home/user/fable-upb-staging/regression/upb_native_r9"` and `RUN_FACTORIAL` hardcodes `STAGE=/home/user/fable-upb-staging` and `R9=$STAGE/regression/upb_native_r9`. Running the pinned `run_factorial.sh` (`e602331f...`) from a new immutable staging path would silently jump back to the stale `/home/user/fable-upb-staging/regression/upb_native_r9` tree.
  2. `QUEUE_FACTORIAL` does not use `QUEUE_WORKER`'s built-in `source_identity` manifest mechanism (`scripts/check_source_identity.py`).
  3. `QUEUE_FACTORIAL`'s `preflight` checks only the first 16 hex characters (`cut -c1-16`) of `eval_upb_native.py` and checks **zero** hashes for `run_factorial.sh`, `eos_factorial_gen.py`, `build_factorial.py`, `prepare_recognition_input.py`, `score_recognition.py`, `stage0_audio.py`, or the checkpoint.
  4. `RUN_FACTORIAL` only records `sha256sum ... > "$OUT/source_hashes.sha256"` (overwriting previous stages) and never asserts equality against pinned digests.
  5. No hashes are pinned in `R49_PREREG` for the scripts that actually execute E0 calibration, E1 teacher forcing, E2 trimming/manifest building, M, or U-0.
- `[RECOMMENDATION]` Require every R49 queue entry on both `dgx` and `dgx2` to declare `QUEUE_WORKER`'s `source_identity` manifest covering full 64-hex SHA-256 digests of every executed script, imported local module, and target checkpoint, and replace hardcoded staging paths in a new reviewed wrapper (with a new pinned SHA-256) that resolves its own directory (`SCRIPT_DIR`) or a required `UPB_STAGE_ROOT` env var and fails closed if unset or mismatched.

---

## 5. Concrete, Low-Cost Alternatives for Under-Specified Phases

- `[RECOMMENDATION]` **E0 (0 GPU-h, CPU-only):**
  - Lock a stratified audit manifest of $N = 60\text{–}80$ existing waveforms (e.g., 20 capping waveforms, 20 paired seed-11 stopping twins, the 3 human-listening rows, 20 matched real targets).
  - Separate two explicit calibration readouts: (a) acoustic speech-end MAE (`<= 50 ms`) and trailing-silence FA (`<= 5%`, with trailing silence explicitly defined, e.g., `>= 200 ms` terminal non-speech) against manual/validated timestamps, counting `"valid": False` as failures under `missing=attempted`; (b) target-content-completion time vs loop/babble classification (e.g., forced-aligner/ASR end-of-target-text timestamp + post-completion vocal-energy ratio).
- `[RECOMMENDATION]` **E1 (`<= 0.6 GPU-h`, sharper discrimination):**
  - Write and review a small companion diagnostic script (preserving historical `eos_factorial_gen.py` untouched) that runs 3 matched passes on 20–30 cap-prone items + 10–20 matched never-capping controls:
    1. Teacher-forced Mimi-encoded real target latents;
    2. Free-running seed-11 (stopping twin);
    3. Free-running seed-29 and seed-47 (capping twins), plus a low-cost noise-switch counterfactual around baseline stop frame `w` (`w-5..w+5`) reusing `EOS_FACTORIAL_GEN`'s already-implemented `--noise-plan` engine.
  - Record `eos_guided`, `eos_cond = out_eos(z_cond)`, `eos_uncond = out_eos(z_uncond)`, `first_eos_crossing_frame`, and conditional attention cursor. Pre-register the 3-way classification rule (stop-head/CFG weakness vs attention stall vs stochastic flow drift).
- `[RECOMMENDATION]` **E2 (`1.2 GPU-h` + `0.4 GPU-h` held-out):**
  - Resolve the lead-trim vs tail-trim ambiguity by running a 4-arm matched ablation on identical `(text, speaker, seed)` tuples: `P0` raw prompt, `P1` deterministic tail-trim (fixed pad, e.g., 40 ms), `P2` deterministic lead+tail edge-trim, and `P3` within-speaker alternative-utterance length-matched control (separating silence removal from `n_v` length reduction and speaker identity). Keep cross-speaker as a separate descriptive stratum.
  - Size each arm to $N \ge 400$ paired generations (e.g., 50 texts × 8 seeds or 100 texts × 4 seeds) so `+0.5 pp` premature truncation is resolvable; tighten cap-reduction gate to `>= 3 pp AND >= 20% relative` (or baseline-stratified); define premature truncation operationally using the locked E0 instrument; specify a non-inferiority margin + `missing=attempted` rule for phonetic/intelligibility readouts on valid-scorer languages only.
- `[RECOMMENDATION]` **M (`0 GPU-h` M-CPU + `1.2 GPU-h` M-GPU):**
  - In M-CPU, run an exact historical-vs-MIT IPA diff and CPE tokenization/OOV audit over all 150 rows/language (`sw/xh/yo`) stratified by clean vs `unsafe`/`alignment`/`no-table`, separating table defects from G1 symbol-convention shift before spending GPU-h.
  - In M-GPU, run multi-seed paired evaluation (e.g., 4 seeds × 150 rows = 600 paired generations/language, fitted to 1.2 GPU-h) so `1 pp` is above single-row noise; gate separately on `0 crashes / 0 untagged unknowns` on clean rows while verifying fail-closed status on retained unsafe/no-table strata; report both paired clean and `missing=attempted` bounds; pre-declare invalid-scorer cells (e.g., Yoruba wav2vec2) as `INSTRUMENT_INVALID` rather than gating on them.
- `[RECOMMENDATION]` **U-0 (`1.5 GPU-h` split into `U-0a` + `U-0b`):**
  - Split into `U-0a` (~0.25 GPU-h: codec encode→decode round-trip calibration on known positive and twin-negative real recordings, computing `AUC_codec`, Cohen's `d_codec`, alignment coverage, operating-point target recall AND twin false alarm, with `missing=attempted` bounds and minimum $N$) → gate `allow_dependency_status: ["PASS"]` → `U-0b` (~1.25 GPU-h: paired-seed G-ctl/geodesic/tomography ONLY on cells locked by `U-0a`, with explicit pre-registered formulas for `TCE` and `OTL`).

---

## What Remains Unverified in This Review
- `[MEASURED FACT]` The following referenced components were not inlined and were not inspected: `eval_upb_native.py`, `experiments/r9/v3/budget_guard.py`, `scripts/check_source_identity.py`, `verify_artifacts.py`, `prepare_recognition_input.py`, `score_recognition.py`, live worker queue files, `UPB_BUDGET_CEILING`, and the yet-to-be-provided executables for E0 calibration, E1 teacher forcing, E2 trimming, M, and U-0.
- `[MEASURED FACT]` This is an independent read-only scientific review only — not an implementation test, release gate, or owner authorization.

---

## Verdict: **HOLD**

Do not queue the R49 GPU chain until the following blocking fixes are completed and re-verified:

1. **Fix budget-ID and budget-guard compliance (`SA-` prefix + preflight guard + 4.9 GPU-h sub-ceiling):** All standalone queue entries must use `SA-` IDs (never `R9b-`), must invoke `budget.py` in `preflight` with explicit per-stage GPU-h estimates, and must enforce R49's `4.9 GPU-h` aggregate reservation (not only the 180 GPU-h global ceiling).
2. **Make `dgx2` hash drift genuinely fail-closed:** Remove hardcoded `/home/user/fable-upb-staging/regression/upb_native_r9` paths in a new reviewed runner (so an immutable staging path is actually executed), attach full 64-hex `source_identity` manifests to every entry covering all scripts and checkpoints, and pin the exact executables for every phase (E0, E1, E2, M, U-0).
3. **Fix queue fail-open and stage-isolation bugs:**
   - Set `"allow_dependency_status": ["PASS"]` explicitly on every gated entry (do not rely on `QUEUE_WORKER`'s `DEFAULT_ALLOW`, which accepts `FAIL` and `INCONCLUSIVE`).
   - Add `"expect"` specs to every producer entry so `artifact_state` reaches `"READY"` for downstream `requires`, and add explicit `depends` between progressive stages.
   - Split generation, scoring, and readout into separate queue entries (or fail-closed on non-expected `score_recognition.py` exit codes rather than converting crashes into `COMPLETE`/`PASS`), and verify exact 1-to-1 `.npz` key completeness instead of `find | wc -l`.
   - Fix `(prompt_audio, ipa)` key collision in `EOS_FACTORIAL_GEN` and verify `voice_latents` is not cached ahead of `CAPTURE["prompt"]` in `eval_upb_native.py`.
4. **Provide reviewed, pinned executables matching the preregistered designs:**
   - E0 calibration script (speech-end MAE + trailing-silence FA + loop/babble separation against reference timestamps, not `STAGE0_AUDIO` alone);
   - E1 teacher-forcing + `eos_cond`/`eos_uncond` diagnostic script;
   - E2 deterministic prompt-trim and within-speaker/cross-speaker manifest builder;
   - M-CPU/M-GPU and U-0a/U-0b scripts.
5. **Tighten under-specified phase gates before execution:** Resolve E2 lead-trim vs tail-trim ambiguity, specify sample sizes/seed counts so E2 (`0.5 pp`) and M (`1 pp`) thresholds are statistically resolvable, integrate `missing=attempted` bounds and non-inferiority margins into E0/E2/M/U-0 gates, distinguish clean-row crashes from tagged fail-closed strata in M, and write exact formulas plus twin false-alarm/alignment-coverage gates for U-0 (`d_codec`, `TCE`, `OTL`).
