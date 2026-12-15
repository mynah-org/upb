Confirmed: I can see the `END OF INPUT` marker and all **8** inlined files (`R0_PRELOCK`, `DGX_RETRY`, `DGX2_RETRY`, `SMOKE4`, `SMOKE4_DGX2`, `RUN_GENERATE`, `NC1_RUN`, `PRESERVE`).

---

## Verdict

**HOLD — DO NOT QUEUE THE FULL RETRY CHAIN YET.**

The retry fixes the French language-filter omission (`UPB_GENERATE_LANGUAGES=fr`) and preserves EMA isolation, but **six concrete operational/scientific blockers** remain (manifest mismatch on `K0X`/`K0Xb`, unverified `e58f996` vs. `16ceef2` encoder revision discrepancy, `expect` only mirroring exit code rather than verifying producer artifacts, unverified scoring capability on `dgx2`, silent-failure swallowing in `preserve_score.sh`, and missing cumulative R0 GPU-h accounting against the 7.0 GPU-h ceiling). No prior failed technical run (`SA-R0Dgx*`, `SA-R0Dgx2*`, `R0R1`–`R0R3`) counts as scientific evidence.

---

## Measured Facts vs. Hypotheses / Unverified Items

### Measured facts (directly observed in the 8 inlined files)
1. **Weight & strata pins (`R0_PRELOCK`)**: Pre-lock froze 11 EMA checkpoints (`W2-HYBRID@8000`, `FX3@{500,2000,4000}`, `FX3b@{500,2000,4000}`, `K0L@2000`, `K0Lb@2000`, `K0X@4000`, `K0Xb@4000`), Gate 2 calibration thresholds (`AUC >= 0.80`, `d-prime >= 1.0`, `>= 20/20` per half; `TCE >= 0.70`, `OTL <= 0.25` where defined), and two frozen strata panels: French `FX3/FX3b` (`n=100`, length `33/33/34`, target-tail `56/43/1`, prompt-tail `54/46/0`) and Kabyle `K0L/K0Lb` (`n=146`, length `48/48/50`, target-tail `45/88/13`, prompt-tail `39/88/19`). `R0_PRELOCK` explicitly states *"No cell is declared calibrated by this receipt"* and *"R0-GEN remains conditional on that instrument gate; existing audio is reused first."*
2. **Encoder revision discrepancy**: `R0_PRELOCK` records `encoder revision: 16ceef25cd6c7a12e3422422cc375623e67d0be6` (and `NC1_RUN` `export-parity` uses `16ceef2`), whereas `DGX_RETRY`, `DGX2_RETRY`, `SMOKE4`, and `SMOKE4_DGX2` all pin `UPB_EVAL_UPBN_REV=e58f996` (and arg 5 `e58f996`), matching the default in `RUN_GENERATE`.
3. **Unpinned Kabyle manifests for `K0X`/`K0Xb`**: In `DGX_RETRY` and `DGX2_RETRY`, `K0Xb-4000` points to `K0Xb/gen_zx/eval_manifest.jsonl` and `K0X-4000` points to `K0X/gen_zx/eval_manifest.jsonl`, while `W2-KAB` uses `K0Lb/gen_zx/eval_manifest.jsonl` (`dgx`) and `K0L/gen_zx/eval_manifest.jsonl` (`dgx2`). `R0_PRELOCK` only verified `K0L/K0Lb` target/prompt manifests, not `K0X/K0Xb`.
4. **`expect` only checks wrapper exit-code mirror**: Every entry in `DGX_RETRY`, `DGX2_RETRY`, `SMOKE4`, and `SMOKE4_DGX2` sets `"expect": {"version": 1, "parent": {"status": ["COMPLETE"]}}` against `{run_dir}/results.json`. Both `NC1_RUN` and the inline `preserve_score.sh` wrapper write `"status": "COMPLETE" if rc == 0 else "FAILED"` to `{run_dir}/results.json`. Neither `expect` nor `{run_dir}/results.json` verifies actual producer artifacts in `$HOME/upb-runtime/exp/nc1/...` (item count, audio files, `standalone_provenance.txt`, `recognition.json`, or probe outputs).
5. **Cross-machine scoring assumptions**: `NC1_RUN` explicitly documents `gen` as `machine 2: scoring is done on machine 1`, and `PRESERVE` explicitly declares `# Machine 1, CPU:` and hardcodes `$HOME/upb-remote-evacuation-20261129/.../wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*` plus `$HOME/fable-upb-staging/cpu.sh`. Yet `DGX2_RETRY` schedules 4 `preserve_score.sh` jobs and 3 `run.sh score` jobs directly on `dgx2`.
6. **Exit-code swallowing in `PRESERVE`**: Line 24 of `preserve_score.sh` runs `... score_recognition.py ... || echo "recognition failed: $ARM"`, swallowing `$SCORE`'s non-zero exit code; line 26 then accepts any non-empty `$O/recognition.json`.
7. **Queue ordering & smoke coverage**: `DGX_RETRY` and `DGX2_RETRY` place all 7 generation entries before all 7 scoring entries (`2.1 GPU-h` each, `4.2 GPU-h` total). `SMOKE4` and `SMOKE4_DGX2` (`0.6 GPU-h` total) only run French generation (`FX3-500` / `FX3b-500`) with no scoring, no Kabyle generation, and no `depends` handoff.
8. **Cross-worker ID/arm collision**: Both `DGX_RETRY` and `DGX2_RETRY` reuse identical queue IDs (`SA-R0R4-FR-W2-8000`, `SA-R0R4-KAB-W2-8000`, `SA-R0R4-SCORE-W2-FR`, `SA-R0R4-SCORE-W2-KAB`) and arm names (`R0R4-W2-FR-EMA`, `R0R4-W2-KAB-EMA`).
9. **Reserved GPU-h in this bundle**: `DGX_RETRY` (`2.1`) + `DGX2_RETRY` (`2.1`) = `4.2 GPU-h` reserved; `SMOKE4` (`0.3`) + `SMOKE4_DGX2` (`0.3`) = `0.6 GPU-h` reserved; combined `4.8 GPU-h` against the `7.0 GPU-h` cumulative R0 ceiling.

### Unverified items / hypotheses (cannot be confirmed from this bundle)
- Exact `verify_artifacts/1` queue-runner schema and whether `allow_dependency_status: ["PASS"]` matches the status emitted when `expect` succeeds (queue runner code is not inlined).
- Exact diff between `e58f996` and `16ceef2` on `upbn/*.py`, and which encoder revision each checkpoint (`W2-HYBRID` vs. `FX3/FX3b/K0L/K0Lb/K0X/K0Xb`) requires.
- Whether `K0X`/`K0Xb` `eval_manifest.jsonl` files are byte-identical to `K0L`/`K0Lb`, and whether any French/Kabyle item exceeds `--max-seconds 30`.
- Whether `dgx2` actually has `run_score.sh`'s Kabyle probe models/environment, the `wav2vec2-xlsr-53-espeak-cv-ft` snapshot, `prepare_recognition_input.py`, `score_recognition.py`, and `$HOME/fable-upb-staging/cpu.sh`.
- Whether `standalone/env.sh` preserves `UPB_GENERATE_LANGUAGES` and whether `standalone/run_score.sh` is purely CPU (`gpu_h: 0.0` accurate) and runs through `cpu.sh`.
- Whether deployed worker scripts match the SHA-256 of the inlined revisions (Rule 10).
- Whether R0-CPU Gate 2 calibration has been completed.
- Exact cumulative R0 GPU-h already spent by `SA-R0Dgx*`, `SA-R0Dgx2*`, and prior retry/smoke runs (`R0R1`–`R0R3`, `SMOKE4`).

---

## Answers to Questions 1–5

### 1. Pre-lock gates and frozen French/Kabyle strata
- **Gate 1 (checkpoint & EMA basis)**: Checkpoint paths and EMA enforcement match the 11 pinned checkpoints in `R0_PRELOCK`. However, `RUN_GENERATE` only logs checkpoint SHA-256 to `standalone_provenance.txt` (does not fail-closed against the pinned hash table), and the encoder revision shifted from `16ceef2...` (`R0_PRELOCK`) to `e58f996` without reconciliation.
- **Gate 2 (codec/instrument thresholds)**: Thresholds are not weakened, **but** no R0-CPU calibration receipt is present. Per `R0_PRELOCK`, running R0-GEN before Gate 2 calibration does not authorize model claims: every cell remains `INCONCLUSIVE` until its real/codec calibration cell passes.
- **Gate 3 (frozen strata)**: **Partially at risk.** French (`FX3`/`FX3b`/`W2-FR`) uses the frozen `FX3-EMA`/`FX3b-EMA` manifests, and `K0L`/`K0Lb`/`W2-KAB` use the frozen `K0L`/`K0Lb` manifests, **but** `K0X-4000` and `K0Xb-4000` read separate `K0X/gen_zx/eval_manifest.jsonl` and `K0Xb/gen_zx/eval_manifest.jsonl` files not covered by `R0_PRELOCK`'s strata check. Also verify `max(duration) <= 30 s` on both manifests so `--max-seconds 30` drops zero items (French mean is 12.313 s).

### 2. Hash-pinned runner/encoder and condition isolation
- **Runner/encoder pinning**: `RUN_GENERATE` strongly pins `eval_upb_native.py` (`0e369e6`, SHA `e1108354...`) and `upbn/*.py` under `flock` with `SHA256SUMS`, symlink checks, git-blob verification, and atomic `standalone_provenance.txt`. Still requires pre-queue SHA-256 verification of deployed worker scripts (`run.sh`, `run_generate.sh`, `run_score.sh`, `preserve_score.sh`) and resolution of `e58f996` vs. `16ceef2`.
- **Language, checkpoint, EMA isolation**:
  - `UPB_GENERATE_LANGUAGES=fr` vs. `kab` cleanly isolates language (assuming `env.sh` does not clobber it).
  - `UPB_GEN_WEIGHTS=ema` + `*-EMA` arm naming is enforced bidirectionally in `NC1_RUN` and post-checked via `recorded "$D"` on `results.json['contract']['checkpoint']['weights'] == 'ema'`.
  - Generation hyperparameters (`CFG=2`, `--seed 11`, `--lang-mode true`, `--unknown-language null`) are matched across all 14 generation jobs.
- **Remaining confound/collision risks**:
  1. `K0X`/`K0Xb` using unverified manifest paths instead of `K0L`/`K0Lb`.
  2. `e58f996` vs. `16ceef2` encoder revision ambiguity across R9 (`W2-HYBRID`) vs. NC1 checkpoints.
  3. Worker-family split (`FX3`+`K0Lb`+`K0Xb` on `dgx`; `FX3b`+`K0L`+`K0X` on `dgx2`) is controlled by running `W2-HYBRID` on both workers—good design, **provided** the identical `R0R4-W2-*-EMA` arm names / queue IDs are disambiguated by worker (`-DGX`/`-DGX2`) so aggregation/fetching cannot overwrite one with the other.

### 3. Queue `expect` contract (`verify_artifacts/1`) and silent-idle operational failures
- **Validity of `expect` syntax**: Cannot be confirmed without the queue runner's `verify_artifacts/1` source (unverified).
- **Does it make producer artifacts READY rather than trusting exit code? NO.** Checking only `parent.status == ["COMPLETE"]` on `{run_dir}/results.json` is functionally equivalent to trusting `rc == 0` because both `NC1_RUN` and the French scoring wrapper derive `"status"` solely from `rc == 0`. A generation that passes `recorded "$D"` with `0` (or partial) generated items, or a `preserve_score.sh` run where `score_recognition.py` fails after writing a partial `recognition.json`, would still satisfy `parent.status == ["COMPLETE"]`.
- **Operational failures that can still fail or silently leave scoring/downstream work idle**:
  1. **`dgx2` scoring environment missing**: `NC1_RUN` and `PRESERVE` both indicate scoring belongs on Machine 1 (`dgx`). If `dgx2` lacks the CTC snapshot, `prepare_recognition_input.py`, `score_recognition.py`, `cpu.sh`, or Kabyle probe assets, all 7 `dgx2` scoring jobs will fail *after* burning `2.1 GPU-h` of generation.
  2. **All-gen-before-all-score ordering + 8-hour worker expiry**: Running 7 generation jobs before the first scoring job delays scoring failure detection and risks worker expiry leaving scoring entries `PENDING`/idle.
  3. **Untested dependency handoff**: `SMOKE4`/`SMOKE4_DGX2` have no dependent scoring entry, leaving `depends` + `allow_dependency_status: ["PASS"]` + `expect` + `preserve_score.sh` + `run.sh score` completely unvalidated.
  4. **`preserve_score.sh` error swallowing & stale-file reuse**: Line 24 swallows `score_recognition.py` non-zero exits; if a partial non-empty `recognition.json` is written, line 20 (`if [[ ! -s "$O/recognition.json" ]]`) also prevents retries from regenerating it.
  5. **`--max-real-per 0.40` untested on the French 100-row panel**: If real-speech PER on the French panel exceeds 0.40, `score_recognition.py` will fail on all 8 French scoring jobs.
  6. **Missing downstream readout stage**: Neither queue file includes `stage0_audio.py`, paired stratum readout, or Gate 2 calibration entries, so the pipeline goes idle after scoring unless chained/monitored end-to-end.

### 4. French `preserve_score.sh` diagnostic vs. model evidence, and Kabyle probe contract
- **French `preserve_score.sh`**:
  - **Appropriate only as a narrow diagnostic** (gross CTC phone intelligibility relative to `real_speech_floor`, plus `hit_max_frames` frame-cap rate), conditional on passing Gate 2 calibration on real/codec French audio.
  - **Strict scientific limitations (must NOT be promoted to model evidence)**:
    - `wav2vec2-xlsr-53-espeak-cv-ft` CTC PER collapses blanks and cannot measure trailing silence, endpoint timing, prosody, or utterance completeness beyond catastrophic truncation/frame-cap hits.
    - Its eSpeak CommonVoice CTC inventory does not match UPB IPA; raw PER is uncalibrated without paired `real_speech_floor` and `W2-HYBRID` controls.
    - It reports an unstratified language aggregate (no per-contrast target recall / twin false alarm, no frozen-strata breakdown); stratified paired analysis must read item-level `recognition.json`/`recognition_input.json` alongside `stage0_audio.py`.
    - Because each queue entry runs a single arm, cross-arm floor consistency checks in `preserve_score.sh` are bypassed until a multi-arm paired readout script runs.
- **Kabyle probe contract**: Command-level dispatch (`run.sh score` -> `standalone/run_score.sh`) preserves the existing Kabyle probe contract (`3e9ce8aa...`), subject to verifying that `run_score.sh` actually runs on `dgx2` (or fetching `dgx2` generations to `dgx` for scoring) and verifying its true GPU usage vs. `gpu_h: 0.0`.

### 5. Budget ceiling (`7.0 GPU-h`) and minimum next interpretation
- **Budget status: UNVERIFIED / AT RISK.** `SMOKE4` + `SMOKE4_DGX2` (`0.6 GPU-h`) + full `DGX_RETRY` + `DGX2_RETRY` (`4.2 GPU-h`) = **`4.8 GPU-h` reserved**. Because `SA-R0R4` follows `SA-R0Dgx*`/`SA-R0Dgx2*` and earlier retry/smoke attempts whose actual consumed GPU-h is absent from this bundle, compliance with the `7.0 GPU-h` cumulative ceiling **cannot be confirmed**. If prior R0 spend exceeds `2.2 GPU-h` (excluding `SMOKE4`) or `2.8 GPU-h` (including `SMOKE4`), the full retry would breach the owner's ceiling.
- **Minimum next interpretation after generation/scoring**:
  1. **Provenance & completeness audit (no model claims yet)**: Verify all 14 `standalone_provenance.txt` files against pinned checkpoint/evaluator/encoder SHAs, `weights == "ema"`, exact item counts (`100/100` FR, `146/146` KAB), zero silent failures in `preserve.log`/`recognition.log`, and cross-worker `W2-HYBRID` parity (`dgx` vs. `dgx2`).
  2. **Gate 2 R0-CPU calibration**: Record real/codec calibration (`AUC`, `d-prime`, `n >= 20/20`, `TCE`/`OTL` where defined) for every instrument used; mark any uncalibrated/failed cell `INCONCLUSIVE`.
  3. **Paired stratified readout on frozen strata**:
     - **Kabyle**: Paired common-sample `W2-8000` vs. `K0L/K0Lb-2000` vs. `K0X/K0Xb-4000` reporting target recall **and** twin false alarm, alignment coverage, missing-sample bounds, frozen-strata breakdown, and `stage0_audio.py` (`upb-prosody-stage0/2`, `vad_ground_truth=false`) duration/trailing diagnostics.
     - **French**: Paired common-sample `W2-8000` vs. `FX3/FX3b@{500,2000,4000}` reporting CTC PER with `real_speech_floor`, `hit_max_frames`, and `stage0_audio.py` distributions across frozen strata (explicitly flagging sparse `>=1.5 s` tail strata `n=1`/`n=0` as non-inferential), keeping diagnostic CTC telemetry separate from calibrated prosody/phonetic claims.
  4. **Independent Neon High review** of the paired readout + Gate 2 receipt before proposing any training or branch decision.

---

## Concrete Blockers (Must Resolve Before Queueing Full Chain)

1. **Manifest pinning for `K0X` / `K0Xb`**: Point `SA-R0R4-KAB-K0XB-4000` to `K0Lb/gen_zx/eval_manifest.jsonl` and `SA-R0R4-KAB-K0X-4000` to `K0L/gen_zx/eval_manifest.jsonl` (or prove byte-identical SHA-256 to the frozen `K0L/K0Lb` manifests).
2. **Encoder revision reconciliation (`e58f996` vs. `16ceef2`)**: Verify `git diff e58f996 16ceef2 -- upbn/` and confirm `e58f996` is valid for all 11 checkpoints (both R9 `W2-HYBRID` and NC1 arms); record the exact resolved 40-char SHA in an addendum to `R0_PRELOCK`.
3. **Verify scoring on `dgx2` (or route scoring to `dgx`)**: Confirm both `preserve_score.sh` (CTC snapshot, `prepare_recognition_input.py`, `score_recognition.py`, `cpu.sh`) and `run.sh score` work on `dgx2`, **or** move `dgx2` scoring onto `dgx` via `fetch.sh` as `NC1_RUN` and `PRESERVE` were originally designed to do.
4. **Strengthen `expect` + fix `preserve_score.sh` exit-code swallowing**:
   - Extend `expect` (per the actual `verify_artifacts/1` spec) to assert producer artifacts exist and meet expected item counts (`$ARM/gen_$PN/results.json`, `standalone_provenance.txt`, `recognition.json`, probe score output), not just `{run_dir}/results.json` status.
   - Fix `preserve_score.sh` line 24 so a non-zero `$SCORE` exit fails the run and does not reuse a partial `recognition.json` (write atomically via `.tmp` + `mv`, or fail immediately on non-zero rc).
5. **Reconcile cumulative R0 GPU-h budget**: Pull exact logged R0 GPU-h from both workers' budget guards (including all failed `SA-R0Dgx*`/`R0R1`–`R0R3`/`SMOKE4` runs) and confirm `prior_spend + remaining_reserved <= 7.0 GPU-h` before queueing.
6. **Verify deployed script SHA-256s** on both workers against the reviewed local revisions (Rule 10).

---

## Alternatives & Operational Improvements

1. **One-pair end-to-end smoke (`GEN -> SCORE`) per worker before the full chain**: Instead of running `SMOKE4` (gen-only) and then duplicating `FX3-500`/`FX3b-500` in the full queue, release **one** generation + its dependent scoring job first (and test one Kabyle `GEN -> SCORE` pair on each worker if `dgx2` scores locally), then reuse the verified `500`-step artifacts rather than regenerating them (saves `0.6 GPU-h`).
2. **Interleave `GEN` and `SCORE` in queue order**: Place each `SCORE` immediately after its `GEN` (rather than all 7 `GEN`s then all 7 `SCORE`s) so scoring failures abort early and completed generations are scored before any 8-hour worker expiry.
3. **Disambiguate `W2` IDs/arms by worker** (`SA-R0R4-DGX-FR-W2-8000` / `R0R4-W2-DGX-FR-EMA` vs. `DGX2`)—or, if cumulative R0 budget is tight, run `W2-FR` and `W2-KAB` on one worker only (saves `0.6 GPU-h`, at the cost of losing the direct cross-worker W2 invariance check).
4. **Append the CPU readout stage** (`stage0_audio.py` + paired stratum readout) as a dependent worker entry (or keeper chain) so the milestone runs end-to-end without leaving downstream interpretation idle.
