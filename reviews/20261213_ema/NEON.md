Findings are ordered by severity, then mapped explicitly to items 1–6.

---

### BLOCKERS (must fix before queueing)

1. **[Q4] Pre-registration reading rules are under-specified and statistically unsound (`docs/SUPERVISED_TRACK.md` §14.1).**
   Once the queue runs, tightening reading rules invalidates the pre-registration; these must be fixed before queueing:
   - **Missing yardsticks (unfalsifiable on most panels):** Prediction (i) and Rules (a)–(b) supply numeric thresholds only for `joint zˤ` count (`|108 - 92| = 16`), `q judged q` (`|0.492 - 0.479| = 0.013`), and `k judged q` (`2/72` vs `3/73` ≈ 1 item). There is **no threshold** for `sx`, `hx`, `verdicts.py` gate flips (coverage, twin false alarm, twin preservation — despite Rule (c) forbidding counts alone), French metrics, or parent-language preservation (`gen_pv`) on arms (Prediction (iv) sets `±2 cap hits/lang` only for the anchor).
   - **Unpaired $n=2$ seed range fails in both directions:**
     - *False positives:* On `q judged q` (`0.013`) and `k judged q` (`1/72 = 0.0139`), a 1-item binomial/sampling fluctuation already exceeds the yardstick. Testing >35 arm×panel metrics under Rule (b) ("If *every* difference is inside the spread") will almost certainly trip Rule (a) by chance.
     - *False negatives:* On `joint zˤ` (spread `16`), a consistent systematic shift (e.g., −10 items on every single arm across all 8 checkpoints) passes Rule (b) on every arm individually while hiding a large, directional EMA effect. Comparing a *paired* within-checkpoint delta (`raw` vs `ema` on the same checkpoint) against an *unpaired* between-seed range discards paired power and ignores sign consistency across arms.
   - **Prediction (iii) cannot be tested by the queued spec:** §14.1 predicts "the ordering `FR3` best holds", but `spec_w1_ema.json` queues only `FR3` and `FS0`. That tests `FR3 > FS0` (and `FR3@500` vs `FR3@1000`), not "`FR3` best" among the other French arms.
   - **Prediction (ii) has no noise tolerance:** "generations at the cap do not increase on EMA" has no per-arm tolerance or aggregate rule; +1 cap hit on a single arm from one-seed sampling noise technically falsifies it.
   - **Missing generation-seed noise baseline:** With one generation seed per panel, raw-vs-EMA differences are confounded with within-weights sampling noise (a small weight perturbation changes flow/sampling trajectories even at the same RNG seed). Add at least one raw-vs-raw second-seed control (e.g., `K0L` or `G1-RAW` on a second seed) and add a paired cross-arm directional summary + item-level discordance check (e.g., McNemar / flip count) to the reading rules.

2. **[Q3, Q5] Unverified pre-queue preconditions on checkpoints, anchor EMA coverage, and panel byte-identity (`docs/SUPERVISED_TRACK.md` §14.1, `spec_w1_ema.json`, `spec_w2_ema.json`).**
   - **`W2-HYBRID` EMA tensor coverage is NOT VERIFIED:** `upbn/acquire3.py` confirms `ck["ema"]` contains both trainable `model.*` and all `cpe.*` parameters for NC1 arms, and `eval_upb_native.py` (`0e369e6`) overlays both. However, `upbn/train.py`'s `EMA(...)` construction site (which produced anchor `W2-HYBRID` step 8,000) is not in the reviewed diff/excerpts. Verify `set(k.split(".", 1)[0] for k in ck["ema"])` on `W2-HYBRID/train/checkpoint_008000.pt` before queueing; if `W2-HYBRID`'s EMA lacks `cpe.*`, `G1-EMA` measures backbone-only EMA with a raw encoder.
   - **Divergent panel paths across workers with no checksum guard:** `spec_w1_ema.json` passes `$HOME/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_{zx,sx}2.jsonl`, whereas `spec_w2_ema.json` passes `$HOME/upb-runtime/exp/nc1/panels/kab_{zx,sx}2.jsonl`. Unlike `preserve` (`experiments/nc1/run.sh:66`), `read`/`gen`/`gen-lang` do not verify panel SHA-256s. Verify byte-identity of all four Kabyle panels across both paths and workers (and against the panels used by the earlier raw readouts).
   - **Verify full checkpoints still exist on disk and match `UPB_EVAL_UPBN_REV`:** If `retain --remove-full` (`experiments/nc1/run.sh:55`) has already run on any raw arm (or runs concurrently), `checkpoint_000500.pt` / `001000.pt` / `002000.pt` will be missing. Also verify every non-`G1` arm's recorded encoder source matches HEAD (`$(upb_commit)`), because both specs omit `REV` for all 9 NC1/S1 arms (`run.sh:49,65,77` resolve `$(upb_commit)` at *execution* time, so any later `upbn/` commit — e.g. trainer rev 7 — can break queued jobs, and `gen-lang` at `run.sh:77` cannot even accept a `[REV]` override).

---

### SHOULD FIX

3. **[Q1] Guard bypass via trailing slash or dot-segment in `ARM` (`experiments/nc1/run.sh:36-40`).**
   `run.sh:37-38` tests `"${1:-}" == *-EMA` on the unvalidated `ARM` string. Calling `run.sh gen RES K0-EMA/ ...` or `K0-EMA/.` with `UPB_GEN_WEIGHTS` unset does **not** match `*-EMA`, passes the guard with `W=()`, and writes **raw** output directly into `$X/K0-EMA/gen_*`. Fix by validating `ARM` against the plain-name regex already used in `experiments/nc1/fetch.sh:40` (`^[A-Za-z0-9][A-Za-z0-9._-]*$`).

4. **[Q1, Q5] `specs/README.md` omits `gen_pv` fetching/scoring from worker 2 and `gen-lang`/`preserve` scoring on worker 1 (`reviews/20261213_ema/specs/README.md`, `experiments/nc1/collect.sh:9-13`, `spec_w2_ema.json`).**
   `README.md` states "Worker 2 generates only (step `gen`); worker 1 fetches and scores (`experiments/nc1/collect.sh`)." In fact, `spec_w2_ema.json` includes 4 `preserve` entries (`K0L-EMA-PV`, `K0b-EMA-PV`, `AB6n-EMA-PV`, `K0s-EMA-PV`), and `collect.sh:10` only fetches `zx sx hx qx` — it skips `gen_pv` completely (which requires `preserve_score.sh`, per `fetch.sh:1`). Likewise, worker 1's 5 `preserve` and 3 `gen-lang` entries are generation-only; document the exact scoring step for both.

5. **[Q5] Manual `$HOME` substitution has no safeguard in `entries.py` (`experiments/nc1/entries.py:21`, `reviews/20261213_ema/specs/README.md`).**
   `entries.py:21` wraps every arg in `shlex.quote(...)`. If an operator runs `entries.py spec_w1_ema.json` without first substituting `$HOME`, all 46 entries are silently queued with single-quoted `'$HOME/...'` paths and fail at `test -s "$CKPT"`. Either reject args containing `$HOME` in `entries.py` or expand them explicitly.

6. **[Q1] `preserve` and `gen-lang` lack the retry/cleanup path of `read|gen`, and `read|gen` skips generation without checking recorded weights (`experiments/nc1/run.sh:49-52,65-67,76-77`).**
   - `read|gen` (`run.sh:50`) moves an incomplete `$D` to `$D.failed_*` before retrying. `preserve` (`run.sh:65-67`) and `gen-lang` (`run.sh:76-77`) do neither: a retry after a partial failure writes into a dirty directory (since `standalone/run_generate.sh:11` only checks `test ! -e "$OUT/results.json"`), and a re-run after completion fails instead of skipping.
   - When `$D/results.json` already exists, `read|gen` (`run.sh:50`) silently skips generation without verifying `contract["checkpoint"]["weights"]` matches `UPB_GEN_WEIGHTS`.

7. **[Q1] `retain` breaks on `*-EMA` arms (`experiments/nc1/run.sh:54-58`).**
   `retain` runs `retain.py "$D/train" ... --remove-full` under `set -e` before converting `$D/gen_*` WAVs to FLAC. Because `*-EMA` arms have no `train/` directory, `retain` will abort before compressing their WAVs (unless `retain.py` tolerates a missing `train/` dir — NOT VERIFIED). Also, running `retain` on fetched worker-2 directories deletes `.wav` files listed in `*.fetch_manifest.sha256`, causing any later `collect.sh` / `fetch.sh:45-54` call to fail checksum verification.

8. **[Q5] Unpaired entry `K0-EMA-QX` burns 0.25 GPU-h without a raw partner (`spec_w1_ema.json`, `docs/SUPERVISED_TRACK.md` §14.1).**
   §14.1 notes `K0` has no raw `q` panel, yet queues `K0-EMA-QX` anyway (while omitting `K0s-EMA-QX`, `B6d-EMA-SX`, `B6d-EMA-PV`). Either add `K0-RAW-QX` so `K0`'s `q` panel is paired, or drop `K0-EMA-QX` (reclaiming 0.25 GPU-h for a generation-seed control or `G1` on the French panel).

9. **[Q6] Major coverage gaps in `tests/test_nc1_run_weights.py`.**
   The new tests would **not** catch:
   - Any bug in `preserve` (raw, EMA, or mismatched) — `preserve` is never called in any test (`test_nc1_run_weights.py:43-71`).
   - Any bug in raw `read` or raw `gen-lang` (only `gen` tests empty `W=()`).
   - `ARM` trailing-slash/dot bypass (`K0-EMA/`, `K0-EMA/.`) writing raw output into an EMA directory.
   - `score K0-EMA zx` (or `cleanup K0-EMA`) *without* `UPB_GEN_WEIGHTS` being accidentally rejected (only `weights="ema"` is tested on `score`/`cleanup`).
   - `read`/`gen` with an explicit 5th arg `REV` (like `G1-EMA`'s `"16ceef2"`) shifting/dropping `--weights ema`.
   - `read`/`gen` retry after partial failure (`$D` moved to `$D.failed_*`, `--weights ema` still passed) or refusal leaving an *existing* raw `K0/gen_zx` untouched.
   - Any real integration defect in `standalone/run_generate.sh`, `eval_upb_native.py` arg parsing/EMA overlay, `entries.py`, or the JSON specs (`tree()` stubs `run_generate.sh` at line 29).
   - All tests are skipped on bash < 5 (`test_nc1_run_weights.py:18`) solely because `run.sh` uses `"${W[@]}"` instead of bash-3.2-safe `${W[@]+"${W[@]}"}`.

---

### NOTES

10. **[Q2] `--weights ema` takes effect cleanly, with two minor caveats (`standalone/run_generate.sh:27-30`, `experiments/nc1/run.sh:14-15,20,67,77`).**
    - `run_generate.sh:27-29` does **not** pass `--weights` at all, so `--weights ema` appended via `"$@"` appears once and overrides the evaluator's `raw` default without even relying on argparse last-wins. It does not conflict with any flag of `run_generate.sh`, `preserve` (`--languages= --per-language 12 --seed 29 --min-seconds 1.5 --max-seconds 14`), or `gen-lang` (`--languages "$LANGS" --seed 29 --min-seconds 1.5 --max-seconds 14`).
    - *Caveat A (provenance):* Neither `standalone/run_generate.sh:30` (`standalone_provenance.txt`) nor `experiments/nc1/run.sh:88-92` (`RESULT.json`) records `"$@"` or `UPB_GEN_WEIGHTS` (only the evaluator's `results.json` records `contract["checkpoint"]["weights"]`).
    - *Caveat B (seed comment vs CLI):* `run.sh:15,20` state `preserve` and `gen-lang` run `(seeds 11 and 29)`, while `run_generate.sh:29` passes `--seed 11` and `run.sh:67,77` append `--seed 29`. Whether `eval_upb_native.py` at `0e369e6` uses `action="append"` (both seeds) or `action="store"` (only seed 29) is NOT VERIFIED from the excerpt; this affects both raw and EMA symmetrically, so it does not break raw-vs-EMA pairing, but verify if you rely on 2-seed variance reduction on `pv`/`fr`.

11. **[Q3] EMA semantics verified for `acquire3.py` arms; step-500 window and weight-norm diagnostic omitted (`upbn/train.py:122-123`, `upbn/acquire3.py`, `docs/SUPERVISED_TRACK.md` §14.1).**
    - Decay formula `min(decay, (1 + step)/(10 + step))` matches §14.1 for `decay = 0.999` (NOT VERIFIED that every arm's CLI used `0.999`): `0.9911` (~112 steps) at 1,000; `0.9955` (~223 steps) at 2,000; `0.9989` (~890 steps) at 8,000. At step 500 (`FR3` is in the spec), `d = 0.9824` (~57-step window — omitted from §14.1).
    - Restart at fork is verified (`step = 0`, fresh `EMA(named, a.ema_decay)` when `not a.resume`; `step` and `ema.shadow` restored on `--resume`). The telescoping weight of step-0 parameters after $N$ steps is $10!/\prod_{k=2}^{10}(N+k) \approx 10^{-18}$ at $N=500$ and $10^{-21}$ at $N=1000$, confirming zero direct parent weight in the EMA shadow.
    - Both trainable `model.*` parameters and all `cpe.*` encoder parameters are in `ck["ema"]` and overlaid by `eval_upb_native.py` (exact match with `acquire3.py:weights_of`); registered buffers (if any) are not EMA'd.
    - Computing `||θ_raw - θ_ema|| / ||θ_raw||` split by `model` vs `cpe` on CPU before/alongside generation is nearly free and directly explains why short-window arms do or don't move.

12. **[Q4] Additional confounds & non-conclusions to keep explicit (`docs/SUPERVISED_TRACK.md` §14.1).**
    - *Historical raw-run drift:* Unlike `G1-RAW`/`G1-EMA` (both generated now), the NC1/S1 raw readouts came from earlier runs (potentially different commits/panel copies/environment); any drift is confounded with raw-vs-EMA.
    - *Window-length confounding:* The checkpoints span 4 EMA time constants (~57, ~112, ~223, ~890 steps); finding "EMA ≈ raw" on 57–223-step restarted constant-LR windows **must not** be extrapolated to G2 (8,000+ steps, LR decay, or continued-parent EMA).
    - *Small-panel granularity:* On `gen_pv` (12 rows/language), ±2 cap hits is ±16.7 pp. Do not conclude stopping equivalence from cap hits alone or from this sample size.

13. **[Q5] Budget arithmetic checks out (`spec_w1_ema.json`, `spec_w2_ema.json`, `specs/README.md`).**
    - `spec_w1_ema.json`: 24 entries, sum `gpu_h` = `3.88` (README: `3.9`).
    - `spec_w2_ema.json`: 22 entries, sum `gpu_h` = `3.60` (README: `3.6`).
    - All 46 arm names, `UPB_GEN_WEIGHTS` envs, checkpoint paths, and panel names are internally consistent with `run.sh`'s `*-EMA` rule (no raw/EMA collisions, no ID collisions between W1 and W2 under `"tag": "ema"`).

---

### Verdict: **GO WITH FIXES**

Required before queueing:
1. **Fix §14.1 pre-registration reading rules:** define decision rules/thresholds for every evaluated panel (`sx`, `hx`, `verdicts.py` gates, French, arm `gen_pv`), replace the single unpaired 2-seed range with a paired cross-arm directional rule + item-level flip count + a 1–2 arm raw second-seed noise baseline, add a noise tolerance to Prediction (ii), and narrow Prediction (iii) to `FR3` vs `FS0` (or add the missing French arms).
2. **Run pre-queue integrity checks:** verify `W2-HYBRID/train/checkpoint_008000.pt`'s `ck["ema"]` includes `cpe.*`, verify all 10 target checkpoints still exist on disk (not stripped by `retain --remove-full`), verify `kab_{zx,sx,hx,qx}*.jsonl` are byte-identical across W1 staging and W2 `nc1/panels`, and pin `REV` (or verify encoder-source identity against HEAD and freeze `upbn/` until the queue drains; add optional `[REV]` to `gen-lang`).
3. **Harden `run.sh`, `entries.py`, `README.md`, and tests:** validate `ARM` against `^[A-Za-z0-9][A-Za-z0-9._-]*$` in `run.sh` (closing the `K0-EMA/` raw-into-EMA bypass), guard against unexpanded `$HOME` in `entries.py`, document the `preserve_score.sh` / `gen-lang` scoring steps in `specs/README.md`, decide on `K0-EMA-QX` (add `K0-RAW-QX` or drop), and add test coverage for `preserve`, raw `read`/`gen-lang`, `K0-EMA/` refusal, `score K0-EMA` without `UPB_GEN_WEIGHTS`, explicit `REV`, and retry behavior.
