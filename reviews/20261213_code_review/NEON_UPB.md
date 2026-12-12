## Verified Findings

### 1. `experiments/nc1/verdicts.py`

1. **[HIGH] `judge()` (L101-106): two-sided `abs(v - absent) <= spread` misclassifies near-zero counts as `PARTIAL` or `PRESENT_WITHOUT_ITS_ROWS`**
   - **Failing input:** `kind="joint"`, `acquired_min=100`, `spread=18`, `absent_level=25`, arm count `v=0` (or any `v < absent - spread`). `abs(0 - 25) = 25 > 18`, so an arm with zero joint tokens gets `PARTIAL` when in `has`/`retains` and `PRESENT_WITHOUT_ITS_ROWS` when untrained.
   - **Minimal fix:** Replace `abs(v - absent) <= cap["spread"]` with `v <= absent + cap["spread"]` on L102, L104, and L106.

2. **[HIGH] `evaluator_status()` (L66-69): fail-open control check for `kind="joint"`**
   - **Failing input:** `absent_arm` reads `marked_and_identity=110` when `acquired_min=100`, `spread=18` (or `absent_level=90`, so `absent_level + spread >= acquired_min`). Unlike the `margin` branch, `joint` never verifies that the absent arm actually reads absent; it returns `SUPPORTED`, and any arm matching the broken control gets `ACQUIRED`/`RETAINED`.
   - **Minimal fix:** Fail closed (`UNSUPPORTED`) when `row["marked_and_identity"] >= cap["acquired_min"]` or `row["marked_and_identity"] + cap["spread"] >= cap["acquired_min"]` (or above an explicit `absent_max`).

3. **[HIGH] `evaluator_status()` (L57), `value()` (L75), `judge()` (L99): unknown `cap["kind"]` hits contradictory `else` branches**
   - **Failing input:** Plan entry with `"kind": "Joint"` or `"kind": "count"`. `evaluator_status()` and `value()` treat it as `"joint"` (returning raw counts), while `judge()` falls into the `else` (`margin`) branch and compares raw counts against margin thresholds.
   - **Minimal fix:** Validate `cap["kind"] in ("joint", "margin")` up front and raise `ValueError` otherwise.

4. **[HIGH] `evaluator_status()` (L67), `value()` (L77), `judge()` (L96-106): zero-denominator `joint` rows are treated as valid `0` measurements instead of `INCONCLUSIVE`/`UNSUPPORTED`**
   - **Failing input:** Alignment/scoring fails completely for an arm (`target_scored=0, target_read=0, marked_and_identity=0`). `value()` returns `0` (not `None`), so `judge()` emits `NOT_ACQUIRED`/`FORGOTTEN`/`ABSENT` (or `PARTIAL`/`PRESENT_WITHOUT_ITS_ROWS` via #1) instead of `INCONCLUSIVE`, and `evaluator_status()` accepts a 0-scored `absent_arm` as `SUPPORTED`. (Also on L98, a `margin` capability with empty denominator prints the wrong reason `"no joint count (marking alone is not a verdict)"`.)
   - **Minimal fix:** In `value()` for `joint`, return `None` if `not row.get("target_scored") or not row.get("target_read")`; apply the same check in `evaluator_status()` L67, and branch the L98 reason on `cap["kind"]`.

5. **[MEDIUM] `counts()` (L28-41) and `margin()` (L44-48): incomplete count validation and uncaught `KeyError`/`TypeError`**
   - **Failing input:**
     - Corrupted table with `twin_marked=150, twin_scored=100` passes `counts()` and deflates `margin()` by 0.5, allowing a failing control arm to slip under `absent_max`.
     - Negative counts, `marked_and_identity > decoded_identity`, `target_scored > target_read`, or `marked_and_identity > target_read` when `target_scored` is `None` all pass `counts()`, violating the docstring ("must not exceed the tokens read").
     - Row with `target_scored=100, twin_scored=100` and missing/`None` `marked` or `twin_marked` crashes `margin()` with `KeyError`/`TypeError` instead of returning `None`.
   - **Minimal fix:** Reject negative values, `target_scored > target_read`, `twin_marked > twin_scored`, `marked > target_read`, `marked_and_identity > target_read`, and `marked_and_identity > decoded_identity` in `counts()`; in `margin()`, require positive denominators and non-`None` `marked`/`twin_marked`.

---

### 2. `standalone/run_train.sh` and `standalone/guards.sh`

6. **[HIGH] `standalone/run_train.sh` (L41-43): trailing `"$@"` overrides guarded CLI flags (`--donor-manifest`, `--replay-manifest`, `--parent`, `--out`)**
   - **Failing input:** Calling `run_train.sh RUN PARENT --donor-manifest /unlicensed.jsonl --out /other/dir` with `UPB_DONOR_MANIFEST` unset. Because `"$@"` comes after the launcher's flags, Python `argparse` takes the last occurrence: `upb_guard_donor`, `POOL_ADMISSION.json`, and the `$RUN/train/results.json` overwrite check are bypassed, while `source_hashes.sha256` and `DONOR_RECEIPT.json` record the default Kabyle dataset.
   - **Minimal fix:** Reject forbidden flags (`--parent`, `--model-dir`, `--pocket-root`, `--donor-manifest`, `--donor-dev-manifest`, `--donor-language`, `--replay-manifest`, `--replay-dev-manifest`, `--out`, and their `=`/prefix forms) in `"$@"` before invoking guards or `acquire3.py`.

7. **[HIGH] `standalone/run_train.sh` (L12-16) and `standalone/guards.sh` (L17): fail-open ledger gate bypass via arithmetic parsing, `UPB_SMOKE_MAX_STEPS`, and `argparse` prefix abbreviation**
   - **Failing inputs:**
     - `--steps 012`: in bash `(( steps <= 10 ))`, `012` is octal `10` -> passes as bounded smoke (no gate), while Python `int("012")` trains 12 steps (`--steps 008` errors out in bash).
     - `--steps=` (empty) or `--steps foo`: evaluates to `0 <= 10` in bash arithmetic -> bypasses gate.
     - `--steps 6 --step 1000`: `run_train.sh` parses `STEPS=6` (skips gate), while `argparse` (`allow_abbrev=True` by default) parses `--step 1000` as `--steps=1000`.
     - Caller sets `UPB_SMOKE_MAX_STEPS=10000` in env -> skips gate unless `env.sh` locks it `readonly`.
     - `--steps` as the final argument crashes at `${args[i+1]}` under `set -u`.
   - **Minimal fix:** Hardcode the smoke cap (`10`, not overridable by env), validate `STEPS` matches `^[1-9][0-9]*$` (strip/reject leading zeros and missing arg values) using `10#$steps`, and reject any `--step*` arg that isn't `--steps`/`--steps=*` (or disable `allow_abbrev` in `acquire3.py`).

8. **[HIGH] `standalone/guards.sh` (L31-44): `upb_guard_gate()` never checks that the gate JSON's `stage` matches the requested stage, nor checks unlisted `upbn/*.py` files**
   - **Failing input:** Stage `NC1` is blocked in the ledger, but an earlier stage `S0` in `L["stages"]` using the same trainer revision passes `audit_ledger.py gate`. Passing `S0`'s gate result in `UPB_GATE_RESULT` is accepted for an `NC1` run because L32 only checks `stage in L["stages"]`. In addition, L39 only hashes `upbn/*` entries present in `sources_file`, ignoring added/unlisted `upbn/*.py` files in the checkout.
   - **Minimal fix:** Pass the expected stage (e.g. `UPB_GATE_STAGE`, required non-empty for non-smoke runs) into `upb_guard_gate()` and require `r.get("stage") == expected_stage`; also verify the set of `upbn/*.py` files on disk matches the `upbn/*.py` entries in `listed`.

9. **[MEDIUM] `standalone/run_train.sh` (L28-32, L39-40): partial donor env override accepted unguarded; `--resume` overwrites provenance and retains stale donor receipt**
   - **Failing input:**
     - Setting `UPB_DONOR_LANGUAGE=de` or `UPB_DONOR_DEV_MANIFEST=/other/dev.jsonl` without `UPB_DONOR_MANIFEST` silently trains Kabyle audio under language `de` with Kabyle's receipt and without running `upb_guard_donor`.
     - Resuming with `--resume` overwrites `$RUN/standalone_provenance.txt` (losing original commit/clean status, unlike `source_hashes.sha256` on L36) and skips updating `DONOR_RECEIPT.json` even if `UPB_DONOR_RECEIPT` changed.
   - **Minimal fix:** Require all three `UPB_DONOR_*` vars to be either all set or all unset; timestamp provenance on resume (`standalone_provenance.resume_<ts>.txt`) and fail if resuming with a receipt that differs from `$RUN/DONOR_RECEIPT.json`.

---

### 3. `tools/release/matched_panel.py`

10. **[HIGH] `main()` (L103-104): `locals().pop(v, None)` is a no-op inside a function; GPU models leak across systems and corrupt `peak_gpu_memory_gib`**
    - **Failing input:** Any multi-system run (including the default `--systems mixed23,g0,g1`). In CPython functions, mutating `locals()` does not unbind local variables (`tts`, `base`, `cpe`). `base` from `mixed23` remains on CUDA while `g0` loads; `base` and `cpe` from `g0` remain on CUDA for the entire `g1` run, inflating `g1`'s reported `peak_gpu_memory_gib` by the full `g0` model and risking OOM.
    - **Minimal fix:** Initialize `tts = base = cpe = None` before the loop; at the end of each iteration set `tts = base = cpe = None`, call `gc.collect()`, then `torch.cuda.empty_cache()`.

11. **[HIGH] `main()` (L39, L62): `sys.path` prepend + `sys.modules` caching contaminates `g1` with `--phoneme-root` / `--g0-release`**
    - **Failing input:** Default order `--systems mixed23,g0,g1` when `a.phoneme_root` or `a.g0_release` contains modules sharing names with `a.pocket_deps` (such as `pocket_tts`). L62 prepends `phoneme_root` and `g0_release` ahead of `pocket_deps` and imports into `sys.modules`, so `g1` runs with the baseline's already-imported modules instead of the isolated standalone loader + `--pocket-deps`.
    - **Minimal fix:** Run each system in a fresh subprocess with its own `PYTHONPATH` (or at minimum isolate `g1` in a subprocess).

12. **[LOW] `main()` (L93-94): hardcoded `12.5` Hz frame count and `str(None)` speaker**
    - **Failing input:** Missing `speaker` writes `"None"` instead of `None`; `g1` discards `info["frames"]` and recomputes `int(round(dur * 12.5))`.
    - **Minimal fix:** Use `row.get("speaker")` (only stringify if not `None`) and return exact `frames` from `gen()` where available.

---

### 4. `experiments/nc1/preserve_score.sh`

13. **[HIGH] Python summary block (L34-40): multi-condition `recognition.json` / `recognition_input.json` silently overwrites PER and mixes cap counts across conditions**
    - **Failing input:** Passing a campaign readout directory (`NAME=DIR`, explicitly supported in L5-6) that contains multiple conditions (e.g. `upb_true_cfg1|de`, `upb_true_cfg2|de`, `real|de`). L38-39 keys `per` only by `key.split("|")[-1]` (language), so the last condition in JSON order silently overwrites earlier ones; L35-36 aggregates `hit_max_frames` across all conditions in `recognition_input.json` without filtering to `upb_true_cfg2`.
    - **Minimal fix:** Filter both `r["by_condition_language"]` (matching prefix `upb_true_cfg2|`, or a configurable condition) and `inp` (`x.get("condition") == cond` when present, or fail if multiple conditions exist without selection).

14. **[HIGH] Peer fetch (L17-18) and `experiments/nc1/collect.sh` (L10-14): non-atomic `ssh ... tar | tar` leaves partial transfers permanently treated as complete, plus unquoted remote interpolation and suppressed SSH errors**
    - **Failing input:**
      - SSH drops mid-transfer after `results.json` is extracted before all `wav/` files arrive. With `set -e` off, execution continues into scoring/analysis on a truncated generation, and every subsequent run skips re-fetching because `[[ -s .../results.json ]]` is true.
      - An `$ARM` with spaces/metacharacters breaks or injects into the remote double-quoted SSH command.
      - `2>/dev/null` on the `test -s` SSH probe hides network/auth failures as "not ready", silently omitting arms from the output table.
    - **Minimal fix:** Extract into a temporary dir (`$X/$ARM/.tmp_...`), check pipeline status, and `mv` into place only on success (removing tmp on failure); quote `$ARM` with `printf '%q'`; distinguish SSH failure (exit 255) from remote `test -s` failure (exit 1).

15. **[MEDIUM] `preserve_score.sh` (L23, L43-44): unchecked `PREP` failure, `StopIteration` on empty `DIRS`, `TypeError` on `None` real floor, and mismatched floors across rows**
    - **Failing inputs:**
      - `PREP` fails on L23 -> L24 still runs `SCORE` on a missing/stale `recognition_input.json`.
      - All args fail or lack `gen_pv` -> `DIRS` is empty -> L43 `next(iter(rows.values()))` crashes with `StopIteration`.
      - Any language in `real_speech_floor` has `"per": null` -> `floor.get(l, float('nan'))` returns `None` -> L44 `f"{None:>16.3f}"` crashes with `TypeError`.
      - First `DIR` has a subset of languages or a different `real_speech_floor` than later `DIR`s -> prints `nan` or a mismatched floor without warning.
    - **Minimal fix:** Guard L23 with `|| { echo "prepare failed: $ARM"; continue; }`; exit non-zero if `DIRS` is empty; format `floor` with `if floor.get(l) is not None else float('nan')`; merge/verify identical `real_speech_floor` across directories.

---

### 5. `experiments/nc1/run.sh`

16. **[HIGH] `step()` `retain` branch (L44-46): `for` loop returns exit status 1 and marks `retain` as `FAILED` whenever the last `gen_*` dir is already converted or none exist**
    - **Failing input:** Running `run.sh retain RES.json ARM` when `ARM` has no `gen_*` directories, or when the alphabetically last `gen_*` directory already contains `flac_manifest.json`. The `[[ -d "$g" && ! -e "$g/flac_manifest.json" ]] && ...` expression evaluates to exit code 1, which becomes the `for` loop's and `step()`'s return code -> `RESULT.json` records `"status": "FAILED"` and `run.sh` exits 1.
    - **Minimal fix:** Use `if [[ -d "$g" && ! -e "$g/flac_manifest.json" ]]; then "$UPB_PY" "$S/audio_to_flac.py" "$g" --remove-wav; fi` inside the loop.

17. **[MEDIUM] `step()` `retain` (L46) vs `read|gen` (L40): `gen_*` glob matches `.failed_*` directories**
    - **Failing input:** A prior failed generation was moved to `$X/$ARM/gen_zx.failed_<ts>` by L40. `retain`'s `for g in "$D"/gen_*` matches it and invokes `audio_to_flac.py --remove-wav` on the failed directory.
    - **Minimal fix:** Skip `*.failed_*` in the `retain` loop (e.g. `[[ "$g" == *.failed_* ]] && continue`) or require `[[ -s "$g/results.json" ]]`.

---

### 6. `experiments/nc1/analyze.sh`

18. **[HIGH] `hx_files.txt` generation (L28-31): failed run leaves 0-byte file that permanently breaks `--only-files` filtering**
    - **Failing input:** `kab_hx.jsonl` is temporarily missing or unreadable on the first run. Shell redirection `> "$X/panels/hx_files.txt"` creates a 0-byte file before Python fails; on all future runs `ls "$X/panels/hx_files.txt"` succeeds on the 0-byte file, so `hx_files.txt` is never regenerated and every `hx` table filters against an empty file list. Also racy under concurrent runs.
    - **Minimal fix:** Check `[[ -s "$X/panels/hx_files.txt" ]]`, write to a temp file (`mktemp`), and `mv` into place only if Python succeeds.

19. **[MEDIUM] `one()` (L15): empty `find` result turns into `W="."`; `pipefail` SIGPIPE**
    - **Failing input:** `$G` has `results.json` but no `.wav`/`.flac` files. `find ... | head -1` outputs `""`, and `dirname ""` returns `"."`, passing the current working directory to `identity_extract.py` instead of failing.
    - **Minimal fix:** Capture `first=$(find "$G" \( -name '*.wav' -o -name '*.flac' \) -print -quit)`, check `[[ -n "$first" ]] || { echo "no audio: $ARM $PN"; return 1; }`, then `W=$(dirname "$first")`.

20. **[MEDIUM] Cap-count check (L42): reads `d.get("max_frames", 240)` instead of `effective_config.max_frames` and overcounts when `hit_max_frames` is `False`**
    - **Failing input:** A `results.json` (see `matched_panel.py:98`, `parity_check.py:38`) stores `max_frames` under `d["effective_config"]["max_frames"]`, not `d["max_frames"]`. If generated with `max_frames=300`, any non-capped item with `frames == 240` is falsely counted as "at the cap" (`r.get("frames") == 240`).
    - **Minimal fix:** Read `mf = (d.get("effective_config") or {}).get("max_frames", d.get("max_frames", 240))`, and fall back to `r.get("frames") == mf` only when `"hit_max_frames"` is absent (`r.get("hit_max_frames") is None`).

21. **[MEDIUM] Error propagation (L14, L16, L25-36, L46) and unquoted expansions (L24-36)**
    - **Failing input:** Scoring, decoding, `joint_table.py`, or `identity_calib.py` fails -> `analyze.sh` ignores the exit codes, writes `$O/${TAG}_DONE_$T`, and exits 0. Unquoted `$(sys ...)` and `$I` also word-split/glob if paths or arm names contain spaces or metacharacters.
    - **Minimal fix:** Track failures across background jobs and table commands, skip writing `_DONE_` and exit non-zero on any failure, and build the `sys` argument list as a bash array (`"${args[@]}"`) with `"$I"` quoted.

---

### 7. `experiments/r9/next/derive_merge.py`

22. **[HIGH] `main()` (L83-84, L91-94): asymmetric `ema` keys silently leave arm A's unmerged EMA weights in the saved checkpoint**
    - **Failing input:** A tensor key `k` exists in `A["ema"]` and not in `B["ema"]` (or an extra key in `A["ema"]` is absent from `model`/`cpe`). Because the output checkpoint mutates `A` in place, L83 `continue`s without touching `A["ema"][k]`, so the saved checkpoint contains unmerged arm-A EMA weights (contradicting the comment `"the raw merge stands"`).
    - **Minimal fix:** Refuse if `set(A.get("ema") or {}) != set(B.get("ema") or {})` (or explicitly delete non-common keys from `A["ema"]` before saving).

23. **[MEDIUM] `main()` (L96-114): unchanged tensors excluded from group `parent_norm`, inflating `rel_a`/`rel_b`; `merged_delta` omitted from group and `ALL` rows**
    - **Failing input:** A group (e.g. `encoder` or `other`) has frozen/unchanged tensors (`na == 0 and nb == 0`). L98 `continue` skips L103 (`g["p2"] += row["parent_norm"] ** 2`), understating `parent_norm` and inflating `rel_a`/`rel_b` for that group. Also `merged_delta` (promised per-group in the docstring, L8-10) is absent from group and `ALL` summary rows.
    - **Minimal fix:** Accumulate `g["p2"]` (and `merged_delta` squared norm) before the `na == 0 and nb == 0` skip, and emit `merged_delta` in group and `ALL` rows.

24. **[MEDIUM] `main()` (L122): `out[:-3] + ".json"` corrupts report path unless `out` has a 3-char extension**
    - **Failing input:** `out="merged.ckpt"` writes `merged.c.json`; `out="merged.safetensors"` writes `merged.safetens.json`.
    - **Minimal fix:** Use `os.path.splitext(out)[0] + ".json"`.

---

### 8. `experiments/s1/build_dose.py` and `experiments/s1/selection_curves.py`

25. **[HIGH] `build_dose.py` `write()` (L91-102): voice prompts for training subsets are drawn from ALL source rows, leaking speech outside the fixed-hour budget, excluded eval texts, and out-of-range durations**
    - **Failing input:** Reader `spk` has 50 utterances in `SOURCE`, 10 selected for `R1.jsonl` (1h budget), 1 matching an eval transcript (`exclude["texts"]`), and 2 of duration 0.3s / 45s. `write()` selects `prompt_audio` from `mates[spk]` (all 50 source rows), exposing the 1h arm to extra unselected recordings, out-of-range durations, and potentially audio of held-out eval texts. Furthermore, if `others` is ever empty (e.g. duplicate `id`s), L99 silently drops the row without updating `report["subsets"][tag]["coverage"]`.
    - **Minimal fix:** Build `mates` for training splits from the subset `rs` itself (enforcing `>= 2` selected rows per reader or selecting within the admissible pool excluding `exclude["texts"]` and out-of-range durations, and explicitly documenting/counting prompt audio), and raise/fail if `not others` instead of silently dropping rows.

26. **[MEDIUM] `build_dose.py` (L43) and `selection_curves.py` (L24): `a.substring` matched against raw JSON line instead of `r["path"]`**
    - **Failing input:** `PATH_SUBSTRING` like `it`, `es`, `de`, `pa`, or `tr` matches JSON keys (`"path"`, `"transcript"`, `"split"`) or IPA strings in unrelated languages; JSON-escaped `\/` in paths can also fail to match.
    - **Minimal fix:** Parse `r = json.loads(x)` (or post-check after fast prefilter) and test `a.substring in r["path"]`.

27. **[MEDIUM] `selection_curves.py` (L28): held-out evaluation texts are not excluded (contradicts docstring L4-5 and diverges from `build_dose.py`)**
    - **Failing input:** Training readers speaking sentences whose IPA matches `eval.jsonl`/`dev.jsonl` remain in the candidate pool because `exclude = {"speakers": rep["eval_readers"]}` omits `"texts"` (and `build_dose.py` never writes `exclude["texts"]` to `REPORT.json`). Additionally, `selection_curves.py` neither drops missing audio paths nor `< 12`-row (or `< 2`-row) readers.
    - **Minimal fix:** Record `eval_texts` in `build_dose.py`'s `REPORT.json` (or read `eval.jsonl`/`dev.jsonl` alongside `REPORT.json`) and pass `"texts"` in `exclude`; align reader/existence filtering with `build_dose.py`.

28. **[MEDIUM] `build_dose.py` (L55-65, L119): silent empty `dev.jsonl` / short `eval.jsonl` and `COMPLETE` status when zero training subsets are built**
    - **Failing inputs:**
      - Fewer than `EVAL_READERS` readers or `ev_readers` with <8 utterances in `[MIN_S, EVAL_MAX_S]` (`len(v) >= 12` was checked *before* duration filtering) -> `dev.jsonl` is silently empty (0 rows) with `status: "COMPLETE"`.
      - All requested `--hours` exceed available readers (`subsets == {}`) -> `leakage_check` is all zeros -> `status: "COMPLETE"` and exit 0.
    - **Minimal fix:** Filter by `[MIN_S, EVAL_MAX_S]` when selecting `ev_readers`, assert `len(eval_rows) == N_EVAL` and `len(dev_rows) == 24`, and fail (`status: "FAILED"`) if no training subsets were built.

---

### 9. `inference/parity_check.py` and `inference/upb_tts.py`

29. **[HIGH] `inference/parity_check.py` (L50-56, L80-82): unhandled `KeyError` when `float32` probe fails or `recs` is empty**
    - **Failing input:** `recs` is empty (`res["records"] == []`, so `recs[0]` raises `IndexError` caught on L53) OR `float32` fails the probe -> `per["float32"]` is `{"status": "FAILED", ...}` with no `"identical_pcm16"` key -> L82 crashes with `KeyError` and `OUT.json` is never written.
    - **Minimal fix:** Reject `if not recs:` up front (exit 4), and on L82 check `f32.get("status") == "COMPLETE"` before indexing `f32["identical_pcm16"]` / `f32["same_frame_count"]`.

30. **[HIGH] `inference/parity_check.py` (L60-61): `n_steps` from `effective_config` is not passed to `tts.synthesize()`**
    - **Failing input:** Evaluator generation used `n_steps != 1` (recorded in `eff["n_steps"]`). `parity_check.py` forwards all other `eff` parameters but leaves `n_steps` at its default `1`, causing false parity failures.
    - **Minimal fix:** Pass `n_steps=int(eff.get("n_steps", 1))` to `tts.synthesize()`.

31. **[MEDIUM] `inference/parity_check.py` (L47-56, L62): `UPBTTS.load()` outside `try/except`, and reference WAV sample rate `sr` ignored**
    - **Failing inputs:**
      - `bfloat16` fails during `UPBTTS.load()` -> crashes whole check instead of recording `per["bfloat16"] = {"status": "FAILED", ...}`.
      - Reference WAV has `sr != tts.sr` -> `sr` from L62 is ignored and mismatched sample-rate audio can pass as `identical_pcm16`.
    - **Minimal fix:** Wrap `UPBTTS.load()` inside the `try` block (initializing `tts = None` before `try`), and require `sr == tts.sr` for `identical_pcm16` (recording `same_sr`).

32. **[MEDIUM] `inference/upb_tts.py` (L137-143): `eos_countdown=0` and `eos_countdown=1` behave identically; negative `eos_countdown` disables stopping**
    - **Failing input:** With `eos_countdown=1`, on the step `eos_val > eos_threshold`, `countdown` is set to `1`, immediately decremented to `0` on L139-140, and L141 `break`s without keeping that frame — identical to `eos_countdown=0` (0 extra frames kept). With `eos_countdown=-1`, `countdown < 0` stays true forever and EOS never triggers. *(Note: do not change `eos_countdown=1` behavior unless the reference evaluator is changed in lockstep, or parity will break.)*
    - **Minimal fix:** Validate `eos_countdown >= 0` (raise `ValueError` if negative), and document or align the off-by-one countdown decrement with the reference evaluator.

33. **[LOW] `inference/upb_tts.py` (L58-60, L65-66): temp directory leak on every `load()` and unvalidated `dtype`**
    - **Failing input:** Repeated `UPBTTS.load()` calls leak `/tmp/upb_tts_*` directories indefinitely; `UPBTTS.load(..., dtype="tensor")` passes arbitrary `torch` attributes to `.to()`.
    - **Minimal fix:** Use `with tempfile.TemporaryDirectory(prefix="upb_tts_") as d:` around `TTSModel.load_model(...)`, and validate `dtype in ("float32", "bfloat16", "float16")`.

---

### 10. `experiments/nc1/entries.py`

34. **[MEDIUM] `entries.py` (L15-16): `s.get("gpu_h")` truthiness drops `0`/`0.0`; unquoted `run`, `step`, `gpu_h`, and `env` keys**
    - **Failing input:** `gpu_h: 0` is falsy so `UPB_STAGE_ESTIMATE_H` is omitted (causing `run.sh` to substitute a nonzero default like `0.35`); a checkout path containing a space breaks `bash {run}`; an `env` entry containing `UPB_STAGE_ESTIMATE_H` alongside `gpu_h` emits duplicate conflicting assignments.
    - **Minimal fix:** Test `if s.get("gpu_h") is not None`, `shlex.quote` `run`, `str(s["step"])`, and `str(s["gpu_h"])`, validate `env` keys match `^[A-Za-z_][A-Za-z0-9_]*$`, and reject duplicate `UPB_STAGE_ESTIMATE_H`.

---

## Suspicions (not verifiable without external files)

1. **`experiments/nc1/run.sh` (L40): `[[ ! -s "$D/results.json" ]]` may skip regenerating failed runs.** If `standalone/run_generate.sh` writes a `results.json` with `"status": "FAILED"` or partial records on failure (similar to `run_train.sh` L23's comment about stopped runs), `read|gen` will silently skip regeneration and score/pass a broken generation.
2. **`experiments/nc1/run.sh` (L14-15, L20 vs L55, L65): `preserve` and `gen-lang` comments say "seeds 11 and 29", but only `--seed 29` is passed.** Cannot tell without `standalone/run_generate.sh` whether `--seed 29` appends to default seed 11 or replaces it (running only 1 seed instead of 2).
3. **`experiments/nc1/run.sh` (L68-69): `export-parity` hardcodes `UPB_EVAL_UPBN_REV=16ceef2`.** If `upbn` has changed since `16ceef2`, `export-parity` tests against an outdated evaluator revision rather than the current checkout.
4. **`experiments/nc1/entries.py` (L10, L17): local path baking and `status: "PENDING"`.** If `entries.py` is run on the dev machine rather than a worker, `os.path.abspath(__file__)` bakes the dev machine's path to `run.sh` into the queue JSON; and emitting `"status": "PENDING"` directly relies on `qadd.py` to force `HELD` if entries must start held.
5. **`experiments/nc1/verdicts.py` (L101-106): `joint` verdicts ignore `twin_marked` (false-alarm rate) and alignment coverage.** A model that marks every token (100% twin false alarm) can still achieve high `marked_and_identity` and receive `ACQUIRED`/`RETAINED` unless upstream `joint_table.py` or a paired margin rule blocks it.
6. **`experiments/r9/next/derive_merge.py` (L71-76): zero-row parent extension assumes newly added language rows initialize to zero.** If any language-grown parameter (e.g. a FiLM scale/gamma) initializes to `1.0` rather than `0.0`, `da = fa - 0` and `db = fb - 0` double the initialization constant when summed (`P + lam * (da + db)`).

---

## Three Findings to Fix First

1. **Fail-open guard bypasses in `standalone/run_train.sh` (L12-16, L41-43) and `standalone/guards.sh` (L17, L31-44) — Findings #6, #7, #8.** Trailing `"$@"` overrides `--donor-manifest`/`--replay-manifest`/`--out` after guards run; octal/empty/`--step` inputs and `UPB_SMOKE_MAX_STEPS` bypass the ledger gate; and `upb_guard_gate` accepts a passing gate from any stage in the ledger rather than the stage being launched.
2. **Broken verdict logic and fail-open control in `experiments/nc1/verdicts.py` (L57-69, L99-106) — Findings #1, #2, #3, #4.** Two-sided `abs(v - absent) <= spread` classifies `v=0` as `PARTIAL` or `PRESENT_WITHOUT_ITS_ROWS`, `joint` evaluators never verify the absent arm actually reads absent, zero-scored rows get real verdicts instead of `INCONCLUSIVE`, and unknown `kind` values silently mix `joint` and `margin` logic.
3. **Silent data/metric corruption in `experiments/nc1/preserve_score.sh` (L34-40) and `tools/release/matched_panel.py` (L39, L62, L103-104) — Findings #13 and #10/#11.** `preserve_score.sh` overwrites PER across conditions and sums cap hits across all conditions in multi-condition campaign readouts; `matched_panel.py`'s `locals().pop()` is a no-op that leaves `g0`'s models on GPU throughout `g1`, invalidating `g1`'s peak memory measurement (while `sys.path`/`sys.modules` leaks baseline modules into `g1`).
