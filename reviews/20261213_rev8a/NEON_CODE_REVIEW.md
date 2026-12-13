### Findings (most severe first)

#### 1. BLOCKER — False refusal of legitimate `--resume` when the model has no private flow generator (`rng_flow is None`)
- **Category:** (1) Correctness / false refusal; (5) Test passes while wired behaviour is broken
- **Location:**
  - `upbn/resume_checks.py`, `checkpoint_state_problems`:
    ```python
    for field in ("rng_python", "rng_cpu", "rng_flow"):
        if field not in checkpoint or checkpoint[field] is None:
            out.append(f"--resume: the checkpoint has no {field} random-generator state; refusing to continue with fresh state")
    ```
  - `upbn/acquire3.py`, `main` (called before `T.make_model`):
    ```python
    resume_problems += RC.checkpoint_state_problems(ck, device.type, a.ema_decay > 0)
    ```
  - `tests/test_resume_checks.py`, `test_resume_state_problems_refuse_fresh_ema_or_generator_fallbacks` (only tests `"rng_flow": b"flow"`, never `"rng_flow": None` for a model without `_skip_rng`).
- **Failing scenario:**
  `upbn/train.py::flow_rng_state(model)` returns `None` when `getattr(model.flow, "_skip_rng", None) is None`, and `save()` in `upbn/acquire3.py` writes `"rng_flow": T.flow_rng_state(model)`. Any checkpoint written by this same code for a model without `_skip_rng` has `"rng_flow": None`, and `--resume` unconditionally refuses it with `SystemExit`.
- **Minimal fix:**
  Mirror the `rng_cuda` check by adding `require_flow_rng: bool` to `checkpoint_state_problems`: always require `"rng_flow" in checkpoint`, and require `checkpoint["rng_flow"] is not None` only when `require_flow_rng` is `True`. In `upbn/acquire3.py`, check `rng_flow` after `T.make_model(...)` with `require_flow_rng = T.flow_rng_state(model) is not None` (or move `checkpoint_state_problems` after `T.make_model`).

---

#### 2. BLOCKER — `torch.load(..., weights_only=False)` executes before `checkpoint_index_problems`
- **Category:** (1) Correctness / wrong order of checks; (3) Crash-safety / unverified deserialization; (5) Test passes while wired behaviour is broken
- **Location:**
  - `upbn/acquire3.py`, `main`:
    ```python
    src = a.resume or a.parent
    ck = torch.load(src, map_location="cpu", weights_only=False)
    ...
    if a.resume:
        ...
        resume_problems += RC.checkpoint_index_problems(a.out, src, int(ck["step"]))
    ```
  - `tests/test_resume_checks.py`, `test_an_unindexed_torn_or_misnamed_checkpoint_is_not_a_verified_state` (tests missing files, `b"x"`, and `b"replaced after the index was written"` directly against `checkpoint_index_problems` and passes, while the wired trainer never reaches `checkpoint_index_problems` on any of those inputs).
- **Failing scenario:**
  1. Resuming from a torn/truncated checkpoint (e.g., `b"x"`), a replaced non-zip file, or a non-existent `--resume` path crashes inside `torch.load` with `RuntimeError`/`EOFError`/`FileNotFoundError` before `checkpoint_index_problems` ever runs.
  2. Resuming from a tampered or unindexed `.pt` file executes arbitrary pickle deserialization (`weights_only=False`) before the `.json` index and `full_sha256` are checked.
- **Minimal fix:**
  When `a.resume` is set, run index existence, JSON parsing, `full_sha256 == sha256_file(src)`, filename-vs-index step check, and later-checkpoint check against the index's `step` **before** calling `torch.load(src, ...)`; after `torch.load`, verify `int(ck["step"]) == rec["step"]`.

---

#### 3. SHOULD FIX — `save()` hashes `path` after `os.replace(tmp, path)` and before writing the `.json` index, creating a multi-second deadlock window on crash
- **Category:** (3) Atomicity / crash-safety in the save path
- **Location:**
  - `upbn/acquire3.py`, `save`:
    ```python
    os.replace(tmp, path)
    sync_dir(path.parent)
    fsync_s = time.perf_counter() - t_fsync
    t_hash = time.perf_counter()
    checkpoint_sha256 = T.sha256(path)
    hash_s = time.perf_counter() - t_hash
    ...
    write_json(a.out / f"checkpoint_{step_now:06d}.json",
               {"step": step_now, "full": str(path), "full_sha256": checkpoint_sha256, "parent": parent})
    ```
- **Failing scenario:**
  `checkpoint_000500.pt` is published at its final path before `T.sha256(path)` reads the whole checkpoint back from disk. If the process is killed during `T.sha256(path)` (seconds on a large checkpoint), `checkpoint_000500.pt` exists without `checkpoint_000500.json`. On restart, resuming from `checkpoint_000500.pt` is refused ("no index file beside it"), and resuming from the previous verified `checkpoint_000250.pt` is **also** refused ("already holds `checkpoint_000500.pt` beyond resume step 250"), wedging the run directory until manual cleanup.
- **Minimal fix:**
  Compute `checkpoint_sha256 = T.sha256(tmp)` and `bytes_written = tmp.stat().st_size` **before** `os.replace(tmp, path)` (and ideally write+fsync the index `.json.tmp` first, then perform the two `os.replace` calls back-to-back followed by `sync_dir`).

---

#### 4. SHOULD FIX — `build_dose.py` does not bind `source_sha` to the parsed byte stream, and mishandles empty/missing hashes and empty `sources`
- **Category:** (4) Hashing / receipt binding errors in `build_dose.py`
- **Location:**
  - `experiments/s1/build_dose.py`, `source_sha_problem` and `main`:
    ```python
    def source_sha_problem(recorded_sha, parsed_sha):
        """Return a refusal message when the receipt did not describe the bytes that were parsed."""
        if recorded_sha == parsed_sha:
            return None
        return f"parsed sha256 {parsed_sha} != receipted sha256 {recorded_sha}"
    ```
    ```python
    recorded_source_sha = receipt.get("sources", [{}])[0].get("sha256")
    problem = source_sha_problem(recorded_source_sha, source_sha)
    ```
- **Failing scenarios:**
  1. **TOCTOU / unbound parse:** The diff does not change how `a.source` is read or hashed; it only compares `receipt["sources"][0]["sha256"]` against the pre-existing `source_sha`. If `source_sha` is computed by a separate `sha(a.source)` read rather than from the exact bytes decoded by the parser, a modification between parsing and `sha(a.source)` (if `sha()` runs after parsing) or between `sha()` and parsing + revert makes `recorded_source_sha == source_sha` pass while the outputs were built from different bytes.
  2. **Missing/empty hash passes silently:** `source_sha_problem(None, None)` and `source_sha_problem("", "")` return `None` because `None == None` / `"" == ""` is `True`.
  3. **Exception on empty `sources`:** If `receipt["sources"]` is `[]` (key present, empty), `receipt.get("sources", [{}])[0]` raises `IndexError`; if `receipt["sources"]` is `None` or `[None]`, it raises `TypeError`/`AttributeError`.
- **Minimal fix:**
  Read `a.source` once into `raw_bytes`, compute `source_sha = hashlib.sha256(raw_bytes).hexdigest()` from `raw_bytes`, and parse from `raw_bytes`. In `source_sha_problem`, require non-empty strings (`if isinstance(recorded_sha, str) and isinstance(parsed_sha, str) and recorded_sha and recorded_sha == parsed_sha: return None`). Extract `recorded_source_sha` via:
  ```python
  sources = receipt.get("sources")
  recorded_source_sha = sources[0].get("sha256") if isinstance(sources, list) and sources and isinstance(sources[0], dict) else None
  ```

---

#### 5. SHOULD FIX — Fresh run into an existing `a.out` overwrites `config.json` and appends to logs before `existing_checkpoint_problem` refuses
- **Category:** (1) Wrong order of checks vs writes; (3) Existing-file handling
- **Location:**
  - `upbn/acquire3.py`, `main` and `save`:
    ```python
    write_json(a.out / "config.json", config)
    ...
    if step == 0 and not a.resume:
        evaluate(0)
        ...
        if not a.no_initial_save:
            save(0)
    ```
    ```python
    path = a.out / f"checkpoint_{step_now:06d}.pt"
    problem = RC.existing_checkpoint_problem(path, step_now)
    ```
- **Failing scenario:**
  Launching a non-resuming run against an `--out` directory that already contains `checkpoint_000000.pt` (or a later checkpoint when `--no-initial-save` is set) clobbers `config.json` and appends foreign lines to `progress.jsonl` (and `train_telemetry.jsonl` under `--no-initial-save`) before `save()` raises. In addition, `existing_checkpoint_problem` checks only `.pt`, not `.json`, so an orphaned stale `checkpoint_{step:06d}.json` is silently overwritten.
- **Minimal fix:**
  On non-resuming runs, pre-check all planned checkpoint paths (`save_steps`, plus `0` unless `a.no_initial_save`) before `write_json(a.out / "config.json", config)`, and have `existing_checkpoint_problem` refuse if either `path` or `path.with_name(path.stem + ".json")` exists (or is a symlink).

---

#### 6. SHOULD FIX — `checkpoint_save_telemetry.jsonl` is not truncated on `--resume`, and `train_telemetry.jsonl` is now written after `save(step)`
- **Category:** (3) Atomicity / crash-safety
- **Location:**
  - `upbn/acquire3.py`, `main`:
    ```python
    removed_lines = {n: truncate_log(a.out / n, step) for n in ("train_telemetry.jsonl", "progress.jsonl")}
    ```
    ```python
    with (a.out / "checkpoint_save_telemetry.jsonl").open("a") as f:
        f.write(json.dumps({"step": step_now, "checkpoint_save": timing}) + "\n")
    ```
    ```python
    if logging:
        ...
        if step in save_steps:
            save_timing = save(step)
            rec["checkpoint_save"] = save_timing
        with (a.out / "train_telemetry.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
    ```
- **Failing scenarios:**
  1. A crash mid-write to `checkpoint_save_telemetry.jsonl` leaves a torn line; on `--resume`, `truncate_log` is not run on it, so the next `save()` appends directly to the torn line and corrupts the JSONL file.
  2. If a crash occurs after `save(step)` commits `.pt` + `.json` and before `train_telemetry.jsonl` is written, resuming from `checkpoint_{step}.pt` starts at `step + 1` and permanently loses step `step`'s telemetry record (before this change, `train_telemetry.jsonl` was written before `save(step)`).
- **Minimal fix:**
  Include `"checkpoint_save_telemetry.jsonl"` in `truncate_log` on `--resume`. Write `train_telemetry.jsonl` before `save(step)` (keeping save timings in `checkpoint_save_telemetry.jsonl` and `results.json`), or flush/fsync if keeping `checkpoint_save` inside `train_telemetry.jsonl`.

---

#### 7. SHOULD FIX — Cross-directory resume allows a foreign checkpoint at `== resume_step` in `a.out`, and `results.json` pairs the wrong path with `last_checkpoint_sha256`
- **Category:** (1) Missed refusal / mismatched metadata
- **Location:**
  - `upbn/resume_checks.py`, `checkpoint_index_problems`:
    ```python
    later = sorted(int(m.group(1)) for p in (out_dir.iterdir() if out_dir.is_dir() else []) for m in [_CK.match(p.name)] if m and int(m.group(1)) > resume_step)
    ```
  - `upbn/acquire3.py`, `main`:
    ```python
    last_checkpoint_sha256 = resumed_from["sha256"] if resumed_from is not None else None
    ...
    "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt"),
    "last_checkpoint_sha256": last_checkpoint_sha256,
    ```
- **Failing scenario:**
  Resuming `--resume /dirA/checkpoint_000500.pt --out /dirB`:
  1. If `/dirB` already contains a different `checkpoint_000500.pt`, `int(m.group(1)) > 500` is `False`, so the foreign checkpoint is allowed to remain in `/dirB`.
  2. If `last_step == 500` (no further steps run), `results.json` writes `"last_checkpoint": "/dirB/checkpoint_000500.pt"` (either non-existent or the foreign file) alongside `"last_checkpoint_sha256"` equal to the hash of `/dirA/checkpoint_000500.pt`.
- **Minimal fix:**
  In `checkpoint_index_problems`, treat any `p` in `out_dir` matching `_CK` with `int(m.group(1)) > resume_step`, or `int(m.group(1)) == resume_step and p.resolve() != resume_path.resolve()`, as conflicting. Track `last_checkpoint_path` alongside `last_checkpoint_sha256` (initialized from `str(a.resume)` when resuming, updated inside `save()`).

---

#### 8. SHOULD FIX — `host_copy` double-copies all tensors on CUDA, distorts `copy_to_host_s` on non-logging save steps, and changes saved tensor device / `OrderedDict` type
- **Category:** (2) Bit-identity of non-resuming runs; (1) Performance/telemetry bug
- **Location:**
  - `upbn/acquire3.py`, `host_copy` and `save`:
    ```python
    def host_copy(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: host_copy(v) for k, v in value.items()}
    ```
    ```python
    t_copy = time.perf_counter()
    payload = host_copy(payload)
    copy_to_host_s = time.perf_counter() - t_copy
    ```
    ```python
    elif step in save_steps:
        save(step)
    ```
- **Failing scenario:**
  1. **Bit-identity note:** RNG consumption, batch order, and numeric tensor values (under `map_location="cpu"`) remain bit-identical for non-resuming runs. However, on GPU, `host_copy` changes serialized checkpoint tensor storage location from CUDA to CPU and converts `OrderedDict` state dicts (`model`, `cpe`) to plain `dict`, so raw `.pt` bytes and `torch.load(path)` without `map_location` differ from pre-patch checkpoints.
  2. **Double copy on CUDA:** For a CUDA tensor, `value.detach().cpu()` already allocates a new host tensor and copies D2H; chaining `.clone()` immediately allocates a second host tensor and copies H2H for every model, EMA, and AdamW state tensor (2× peak host RAM during `save()` and inflated `copy_to_host_s`).
  3. **Skewed telemetry on non-logging saves:** On `logging` steps, `float(loss.detach())` syncs CUDA before `save(step)`. On `elif step in save_steps: save(step)`, nothing syncs CUDA after `opt.step()`/`ema.update(step)`, so the first `.cpu()` inside `host_copy` blocks on the step's queued GPU kernels and charges training compute time to `copy_to_host_s`.
- **Minimal fix:**
  In `host_copy`: `t = value.detach(); return t.cpu() if t.device.type != "cpu" else t.clone()` (and preserve `OrderedDict` if strict type identity is required). Call `if device.type == "cuda": torch.cuda.synchronize()` before `t_copy = time.perf_counter()`. Also update `def save(step_now: int) -> None:` to `-> dict:`.

---

#### 9. NIT — Edge-case validation gaps in `upbn/resume_checks.py`
- **Category:** (1) Missed refusals / exceptions on edge-case inputs
- **Location & failing scenarios:**
  1. `resume_input_problems`:
     ```python
     if role not in stored:
         ...
     elif manifests_by_role_now.get(role) != stored[role]:
     ```
     Unlike `tokenizer_sha256` and `effective_pools_sha256`, this checks key presence instead of truthiness; if both `stored[role]` and `manifests_by_role_now.get(role)` are `None` or `""`, it passes without refusal. Fix: `if not stored.get(role):`.
  2. `checkpoint_index_problems`:
     ```python
     if rec.get("step") != resume_step:
     ```
     In Python, `False == 0` and `True == 1`, so an index with `{"step": false}` passes for `resume_step=0`. Fix: `if type(rec.get("step")) is not int or rec.get("step") != resume_step:`.
  3. `checkpoint_state_problems`:
     ```python
     if require_ema and not checkpoint.get("ema"):
     ```
     A non-dict truthy `ema` (e.g. `True`) passes here and later raises `AttributeError` at `ck["ema"].items()`. Fix: `if require_ema and (not isinstance(checkpoint.get("ema"), dict) or not checkpoint["ema"]):`.
  4. `recovery_steps` / `longest_unprotected_stretch` / `recovery_cadence_minutes` / `recovery_interval_steps` / `nonfinite_grad_problem`:
     - `recovery_steps(1020, 500, [1050])`: `sci` is not filtered to `<= total_steps`, so `s = 1000` is skipped because of a scientific step (`1050`) beyond `total_steps` that will never execute.
     - `longest_unprotected_stretch(0, [], [])`: `pts` has length 1 (`[0]`), so `max(...)` raises `ValueError: max() iterable argument is empty`.
     - `isinstance(x, (int, float))` in `recovery_cadence_minutes`, `recovery_interval_steps`, and `nonfinite_grad_problem` accepts `bool` (`True`/`False`) because `bool` subclasses `int` (unlike `empty_pool_problems`, which guards `isinstance(n, bool)`).
     - `recovery_interval_steps(..., multiple=0)` raises `ZeroDivisionError`; `recovery_steps(..., interval=-50)` silently returns `[]` instead of raising `ValueError`.

---

**Verdict: FIX FIRST**
