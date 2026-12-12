Confirmed: `END-OF-BUNDLE-MARKER-7Q4` is visible and the complete bundle was read.

> **Scope note (not verified here):** `src/stit/phonetics.py` was not included in the bundle, so `phonetics.segment()` was not audited for `PYTHONHASHSEED`, Unicode, or external data-file dependence. This is a static review; no code or tests were executed.

---

### 1. Owner Requirements Coverage and Uncaptured Output-Changing Factors

| Owner requirement | Where recorded | Still NOT captured (can change outputs or validity) |
|---|---|---|
| Source corpus revisions & hashes | `sources[*].sha256` (bytes, path) | **Audio filesystem state**: `os.path.exists(p)` filters rows before selection, but only the *count* (`rows_with_missing_audio`) is recorded—two machines missing 5 *different* audio files produce identical receipts' `exclusions` and different subsets. **TOCTOU**: `a.source` is read at line 47, hashed at line 75 and again at line 125. |
| Selector & builder revision | `tool.sha256`, `tool.repository_commit`, `toolkit.selector`, `toolkit.implementation` | **Non-`.py` package data / `.so` extensions** inside `stit`; **split-package imports** (if `stit.select` is imported from a different path on `sys.path` than `stit.receipt`, `implementation()` hashes `receipt.py`'s directory, not `select.py`'s); **zip/wheel imports** (`rglob("*.py")` yields `[]` and silently returns the empty-list SHA-256); **dirty git worktree** (`repository_commit` has no dirty flag); external helper modules imported by a builder outside `stit/`. |
| Complete effective configuration | `config` | Implicit/hardcoded knobs in `build_dose.py` (`per_reader_eval_cap = N_EVAL // EVAL_READERS + 2`, `min_dev_rows_per_reader = 2`, `min_dev_rows_total = 12`, `min_rows_per_reader = 2`, filename->id/speaker parsing `basename -> split("_")[0]`) and implicit `S.greedy`/`S.random_matched` defaults (`context=True`, `profile=None`). Edits to constants in `build_dose.py` *are* caught by `tool.sha256`, and edits to `stit` defaults by `toolkit.implementation`, so the gap is mainly self-documentation and `config` diffability. |
| Random seeds & ordering rules | `seeds`, `ordering` | **Python version** (`toolkit.python`) is recorded, but **`same_build` ignores it**—and Python 3.12 changed built-in `sum()` on floats to Neumaier compensated summation (affecting `sum(r["duration"] for r in picked)` by 1 ULP vs Python 3.11). **`PYTHONHASHSEED`** is not recorded (no order-sensitive `set`/`dict` iteration was found in `build_dose.py` or `select.py`—`us_counts` is sorted, `readers` is sorted, `random_matched` sorts by `id`; `_weights` iterates `set(us)` into a `Counter` whose key order is unused—but `phonetics.py` is unaudited). **Unicode DB version** (`unicodedata.unidata_version`, affects `str.lower()`/`str.split()`) is not recorded (Python `str.lower()` is not locale-dependent, and UTF-8 is explicit in both files). **Cross-machine `libm`** (`math.log` 1-ULP diff can cross a 12-sig-fig boundary in `bound(i)`). **Source file row order** affects `ev_pool` before shuffling (captured indirectly by `sources[0].sha256` and noted in `ordering`). **Environment variables** (`PYTHONPATH`, `PYTHONHASHSEED`, `VIRTUAL_ENV`) are not recorded. |
| Speaker splits & exclusions | `splits`, `exclusions` | `dev_readers` (can be a strict subset of `eval_readers` after `n_dev >= 2`); exact set of missing audio paths; `exclusions.texts_sha256` hashes a **non-deduplicated** list rather than the unique set actually excluded. |
| Selection objective & constraints | `objective` | `validate()` does not check that `objective` is a non-empty dict; `build_dose.py` writes prose instead of recording `S.greedy(...)["settings"]`. |
| Exact reproducible invocation | `invocation.argv` | Docstring promises working directory (`cwd`), which `make()` **does not record**. Conversely, verbatim `sys.argv` captures machine-specific absolute paths (public-repo leak and non-portable). `PYTHONPATH` / STIT source path is omitted. |
| Output manifest hashes & licences | `outputs`, `licences` | `validate()` allows `[{}]` in `licences` (bypassing the empty-licence check) and does not validate `bytes`/`rows`. `check()` ignores `bytes`, `rows`, and `receipt["status"] == "FAILED"`. |
| Deterministic rebuild test | `tests/test_build_dose_rebuild.py` | Runs both builds with identical env (`PYTHONHASHSEED`), identical `source` path, identical `cwd`, and trivial synthetic data (misses cross-path `REPORT.json` failure, missing audio, duration filters, text exclusions, ties, nesting). |

---

### 2. `experiments/s1/build_dose.py` — Line-by-Line Review

#### Sources of non-determinism, machine dependence, and bugs
1. **L35, L47, L118 — Unclosed file handles & TOCTOU on `REPORT.json` and `a.source`:**
   - L118: `json.dump(report, open(os.path.join(a.out, "REPORT.json"), "w", ...))` relies on CPython refcount GC to flush/close `REPORT.json` before L135 hashes it. Use `with open(...)`.
   - L35 `sha(path)` reads the entire file into RAM without `with` and duplicates streaming `RCP.sha256(path)`.
   - L47 reads `a.source`, L75 hashes `a.source`, L125 hashes `a.source` again; L124 hashes `build_dose.py` (`here`) at the *end* of the run, and L136 hashes `stit` (`implementation()`) *after* selection ran. Hash `here` and `implementation()` at start, and hash `a.source` while streaming it once.
2. **L48 — Broken fast pre-filter on raw JSON lines:**
   `if a.substring not in x: continue` silently drops valid rows if `r["path"]` contains JSON-escaped characters (`\uXXXX` from `ensure_ascii=True`, or valid JSON `\/`).
3. **L52 — External filesystem dependence (`os.path.exists(p)`):**
   Selection depends on which audio files exist on disk at runtime (and on `cwd` if `p` is relative). Only the count `missing` is recorded; two machines missing different files of equal count produce identical `exclusions` and different subsets. Also `os.path.exists` accepts directories and 0-byte files.
4. **L54 — Silent `id` collision & MLS filename assumption:**
   `name = os.path.splitext(os.path.basename(p))[0]`, `speaker = name.split("_")[0]`. Duplicate basenames in different directories collide on `id`, causing `S.random_matched` (Timsort stability) and `S.greedy` (heap tie-breaker `i`) to silently fall back to source file order. No uniqueness check exists.
5. **L56–63 — Source row order changes splits and subsets:**
   `by[k]` preserves source line order and `ev_pool` is NOT sorted by `id` before `rng.shuffle(ev_pool)`. Permuting lines in `a.source` changes `eval_rows`, `dev_rows`, `exclude["texts"]`, and all training subsets. Sorting `by[k]` by `(r["id"], r["audio"])` removes this sensitivity.
6. **L75 + L135 — `REPORT.json` breaks cross-machine `same_build`:**
   `report` embeds `"source": a.source` verbatim (L75) AND `REPORT.json` is hashed inside `outputs` (L135). Rebuilding the exact same `source.jsonl` from `/mnt/dgx2/...` vs `/mnt/dgx1/...` (or `./source.jsonl` vs `/abs/source.jsonl`) changes `REPORT.json`'s SHA-256 and **fails `same_build` on `outputs:REPORT.json`**.
7. **L79–80, L109–113 — `--hours` edge cases:**
   - Small `--hours` can round `n_readers` to `0` (`0.01h`), writing empty `R`/`P` manifests with `status: "COMPLETE"`.
   - Unsorted `--hours` (e.g. `10,3,1`) makes `random_subsets_overlap` report backwards containment; duplicate `--hours` silently overwrites `subsets[tag]`.
8. **L90 — Cross-Python-version floating-point drift:**
   `sum(r["duration"] for r in picked)` uses naive summation in Python ≤3.11 and Neumaier compensated summation in Python ≥3.12. A 1-ULP difference in `budget_s` can flip the `total + d > budget_s` boundary check on the final row of `S.greedy`. Use `math.fsum` (or an explicit accumulator matching `S.greedy`'s `total += d`).
9. **L121 — `git rev-parse HEAD` ignores dirty tree:**
   Records a clean commit hash even when `build_dose.py` (or repo files) has uncommitted edits.
10. **L138 — `receipt["status"]` added post-`RCP.make()`:**
    Bypasses `RCP.validate()` and is ignored by `RCP.check()` and `RCP.same_build()`. A `FAILED` build writes a `RECEIPT.json` for which `RCP.check()` reports `"MATCH"`.

#### Receipt field accuracy vs actual code
- **`ordering` (L129–131):**
  - "usable length" does not state that *training* readers are also gated by `[MIN_S, EVAL_MAX_S]` (`[2, 14]`), not `[MIN_S, MAX_S]` (`[2, 20]`).
  - Does not state lexicographic string sort on reader IDs (`"1000" < "200"`) or Python banker's rounding (`round()`).
  - Omits the eval per-reader cap (`N_EVAL // EVAL_READERS + 2 = 8`), the `ev[:100]` / `ev[100:124]` slice, and the `n_dev >= 2` dev filter.
  - Omits the **random arm's ordering** entirely (`S.random_matched` sorts admissible rows by `id` then shuffles per reader; concatenated in `order[:n_readers]` order).
  - Coverage tie rule says `(gain, then id)`—omits 12-sig-fig rounding and fallback input index `i`.
- **`seeds` (L128):** `"sha256('<seed>:<reader>') mod 2**31"` matches L87 conceptually, but is ambiguous on encoding/endianness—state `int(sha256(utf8(f"{seed}:{reader}")).hexdigest(), 16) % 2**31` (big-endian full digest).
- **`exclusions.texts_sha256` (L133):** Computed over `sorted(exclude["texts"])`, which **retains duplicates**, whereas `S.admissible()` excludes `set(exclude["texts"])` (unique normalized texts). Deduplicate (`sorted(set(exclude["texts"]))`) for both `texts_sha256` and `report["eval_texts"]`. Note also `ev` includes dev rows later dropped by `n_dev < 2` (matches the phrase "development candidate row", though "candidate" could be confused with `ev_pool`).

#### Absolute paths (public-repo & portability)
- **Where absolute paths currently appear:** `RECEIPT.json["sources"][0]["path"]`, `RECEIPT.json["invocation"]["argv"]` (script, source, output), `REPORT.json["source"]`, and `audio` in every output `.jsonl`.
- **What should be relative, and to what root:**
  - `outputs[*].path` in `RECEIPT.json`: relative to output dir (`a.out`) — already correct.
  - `sources[*].path` in `RECEIPT.json` and `REPORT.json["source"]`: relative to an explicit `--sources-root` (corpus/data root), never raw host paths.
  - `invocation["argv"]` in publishable receipts: relativize `argv[0]` to repo-relative `tool.name`, `source` to `--sources-root`, and `out` to basename/logical dir (or strip host prefixes), so committing `RECEIPT.json` to a public repo never leaks `/home/<user>/...` or host mount layouts.
  - Output manifests' `"audio"`: remain DGX-local (never committed to the public repo); cross-DGX portability requires paths relative to a shared `$DATA_ROOT` in `source.jsonl` itself (paired with trainer support).

---

### 3. `src/stit/receipt.py`

#### Can `make` / `validate` accept an incomplete or malformed receipt?
**Yes:**
- `toolkit`, `splits`, `exclusions`, `objective`: presence is checked, **type and content are not**. `toolkit: {}` or `toolkit: None` passes `validate()` (and crashes `same_build` or silently matches `None == None`!). `splits: None`, `exclusions: {}`, `objective: None` all pass.
- `licences`: `[{}]` or `[""]` passes `validate()`, defeating the requirement that every licence record has at least `source` and `licence` (or an explicit reason in `notes`).
- `ordering`: `[""]` or `[None]` passes.
- `invocation`: `{"argv": "not-a-list"}` passes (truthy string). Docstring promises working directory, which `make()` never writes.
- `sources` / `outputs`: empty string `path: ""`, absolute paths or `../` traversal in `outputs`, duplicate paths, and missing/wrong-typed `bytes` or `rows` all pass.
- `tool`: `name: 123` passes; `version` is undocumented/unchecked in `validate()`.
- Serialization mismatch: `make()` accepts Python `tuple`s or non-string dict keys (which `json.dumps` silently converts), so `same_build(in_memory, loaded_from_disk)` can disagree.

#### Can `check()` report `MATCH` wrongly?
**Yes, in five ways:**
1. **Absolute source path silently ignores `sources_root`:** `p = p if p.is_absolute() or root is None else root / p`. Passing `sources_root="/mirror/data"` against a receipt with an absolute `sources[0]["path"]` silently verifies the original path instead of `sources_root`.
2. **Relative source path with `sources_root=None`:** resolves against `os.getcwd()`, not the receipt directory.
3. **Absolute path or `../` traversal in `outputs`:** escapes `base` (the receipt's directory) and reports `MATCH` on files outside the build output dir.
4. **Ignores `bytes`, `rows`, and `status: "FAILED"`:** a forged `rows` count or a failed build (`status: "FAILED"`) reports `MATCH`.
5. **Symlinks & TOCTOU:** `p.is_file()` follows symlinks (including symlinks escaping `base`); conversely `file_record(path, root)` crashes with `ValueError` if a symlink inside `root` resolves outside `root`. `check()` only verifies disk state at check time, not at read/training time.

#### Is `same_build(a, b)` sound?
**Not yet—both false positives and false negatives:**
- **False positives (ignores things it shouldn't):**
  - `outputs` is keyed by `os.path.basename(f["path"])`: subdirectory outputs with the same filename (`train/manifest.jsonl` and `eval/manifest.jsonl`) **silently overwrite each other**, and moving a file into a different subdir goes undetected. Compare normalized relative paths (`Path(f["path"]).as_posix()`).
  - `sources` compares `sorted(f["sha256"] ...)`: swapping two inputs (e.g. corpus vs exclusion manifest) compares equal.
  - Ignores `status` (e.g. `FAILED` vs `COMPLETE`), `licences`, `tool.version`, `toolkit.version`.
  - Ignores `toolkit.python` (reasonable for allowing cross-machine patch-version rebuilds *if* outputs match, but minor-version changes like 3.11→3.12 can shift float `sum()`/Unicode; should at least be surfaced as an env difference or explicitly documented).
- **False negatives (breaks honest rebuilds across machines):**
  - Compares `config`, `splits`, `exclusions`, and hashed `outputs` literally. Any absolute path placed in `config` (or in a hashed output like `REPORT.json["source"]`) causes two identical rebuilds on two machines to fail `same_build`.

#### Is `implementation()` stable and sufficient?
**No:**
- **Silent empty-package bug:** If `stit` is imported from a zip/wheel where `Path(__file__).resolve().parent` has no `.py` files on disk, `rglob("*.py")` returns `[]` and `implementation()` silently returns the SHA-256 of `"[]"`. Assert `items` is non-empty.
- **Split-install blind spot:** Hashes `receipt.py`'s directory, not `selector.__file__`'s directory. If `stit` is importable from two places, `selector` can come from a different copy than `implementation()` hashes.
- **Misses non-`.py` files:** Ignores any `.json`/`.tsv` tables or compiled `.so`/`.pyd` extensions inside `pkg`.
- **Cross-OS instability:** `str(p.relative_to(pkg))` uses `\` on Windows vs `/` on POSIX; use `.as_posix()`. Also any stray scratch `.py` file inside `src/stit/` alters the digest across machines.

---

### 4. The Deterministic-Rebuild Test & Surviving Mutations

#### Why `tests/test_build_dose_rebuild.py` can pass while the builder is non-deterministic
1. **Shared environment (`PYTHONHASHSEED`):** `env={**os.environ, ...}` passes the same `PYTHONHASHSEED` to both builds whenever the parent shell/runner sets it; hash-order bugs survive completely.
2. **Same `source` path and same `cwd`:** Running `a` and `b` against the same `str(src)` in the same `cwd` **completely misses the real cross-machine `REPORT.json["source"]` bug** (copying `source.jsonl` to a second path immediately makes `same_build` fail today!).
3. **Narrow synthetic data:** All durations lie in `[4.0, 12.9]` (never exercises `< MIN_S`, `14–20s`, or `> MAX_S`); all audio files exist (`missing == 0`); no shared eval/train texts; no reader has `< 12` usable rows; no ties; no `NOT_BUILT`/`FAILED`.

#### What would make it bite
- Run build `a` and `b` with **distinct `PYTHONHASHSEED`** (`"1"` vs `"2"`), **distinct `cwd`**, and **distinct paths to byte-identical copies of `source.jsonl`** (with `--sources-root`).
- Add a **shuffled-source control**: permute lines of `source.jsonl` and verify either invariance of output manifests (after sorting `by[k]`) or explicit divergence if line-order dependence is kept.
- Add synthetic rows covering `< 2s`, `15–19s`, `> 20s`, missing audio (including two builds missing *different* files of the same count), a training row sharing an eval text, a reader with `< 12` usable rows, and assert `R0.1 ⊂ R0.2` and `exclusions["texts_sha256"]` equality against the unique excluded set.

#### Concrete mutations that currently survive the tests
- **`build_dose.py`:**
  1. Delete `os.path.exists(p)` check -> survives (`missing == 0` in test).
  2. Pass `exclude={"speakers": ev_readers, "texts": []}` to `S.greedy`/`S.random_matched` -> survives (no shared texts in synthetic corpus).
  3. Change `MAX_S = 20.0` to `999.0` or `EVAL_MAX_S = 14.0` to `20.0` -> survives (durations all in `[4.0, 12.9]`).
  4. Replace `texts_sha256` with `"0" * 64` -> survives (never verified).
  5. Break nesting (`R0.1 ⊂ R0.2`) by hashing `f"{a.seed}:{h}:{k}"` -> survives (nesting never asserted).
  6. Replace `list(tr_readers)` with `list(set(tr_readers))` -> survives whenever `PYTHONHASHSEED` is fixed in the caller's environment.
- **`receipt.py`:**
  1. Delete `sources_root` handling in `check()` -> survives (`test_receipt.py` never calls `check(..., sources_root=...)`).
  2. Delete `config`, `ordering`, `splits`, `exclusions`, `objective`, and `toolkit.selector` checks from `same_build()` -> **all six survive** `test_receipt.py`!
  3. Pass `toolkit: {}`, `splits: None`, `exclusions: None`, `objective: None`, `licences: [{}]` -> all pass `validate()`.
  4. Put two outputs in `a/x.jsonl` and `b/x.jsonl` and corrupt `a/x.jsonl` -> `same_build` ignores `a/x.jsonl` due to basename collision.

---

### 5. Selector Version 4 → 5 (`-float(f"{gain(i):.12g}")`) and Its New Tests

1. **Correctness:** Fixes the v4 bug (positive gains `< 5e-10` collapsing to `0.0` and losing to zero-gain rows) and preserves the lazy-greedy upper-bound invariant because decimal rounding to 12 significant digits is monotone non-decreasing for $x \ge 0$. (Minor numerical note: `step()`'s `math.log(2 + c) - math.log(1 + c)` suffers cancellation at huge `c`; `math.log1p(1.0 / (1 + c))` is strictly cleaner.)
2. **Can equal gains still be split by rounding boundaries? YES.**
   Any fixed bucketing/rounding grid has halfway boundaries (e.g., `1.000000000005`). Two rows with mathematically identical gains whose floating-point paths (or cross-machine `libm` `math.log` values) differ by 1 ULP (`~1e-16`), one landing at `1.000000000005 - 1e-16` and the other at `1.000000000005 + 1e-16`, round to `1.0` vs `1.00000000001`—splitting the tie and letting the larger `id` win.
3. **Is there a cleaner rule? YES:**
   Keep **exact** `(-gain(i), str(id), i)` in the heap (no rounding in heap bounds at all). Once the top candidate is verified fresh with best gain `g_best` (positive), lazily pop/refresh any remaining heap entries whose stale upper bound `-heap[0][0] >= g_best * (1.0 - 1e-12)`, collect those whose *fresh* gain satisfies `fresh >= g_best * (1.0 - 1e-12)`, pick the smallest `(str(id), i)` among them, and push the rest back. Because the band is anchored to `g_best` at pop time, there are **zero quantization boundaries**, full scale invariance, exact heap bounds, and negligible overhead (~8 lines of code).
4. **Can the three new selector tests fail?**
   - `test_case_a_very_small_positive_gain_still_beats_a_zero_gain`: **Yes** — fails on v4 (`gain ≈ 1.39e-10` rounds to `0.0`, picking `"a"`).
   - `test_case_small_gains_keep_their_order_at_any_scale`: **Yes** — fails on v4 for `scale <= 1e-9`.
   - `test_case_equal_gains_still_go_to_the_smaller_id_at_small_scale`: **NO (tautological for tie-collapsing!)** — all three rows have identical `ipa`, `duration`, `speaker`, and `quality`, so their gains are bit-for-bit identical. It passes on v4, passes on v5, AND **passes if you delete tie rounding completely (`return -gain(i)`)**. To actually test tie collapsing at small scale, give `"a"` `quality=3e-11` and `"b"` `quality=3e-11 * (1 + 1e-14)` (or two different floating-point paths with a 1-ULP gap, smaller float on `"a"`), which fails under raw `-gain(i)` and passes only with relative tie tolerance.
   *(Bonus check: the new `test_identity.py` threshold test is valid and kills the `finite + [inf]` regression.)*

---

### 6. Training Run Receipt: Minimal Link to Consumed Subset (No New Framework)

Add **two fields** to the existing training run metadata/config JSON:
```json
"dataset_receipt": {
  "path": "<relative-to-data-or-runs-root>/RECEIPT.json",
  "sha256": "<64-hex sha256 of RECEIPT.json>"
},
"dataset_manifests": {
  "train": {"path": "P3.jsonl", "sha256": "<64-hex sha256 of bytes actually read by trainer>"},
  "dev":   {"path": "dev.jsonl", "sha256": "<64-hex sha256 of bytes actually read by trainer>"}
}
```
And enforce one startup check in the trainer: load `RECEIPT.json`, assert `status == "COMPLETE"`, and assert each manifest's actually-read SHA-256 equals the corresponding entry in `RECEIPT.json["outputs"]`. `dataset_receipt` pins full construction provenance; `dataset_manifests` pins *which* arm/dose was consumed and closes the post-build TOCTOU gap.

---

### 7. Verdicts and Actionable Findings Table

- **(A) `src/stit/receipt.py` (merge into STIT):** **GO WITH CHANGES** — sound core design, but `validate()`, `check()`, `same_build()`, and `implementation()` have concrete bypasses/bugs that must be closed before treating receipts as authoritative.
- **(B) `experiments/s1/build_dose.py` (next real subset):** **NO-GO** until minimal fixes land — cross-path rebuilds already fail `same_build` via `REPORT.json["source"]`, absolute paths leak into `RECEIPT.json`/`REPORT.json`, missing-audio identity is unrecorded, and there are TOCTOU, unclosed-file, JSON-escape, duplicate-text-hash, and Python 3.11/3.12 `sum()` bugs.
- **(C) `src/stit/select.py` v5 (pinning):** **GO WITH CHANGES** — v5 fixes the v4 bug safely, but Test 3 is tautological and `:.12g` still has rounding-boundary splits; fix Test 3 immediately, and prefer replacing `:.12g` with the pop-time `rel_tol=1e-12` tie-band (plus `log1p`) before pinning.

| Item | Status | Severity | Concrete scenario | Minimal fix |
|---|---|---|---|---|
| `build_dose.py`: `REPORT.json` embeds raw `a.source` (L75, L135) | Defect | **HIGH** | Rebuild same `source.jsonl` from another path/machine → `REPORT.json` bytes differ → `same_build` fails on `outputs:REPORT.json`; also leaks host paths. | Add `--sources-root`; write relative source path (or `source_sha256` only) in `REPORT.json` and `RCP.file_record(a.source, root=...)`. |
| `build_dose.py`: `os.path.exists(p)` only records count (L52, L133) | Defect | **HIGH** | Machine A and B each miss 5 *different* audio files → identical `rows_with_missing_audio: 5`, different subsets. | Record `missing_audio_sha256` (hash of sorted missing IDs/relative paths) and/or `present_rows_sha256` in `exclusions`; use `os.path.isfile(p)`. |
| `receipt.py`: `check()` ignores `sources_root` on abs paths & allows `../`/abs in `outputs` | Defect | **HIGH** | `check(rcp, sources_root="/mirror")` silently checks original abs path; receipt with `outputs: [{"path": "/etc/hosts", ...}]` or `../x` returns `MATCH`. | In `check()`, reject abs/`..` paths in `outputs` (verify resolved path is under `base`); error if `sources_root` is passed with an absolute source path. |
| `receipt.py`: `same_build()` keys `outputs` by `basename` & sorts `sources` | Defect | **HIGH** | Two outputs `train/m.jsonl` and `eval/m.jsonl` collide and one is silently ignored; swapping two source files compares equal. | Key `outputs` by normalized relative path (`Path(p).as_posix()`); compare `sources` in order (or with roles), not `sorted` across heterogeneous inputs. |
| `receipt.py`: `validate()` skips `toolkit`, `splits`, `exclusions`, `objective`, `licences` items | Defect | **HIGH** | Receipt with `toolkit: {}`, `splits: None`, `objective: None`, `licences: [{}]` passes `validate()`; `toolkit: None` crashes `same_build`. | Validate `toolkit` dict + `_is_sha(implementation)`, non-empty dicts for `splits`/`exclusions`/`objective`, `argv` list of strings, non-empty relative `outputs` paths, and `source`+`licence` keys in each `licences` element. |
| `build_dose.py`: `status: "FAILED"` ignored by `check()` / `same_build()` (L138) | Defect | **HIGH** | Failed dose build writes `RECEIPT.json`; downstream `RCP.check()` returns `MATCH`. | Include optional `status` in schema/check/same_build (or fail `check()` / warn when `status != "COMPLETE"`), and have trainers assert `status == "COMPLETE"`. |
| `build_dose.py`: `a.source` TOCTOU & unclosed `open()` on `REPORT.json` (L47, L75, L118, L125) | Defect | **MEDIUM** | Source edited mid-run gives mismatched hash; non-refcounted Python hashes unflushed `REPORT.json`. | Use `with open(...)` everywhere; stream-hash `a.source` while reading once; hash `build_dose.py` and `RCP.implementation()` at start. |
| `build_dose.py`: raw-line `a.substring not in x` pre-filter (L48) | Defect | **MEDIUM** | JSON path with `\uXXXX` or `\/` escapes is silently skipped before `json.loads`. | Remove line pre-filter (check `a.substring in r["path"]` after `json.loads`). |
| `build_dose.py`: `ev_pool` depends on source row order & duplicate `id`s unchecked (L54, L62) | Defect | **MEDIUM** | Permuted `source.jsonl` or duplicate basenames in two subdirs silently change `eval`/`dev`/subsets. | Sort `by[k]` by `(r["id"], r["audio"])` before shuffling `ev_pool`; raise on duplicate `id`. |
| `build_dose.py`: `sum(r["duration"] ...)` Python 3.11 vs 3.12 float drift (L90) | Defect | **MEDIUM** | Python 3.12 Neumaier `sum()` differs by 1 ULP from 3.11 naive `sum()`, flipping final row at `budget_s` boundary. | Use `math.fsum(...)` (or explicit loop matching `S.greedy`). |
| `build_dose.py`: `texts_sha256` hashes duplicates; `ordering`/`seeds` inaccurate (L128–133) | Defect | **MEDIUM** | Duplicate IPA in `ev` changes `texts_sha256` though `admissible` excludes a `set`; `ordering` omits random arm & eval caps. | Hash `sorted(set(exclude["texts"]))`; document `eval_max_s` gate, eval caps, dev filter, random-arm ordering, and big-endian UTF-8 seed formula; record `dev_readers` & `git` dirty flag. |
| `build_dose.py`: raw `argv` leaks absolute paths; `--hours` edge cases (L79, L109) | Defect | **MEDIUM** | Publicly committed `RECEIPT.json` exposes `/home/<user>/...`; `--hours 0.01` builds empty subsets as `COMPLETE`. | Relativize paths in `argv` for published receipts; assert `n_readers >= 1` and strictly increasing `--hours`. |
| `receipt.py`: `implementation()` zip/split-import/OS-sep gaps | Defect | **MEDIUM** | Zip import returns empty-list hash; split `stit.select` import hashes wrong dir; Windows `\` differs from POSIX `/`. | Use `.as_posix()`, assert `items` non-empty, verify `selector.__file__` lies under `pkg` (when `selector` given), hash package data files if added. |
| `receipt.py`: `check()` ignores `bytes`/`rows`; docstring claims `cwd` | Minor | **LOW** | Tampered `rows` field in receipt still returns `MATCH`; docstring disagrees with `make()`. | Verify `bytes` (and `rows` if present) in `check()`; remove `cwd` from docstring (or record separately outside `same_build`). |
| `test_build_dose_rebuild.py` & `test_receipt.py`: weak coverage | Test gap | **MEDIUM** | Same `PYTHONHASHSEED`, same `src` path, trivial durations; 6 `same_build` keys and `sources_root` untested. | Vary `PYTHONHASHSEED`, `cwd`, and `source` path in rebuild test; add edge-case rows, nesting & `texts_sha256` checks; test all `same_build` keys and `sources_root`. |
| `select.py` v5: `:.12g` boundary split & tautological Test 3 | Defect / Test gap | **MEDIUM** | 1-ULP noise near `...5` splits equal gains; Test 3 passes even if rounding is deleted (`return -gain(i)`). | Fix Test 3 with a `1e-14` relative perturbation (smaller on `"a"`); replace `:.12g` with pop-time `rel_tol=1e-12` tie-band over exact heap bounds + `math.log1p(1.0 / (1 + c))`. |
