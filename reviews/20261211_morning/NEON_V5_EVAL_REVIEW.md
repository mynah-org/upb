### Numbered Findings

#### 1. **BLOCKER** — Smoke test for `R10-ATOM-XZ` will likely fail falsely on an 8-row slice and block the entire atomic queue
- **Location:** `run_eval_contract_smoke.sh` (`--manifest "$R9/panels/acq/kab_eval.jsonl" ... --per-language 8`), `eval_contract_check.py` (`held_out_{seg}_on_unknown_row`), `make_morning_entries.py` (`smoke()`, `SMOKES`).
- **Concrete failing scenario:** `R10q-ATOMEVAL-SMOKE-XZ` runs `eval_upb_native.py` on the first 8 `sha256(filename)`-sorted rows of `kab_eval.jsonl`. In `eval_contract_check.py`, `hit = [r for r in recs if seg in ipa(r)]` and `held_out_zˤ_on_unknown_row` requires `bool(hit)` to be `True`. Because `zˤ` appears in only 146 rows of the entire `kab_eval.jsonl`, an arbitrary 8-row slice has a high probability of containing **zero** `zˤ` rows (`len(hit) == 0`). That causes a valid `R10-ATOM-XZ` checkpoint to fail `R10q-ATOMEVAL-SMOKE-XZ`, blocking all 4 `atom` jobs plus `R10q-XZ2-ATOM-A4K` and `R10q-XZ2-ATOM-XZ`. Conversely, for `R10-ATOM-A4K` (`zˤ` in `added`, `held=[]`), an 8-row slice without `zˤ` passes without ever exercising `zˤ`.
- **Minimal fix:** Pass `kab_zx2.jsonl` (or a small fixed manifest containing both `zˤ` rows and `zˤ`-free rows with other added segments) as the smoke manifest for `run_eval_contract_smoke.sh` (e.g., via an optional manifest argument or env override), and keep `eval_contract_check.py`'s requirement that `hit` is non-empty.

---

#### 2. **HIGH** — `eval_contract_check.py` has vacuous/weak vocabulary checks, unchecked fields, and non-discriminating unit tests
- **Location:** `eval_contract_check.py` (`IGNORED`, `check()`), `test_eval_contract_check.py` (`case()`, `test_each_departure_from_the_training_record_fails_its_own_check()`).
- **Concrete failing scenarios:**
  1. **Self-comparison (vacuous):** `held_out_{seg}_not_in_vocabulary` checks `seg not in added`, where both `seg` (`cfg["excluded_segments"]`) and `added` (`cfg["atomic_segments_added"]`) come solely from `TRAIN/config.json`. It never inspects the checkpoint's `cpe_config["atomic_vocab"]`.
  2. **OOV confounding on held-out rows:** `held_out_{seg}_on_unknown_row` checks `unknown_atomic_segments >= ipa(r).count(seg)` using raw substring matching. If `zˤ` were wrongly in the vocabulary (`0` unknowns from `zˤ`) but the utterance contained another unseen segment (e.g., an unseen geminate), `unknown_atomic_segments >= 1` still passes.
  3. **Weak `any(...)` + substring match on added segments:** `added_segments_use_their_own_rows` checks `any(r.get("unknown_atomic_segments") == 0 for r in seen)` where `seen` uses substring `s in ipa(r)`. If 27 of 28 added segments are broken and 1 row happens to use only the 1 working segment — or if an added segment is a substring of an already-known parent segment (e.g., `q` inside `qʷ`) — this check passes.
  4. **Silent skip on missing config keys:** `if "atomic_vocab_size" in cfg:` and `if arm == "atomic_fixed" and (added or held):` silently skip their checks if those keys are absent or renamed in `TRAIN/config.json`.
  5. **Unchecked provenance & weights:** `contract["checkpoint"]["weights"]` (`raw` vs `ema`) is never checked (and `"weights"` is in `IGNORED`, alongside 8 CLI flags that are not even present in `eval_upb_native.py`'s `effective_config`). `ref`'s `contract["sources"]["eval_upb_native.py"]`, `neon_cpe/*`, `hybrid/tts/phonemes/batch.py`, and `parent_model` are never compared against `gen`. `evaluator_checks_all_pass` does not verify that all 6 expected checks are present; `checkpoint_step` and `feature_version` pass if all compared values are `None`.
  6. **Unit-test blind spots:** `test_eval_contract_check.py` uses a drifted fixture (`"seed"` instead of `"seeds"`, `"out"` in `effective_config`, only 2 of 6 `contract.checks`), mutates *all* records at once when testing `added_segments_use_their_own_rows` (masking the `any(...)` bug), and tests `held_out_zˤ_not_in_vocabulary` only by contradicting `cfg` with itself.
- **Minimal fix:**
  - Read `ck["cpe_config"]["atomic_vocab"]` directly (or pass a small JSON dump of it / `torch.load(..., map_location="cpu")` metadata if acceptable; if pure-JSON is required, assert `atomic_vocab_size` is present when `arm == "atomic_fixed"` and check `unknown_atomic_segments == 0` across **all** `seen` rows whose segments are in training vocab, or verify per-segment lookup by importing `upbn.encoder` from `UPBN_DIR` on the checkpoint config).
  - Require all 6 `contract.checks` keys (`parent_identity`, `training_source_identity`, `encoder_identity`, `prompt_contract`, `backbone_identity`, `generation_parity`), check `gen["contract"]["sources"]["eval_upb_native.py"] == ref["contract"]["sources"]["eval_upb_native.py"]`, check `checkpoint_step is not None` and `feature_version is not None`, check expected `weights` (`raw`/`ema`), and align `test_eval_contract_check.py` to the real `effective_config` schema plus negative tests for `hit == []`, single-broken-added-segment, and missing checks.

---

#### 3. **HIGH** — `run_eval.sh` records revision-3 `upbn` hashes in `preserve/source_hashes.sha256` during revision-5 runs
- **Location:** `run_eval.sh` line 16 (`sha256sum "$V2/eval_upb_native.py" "$V2"/upbn/*.py "$MANIFEST" > "$OUT/source_hashes.sha256"`), invoked by `run_acq_eval.sh` for the `preserve` stage.
- **Concrete failing scenario:** In `run_acq_eval.sh`, `--cpe-root ROOT5 [--weights ema]` **does** reach all four evaluator invocations (`kab`, `host`, `kabvoice`, and `preserve` via `run_eval.sh`), so no stage silently executes with rev-3 `upbn`. However, `run_eval.sh` unconditionally hashes `"$V2"/upbn/*.py` (revision 3) into `$OUT/preserve/source_hashes.sha256`. Every atomic `eval` and `eval_ema` readout will therefore have a `preserve/source_hashes.sha256` claiming rev-3 `upbn/encoder.py` was used, contradicting `preserve/gen/results.json` (`contract.sources["upbn/encoder.py"]`, rev 5).
- **Minimal fix:** In `run_eval.sh`, parse `--cpe-root` from `"$@"` (defaulting to `$V2` for `upbn`) and hash `"$UPBN_ROOT"/upbn/*.py` instead of hardcoding `"$V2"/upbn/*.py` (or record the actual `--cpe-root` directory if `$CPE_ROOT/upbn` exists).

---

#### 4. **HIGH** — `run_xz_eval.sh` reuses stale or failed `$OUT/kab/results.json` on retry or panel change
- **Location:** `run_xz_eval.sh` (`if [[ ! -s "$OUT/kab/results.json" ]]; then ...`), `make_morning_entries.py` (`xz2()` preflight: `test ! -e {o}/results.json`).
- **Concrete failing scenarios:**
  1. **Retry after `CONTRACT_VIOLATION`:** `eval_upb_native.py` writes a non-empty `$OUT/kab/results.json` (`status: CONTRACT_VIOLATION`) before exiting rc 2. Because `run_xz_eval.sh` exits under `set -e` before creating `$OUT/results.json`, a retry passes preflight (`test ! -e {o}/results.json`), sees `-s "$OUT/kab/results.json"`, **skips `eval_upb_native.py`**, and crashes in `acq_convert.py` on the violation JSON instead of re-running generation.
  2. **Retry with changed `XZ_PANEL`, `CKPT`, or `--weights` after scorer failure:** If generation completed (`$OUT/kab/results.json` exists) and `kab_probe_score.py` timed out before writing `$OUT/results.json`, re-running with a different `XZ_PANEL` or `--weights` overwrites `$OUT/source_hashes.sha256` with the new inputs, skips generation, and scores the **old** audio. If both panels have the same row count, the run exits `COMPLETE` with falsified provenance.
- **Minimal fix:** Before reusing `$OUT/kab/results.json`, verify `status == "COMPLETE"`, `contract.rows.manifest_sha256 == sha256($PAN)`, `contract.checkpoint.sha256 == sha256($CKPT)`, and matching `--weights`; otherwise move `$OUT/kab` to `_moved_aside` and regenerate. Even simpler for `xz2`: change preflight to `test ! -e {o}` (matching `atom()`).

---

#### 5. **HIGH** — `run_xz_eval.sh` completeness check can mark a failed or degenerate generation `COMPLETE`
- **Location:** `run_xz_eval.sh` (final Python block).
- **Concrete failing scenarios:**
  1. **Zero-frame / empty WAVs:** If `eval_upb_native.py` hits EOS on frame 0 for some or all rows, it writes 0-sample WAVs (`frames: 0`), still appends records for every `filename`, and exits `COMPLETE`. `run_xz_eval.sh` checks only `len({r["filename"] for r in gen["records"]}) == rows` and `os.path.getsize("kab_tokens.jsonl") > 0` (which passes if even 1 of 146 utterances produced a token), marking a largely empty run `COMPLETE`.
  2. **Empty `kab_probe.json` / partial scoring:** `os.path.exists(f"{out}/kab_probe.json")` passes on a 0-byte file, and `kab_tokens.jsonl > 0` does not verify that all 146 rows / expected tokens were scored.
  3. **Missing `gen["status"]` and manifest-identity check:** It does not check `gen.get("status") == "COMPLETE"`, all `contract.checks == "PASS"`, or that the generated filename set matches `$PAN`.
  4. **Unhandled `FileNotFoundError`:** If `kab_probe_score.py` exits 0 without creating `kab_tokens.jsonl`, `os.path.getsize(...)` throws an uncaught exception and leaves `$OUT/results.json` unwritten.
- **Minimal fix:** Require `gen.get("status") == "COMPLETE"`, all `gen["contract"]["checks"].values() == "PASS"`, `gen["contract"]["rows"]["manifest_sha256"] == sha256(pan)`, `{r["filename"] for r in gen["records"]} == panel_filenames`, `all(r.get("frames", 0) > 0 for r in gen["records"])`, `os.path.isfile(...) and os.path.getsize(...) > 0` for both `kab_probe.json` and `kab_tokens.jsonl`, and check token/item count in `kab_tokens.jsonl`.

---

#### 6. **MEDIUM** — Import precedence and incomplete `upbn` / dependency source-identity coverage in `eval_upb_native.py`
- **Location:** `eval_upb_native.py` (`sys.path.insert` block and `if native:` hash check).
- **Concrete failing scenarios:**
  1. **`pocket_root` / `phoneme_root` shadow `--cpe-root`:** The four `sys.path.insert(0, ...)` calls yield `sys.path[:4] == [pocket_root, phoneme_root, cpe_root, eval_dir]`. Any `upbn` or `neon_cpe` package (or module) present inside `pocket_root` or `phoneme_root` silently shadows `--cpe-root ROOT`. (For `neon_cpe`, native checkpoints perform **no** hash check against training.)
  2. **Namespace-package fall-through (if `upbn/__init__.py` is absent):** If `upbn` is a PEP 420 namespace package (no `__init__.py` in either `ROOT/upbn` or `$V2/upbn`), Python merges both into `upbn.__path__`, so any submodule missing from `ROOT/upbn` falls through to `$V2/upbn`. If `ROOT/upbn` lacks `__init__.py` while `$V2/upbn` has one, PEP 420 loads the entire regular package from `$V2/upbn` (caught fail-closed on `encoder.py`, but breaks the intended override). If `ROOT/upbn` has `__init__.py`, `upbn.__path__` is strictly `[ROOT/upbn]` and lazy `upbn.*` imports cannot fall through to `$V2/upbn`.
  3. **Only 3 `upbn` files are checked, and missing keys silently pass:** `eval_upb_native.py` hashes and checks only `upbn/encoder.py`, `upbn/schema_v3.py`, and `upbn/phonetics_v2.py`, and uses `if want and want != sources[name]:` — silently skipping any file absent from `tcfg["sources"]` while still recording `training_source_identity = "PASS"`. Files whose revision can differ **silently** and affect atomic-arm inference:
     - `upbn/__init__.py` (executed on `import upbn.encoder`, unchecked);
     - any helper/table submodule inside `upbn/` imported by `upbn/phonetics_v2.py` (which `atomic_fixed` uses for `segment_utterance`, `STRESS`, `base_segment_key`);
     - `neon_cpe/serving_bridge.py` (used in the parity probe; not verified against training hashes) and `neon_cpe` sibling imports (since `DEFAULT_CPE_ROOT` is no longer on `sys.path`, any sibling import outside `neon_cpe` would fail with `ModuleNotFoundError` unless shadowed);
     - `hybrid/tts/phonemes/batch.py` (hashed in `sources`, never checked against training) and `pocket_tts/*` (not even hashed);
     - stale `.pyc` bytecode inside `ROOT/upbn/__pycache__` with matching mtime+size (only `mod.__file__` `.py` is hashed; `$V2/upbn/__pycache__` is not used once `upbn` resolves to `ROOT/upbn`).
- **Minimal fix:** Since `eval_upb_native.py` must stay byte-identical, verify in the smoke preflight/check that (a) neither `pocket_root` nor `phoneme_root` contains a `upbn` or `neon_cpe` directory/module, (b) `ROOT/upbn/__init__.py` exists and matches `SOURCES.sha256`, (c) `ROOT/upbn` contains no extra unchecked `.py` modules that differ from rev 3/rev 5, and (d) `ROOT/neon_cpe` resolves to `DEFAULT_CPE_ROOT/neon_cpe`.

---

#### 7. **MEDIUM** — Budget-guard GPU-hour estimates in `make_morning_entries.py` significantly underestimate actual runtime
- **Location:** `make_morning_entries.py` (`atom()`: `0.25`; `xz2()`: `0.15`).
- **Concrete failing scenario:** `run_xz_eval.sh` documents its GPU stage at ~11 minutes (`0.183` GPU-h > `0.15` guard). `run_acq_eval.sh` runs four GPU generation stages (`kab` 200 rows, `host`, `kabvoice`, 2-seed `preserve`) plus GPU CTC recognition (`score_recognition.py --device cuda`), realistically consuming `0.75–1.5+` GPU-h — 3–6× the `0.25` GPU-h reservation. Near the 36 GPU-hour ceiling, the guard can admit jobs that breach the cap.
- **Minimal fix:** Raise the guard reservations to realistic upper bounds (e.g., `1.25`–`1.5` GPU-h for `atom`, `0.25` GPU-h for `xz2`).

---

#### 8. **MEDIUM** — `build_xz_panel2.py` / `select_prompt` edge cases and unverified `xz2` panel metadata & guard shell syntax
- **Location:** `build_xz_panel2.py` (`build()`), `eval_upb_native.py` (`select_prompt()`), `make_morning_entries.py` (`xz2()`).
- **Concrete failing scenarios:**
  1. **`self_prompt`/`split` carryover:** `build_xz_panel2.py` writes `{**r, "prompt_audio": ..., "prompt_ipa": ...}` without stripping `self_prompt` or `split`. If any row in `kab_eval.jsonl` carried both keys, `select_prompt` would enter the `self_split` branch instead of `explicit_independent`, skipping the `prompt_ipa` check or rejecting the row.
  2. **Duration filter mismatch:** `build_xz_panel2.py` does not filter target rows by `[0, 30]` s, whereas `run_xz_eval.sh` passes `--min-seconds 0 --max-seconds 30`. Any target row with `duration > 30` would be dropped by `choose_rows`, causing `n == rows` to fail.
  3. **Weaker check in `select_prompt`:** For `explicit_independent`, `select_prompt` checks different audio path, different `prompt_ipa`, and file existence, but does **not** verify same-speaker or same-language (relying entirely on `build_xz_panel2.py`).
  4. **Unverified hypothesis claim:** `make_morning_entries.py` hardcodes `"146 rows, 151 tokens, explicit independent prompts without the segment"` in `xz2` hypotheses, even though `build_xz_panel2.py` drops rows with no same-speaker mate (`left_out_no_independent_prompt`) and falls back to `zˤ`-bearing prompts (`prompt_holds_segment=True`) when `free` is empty.
  5. **Guard command concatenation:** `n2.guard(L, ...) + f"XZ_PANEL={PANEL2} bash ..."` assumes `n2.guard(...)` ends with a shell separator (`&& ` or `; `). If `n2.guard` is instead an exec-wrapper prefix (e.g., `guard ... -- `), `XZ_PANEL=...` will fail as an executable name.
- **Minimal fix:** In `build_xz_panel2.py`, pop `self_prompt`/`split` on emitted rows and assert all target durations are within `[0, 30]` s (or None); check `kab_zx2.jsonl.info.json` before release to confirm `rows == 146`, `left_out == 0`, and `rows_prompt_holds_segment == 0` (or stratify if `> 0`); use `env XZ_PANEL={PANEL2} bash ...` in `make_morning_entries.py` (or verify `n2.guard` ends in `&& `).

---

#### 9. **MEDIUM** — Evaluator failures leave `result_file` unwritten; `run_acq_eval.sh` orphans background scorers
- **Location:** `run_xz_eval.sh` (line 21), `run_acq_eval.sh` (lines 22–32).
- **Concrete failing scenario:** Under `set -euo pipefail`, if `eval_upb_native.py` exits with `CONTRACT_VIOLATION` (rc 2), neither wrapper writes `$OUT/results.json` (the queue's `result_file`), unlike `run_eval_contract_smoke.sh`. In `run_acq_eval.sh`, if `gen host`, `gen kabvoice`, or `run_eval.sh` fails, already-launched background `cpu.sh` scorer subshells continue running unawaited as orphans.
- **Minimal fix:** Capture `eval_upb_native.py` exit codes and write `{"status": "CONTRACT_VIOLATION" | "FAILED", ...}` to `$OUT/results.json` before exiting; in `run_acq_eval.sh`, add an `EXIT`/`ERR` trap that terminates background scorer PIDs on abnormal exit.

---

#### 10. **LOW** — `fetch_peer_ckpt.sh` / `make_morning_entries.py` minor robustness and coverage gaps
- **Location:** `fetch_peer_ckpt.sh`, `make_morning_entries.py` (`smoke()`, `xz2()`).
- **Concrete failing scenarios:**
  1. `R10q-FETCH-*` preflight checks `checkpoint_NNNNNN.json` but not `config.json`; if `config.json` hasn't synced from the peer, `fetch_peer_ckpt.sh` fails only after copying the multi-GB `.pt` file.
  2. `fetch.json` is written non-atomically (`>`), and `cp -p` fails on retry if source metadata files are `0444`.
  3. `fetch_peer_ckpt.sh` does not copy `import_source_hashes.txt` (harmless for `upbn/1` native checkpoints, which embed `sources` in `tcfg`, but would downgrade `training_source_identity` to `NOT_RECORDED` if `W2-SHUF` were a non-native `neon_cpe` checkpoint).
  4. `R10q-XZ2-*` peer entries check `test -s {c}` in `preflight`, which assumes the queue runner evaluates `preflight` *after* `depends` (`R10q-FETCH-*`) finish.
  5. `smoke()` only tests `raw` weights, leaving `--weights ema` untested until full `atom` runs (though `eval_upb_native.py`'s EMA load is shared across arms).
- **Minimal fix:** Add `test -s $R9/peer/runs/$RUN/train/config.json` to `R10q-FETCH-*` preflight and `fetch_peer_ckpt.sh` before `rsync`; use `cp -f` (not `-p`) and atomic write for `fetch.json`; confirm `W2-SHUF` is `upbn/1` native (or also copy `import_source_hashes.txt`).

---

### Verified Sound (Explicit Checks from Q2 & Q3)
- **Rev-3 vs rev-5 `build_encoder` equivalence (Q2):** `encoder_rev3_to_rev5.diff` adds only `atomic_keys_of` and `add_segments`; neither is called by `build_encoder`, `featurize_texts`, `front`, `forward`, `encode_texts`, or `eval_upb_native.py`, and `EncoderConfig` is unchanged. `add_segments` appends rows to `atomic.weight` and stress-free keys to `cfg.atomic_vocab` in identical order, `UPBEncoder.__init__` rebuilds `seg_to_id = {s: i + 2 for i, s in enumerate(cfg.atomic_vocab)}` and `nn.Embedding(len(atomic_vocab) + 2, d, padding_idx=PAD)`, `load_state_dict(..., strict=True)` enforces exact row count, stress fallback resolves stressed tokens to their stress-free base + `prosody` bits, and `<unk>` (`id=1`, never `PAD=0`) with `unk_dropout` disabled under `.eval()` behaves identically. Assuming `phonetics_v2.py` and `schema_v3.py` are unchanged between rev 3 and rev 5, loading under rev 3 would be **bit-identical**; the refusal is purely a provenance gate. (Only an external permutation of `atomic_vocab` relative to `atomic.weight` could load silently wrong under either revision.)
- **Flag forwarding in `run_acq_eval.sh` (Q3):** Passing `200 --cpe-root ROOT5 [--weights ema]` forwards `--cpe-root ROOT5 [--weights ema]` to all four evaluator calls (`kab`, `host`, `kabvoice`, and `preserve` via `run_eval.sh`). Only `preserve/source_hashes.sha256` is misleading (Finding 3).

---

### Verdict

**Do not release the full evaluations as-is; apply the minimal fixes for Findings 1–5 (and check Finding 6's `pocket_root`/`phoneme_root`/`__init__.py` preconditions and Finding 7's budget guards) first, then release after the smoke passes.** The core `--cpe-root` import-root mechanism is sound for inference — rev-5 differs from rev-3 only by training-time vocabulary-extension methods, so inference is numerically equivalent to rev-3 and `--cpe-root` reaches every evaluator call — **but** the current smoke gate is very likely to false-fail on `R10-ATOM-XZ` (Finding 1), `eval_contract_check.py` fails to truly verify vocabulary membership/usage (Finding 2), `run_eval.sh` writes false rev-3 `upbn` hashes into `preserve/source_hashes.sha256` (Finding 3), and `run_xz_eval.sh` can reuse stale/broken `kab/results.json` or mark empty/degenerate generations `COMPLETE` (Findings 4–5). For the report, state clearly that: (1) the atomic rev-5 checkpoints were evaluated with the **byte-identical pinned evaluator** via `--cpe-root` supplying the rev-5 `upbn` package whose inference path is bit-identical to rev-3 (`encoder.py` differs only in two unused training-time methods, verified by source hashes); (2) **Panel 2 (`kab_zx2.jsonl`) replaces Panel 1 and is NOT comparable to Panel 1's 46 completed rows** — both the item/speaker population (46 vs. 146) and the voice prompts on the 46 overlapping rows changed completely (from 100% `zˤ`-bearing prompts in Panel 1 to `zˤ`-free prompts in Panel 2), nor are Panel 2 prompts paired with `run_acq_eval.sh`'s standard `kab` readout; (3) preferring `zˤ`-free prompts is a sound anti-leakage control with zero arm-vs-arm bias within Panel 2 (all 14 systems share identical fixed prompts, one machine, one evaluator, one scorer), while disclosing `left_out_no_independent_prompt`, `rows_prompt_holds_segment` (stratifying if `> 0`), any prompt-duration shift, and the fact that parent systems (`*-PE`) use `--weights ema` whereas stage-2 fine-tuned systems use `raw` weights.
