END OF INPUT marker visible; 14 files received (`holdouts.py` / `holdouts.exposure_reasons` is not among the 14 inlined files and is therefore not reviewed).

### Findings

1. **[BLOCKER]** `experiments/r9/next/validation/run_prep_cpu.sh` (lines 45–48) & `experiments/r9/next/relational_shuffle.py` (`check`, `build`) — **`--pair "q|k"` guarantees refusal of both relational maps and fails `PREP/SUMMARY.json`**
   - **Scenario:** `run_prep_cpu.sh` passes `--pair "q|k"` to `map_relational_free`, `map_relational_bounded`, and both `map_full_*` runs. `q` and `k` differ only in the core lane (`L(true["q"], "modifier") - L(true["k"], "modifier") == frozenset()`), so in `relational_shuffle.py:check`, `bool(diff_true)` is `False` and `relation_kept` is unconditionally `False` on every seed. Both `map_relational_free` (500 tries) and `map_relational_bounded` (5000 tries) will exit `3` (`REFUSED`), setting `PREP/SUMMARY.json` to `"FAILED"` and blocking every evening queue entry (`READY` greps for `"status": "COMPLETE"`). In `full` mode, `q|k` is silently ignored by the modifier check while polluting `base_spread` with `k`.
   - **Minimal fix:** Remove `--pair "q|k"` from all four `relational_shuffle.py` calls in `run_prep_cpu.sh`. In `relational_shuffle.py:build`, validate all declared pairs upfront before the `tries` loop (refuse immediately if `m`/`p` is missing or `diff_true` is empty) instead of burning `tries` iterations.

2. **[BLOCKER]** `experiments/r9/next/make_tonight_entries.py` (`worker1`) — **`core` (minimal + sufficiency causal table) is detached from the rest of worker 1's chain**
   - **Scenario:** `worker1()` unpacks `core` from `worker1_causal_and_unsh()` and never uses it. `EOSDUMP` starts with `prev = ["R10v-GAP-EOSDUMP"]` (not waiting on `core`), and `out[peer_at]["depends"] = [peer[-1]["id"]]` overwrites `EXTENDED[0]`'s original dependency on `core`. Worker 1's queue splits into two disconnected chains: `R10v-GAP-CAUSAL -> MINIMAL -> SUFFICIENCY (core)` and `R10v-GAP-EOSDUMP -> EOSDUMP -> peer -> EXTENDED -> PLAIN -> UNSH`. Once `R10v-GAP-EOSDUMP` passes, `EOSDUMP`, `peer`, `EXTENDED`, `PLAIN`, and `UNSH` can all run before `MINIMAL`/`SUFFICIENCY` finish (or even if they fail), violating both one-GPU-job-at-a-time and the decision rule that later stages wait for necessity + sufficiency.
   - **Minimal fix:** Change `prev` on line 81 from `["R10v-GAP-EOSDUMP"]` to `[core, "R10v-GAP-EOSDUMP"]` (and keep `allow_dependency_status: ["PASS"]`).

3. **[HIGH]** `experiments/r9/next/relational_shuffle.py` (`build`, `build_once`, `fits`) & `experiments/r9/next/shuffle_audit.py` (`_schema`) — **Uncached `features()` and per-try graph rebuilds can take hours at `--tries 5000`**
   - **Scenario:** `_schema()` returns an uncached lambda wrapping `v3.segment_feature_vector(s)` plus a set comprehension. In `relational_shuffle.py:build`, every try calls `build_once()` from scratch, redoing `decompose`, `precomposed`, `same`, `patterns`, and the full `U × U` admissibility graph `adj` in `match()`—all of which are seed-independent. On `N ≈ 300` keys (`U ≈ 150` cores) with `--tries 5000` (`map_relational_bounded` in `run_prep_cpu.sh`), `fits()` runs ~`2×10⁵` `features()` calls per try → ~`10⁹` calls (~hours on CPU).
   - **Minimal fix:** Wrap `feats` with `functools.lru_cache(maxsize=None)` in `shuffle_audit._schema()` (and/or inside `relational_shuffle.build`), and hoist `parts`, `precomposed`, `units`, `same`, `groups`, `patterns`, and `adj` out of the `for s in range(...)` loop so each try only shuffles `adj` and `order` and runs `check()` against precomputed `true`.

4. **[HIGH]** `experiments/r9/next/make_tonight_entries.py` (`worker1`) — **`peer` entries fan out in parallel from `[last]` and `out[peer_at]` only depends on `peer[-1]`**
   - **Scenario:** `QX2-HYBRID-PE`, `QX2-HYBRID-A4K`, `R10t-FETCH-R10-HYBRID-XJ`, and `R10t-FETCH-R10-HYBRID-XQ` all depend on `[last]`, while `out[peer_at]` (`EXTENDED[0]`) depends only on `[peer[-1]["id"]]` (`QX2-HYBRID-XQ`). All four peer branches are runnable simultaneously on worker 1 (up to 4 concurrent GPU jobs), and if `QX2-HYBRID-XQ` reaches a `FINAL` state before `QX2-HYBRID-PE`, `QX2-HYBRID-A4K`, or `XZ2-HYBRID-XJ` finish, `EXTENDED[0]` is unblocked while those GPU jobs are still running. Also, placing 7-hour `FETCH` waits before `EXTENDED`/`PLAIN` blocks those local GPU jobs whenever worker 2 is still training.
   - **Minimal fix:** Chain `peer` entries serially (each entry depends on the previous one with `allow=FINAL`, keeping `allow=("PASS",)` on each panel that immediately follows its `FETCH`), or if `FETCH` must stay last per OWN-26, keep `peer` fetches at the end of the lane.

5. **[HIGH]** `experiments/r9/next/exposure_audit2.py` (`scan_row`) — **Upper-case pass double-counts every lowercase hit whenever any unrelated uppercase character exists in the phone field**
   - **Scenario:** `row = {"ipa": "A zˤ"}` (any capital letter anywhere in `ipa` alongside lowercase `zˤ`), `segments = ["zˤ"]`. Because `raw.lower() != raw`, the second iteration runs on `"a zˤ"` and adds `ks.count("zˤ") == 1` again under `"zˤ (upper case)"`, yielding `{"zˤ": 1, "zˤ (upper case)": 1}` (`per_seg["zˤ"] = 2` instead of `1`, and a phantom upper-case hit). On `"zˤ Zˤ"`, it reports `1` regular + `2` upper-case = `3` instead of `2`. The same double-count occurs for `spellings(s)`.
   - **Minimal fix:** Compute counts on `raw` first (`raw_c`), then when `raw.lower() != raw`, add only `max(0, low_c - raw_c)` under the `" (upper case)"` label.

6. **[HIGH]** `experiments/r9/next/eos_fit_adapter.py` (`join`) — **False refusal when dump index rows omit `"ipa"` or have `ipa=None`**
   - **Scenario:** If `dump_index.jsonl` does not include `"ipa"` (or has `None` on at least one row in `fit` and one in `replay`), `texts("fit")` and `texts("replay")` both contain `None`, so `texts("fit") & texts("replay") == {None}` and `join()` refuses every fit with `"1 texts are in both the fit and the replay split"`. (Compare `speakers`, which explicitly filters `is not None`.)
   - **Minimal fix:** Filter `and by_id[it["id"]].get("ipa")` inside `texts`.

7. **[HIGH]** `experiments/r9/next/validation/mod_norms.py` (`measure`) — **Signed `enc.mod_scale` can produce negative norms, and unvalidated `--also` features silently wrap via negative indexing**
   - **Scenario A:** In `upbn/encoder.py`, `self.mod_scale` is an unconstrained `nn.Parameter`. If training drives `mod_scale < 0`, `size(f)` (`float(enc.mod_scale * gate[...] * enc.modifier[...].norm())`) returns a negative `lane` norm and negative `lane_to_interaction`.
   - **Scenario B:** Passing a non-modifier feature to `--also` (e.g. a core feature with `v3.FEATURE_INDEX[g] < a`) produces a negative index `v3.FEATURE_INDEX[g] - a`; PyTorch silently wraps around from the end of `gate` and `enc.modifier` and reports another modifier's values under `g`'s name.
   - **Minimal fix:** Use `enc.mod_scale.abs()` in `size(f)`, verify `float(xm[idx]) == 1.0 and float(xp[idx]) == 0.0` for the pair's differing feature, and validate `g in v3.FEATURE_INDEX and a <= v3.FEATURE_INDEX[g] < b` for every `g in also` before measuring.

8. **[MEDIUM]** `experiments/r9/next/relational_shuffle.py` (`decompose`, `match`) — **NFD passed to `features()` inside `decompose`, plus recursive Kuhn DFS depth**
   - **Scenario A:** `decompose` passes raw NFD `part` to `features(part)` and checks `features(k[:i] + part + k[i + size:]) == fk` (which is identically `features(NFD(key)) == features(key)`), even though it returns `NFC(part)` and `build_once` evaluates `NFC(pre + v + suf)`. For any precomposed core letter with a modifier (e.g. `çː`, `üː`, `öː`, `äː`), if `v3.segment_feature_vector` expects NFC, `features("c\u0327")` fails to match `core_l` and decomposition fails.
   - **Scenario B:** `match()` uses recursive `place(u, seen)` with call depth up to `len(items)`. Safe for ~100–300 stratified cores, but hits `RecursionError` if an unstratified or large multi-corpus inventory approaches Python's 1000-frame limit.
   - **Minimal fix:** Normalize `nfc_part = unicodedata.normalize("NFC", part)` before `features(nfc_part)` and check `features(unicodedata.normalize("NFC", k[:i] + nfc_part + k[i + size:])) == fk`. Replace recursive `place` with an iterative BFS augmenting-path search.

9. **[MEDIUM]** `experiments/r9/next/train_parent_map.py` (`main`, `refusals`, `trainer_args`) — **Success status written as `"TRAINER_EXIT_0"`, fragile checkpoint selection, and pre-run directory/arg edge cases**
   - **Scenario A:** When training and checkpoint verification both succeed, `PARENT_MAP.json` retains `"status": "TRAINER_EXIT_0"` (never updated to `"COMPLETE"`), and if the trainer raises a non-`SystemExit` exception (e.g. CUDA OOM), `PARENT_MAP.json` stays `"STARTED"`.
   - **Scenario B:** `cks = sorted(n for n in os.listdir(out) if n.startswith("checkpoint_") and n.endswith(".pt"))` uses lexicographic sort on the top level of `out` only: non-step files like `checkpoint_best.pt`/`checkpoint_init.pt` sort after `checkpoint_008000.pt`, step ≥ 1,000,000 sorts before `checkpoint_999000.pt`, and checkpoints in a subdir fail with `FAILED_NO_CHECKPOINT` after a full GPU run.
   - **Scenario C:** `train_parent_map.py` calls `os.makedirs(out)` before running `train.py` (which breaks if `train.py` refuses an existing `--out`), `--resume`/`--init-from` can be bypassed via `argparse` abbreviations like `--res` (caught only after training by `calls != 1`), `--out=` crashes on `os.makedirs("")`, `--check-only` needlessly requires `--trainer-root` and `--`, and in-memory monkey-patching would not propagate to `spawn`-based child processes if the trainer ever used them.
   - **Minimal fix:** Set `marker["status"] = "COMPLETE"` after `probs` passes; wrap `run_path` in `except Exception` to record failure in `PARENT_MAP.json`; match numeric step checkpoints (`checkpoint_(\d+)\.pt`) sorted by `int(step)` (falling back to mtime); reject any arg starting with `--res`/`--init` and empty `--out`; handle `--check-only` before checking `--` and `--trainer-root`.

10. **[MEDIUM]** `experiments/r9/next/unshared_modifier.py` (`build`) — **Does not verify `feature` is in the `"modifier"` lane, and tests candidates on only one arbitrary plain consonant**
    - **Scenario A:** Passing a `tone` feature (not in `"modifier"`) passes all post-checks in `build()` (`lane(fi, "core") == lane(fk, "core")`, `lane(fi, "modifier") == (lane(fk, "modifier") - {feature}) | {assigned[k]}`, and `fi == (fk - {feature}) | {assigned[k]}`) and outputs `"status": "COMPLETE"` with a tone replaced by a modifier. Also, 2 marked segments sharing 1 core (`sˤ`, `sˤː`) pass `len(marked) < 2` even though `len(cores) == 1`.
    - **Scenario B:** `plain_probe` is hardcoded to the first plain consonant (`"is_consonant"`), so vowel-only inventories fail and a modifier character that works on `plain_probe` but fails on one marked core/geminate causes an avoidable `REFUSED` even when other unused modifiers exist.
    - **Minimal fix:** Reject upfront if `lane_of(feature) != "modifier"` or `len(cores) < 2`; validate each candidate `c` against every `k` in a core before assigning it (or pick `plain_probe` from the same stratum as `marked[0]`).

11. **[MEDIUM]** `experiments/r9/next/derive_shuffle_ckpt.py` (`main`) — **`from-hybrid` leaves `"arm": "hybrid_v3"` stale in `out/config.json`**
    - **Scenario:** The checkpoint verification itself (`tree_diff(a, b, {("cpe_config", "shuffle_map"), ("cpe_config", "arm")})` + exact checks on `b["cpe_config"]` and `sha(sp)`) genuinely proves the whole checkpoint. However, lines 92–97 copy `src/config.json` to `out/config.json` without updating `"arm"` to `"hybrid_v3_shuffled"`, so `out/config.json` disagrees with `checkpoint_*.pt`. (Also, `main([])` raises `IndexError` instead of returning `2`.)
    - **Minimal fix:** When `fn == "config.json"` and `from_hybrid`, set `d["arm"] = "hybrid_v3_shuffled"`. Guard `len(argv)` at the top of `main()`.

12. **[MEDIUM]** `experiments/r9/next/exposure_audit2.py` (`scan_row`, `audit`, `main`) — **NFD `--orth` explodes counts, empty `corpora` reports `complete=True`, and CLI typos silently skip/overwrite corpora**
    - **Scenario A:** `--orth "zˤ=z\u0323"` (NFD `ẓ`): `for c in chars` iterates `'z'` and `'\u0323'`, counting every plain `'z'` in `text` as an orthographic hit.
    - **Scenario B:** `audit({}, ["zˤ"])` returns `"complete": True` (`all(...)` over `{}` is `True`). In `main()`, duplicate `NAME=path` silently overwrites the earlier corpus, a typo in `--kept NAME` silently audits without filtering, and repeated `--orth` for the same segment overwrites instead of appending.
    - **Minimal fix:** Normalize `chars = unicodedata.normalize("NFC", chars)` before iterating; require `bool(out)` in `complete`; in `main()`, refuse duplicate corpus names, `set(kept_names) - set(corpora)`, or specs lacking `"="`, and append `orth[s] = orth.get(s, "") + c`. (Note: `audit()`'s `k.startswith(s)` with `sorted(segments, key=len, reverse=True)` is safe for spaceless IPA segments because all suffixes begin with a space, though returning `(seg, kind)` from `scan_row` is cleaner.)

13. **[MEDIUM]** `experiments/r9/next/eos_fit_adapter.py` (`join`, `apply_head`, `head_consistency`, `main`) — **Crash on missing `id`, unchecked `confirm` text overlap / missing `speaker`, and unvalidated head shapes/zero-frame trajectories**
    - **Scenario A:** If one item in `ITEMS.jsonl` lacks `"id"` (`None`) and another has an unknown string id, `sorted(set(ids) - set(by_id))` raises `TypeError`.
    - **Scenario B:** If dump rows omit `"speaker"`, `speakers()` returns `set()` for every split and speaker-disjointness vacuously passes; `texts` checks `fit & replay` only, not overlap with `confirm`. (Confirmed: `confirm` itself cannot leak into the fit or offline screen.)
    - **Scenario C:** `head_consistency([], [])` returns `0.0` (accepts empty 0-frame dumps); `apply_head` crashes with `TypeError` on 1-D `(D,)` or 3-D `(1, T, D)` numpy arrays and silently truncates dimension mismatches in the non-numpy branch; a refitted head with zero norm or `NaN` produces `NaN` in `eos_refit.json` with `"status": "COMPLETE"`, and a partial `head_refit.pt` written before a non-zero fit-tool exit is left on disk.
    - **Minimal fix:** Validate string `"id"` before sorting; flag rows missing `"speaker"` and check text overlap against `confirm`; return `None` in `head_consistency` when `not recomputed`; assert `z.ndim == 2 and z.shape[1] == weight.shape[0]`; check `np.isfinite(w1).all()` and positive norm before marking `COMPLETE`, and unlink `new_p` when `run.returncode != 0`.

14. **[MEDIUM]** `experiments/r9/next/unk_drift.py` (`report`) — **Holdout check misses geminate or stressed keys of the held-out segment in `atomic_vocab`**
    - **Scenario:** `held = ["zˤ"]` and the arm's `atomic_vocab` contains `"zˤː"` (geminate) or `"ˈzˤ"` (stressed) but not `"zˤ"`. `h in av` is `False`, so `unk_drift.py` reports `"status": "COMPLETE"` even though `UPBEncoder.featurize_texts` routed those tokens to their own rows rather than `<unk>`. (Also, if any pair has `dn == 0`, line 63 crashes summing `None` in `mean_move_towards_marked`.)
    - **Minimal fix:** Flag any `k in av` where `k.replace("ˈ", "").replace("ˌ", "").replace("ː", "") == h`. Filter out `None` values before averaging `mean_move_towards_marked`.

15. **[MEDIUM]** `experiments/r9/next/validation/mod_norms.py` (`measure`, docstring) — **One-segment text is word-initial+final (not word-medial), and multi-token segmentation is silently truncated**
    - **Scenario:** `featurize_texts([marked], [language])` sets `word_initial=1, word_final=1` (contradicting the docstring's `"word-medial flags as featurised for a one-segment text"`), which feeds into `core` (via `additive`), `mod_gate`, and `inter_in`. Also, `pm["features"][0, 0]` never checks `pm["lengths"][0] == 1` or `pp["lengths"][0] == 1`, so an input that segments into 0 or ≥2 tokens silently inspects only index 0.
    - **Minimal fix:** Refuse when `int(pm["lengths"][0]) != 1 or int(pp["lengths"][0]) != 1`. Either zero `word_initial`/`word_final` in `xm`/`xp` if word-medial is intended, or correct the docstring and record the actual `(word_initial, word_final)` values in the output.

16. **[MEDIUM]** `experiments/r9/next/run_iv_panel.sh` (lines 29, 35) — **`[[ $src == 0 ]] && ... || src=$?` clobbers `acq_convert.py`'s exit code, and truncated JSON crashes before writing `iv_panel.json`**
    - **Scenario:** If `acq_convert.py` exits `2`, `[[ $src == 0 ]]` is false (status `1`), triggering `|| src=$?` and overwriting `src` from `2` to `1` (still writes `FAILED`, does not abort under `set -e`). If `intervene.py` crashes mid-write leaving a truncated `intervention.json` or `results.intervened.json`, `json.load` throws `JSONDecodeError` and no `iv_panel.json` is written.
    - **Minimal fix:** Replace line 29 with `if [[ $src == 0 ]]; then timeout ... || src=$?; fi`, and guard both `json.load` calls with `try/except (OSError, ValueError)`.

17. **[MEDIUM]** `experiments/r9/next/validation/run_prep_cpu.sh` (lines 20, 54–60) — **Always exits `0` on failure, writes `SUMMARY.json` non-atomically, and ignores `HYB` env override**
    - **Scenario:** When any step fails, `SUMMARY.json` records `"status": "FAILED"` but the trailing Python block exits `0`, so callers checking exit status see success. Also `HYB=...` (line 20) overwrites any user-provided `HYB` env var, unlike every other input variable.
    - **Minimal fix:** Write `SUMMARY.json` via `.tmp` + `os.replace`, add `sys.exit(0 if body["status"] == "COMPLETE" else 4)`, and change line 20 to `HYB=${HYB:-...}`.

18. **[LOW]** `experiments/r9/next/make_tonight_entries.py` (`worker1_causal_and_unsh`) — **`UNSH` entries omit the `READY` (`PREP/SUMMARY.json COMPLETE`) preflight check**
    - **Scenario:** `UNSH` trains from `$PREP/W2-HYBRID-UNSH/train/checkpoint_008000.pt`, which comes from `run_prep_cpu.sh`, but unlike `IV`, `EOSDUMP`, and `QX2`, its preflight does not check `PREP/SUMMARY.json` is `COMPLETE` (so a partial `PREP` run where `unshared_parent` succeeded while `tests_new` or `expo_zx` failed would not block `UNSH`). Note also that `NOZD`/`NOQ` append `--twin-pairs ...` after `day.TWIN`: verify `day.TWIN` either omits `--twin-pairs` or the trainer uses last-wins (`action="store"`), not `action="append"`.
    - **Minimal fix:** Prepend `READY` to `UNSH` entries' preflight after `L.stage("UNSH", ...)`.

---

### Per-file Verdicts

| File | Verdict | Notes |
|---|---|---|
| `upbn/encoder.py` | **Ready for worker validation** | Clean. |
| `experiments/r9/next/relational_shuffle.py` | **Fix first** | Findings #1, #3, #8 (caching/hoisting + upfront pair validation + NFC in `decompose`). |
| `experiments/r9/next/train_parent_map.py` | **Fix first** | Finding #9 (`COMPLETE` status, numeric checkpoint selection, exception/arg hardening). |
| `experiments/r9/next/unshared_modifier.py` | **Fix first** | Finding #10 (`lane_of(feature) == "modifier"`, `len(cores) >= 2`). |
| `experiments/r9/next/derive_shuffle_ckpt.py` | **Fix first** | Finding #11 (`out/config.json` stale `arm` on `from-hybrid`). |
| `experiments/r9/next/exposure_audit2.py` | **Fix first** | Findings #5, #12 (upper-case double-count, NFD `--orth`, empty `corpora` / `--kept` / duplicate specs). |
| `experiments/r9/next/eos_fit_adapter.py` | **Fix first** | Findings #6, #13 (`texts` with missing `ipa`, missing `id` sort crash, head/frame validation). |
| `experiments/r9/next/unk_drift.py` | **Fix first** | Finding #14 (geminate/stressed held-out check, `None` guard in mean). |
| `experiments/r9/next/validation/mod_norms.py` | **Fix first** | Findings #7, #15 (`mod_scale.abs()`, `--also` lane check, length==1 check + word-position flags). |
| `experiments/r9/next/run_iv_panel.sh` | **Fix first** | Finding #16 (`if [[ $src == 0 ]]` + safe `json.load`). |
| `experiments/r9/next/run_eos_dump.sh` | **Ready for worker validation** | Clean (arg counts, `set -e` handling, verdict checks all sound). |
| `experiments/r9/next/validation/run_prep_cpu.sh` | **Fix first** | Findings #1, #17 (blocker `--pair "q|k"`, non-zero exit on `FAILED`). |
| `experiments/r9/next/make_tonight_entries.py` | **Fix first** | Findings #2, #4, #18 (blocker detached `core`, parallel `peer` fan-out). |
| `experiments/r9/next/shuffle_audit.py` | **Fix first** | Finding #3 (add `lru_cache` to `_schema().feats` so `relational_shuffle.py` doesn't stall). |
