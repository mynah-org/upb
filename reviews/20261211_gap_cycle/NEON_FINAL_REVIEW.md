**Scope / truncation note:** The prompt text was truncated at `<truncated 55094 bytes>` inside `tests/test_holdouts.py`. Consequently, I reviewed all 21 complete inlined files (`upbn/encoder.py`, all 11 files in `experiments/r9/next/`, the 5 validation scripts/docs, `NDR01_SHUFFLED_CONTROL.md`, `VALIDATION_RUNBOOK.md`, `test_intervene_torch.py`, `test_identity.py`), and did **not** see `eval_upb_native.py`, the 12 JSON files in `validation/specs/*.json`, `upbn/schema_v3.py`, `upbn/phonetics_v2.py`, or the remaining tests / NDR & LIR logs. Where a check depends on those unseen files, I state that explicitly rather than guessing.

---

# Numbered Findings

## 1. Implementation & Validation Defects

### F-01 [BLOCKER] — `random_vector` leaves `rv_dir` stranded on CPU and crashes on GPU
* **File / function:** `experiments/r9/next/intervene.py` — `install()` / `front_iv()` / `build_iv()`
* **Concrete scenario:** `build_iv` calls `install(enc, spec, log)` immediately after `build_encoder(...)`, while `enc` is still on **CPU** (fp32). `install()` computes `rv_dir = (r / r.norm()).to(enc.modifier.device, enc.modifier.dtype)` as a closed-over local tensor, **not** an `nn.Module` buffer. When the evaluator subsequently calls `enc.to("cuda")` (or casts dtype), `enc.modifier` moves to CUDA while `rv_dir` stays on CPU. At the first forward pass on GPU, `new = new + size * rv_dir` raises `RuntimeError: Expected all tensors to be on the same device`. Moreover, if a caller ever invokes `build_encoder(cfg, state=None)` followed by `load_state_dict()`, `rv_dir` is orthogonalised against random initial weights instead of the loaded modifier. Neither `test_intervene_torch.py` (CPU), `ckpt_compat.py` (CPU), nor `V-CAUSAL` (omits `random_vector`) catches this.
* **Minimal fix:** Register `rv_dir` via `enc.register_buffer("_iv_rv_dir", rv_dir, persistent=False)` **or** convert `rv_dir.to(device=new.device, dtype=new.dtype)` inside `front_iv`; and in `build_iv`, require `state is not None` (or compute `rv_dir` lazily on the first `front_iv` call after weights/device are settled). Add a GPU test with a `random_vector` spec to `V-CAUSAL` and a `.to(dtype=torch.bfloat16)` / post-install dtype-change test to `test_intervene_torch.py`.

### F-02 [BLOCKER] — `tree_diff()` crashes with `TypeError` on any checkpoint containing a `numpy.ndarray`
* **File / function:** `experiments/r9/next/derive_eos_ckpt.py` — `tree_diff()` (also imported by `derive_shuffle_ckpt.py`)
* **Concrete scenario:** `is_tensor = lambda x: hasattr(x, "shape") and hasattr(x, "dtype")` matches `numpy.ndarray` (common in PyTorch checkpoints that store `numpy.random.get_state()` or metadata arrays). `tensor_equal` then calls `torch.equal(a, b)` on two `numpy.ndarray` objects, crashing with `TypeError: equal(): argument 'input' (position 1) must be Tensor, not numpy.ndarray`.
* **Minimal fix:** Check `torch.is_tensor(x)` for PyTorch tensors, and handle `isinstance(a, np.ndarray)` separately with `a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)` (or reject non-torch arrays cleanly only when unequal).

### F-03 [BLOCKER] — `V-CAUSAL` GPU locality check is vacuous (0 unselected rows), and `iv_compare.py` skips locality for `out_patch` and miscounts missing wavs as "changed"
* **File / function:** `experiments/r9/next/validation/run_validation_gpu.sh` (`V-CAUSAL`) and `experiments/r9/next/validation/iv_compare.py` (`effect()`)
* **Concrete scenario:**
  1. `run_validation_gpu.sh` runs `V-CAUSAL` on 8 rows of `PANEL=$R9/panels/acq_xz/kab_zx2.jsonl`, where **every** row contains `zˤ`. For `zx_remove_feature` and `zx_modifier_lane_zero`, `t["selected"] == 0` is **never true** on any of the 8 rows, so `leaked` is vacuously `[]` and `V-CAUSAL` declares locality verified without testing a single unselected recording.
  2. For `zx_out_target` (`out_patch`), `intervene.py` never logs patched token counts (`tokens_selected_total` is always `0`), and `iv_compare.py` sets `per_text = False`, skipping locality completely.
  3. In `iv_compare.py` `effect()`, `same()` returns `False` when `wav_sha256` or `trace` is `None`; `differs = not same(...)` then counts missing wavs/traces as `changed += 1` instead of failing.
* **Minimal fix:** (a) Run `V-CAUSAL` on a mixed 8-row validation manifest (e.g., 4 rows with `zˤ` + 4 Kabyle rows without `zˤ`), and add `random_vector` and `out_patch(neighbours)` specs; (b) in `iv_compare.py`, fail explicitly if `wav_sha256` or `trace` is `None`, report `unselected_verified_identical`, and require `min_unselected >= 1` when verifying locality; (c) in `intervene.py`, log `out_patch` substituted/patched counts per text into `intervention.json` so `iv_compare.py` can check locality for `out_patch` too.

### F-04 [BLOCKER] — `shuffle_audit.py extend(..., mode="scrambled")` does NOT scramble the emphatic or length sub-systems; `mode="consistent"` creates geminate collisions (`tː == t`) and out-of-class vowel emphatics (`tˤ → aːʰˤ`)
* **File / function:** `experiments/r9/next/shuffle_audit.py` — `extend()`, `split_core()`
* **Concrete scenario:**
  1. **SCRAMBLED:** `new = sorted(k for k in inventory if k not in mapping)` has 28 uncovered Kabyle segments: **10 are emphatics** (`zˤ, sˤ, tˤ, ðˤ, rˤ` + geminates, 36%) and **~18 are geminates** (~65%). Deranging `new` among itself (`derange(new)`) leaves `mod_pharyngealized` concentrated 100% on the 28 uncovered segments, maps ~36% of emphatics to other emphatics, and maps ~65% of geminates to other geminates. Held-out `zˤ` has a **~36% chance by seed luck** of still mapping to an emphatic (keeping `mod_pharyngealized = 1`!), and a ~64% chance of mapping to a non-emphatic (making floor recall a tautology because `zˤ` literally has `mod_pharyngealized = 0`).
  2. **CONSISTENT:** `mapping["t"] == "aːʰ"` (already carries `mod_long` and `mod_aspirated`). `add["tː"] = "aːʰ" + "ː"` has the **exact same feature vector as `t`** (`tː` collides with its own singleton!), and `add["tˤ"] = "aːʰˤ"` turns an emphatic stop into a long aspirated pharyngealised **vowel**, breaking the core-cluster geometry that `mod_gate(core)` depends on. Furthermore, if `v2.COMBINING` includes the affricate tie bar `U+0361`, `split_core` strips it from uncovered affricates. Finally, `run_validation_cpu.sh` extends from `inventory_kab_train.json` alone — any segment present only in `kab_eval.jsonl` stays unmapped (keeps its true vector).
* **Minimal fix:** (a) Pass the **union** of train + eval + panel inventories to `extend`; (b) audit `v2.COMBINING` to exclude tie bars (`͡`, `͜`) in `split_core`; (c) refuse `extend` automatically (or gate explicitly) on self-pair collisions (`tː == t`) and report whether `add[held_out]` retains `mod_pharyngealized` in `scrambled`; (d) scientifically, recognise that extending a *scrambled* parent cannot cleanly produce either control without the confounds analysed in Section 2 below.

### F-05 [HIGH] — `modifier_scale` (1a) ablates the ENTIRE modifier lane, confounding pharyngealisation with length (`mod_long`) on geminates `zˤː`
* **File / function:** `experiments/r9/next/intervene.py` — `front_iv()`
* **Concrete scenario:** `UPBEncoder.front` computes `mod = self.mod_scale * ((sigmoid(self.mod_gate(core)) * x[..., a:b]) @ self.modifier)` summing over *all* modifier-lane bits. When `select` uses `match: "ignore_length"` (selecting both `zˤ` and `zˤː`), `modifier_scale = 0` zeroes **both** `mod_pharyngealized` and `mod_long` on `zˤː`, whereas `features: {"mod_pharyngealized": 0}` (1b) removes only `mod_pharyngealized` and preserves `mod_long`. Thus 1a is **not** "the gated pharyngeal-modifier contribution only" whenever a selected token carries any second modifier-lane bit (confirmed for geminates `zˤː` in `NDR01_SHUFFLED_CONTROL.md`).
* **Minimal fix:** Either (a) add a per-feature modifier-lane scaling op (e.g., `modifier_feature_scale: {"mod_pharyngealized": 0.0}` that zeros only `rv_col` in `g * x[..., a:b]` while leaving `inter_in(x)` intact — the true 1a!), or (b) run 1a vs 1b stratified by singleton `zˤ` vs geminate `zˤː` (and verify no other modifier-lane feature is active on singleton `zˤ` in `schema_v3.py`).

### F-06 [HIGH] — `out_patch` (`neighbours`) must use `radius >= 3` to match `UPBEncoder.ctx_blocks`, and `substitute_text` crashes on any plain-consonant substitution in sentences containing emphatics/affricates
* **File / function:** `experiments/r9/next/intervene.py` — `substitute_text()`, `check_substitution()`, `forward_iv()`
* **Concrete scenario:**
  1. `UPBEncoder` stacks `ContextBlock(d, 3)` (radius ±1) and `ContextBlock(d, 5)` (radius ±2), so the output-site receptive field of a token is **±3 tokens**. Any `out_patch` with `positions="neighbours"` and `radius=1` or `radius=2` leaves residual `zˤ` information at offsets `±2..±3` unpatched! (Cannot verify what `radius` the truncated spec JSON declared.)
  2. `substitute_text` performs raw substring replacement instead of segment-level replacement. Substituting `{"z": "zˤ"}` (or `{"z": "s"}`) on any text that also contains `zˤ` or `d͡z` corrupts `zˤ → zˤˤ` / `sˤ` and triggers `ValueError` in `check_substitution` — crashing the run even on a non-selecting text containing only `zˤ`!
* **Minimal fix:** Perform substitution on the segmented token list (replacing `tok.text` only when `strip(tok.text)[1].replace("ː", "") in substitute`, preserving stress and `ː`), and verify any `neighbours` spec for `UPBEncoder` uses `radius: 3`.

### F-07 [HIGH] — `eos_replay.label_item()` has no upper bound on `energy_end_s - last_phone_end_s`, turning 15-second post-speech hallucinations into `"good"` stops and starving `frame_labels` of stop frames
* **File / function:** `experiments/r9/next/eos_replay.py` — `label_item()`, `classify()`, `frame_labels()`
* **Concrete scenario:** A capped trajectory finishes real speech at `last_phone_end_s = 3.0 s` and then hallucinates babble/noise until `duration_s = 20.0 s`, so `energy_end_s = 19.8 s`. `label_item` only checks `energy_end_s < last_phone_end_s - 0.5` (False) and `last_phone_end_s > duration_s + 0.08` (False), accepting the item with `end_min = 3.0, end_max = 19.8`. Then `classify()` calls ANY stop between `2.9 s` and `20.4 s` **`"good"`**, and `frame_labels()` produces **zero** `1` (stop) labels for the exact capped failure mode the refit is meant to cure!
* **Minimal fix:** Add an upper disagreement check (e.g., `energy_end_s > last_phone_end_s + max_tail_gap_s`, or separate `hallucinated_tail` handling where `end_max` is anchored to `last_phone_end_s` when the recogniser confirms no further words rather than trusting energy over 15 s of babble) and check `energy_end_s <= duration_s + 1.0 / FPS`.

### F-08 [HIGH] — `eos_replay.choose_shift()` suffers from shift-dependent censoring bias, pools across languages (hiding per-language speech cutting), is underpowered at `min_judged=30`, and `main()` hardcodes `rounded=True`
* **File / function:** `experiments/r9/next/eos_replay.py` — `choose_shift()`, `main()`
* **Concrete scenario:**
  1. On censored (stopped) trajectories, a negative shift pushes `good` stopped items past their censoring point so they drop out of `judged` as `censored`, while positive shifts keep them — comparing different shifts on different denominators (and `max_unjudged_share=0.5` allows up to half the fit set to drop out).
  2. Pooling Kabyle (1/8 of rows) with 7 parent languages allows a shift that cuts **15% of Kabyle speech** to pass pooled `early_or_empty <= 0.02` (`0.15/8 = 0.019`).
  3. At `min_judged = 30`, `0/30` early stops passes `<= 0.02` even though its 95% Clopper-Pearson upper bound is **11.6%**.
  4. `main()` hardcodes `rounded=True`, discarding unrounded float32 dump logits within `0.0005` of threshold as ambiguous.
* **Minimal fix:** Restrict `choose_shift` to uncensored dumps (or require per-shift `censored == 0` / explicit censoring-bounded worst-case rates); enforce `early_or_empty <= max_early` **per language** (not only pooled); raise `min_judged` (e.g., ≥ 100 per language, or use an upper confidence bound on `early_or_empty`); add `--unrounded` flag in `main()`.

### F-09 [HIGH] — `holdouts.mdd()` uses a single random Bernoulli draw (can collapse to `0.0`, falsely passing `READY`); `holdouts.gate()` fails open on `hits[s]=None` and omits twin-panel speaker count & identity target check
* **File / function:** `experiments/r9/next/holdouts.py` — `mdd()`, `exposure_reasons()`, `feature_reasons()`, `gate()`
* **Concrete scenario:**
  1. `mdd()` draws ONE fixed `flags = [rng.random() < rate for _ in range(n)]` and bootstraps it. At `rate = 0.05` and `n = 30`, `(0.95)^30 = 21.5%` of seeds yield all-False `flags` -> `se = 0.0` -> **`mdd = 0.0`**, falsely passing `mdd <= 0.15`! Even at `rate = 0.5`, sorting `tokens_per_speaker` descending makes `mdd` swing wildly depending on whether the single seed hits the heaviest speakers. (`n = 1` also returns `0.0`.)
  2. In `exposure_reasons()`, `elif rec["hits"][s]:` treats `hits[s] = None` as 0 hits (**fail-open**).
  3. `gate()` never checks `twin_panel["speakers"]` (100 plain tokens from 1 speaker passes), never checks `identity["target"]` matches the holdout's pair, never rejects `mdd <= 0`, and drops `acknowledged_neighbours` from its returned summary.
* **Minimal fix:** Replace `mdd()`'s one-draw bootstrap with the exact Kish speaker-cluster formula `se = sqrt(rate * (1 - rate) * sum(c*c for c in cs) / (sum(cs) ** 2))` (require `len(cs) >= 2`, and default/enforce conservative `rate=0.5` when gating); check `not isinstance(hits[s], int) or hits[s] != 0`; add `min_twin_speakers`, `identity.target`, `mdd > 0`, and return `acknowledged_neighbours` in `gate()`.

### F-10 [HIGH] — `identity.calibrate()` has no unread-rate ceiling, selects `tau` in-sample on unfiltered tokens, uses inflated multi-symbol class sums, and `identity_extract.py` fails open on missing audio & does not align real distractors as the target
* **File / function:** `experiments/r9/next/identity.py` (`class_scores()`, `decide()`, `calibrate()`, `cells()`) and `experiments/r9/next/identity_extract.py` (`main()`)
* **Concrete scenario:**
  1. **No unread ceiling in `calibrate()`:** If 90% of `copy_synthesis` tokens fail alignment (`unread = 360`), `calibrate` still returns `"validated"` if the 20 remaining readable tokens pass.
  2. **Distractors not aligned as target:** `identity.py` claims real distractors are "scored AS IF they were the target", but `identity_extract.py` uses `kab_probe` spans aligned to the distractor's **true** phone (`ð` or `s`) and runs `align(ref, hyp)` with the true phone in `ref`. On generated `zˤ` tokens mispronounced as `[ðˤ]`, forced alignment hunts for `z` (different window!) and `ref` has `z` (different edit-distance alignment!). Real-distractor rejection is therefore overestimated relative to generated tokens.
  3. **In-sample pooled `tau` + unfiltered `tgt` + hidden 0.05 tolerance:** `tgt` in `calibrate()` does not filter `condition in conditions` or `decode_op is not None`, chooses `tau` on the same tokens used to test recall, and `rec < min_recall - 0.05` silently lowers the effective recall floor from `0.85` to `0.80`.
  4. **Multi-symbol class sum inflation:** `class_scores` sums per-symbol *window maxima* across up to 13 frames (~260 ms). A multi-symbol class (e.g., `["ð", "d"]` or `["a", "i"]`) can exceed `1.0` by summing peaks at different frames and beat a single-symbol target `"z"` with posterior `0.90`.
  5. **Silent fail-open in `identity_extract.py`:** Passing the wrong `AUDIO_ROOT` makes `path.exists()` False for all files; the script silently writes `None` for all tokens and exits **`0`** (so `run_validation_cpu.sh`'s `identity_extract` step passes even if 0 wavs were read!).
  6. **Diagnostic bug in `decide()` / `cells()`:** When `w_ok=True` and `d_ok=False`, `decide()` sets `rival = None`, so `cells()` counts it under `rivals_of_marked_other["None"]` instead of recording the decoded symbol or `"deleted"`.
* **Minimal fix:** Add a `max_unread_share` gate (e.g., `<= 0.15`) per condition in `calibrate()`; filter `tgt` to `condition in conditions` and `decode_op is not None`; remove the hidden `-0.05` tolerance (or expose `min_combined_recall` explicitly) and cross-validate / split threshold calibration; compute class scores frame-wise (`max_t sum_{s in cls} post[t, s]`) or use `max` over class symbols; align real distractors with the target symbol substituted in the transcript (matching generated scoring); make `identity_extract.py` fail closed if any expected `ok` audio file is missing; record `decode_symbol or "del"` when `w_ok and not d_ok`.

### F-11 [HIGH] — `access_gate.verdict()` can return `ACCESSIBLE` for an unacquired contrast, a 45%-false-alarm host cell, or a reversed CI, and silently treats missing `reference_donor.false_alarm` as `0.0`
* **File / function:** `experiments/r9/next/access_gate.py` — `measurement_reasons()`, `verdict()`
* **Concrete scenario:**
  1. `reference_donor = {"recall": 0.73}` (omitting `false_alarm`) is silently evaluated as `net = 0.73 - 0.0`.
  2. If `reference_donor` and `donor` and `host` all have `net ≈ 0.01` (no contrast acquired!), `drop = 0.0` and `gap_ci = [-0.03, +0.03] < 0.10` -> **`ACCESSIBLE`**!
  3. If `donor` has `recall=0.65, fa=0.05 (net=0.60)` and `host` has `recall=0.98, fa=0.45 (net=0.53)` with `gap_ci = [0.04, 0.095]`, **`ACCESSIBLE`** is returned despite **45% false alarm** on host plain twins!
  4. A reversed interval `gap_ci = [0.25, 0.05]` satisfies `gap_ci[1] < 0.10` -> **`ACCESSIBLE`**! `NaN` in `drift`, `similarity`, or `drop` silently passes all `<` / `>` checks.
  5. `donor` / `host` accept `n_plain = 1`, and `similarity` has no absolute floor on `to_host_prompt` (noise with `0.15` vs `0.05` passes).
* **Minimal fix:** Require finite numbers everywhere (`math.isfinite`), `gap_ci[0] <= gap_ci[1]`, and `gap_ci[0] <= (donor_net - host_net) + 1e-6` and `(donor_net - host_net) - 1e-6 <= gap_ci[1]`; require `reference_donor["false_alarm"] is not None`; add `min_cell_tokens` (marked & plain), `min_donor_net` (contrast actually present), `max_cell_false_alarm`, and `min_host_similarity`.

### F-12 [MEDIUM] — `ckpt_compat.py` silently passes `out_patch` specs that change 0 texts, may false-fail `language` specs, and skips `upbn_root()` resolution
* **File / function:** `experiments/r9/next/validation/ckpt_compat.py` — `main()`
* **Concrete scenario:** Line 63 evaluates `... if "out_patch" not in spec else finite`, so an `out_patch` spec with `texts_changed == 0` passes unconditionally. For a `language` spec matching the checkpoint's already-passed `langs`, `expect_change` is `True` while `changed == 0` (false fail). On `kab_zx2.jsonl[:40]`, specs selecting plain `z` may hit 0 tokens and silently skip exercising `front_iv`'s edit path.
* **Minimal fix:** For `out_patch`, verify `texts_changed > 0` (when substituted tokens exist) and output-site locality (`got[unpatched] == ref[unpatched]`); compute `expect_change` for `language` only when `spec["language"]` differs from at least one row's `lg`; pass a panel guaranteed to contain both `zˤ` and plain `z`.

### F-13 [MEDIUM] — `eos_dump.py` forward-hook assumptions (`z.ndim == 2`, `batch == 1`, `2 <= calls_before_main_loop <= 120`, `@classmethod` patching, repeated/multi-value flags) and `eos_dump_check.py` missing audio check
* **File / function:** `experiments/r9/next/eos_dump.py`, `experiments/r9/next/validation/eos_dump_check.py`
* **Concrete scenario:**
  1. If `flow.out_eos` receives `(1, 1, 1024)` (3D) instead of `(1, 1024)` (2D) or runs on a CFG batch of 2, `hook` raises `RuntimeError` (fail-closed, will surface in `V-EOSDUMP`).
  2. Assigning a plain function `load_hooked` to `PhonemeBatchTTS.load` without `staticmethod(...)` relies on class-only calls.
  3. `rest.count("--cfg") == 1` does not catch `--cfg 1.0,2.0` or `--cfg 1.0 2.0`, and `_arg()` in both `eos_dump.py` and `intervene.py` uses `argv.index()` (first occurrence) while `argparse` uses the last occurrence and supports `--flag=val`.
  4. `eos_dump_check.py` does not check audio prefix parity (claimed in `eos_dump.py`'s docstring) nor `results.json` `status == "COMPLETE"`, and if all 8 rows in `V-BASE` hit `max_frames`, `V-EOSDUMP` never tests an actual early/mid-utterance stop!
* **Minimal fix:** Wrap `load_hooked` in `staticmethod(...)`; accept `(1, d)` or `(1, 1, d)` cleanly; reject duplicate flags and `--flag=` forms in `_arg()`; ensure `V-EOSDUMP` includes at least one row that stops before `max_frames` in `V-BASE`, and verify `results.json` status and audio prefix parity (or update the docstring if codec decoding is non-causal across trailing frames).

### F-14 [MEDIUM] — `run_validation_cpu.sh` self-tests `derive_eos_ckpt.py` with an identical head (cannot detect a no-op), and `run_validation_gpu.sh` checks `AFTER` checkpoint hash *after* writing `results.json: COMPLETE` and silently falls back to `CFG=2.0`
* **File / function:** `experiments/r9/next/validation/run_validation_cpu.sh`, `experiments/r9/next/validation/run_validation_gpu.sh`
* **Concrete scenario:**
  1. Replacing the EOS head with the checkpoint's own head passes even if `replace_head` did nothing; `ema` weights are not tested either.
  2. In `run_validation_gpu.sh`, `verdict` writes `COMPLETE` to `$OUT/results.json` before `test "$BEFORE" = "$AFTER"` runs; and `W1_SELECTION.json` read failure silently falls back to `CFG=2.0`.
* **Minimal fix:** Test `derive_eos_ckpt.py` with a perturbed head (e.g., `bias + 1.0`) and verify the saved head equals the perturbed head; move `AFTER` check into/before `verdict`; fail closed if `W1_SELECTION.json` is missing or lacks `cfg`.

### F-15 [LOW] — Minor validation & hygiene gaps across `intervene.py`, `build_twin_panel.py`, `derive_*_ckpt.py`
* **Files / functions:**
  * `intervene.py` `validate()`: does not reject stress marks (`ˈ`, `ˌ`) in `select.segments` or `out_patch.substitute` (would silently select 0 tokens). In `main()`, move `os.replace(res, ...)` *before* `write(moved, evaluated)` to avoid leaving `results.json` on disk if `write(moved)` fails. Also check whether `language` override changes `v3.segment_feature_vector(..., profile=profile)` intentionally (it does — `featurize_iv` overrides `languages` before `featurize`, affecting both FiLM and `profile`; document this explicitly).
  * `build_twin_panel.py`: `exclude = []` passes `not all(exclude)`; negative `max_rows` slices off the tail; `exclude` entries containing `ː` never match stripped keys; does not verify whether `build_xz_panel2.build` excludes `exclude` from the independent prompt.
  * `derive_eos_ckpt.py` / `derive_shuffle_ckpt.py`: `config.json`, `checkpoint_NNNNNN.json`, and `derivation.json` are written non-atomically without `with` blocks, and if `src/config.json` is missing after `publish()`, the derived `.pt` is left published without `derivation.json`.

---

## 2. Scientific Validity of `NDR01_SHUFFLED_CONTROL.md` and `CONSISTENT` / `SCRAMBLED`

### Audit of Section 4's Impact Table
| Conclusion | Table verdict | Independent review verdict |
|---|---|---|
| Parents (7 languages) | UNAFFECTED | **Justified**, conditional on tonight's audit confirming negligible uncovered share on parent *eval* rows. |
| Seen Kabyle contrasts | REWORDED | **Mostly justified, understates one asymmetry:** For `zˤ, sˤ, tˤ, ðˤ, rˤ, ħ, ʕ`, the new member was not only true-vectored, it also carried a unique parent-absent feature (`mod_pharyngealized`) against a *far-apart* deranged plain twin (`z → ʁ`, `t → aːʰ`), making seen separation easier than a true minimal pair. |
| Held-out `zˤ`: hybrid 0.73 vs shuffled 0.22 (+0.51) & no-other-emphatic 0.66 vs 0.13 | STANDS, REINTERPRETED | **NOT JUSTIFIED as worded.** The claim *"isolates the availability of the trained BASE consonant, with the modifier lane held equal"* is **false**: (1) in `shuffled`, the 4 trained emphatics had **zero minimal pairs** (plain twins were deranged), and their true cores (`s, t, ð, r`) were pretrained as **wrong parent sounds**, so `mod_pharyngealized` had to overwrite 4 wrong consonants rather than learning a clean pharyngealisation delta; (2) the shuffled parent's `mod_gate`, `mod_scale`, `ctx_blocks`, and `inter` never learned compositional modifier mechanics over 7 languages. **Simpler reading:** `hybrid − shuffled` compares compositional generalisation in a compositionally pretrained encoder with true bases + true minimal pairs against combining an *alien* base consonant (`core_donor` `X`) with a pharyngeal feature trained without minimal pairs in a non-compositional parent. |
| Shuffled false alarm on `z` | REWORDED | **Justified** (`z` was learned as `ʁ`'s vector, sharing zero features with `zˤ`). |
| Atomic / flat / analogical-atomic | UNAFFECTED | **Justified.** |
| Seeds 2 & 3 of shuffled arms | VALID AS REPLICATIONS | **Caveat:** Internal contradiction in the note — Section 4 says "same parent / same map", while Sections 3 & 6 refer to *"both shuffled parents' maps"*. If seeds 2 & 3 share one parent, they replicate acquisition noise on one fixed `core_donor` `X`; if they use different shuffled parents, each seed has a **different** `core_donor` `X` for `z` (potentially a vowel vs a fricative!), which can shift the `zˤ` marked rate across seeds purely due to map luck. |

### What does a `0.22` marked rate (and `0.13` without other emphatics) in the shuffled held-out arm actually mean?
* At test time, `zˤ` feeds `(core_of_z, mod_pharyngealized = 1)` into the shuffled encoder. `core_of_z` was trained as some **other** parent sound `X` (`shuffle_map[X] == "z"`), while `mod_pharyngealized = 1` was trained on the 4 seen emphatics.
* Because the probe forces alignment of the recogniser symbol **`z`** and never checks base-consonant identity, a `0.22` marked rate is **ambiguous across four distinct phenomena**: (1) `[Xˤ]` — pharyngealisation/F2-lowering transferred onto the *wrong* consonant `X`; (2) collapse onto one of the 4 trained emphatics (`ðˤ/sˤ/rˤ/tˤ`); (3) sentence-level emphasis spread (notice dropping other emphatics cuts `0.22` nearly in half to `0.13`); or (4) alignment capture onto an adjacent backed vowel. Until `core_donors` + unconstrained decode / `identity.py` are run on the shuffled audio, `0.22` cannot be read as "22% `[zˤ]`".

### Are `CONSISTENT` and `SCRAMBLED` the right pair? Four outcome patterns & confounds
* **Major confounds (as implemented):**
  1. **Unpretrained compositional parent (`CONSISTENT`):** Extending the *scrambled* parent only at Kabyle acquisition means `CONSISTENT` starts from a parent whose 7-language pretraining broke every modifier pair (`a`/`aː`, `t`/`tʰ`, etc.) — unlike `hybrid`, which pretrained compositional modifier mechanics for 8000 steps.
  2. **Heterogeneous / colliding images (`CONSISTENT`):** `t → aːʰ` causes `tː` to collide with `t` and turns `tˤ` into a long aspirated pharyngealised **vowel** (`aːʰˤ`), destroying the coronal-consonant core cluster that `mod_gate(core)` relies on.
  3. **Incomplete scrambling (`SCRAMBLED`):** Deranging the 28 uncovered segments among themselves leaves `mod_pharyngealized` 100% on the uncovered set (~36% chance `zˤ` still gets `mod_pharyngealized = 1`; ~64% chance it gets `0`, making floor recall tautological).
* **What the four outcome patterns actually license:**
  * **CONSISTENT high, SCRAMBLED low:** Strong evidence that the architecture composes over arbitrary consistent structure even *without* phonetic truth or compositional pretraining — **provided** you verify `SCRAMBLED` wasn't trivially low only because `add["zˤ"]` lacked `mod_pharyngealized` (wait: in a true no-structure control, `zˤ` *shouldn't* share a systematic bit with the trained emphatics — that's what makes the contrast with `CONSISTENT` informative, just don't call `SCRAMBLED` alone an unexpected test!).
  * **CONSISTENT low, SCRAMBLED low:** **Does NOT prove phonetic truth is required** — equally explained by the non-compositional parent pretraining and `tˤ → aːʰˤ` / collision damage!
  * **CONSISTENT high, SCRAMBLED high** or **CONSISTENT low, SCRAMBLED high:** Signals a map leak (e.g., `SCRAMBLED` mapped `zˤ` to a trained emphatic) or prompt/context/probe artifact.

---

## 3. Intervention Specifications & Scorer Semantics

*(The 12 JSON specs were truncated; review is based on `intervene.py` and the named specs in `run_validation_gpu.sh`.)*

* **Implementation gaps affecting the decisive set:** (1) `modifier_scale=0` (1a) ablates `mod_long` on geminates `zˤː` (F-05); (2) `random_vector` crashes on GPU (F-01); (3) `out_patch` (`neighbours`) must use `radius=3` to cover `ctx_blocks` (F-06); (4) `out_patch` substituting plain `z` crashes on texts containing `zˤ` or `d͡z` (F-06); (5) `wrong_modifier` must be verified to be a parent-trained modifier with non-trivial learned norm, otherwise a null effect is uninformative.
* **What keeping the manifest's row text implies for reading "marked rate":**
  * **Ablations on `zˤ` (1a, 1b, `out_patch` `zˤ → z`):** Scored as the marked member ("recall"). A drop from `0.73` toward `0.04` is **not** distinguishable from garbling/deletion unless paired with `unread` rate and `plain_identity` (confirming `zˤ` actually became plain `[z]`, not silence/noise).
  * **Injection on plain `z` (and specificity controls on plain `z`):** Because the manifest still says **`z`**, the scorer reports the result as **"false alarm rate"** (not recall!). Sufficiency = "false alarm rate" jumping from `~0.04` toward `~0.73` **on the plain-twin panel** (not `kab_zx2.jsonl`, which has only 24 plain `z` tokens all co-occurring with `zˤ`), accompanied by `identity` confirming `[z]` stayed `[z]` (not `[ðˤ]`/`[sˤ]`) and `unread` staying flat. For wrong-modifier and random-vector controls, the binary probe was never calibrated on aspirated/palatalized/perturbed `z`, so out-of-distribution probe hits or alignment failures must be checked via `unread` + `identity`.
  * **Base swap on `zˤ` (e.g., core `z → s` or `ð`):** **Cannot be interpreted from the `zˤ | z` probe's marked rate alone!** Forced alignment still hunts for `z`. If the swap *succeeds* (model produces `[sˤ]`/`[ðˤ]`), forced alignment either fails (dropping marked rate for the wrong reason) or snaps onto `[sˤ]`/`[ðˤ]` and scores it `marked` (keeping marked rate high despite the base changing!). Base swap **requires** unconstrained phonetic decode / `identity.py` to confirm `z` drops and the target swapped consonant rises.

---

## 4. Validation Plan Sufficiency

The runbook is **not yet sufficient** to call the launchers **VERIFIED**:
* **8-row null parity (`V-PARITY`) is necessary but NOT sufficient:** `front_iv` short-circuits immediately on `front_null or not mask.any()`, and `forward_iv` short-circuits on `op is None`. Thus `V-PARITY` executes **zero lines** of the actual intervention arithmetic. You also need an active-path identity parity check on GPU (e.g., `modifier_scale=1.0, interaction_scale=1.0`, `out_patch` with `alpha=0.0`, and an absent-segment spec `"ʘ"`).
* **Critical omissions in the current runbook:** `random_vector` never runs on GPU (misses F-01 crash); `V-CAUSAL` tests 0 unselected rows (misses locality, F-03); `out_patch(neighbours)`, `language`, `gate`, `interaction_scale`, and `flat_v2` never run on GPU; `derive_eos_selftest` uses an unchanged head (misses no-op bug, F-14); `identity_extract` fails open on missing audio (F-10); `V-EOSDUMP` does not verify that at least one row stopped before `max_frames` or check audio parity (F-13); quarantine-on-exception is never exercised on a real run.

---

## 5. Review of the Two Rejections (NDR-05 & LIR-03)

* **NDR-05 (Sibling evaluator rejected; hardened launcher kept):** **Sound decision overall**, because a 560-line forked evaluator risks silent drift whereas `intervene.py` executes the pinned generation loop verbatim and isolates outputs via `INTERVENED.json` + `results.intervened.json` + `standard_readout_guard`. **Residual risks:** (1) `SIGKILL`/OOM window between evaluator writing `results.json` and launcher renaming it (mitigated by separate output tree + renaming `results.json` *before* writing `results.intervened.json`); (2) `_arg()` vs `argparse` divergence on repeated/`=` flags (F-13); (3) relies on `eval_upb_native.py` exclusively building via `build_encoder` and routing through `featurize_texts`/`forward`.
* **LIR-03 (`random_vector` norm matched to gated modifier contribution):** **Partially sound, with two residual scientific risks** (plus the F-01 GPU crash). Matching `||mod_scale * g_pharyn * modifier[pharyn]||` is the right norm control for the **modifier lane alone**, *but*: (1) if `inter` carries non-trivial norm, feature injection `mod_pharyngealized: 1` perturbs `front` by `||Δ_mod + Δ_inter||`, not `||Δ_mod||`, so the norm match can be off whenever 1a ≠ 1b; (2) a single random direction (`seed`) is only orthogonalised against `enc.modifier[rv_col]`, not against `Δ_inter` or other learned phonetic directions — run 2–3 seeds and log cosine similarity to `Δ_inter` and other modifiers.

---

# (a) Verdict Per File

| File | Verdict | Blocking / key reasons |
|---|---|---|
| `upbn/encoder.py` | **Ready** (pinned reference) | No defects found; note `ctx_blocks` receptive field is ±3 and `modifier_scale` acts on the whole modifier lane. |
| `experiments/r9/next/intervene.py` | **Fix first** | F-01 (BLOCKER GPU crash on `random_vector`), F-03 (no `out_patch` logging), F-05 (1a vs `mod_long` on `zˤː`), F-06 (`substitute_text` substring crash), F-13 (`_arg`), F-15 (stress check & rename order). |
| `experiments/r9/next/eos_replay.py` | **Fix first** | F-07 (`label_item` unbounded upper energy tail), F-08 (`choose_shift` censoring bias, pooled languages, `min_judged=30`, hardcoded `rounded=True`). |
| `experiments/r9/next/eos_dump.py` | **Fix first** | F-13 (`staticmethod(load_hooked)`, 3D/CFG input shape guard, `_arg` / multi-value `--cfg`/`--seed`). |
| `experiments/r9/next/derive_eos_ckpt.py` | **Fix first** | F-02 (BLOCKER `tree_diff` crash on `numpy.ndarray`), F-15 (atomic writes / check sidecar files before `publish`). |
| `experiments/r9/next/identity.py` | **Fix first** | F-10 (no unread ceiling, unfiltered `tgt`, `-0.05` tolerance, multi-symbol score inflation, `rival=None` when `w_ok and not d_ok`). |
| `experiments/r9/next/identity_extract.py` | **Fix first** | F-10 (silent fail-open on missing audio; real distractors aligned as true phone instead of target). |
| `experiments/r9/next/holdouts.py` | **Fix first** | F-09 (`mdd` one-draw bootstrap can return `0.0`; `hits[s]=None` fail-open; missing twin speaker count & identity target check). |
| `experiments/r9/next/build_twin_panel.py` | **Fix first** | F-15 (`exclude=[]` accepted, negative `max_rows`, `ː` in `exclude`, prompt exclusion check). |
| `experiments/r9/next/access_gate.py` | **Fix first** | F-11 (`reference_donor.false_alarm` defaulted to 0; `ACCESSIBLE` on zero contrast / high FA / reversed CI; `NaN` fail-open; no cell `n` or host similarity floor). |
| `experiments/r9/next/shuffle_audit.py` | **Fix first** | F-04 (BLOCKER `scrambled` keeps emphatics/geminates concentrated in `new`; `consistent` `tː==t` collision & `split_core` tie-bar check). |
| `experiments/r9/next/derive_shuffle_ckpt.py` | **Fix first** | F-02 (inherits `tree_diff` `numpy.ndarray` crash), F-15 (non-atomic sidecar writes). |
| `experiments/r9/next/validation/iv_compare.py` | **Fix first** | F-03 (vacuous locality, no `out_patch` locality, missing wav/trace counted as `changed`). |
| `experiments/r9/next/validation/eos_dump_check.py` | **Fix first** | F-13 (missing `results.json` status check, no audio prefix check vs docstring). |
| `experiments/r9/next/validation/ckpt_compat.py` | **Fix first** | F-12 (`out_patch` only checks `finite`; `language` false-fail risk; plain-`z` 0-token risk). |
| `experiments/r9/next/validation/run_validation_gpu.sh` | **Fix first** | F-01/F-03 (vacuous locality on `kab_zx2.jsonl`, missing `random_vector` / active parity / mixed rows), F-14 (`AFTER` check after `verdict`, silent `CFG=2.0` fallback). |
| `experiments/r9/next/validation/run_validation_cpu.sh` | **Fix first** | F-04 (extend only on `kab_train`), F-10 (`identity_extract` fail-open), F-14 (identical-head EOS self-test). |
| `tests/test_intervene_torch.py` | **Ready (extend)** | Passes what it tests; add post-install dtype/device move test for `random_vector` and geminate `1a` vs `1b` test. |
| `tests/test_identity.py` | **Ready (extend)** | Add tests for unread-ceiling rejection, multi-symbol class score bound, and `w_ok and not d_ok` rival reporting. |

---

# (b) Three Most Important Scientific Cautions for Tonight's Results (Shuffled Seeds 2 & 3, `sˤ` Holdout) Given NDR-01

1. **Shuffled seeds 2 and 3 are NOT a "no phonetic structure" baseline — check their `shuffle_map` and `core_donors` before reading any number.** Every Kabyle emphatic (`zˤ, sˤ, tˤ, ðˤ, rˤ`) kept its true feature vector and its unique `mod_pharyngealized` bit while its plain twin was deranged. If seeds 2 and 3 share the same parent map as seed 1, they only replicate acquisition variance on one fixed `core_donor` `X` for `z`; if they use different shuffled parents, differences in `zˤ` recall across seeds may simply reflect which parent sound `X` happened to map to `z` (e.g., a voiced fricative vs a vowel). And whatever marked rate they produce on held-out `zˤ` or `sˤ` cannot be read as realising `[zˤ]`/`[sˤ]` without unconstrained decoding / `identity.py` (it may be `[Xˤ]`, collapse to a seen emphatic, or sentence-level emphasis spread).
2. **In the `sˤ` holdout, watch BOTH nearest-neighbour interpolation AND `zˤ` asymmetry.** Holding out `sˤ` leaves **`zˤ`** (one voicing bit away, 131 tokens vs `sˤ`'s 42!) and **`tˤ, ðˤ, rˤ`** in training — AND in the shuffled arm, `sˤ` is ALSO uncovered while plain `s → x` is deranged! First, `sˤ` has only 42 eval tokens in Kabyle (far below `holdouts.py`'s `min_marked_tokens = 100` — check speaker count and MDD before drawing any conclusion!). Second, if `hybrid` succeeds on held-out `sˤ` (and/or `shuffled` scores higher on `sˤ` than on `zˤ`), verify via `identity.py` that it isn't realizing `[zˤ]` or `[tˤ]` (a voicing/manner neighbour), and compare `core_donor(s)` vs `core_donor(z)` in the shuffled arm (`s`'s core was trained as some other parent sound, just like `z`'s).
3. **Do NOT cite `hybrid − shuffled` as proving "base-consonant availability with modifier lane held equal" or "phonetic truth is required."** Neither claim is licensed by the unextended shuffled arm (minimal pairs were broken, parent pretraining had no compositional modifier lane, and the 4 seen emphatics sat on mismatched parent cores). Report tonight's shuffled numbers transparently as *"the partially-deranged control (NDR-01: true emphatic sub-system with deranged plain twins and mismatched parent cores)"*, and hold any claim about "arbitrary systematic structure vs phonetic truth" until a genuinely unconfounded control (ideally a parent pretrained with a structure-preserving map, not just an acquisition-time extension) is run.

---

# (c) What I Would Still NOT Claim Even After All of This Passes

1. **That the backbone itself is compositional (as opposed to the encoder's `front` carrying necessary/sufficient information into a fixed backbone):** Interventions at `enc.front` and `enc.forward` establish what information the encoder supplies and whether it is locally necessary/sufficient at the encoder boundary; they do not dissect how FlowLM's cross-attention or flow layers use or compose it.
2. **That `hybrid`'s advantage requires *phonetically true* feature values rather than *compositionally pretrained systematic structure*:** Even if `CONSISTENT` fails and `SCRAMBLED` fails after fixing F-04, `CONSISTENT` still starts from a parent pretrained on a scrambled map (no pretrained modifier-lane compositionality) and maps `tˤ` to a vowel (`aːʰˤ`). Only a parent pretrained from step 0 with a structure-preserving derangement separates phonetic truth from systematic structure.
3. **Zero-shot composition beyond the nearest-neighbour / single-modifier regime (`zˤ` with `ðˤ/sˤ/tˤ/rˤ` seen):** Single-segment holdouts (`zˤ` alone, or `sˤ` alone) leave 1-feature-away trained emphatics in training (`sˤ` for `zˤ`; `zˤ` for `sˤ`). True compositional generalisation rather than local manifold interpolation requires multi-segment holdouts (e.g., holding out `zˤ + sˤ + ðˤ` together) passing `holdouts.gate` **and** base-consonant `identity` calibrated on target-aligned distractors.
4. **That the base English/pretrained TTS model had zero exposure to pharyngealisation or uvular/emphatic acoustics:** As `holdouts.py` rightly flags (`base_model_exposure: "NOT VERIFIED"`), the exposure audit covers only the UPB parent and acquisition corpora, not the underlying pretrained backbone's audio pretraining data.
5. **That causal sufficiency/necessity on 1–2 seeds of Kabyle emphatics generalises to core-lane composition (unseen place × manner) or arbitrary cross-language transfer:** Until a `core`-lane holdout passes `holdouts.gate` and cross-voice/cross-language cells pass the hardened `access_gate.verdict` (with real-speech probe drift bounded and host voice preserved), the evidence stays scoped to modifier-lane composition of pharyngealisation in Kabyle.
