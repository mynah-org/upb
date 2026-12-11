I can see the `END OF INPUT` marker and all 25 inlined files.

---

### 1. Numbered Findings

1. **[HIGH] Unverified base-swap feature set and scorer-inversion trap in `zx_base_swap_voiceless.json`**
   - **File / Function**: `experiments/r9/next/validation/specs/zx_base_swap_voiceless.json`; `experiments/r9/next/intervene.py:install` (`front_iv`); `v2/eval_upb_native.py:emit`.
   - **Concrete scenario**: The spec claims `"core of s, modifier kept: expected sˤ-like"` by setting only `{"e1_voiced": 0, "e2_voiced": 0}`. Because `upbn/schema_v3.py` is not verified against this spec, if schema v3 encodes voicelessness with an explicit bit (e.g. `e1_voiceless` / `e2_voiceless` or a laryngeal/fortis bit) or any other feature differs between `z` and `s`, zeroing `e1_voiced`/`e2_voiced` creates an unattested "neither voiced nor voiceless" core (also reducing core norm) rather than the core of `s`. Even if voicing is purely privative, `eval_upb_native.py` still writes the manifest's `row["ipa"]` (`zˤ`) into `results.intervened.json`, so a standard `zˤ`-recall readout cannot distinguish a successful swap (`zˤ -> sˤ`) from pharyngeal loss (`zˤ -> z`) or phone collapse.
   - **Minimal fix**: Add a pre-flight test asserting that `v3.segment_feature_vector("zˤ", ...)` after applying the spec's `features` equals `v3.segment_feature_vector("sˤ", ...)` elementwise (adding any missing voiceless bits if they differ). Score this cell by target-position confusion (`zˤ -> sˤ` rate) or against a counterfactual `zˤ -> sˤ` manifest.

2. **[HIGH] GPU smoke `base` step fails falsely when `training_source_identity` is `"NOT_RECORDED"`**
   - **File / Function**: `experiments/r9/next/validation/run_validation_gpu.sh` (`base` branch) vs `v2/eval_upb_native.py:main`.
   - **Concrete scenario**: For a `upbn/1` checkpoint whose `config` lacks `"sources"`, `eval_upb_native.py` sets `contract["checks"]["training_source_identity"] = "NOT_RECORDED"` and exits 0 with `status: "COMPLETE"`. `run_validation_gpu.sh` marks `base.json` as `"COMPLETE"` only if `all(v=='PASS' for v in r['contract']['checks'].values())`, causing a false `FAILED` verdict on valid checkpoints without recorded source hashes.
   - **Minimal fix**: Accept `v in ("PASS", "NOT_RECORDED")` for `training_source_identity` (while requiring `"PASS"` for `parent_identity`, `encoder_identity`, `prompt_contract`, `backbone_identity`, `generation_parity`, and `r["status"] == "COMPLETE"`).

3. **[HIGH] GPU smoke skips key code paths (`slerp` trig body, `flat_v2`, `language`, `interaction_scale`) and `iv_compare.py effect` misses within-utterance leakage and partial failures**
   - **File / Function**: `experiments/r9/next/validation/run_validation_gpu.sh` (`parity`, `causal`); `experiments/r9/next/validation/iv_compare.py:effect`; `experiments/r9/next/intervene.py:install` (`front_iv`, `forward_iv`, `slerp`).
   - **Concrete scenario**:
     - (a) `slerp` short-circuits at `alpha == 0.0` (`active_identity_out`) and `alpha == 1.0` (`zx_out_target`, `zx_out_neighbours`), so the entire spherical interpolation math (`acos`, `cos[where] < -0.999`, `sin`) is never exercised on GPU. Neither `zx_out_half`, `flat_remove_feature`, `zx_interaction_zero`, `gate`, nor `language` override is tested in the GPU smoke.
     - (b) In `iv_compare.py:effect`, locality is checked only on untouched utterances, which hit early returns (`if not bool(mask.any()): return base` / `if not bool(pos.any()): return out`). A masking bug that corrupts *non-selected* tokens inside a *touched* utterance passes `effect` as `COMPLETE`.
     - (c) `effect()` defaults to `min_changed = 1`: on the 4-touched / 4-untouched mixed smoke panel, 3 of 4 `zˤ` rows could remain silently identical (`selected_but_identical == 3`) and `effect` still returns `COMPLETE`.
   - **Minimal fix**: Add `zx_out_half` (and a `zx_interaction_zero` / `language` smoke) to `causal`; pass a strict threshold (`selected_but_identical == 0`, or `min_changed == 4`) on the smoke panel; run `tests/test_intervene_torch.py` in the validation gate to verify token-level locality inside touched sequences.

4. **[HIGH] `language` override silently desynchronizes `eval_upb_native.py` record metadata and collapses distinct `--lang-mode` conditions**
   - **File / Function**: `experiments/r9/next/intervene.py:install` (`featurize_iv`, `main`) vs `v2/eval_upb_native.py:main`.
   - **Concrete scenario**: When `spec` sets `"language"`, `featurize_iv` silently replaces `languages` with `[spec["language"]] * len(texts)`. Meanwhile `eval_upb_native.py` still fails closed on unknown manifest languages unless `--unknown-language null` is passed, still labels records `upb_true_cfg*` / `upb_null_cfg*` with `"requested_lang": lang` (the manifest language, not `spec["language"]`), and if both `--lang-mode true --lang-mode null` are supplied, generates the same intervened audio twice under two misleading condition names.
   - **Minimal fix**: In `intervene.py`, refuse multiple `--lang-mode` values when `"language"` is in `spec`, and stamp `"effective_language": spec["language"]` onto every record (or top-level metadata) when rewriting `results.intervened.json`.

5. **[MEDIUM] `upbn_root` and `eos_dump.py` do not resolve symlinks on the evaluator path, diverging from `eval_upb_native.py`**
   - **File / Function**: `experiments/r9/next/intervene.py:upbn_root`; `experiments/r9/next/eos_dump.py:main`.
   - **Concrete scenario**: `eval_upb_native.py` inserts `Path(__file__).resolve().parent` (resolving symlinks) onto `sys.path`. Both `intervene.py` (`os.path.dirname(os.path.abspath(evaluator))`) and `eos_dump.py` (`os.path.dirname(os.path.abspath(argv[0]))`) use `abspath` instead of `realpath`. If the evaluator is invoked via a symlink and `upbn/` sits beside the real file (or a stale copy sits beside the symlink), the launchers fail with exit 4 or import a different `upbn` package than the evaluator would.
   - **Minimal fix**: Replace `os.path.dirname(os.path.abspath(evaluator))` with `os.path.dirname(os.path.realpath(evaluator))` in both files.

6. **[MEDIUM] `tokens_selected_total` and `by_text[sha]["calls"]` double-count the parity probe and per-row stats call**
   - **File / Function**: `experiments/r9/next/intervene.py:install` (`featurize_iv`), `main` vs `v2/eval_upb_native.py:main`.
   - **Concrete scenario**: `eval_upb_native.py` calls `cpe.featurize_texts` twice on `rows[0]` in the generation-parity probe (`mine` and `ref`), once per row in the main loop solely to compute `unk_atomic`/`zero_feat` (without calling `forward`), and once per `(lang_mode, cfg, seed)` inside `generate()`. Because `featurize_iv` appends to `log` on every call, `tokens_selected_total` sums across all diagnostic and probe calls (e.g. 4× for `rows[0]` and 2× for all other rows on a 1-cfg/1-seed run).
   - **Minimal fix**: Report `tokens_selected_unique_texts = sum(r["selected"] for r in by_text.values())` alongside `featurize_calls` (or count selection inside `forward_iv` so stats-only calls are excluded).

7. **[MEDIUM] Standard-schema files survive as `evaluator_output.*.json`, and `standard_readout_guard` ignores `EOS_DUMP.json`**
   - **File / Function**: `experiments/r9/next/intervene.py:main`, `standard_readout_guard`; `experiments/r9/next/eos_dump.py:main`.
   - **Concrete scenario**: Even on a clean `COMPLETE` run (beyond the documented `SIGKILL` window before `os.replace`), both launchers keep `evaluator_output.unlabelled.json` / `evaluator_output.head_silenced.json` on disk with `"schema": "upb-native-eval/2"`, `"status": "COMPLETE"`, and the full passing `"contract"` block. Any downstream tool pointed directly at that JSON file path will read it as a standard readout. Additionally, `standard_readout_guard(directory)` checks only `INTERVENED.json` and `results.intervened.json`, not `EOS_DUMP.json` or `eos_dump.json`.
   - **Minimal fix**: Remove `results.json` after `results.intervened.json` / `eos_dump.json` is durably written (only keeping a quarantined copy on `FAILED` with its `schema` mutated), and add `EOS_DUMP.json` / `eos_dump.json` to `standard_readout_guard`.

8. **[MEDIUM] `--base-text-control` breaks `iv_compare.py` (`parity` and `effect`)**
   - **File / Function**: `experiments/r9/next/validation/iv_compare.py:same`, `effect`; `experiments/r9/next/intervene.py:main`; `v2/eval_upb_native.py:main`.
   - **Concrete scenario**: `eval_upb_native.py` emits `parent_text_cfg*` records without an `eos_trace` when `--base-text-control` is passed. `eos_dump.py` explicitly rejects `--base-text-control`, but `intervene.py` allows it; subsequently `iv_compare.py` fails with `"audio or EOS trace missing"` because `trace` is `None`.
   - **Minimal fix**: Reject `--base-text-control` in `intervene.py` (parent orthographic generation does not use `cpe`), or exempt `parent_text_cfg*` from the `trace` requirement in `iv_compare.py`.

9. **[MEDIUM] Norm-matching and pathway confounds across `z_inject_pharyngeal`, `zx_random_vector`, `zx_random_on_marked`, and `zx_wrong_modifier`**
   - **File / Function**: `experiments/r9/next/validation/specs/{z_inject_pharyngeal,zx_random_vector,zx_random_on_marked,zx_wrong_modifier}.json`; `experiments/r9/next/intervene.py:install` (`front_iv`).
   - **Concrete scenario**:
     - (a) `z_inject_pharyngeal` edits `features`, activating BOTH the modifier lane (`v_phar`) AND `inter` (`Δinter = inter(zˤ) - inter(z)`), whereas its paired control `zx_random_vector` matches only `||v_phar||`. Moreover, none of the 16 specs injects `mod_pharyngealized` into the modifier lane without `inter` (needed to isolate modifier-lane sufficiency on plain `z`).
     - (b) `zx_wrong_modifier` sets `mod_labialized: 1` on `z`, where `mod_gate(core(z))` may strongly suppress labialization (if training only had labialized velars), causing `zx_wrong_modifier` to collapse silently into `zx_remove_feature` without injecting a comparable-norm wrong direction.
     - (c) `zx_random_vector` and `zx_random_on_marked` each use a single fixed random direction (`1` seed) for the whole run.
   - **Minimal fix**: Add a spec `z_inject_pharyngeal_no_inter` (`select: ["z"]`, `features: {"mod_pharyngealized": 1}`, `interaction_scale: 0.0`); log offline `||v_phar||`, `||Δinter||`, and `||v_lab||` on `z`/`zˤ` (if `g_lab` suppresses `v_lab`, choose an un-suppressed wrong modifier or fix `gate`); run 2–3 seeds for each random-vector control.

10. **[MEDIUM] `flat_remove_feature.json` is floor-confounded on held-out `zˤ`**
    - **File / Function**: `experiments/r9/next/validation/specs/flat_remove_feature.json`.
    - **Concrete scenario**: On the held-out `zˤ` checkpoint, `flat_v2` already fails to realize `zˤ` (near-zero recall). Removing `pharyngealized` at `zˤ` cannot test necessity because recall has nowhere to drop.
    - **Minimal fix**: Interpret it on held-out `zˤ` strictly as an acoustic-sensitivity/null check, and add a `flat_v2` ablation on a *trained* emphatic (e.g. `sˤ`) to verify `flat_v2` actually reads `"pharyngealized"` on seen segments.

11. **[LOW] Minor edge cases in `intervene.py` spec validation, `substitute_text`, and `hybrid_v3_shuffled`**
    - **File / Function**: `experiments/r9/next/intervene.py:validate`, `selected`, `substitute_text`, `install`.
    - **Concrete scenario**:
      - (a) `validate()` accepts `"ː"` inside `select.segments` when `match == "ignore_length"`, causing `selected()` (`key.replace("ː", "") in select["segments"]`) to silently miss singletons (e.g. `["zˤː"]` with `ignore_length` never matches `"zˤ"`).
      - (b) `validate()` does not NFC-normalize segment keys (harmless for `zˤ`, U+007A U+02E4, but fragile for combining diacritics).
      - (c) `HYBRID` allows `hybrid_v3_shuffled`, where `token_mask` selects on original segment keys while `front_iv` edits post-`shuffle_map` feature vectors (so `mod_pharyngealized` is generally not even `1` on `zˤ`).
      - (d) `substitute_text` assumes `base` is a literal substring of `seg` (non-canonical `zːˤ` would be skipped and then caught fail-closed by `check_substitution`).
    - **Minimal fix**: Forbid `"ː"` in `select.segments` when `match == "ignore_length"` (or strip `"ː"` on both sides), NFC-normalize segment keys in `validate()`, and document/restrict feature-level specs on `hybrid_v3_shuffled`.

12. **[LOW] `eos_dump_check.py` never validates the saved `z` tensors or checks for extra records in `dump_index.jsonl`**
    - **File / Function**: `experiments/r9/next/validation/eos_dump_check.py:compare`.
    - **Concrete scenario**: `compare()` verifies `logit` prefix parity and `stop_frame` replay for every record in `served`, confirming call alignment, but never loads or checks `z` in `dump/NNNNN.npz` (shape `(frames, d)`, finite values, or `out_eos(z) ≈ logit`), and silently ignores extra rows in `dump_index.jsonl`.
    - **Minimal fix**: Assert `set(dump) == set(served)`, verify `z.ndim == 2 and z.shape[0] == len(lg)` and `np.isfinite(z).all()`, and spot-check `flow_lm.out_eos(z) ≈ logit` on one trajectory in GPU smoke.

13. **[LOW] Minor script robustness issues in `run_validation_gpu.sh`**
    - **File / Function**: `experiments/r9/next/validation/run_validation_gpu.sh` (manifest builder, `args()`, `verdict()`).
    - **Concrete scenario**: `r["prompt_ipa"]` raises `KeyError`/`TypeError` if any row in `kab_sx2.jsonl` lacks `prompt_ipa` or sets it to `None`; `$(args)` is unquoted; `$OUT/results.json` is written non-atomically (unlike the Python tools).
    - **Minimal fix**: Use `(r.get("prompt_ipa") or "")`, store evaluator flags in a bash array `"${ARGS[@]}"`, and write `$OUT/results.json` via `.tmp` + `os.replace`.

---

### 2. Targeted Answers on Mechanics (Q1, Q3, Q4)

- **Monkey-patching coverage & call order (`intervene.py` vs `eval_upb_native.py`)**:
  - `eval_upb_native.py` folds EMA weights into `cpe_state` *before* calling `upbn_enc.build_encoder(ck["cpe_config"], cpe_state)` and moves `cpe` via `.to(args.device).eval()` *after* (no dtype cast on `cpe`; output `emb` is cast later in `generate()`). `install()` binds closures on the instance `enc`, looks up submodules/parameters dynamically on `enc`, and casts `rv_dir` to `(new.device, new.dtype)` at use — nothing goes stale after `.to(args.device)`.
  - `generate()` calls `cpe.encode_texts(...)` once for the text-conditioned branch (the unconditional CFG branch is `[flow_lm.bos_before_voice[0]]` only, so it never calls `cpe`). `encode_texts` calls `self.featurize_texts` and `self.forward` (and `nn.Module.__call__` also dispatches to `self.forward`), reaching `featurize_iv`, `front_iv`, and `forward_iv`. Non-native (`neon_cpe`) checkpoints bypass `build_encoder` and fail closed (`len(built) == 0`, exit 4). `base_text_control` calls the parent `tts.generate` (untouched by `intervene.py`, but incompatible with `iv_compare.py`, see Finding 8).
  - Evaluator contract checks hash source *files* on disk and `cpe_state` (the loaded dict), and the internal generation-parity probe compares `generate()` vs `bridge_mod.generate_with_cpe()` through the *same* intervened `cpe` — so all evaluator checks pass misleadingly under an intervention. `intervene.py` mitigates this by writing `INTERVENED.json` upfront, renaming `results.json` to `results.intervened.json` (`upb-native-eval-intervened/1`), and relabelling `contract` to `evaluator_contract_of_unintervened_sources`, leaving only the documented `SIGKILL` window and `evaluator_output.unlabelled.json` (Finding 7).

- **EOS dump hook & head-silencing parity (`eos_dump.py` vs `eval_upb_native.py`)**:
  - The forward hook on `tts.flow.out_eos` sees the exact post-CFG tensor `z` (`[1, d]`, float32) and the exact output scalar that `eval_upb_native.py` thresholds (`eos_val > eos_threshold`) and rounds (`round(eos_val, 3)`). Wrapping `PhonemeBatchTTS.load` via `staticmethod(load_hooked)` over the captured bound `classmethod` (or `staticmethod`) works cleanly.
  - Because `--base-text-control` is refused and no `out_eos` calls occur after the main loop, slicing from the end of `logits` in `split_log` with per-frame `decimals=3` verification and the `2 <= calls_before_main_loop <= 120` guard (parity probe runs `2 * min(max_frames, 60)` frames) cannot silently mis-assign calls.
  - **Side-effect freedom up to the stop frame**: Yes, for latents and EOS logits, *provided `max_frames` matches the served run*. `generate()` re-seeds CPU and CUDA RNG at the start of every utterance (so running extra frames on utterance $k$ does not shift utterance $k+1$'s RNG), `eos_threshold` never feeds into `prefix`, `state`, `transformer`, `z`, `noise`, `decode`, or `x_lat` prior to `break`, and the hook is read-only. Only the decoded `wav` differs (Mimi decodes the full `max_frames` latent sequence at once).

- **Sufficiency of `iv_compare.py` + GPU smoke**:
  - **Sufficient for**: proving bit-exact wrapper neutrality (`null`, `active_identity_front`, `active_identity_out`), absence of cross-utterance leakage on untouched rows, non-zero propagation to audio on at least one touched row, and served-to-dump EOS prefix + stop-frame replay parity.
  - **Still misses**: `slerp` trig path (`alpha ∈ (0,1)`), `flat_v2`/`language`/`interaction_scale`/`gate` code paths, within-utterance token locality (masked by `mask.any()` early returns), per-row completeness (`min_changed=1`), phonetic/acoustic directionality or intelligibility, and `z`-tensor integrity in `eos_dump_check.py`.

---

### 3. Table of the 16 Specifications

| # | Spec | Exact change in encoder (`validate` → `install` → `front`/`forward`) | Valid as declared? | How to read it (scorer expects manifest symbol) |
|---|---|---|---|---|
| 1 | `active_identity_front` | `hybrid_v3`; on `zˤ`/`zˤː`, recomputes `front` via `front_iv` as `core + 1.0*mod + 1.0*inter` (`is_null=False`). | **Yes** (parity gate; note it does not exercise `modifier_feature_scale` or `features` branches). | Parity gate only (`iv_compare.py parity` must be bit-identical to clean run). |
| 2 | `active_identity_out` | `hybrid_v3`; `front` untouched; in `forward_iv` substitutes `zˤ→z`, encodes `alt`, calls `slerp(..., alpha=0.0)` which short-circuits to `out`. | **Partially**: tests substitution/alignment/second-pass plumbing, but **skips `slerp` trig math** via `a == 0.0` shortcut. | Parity gate only (`iv_compare.py parity`). |
| 3 | `flat_remove_feature` | `flat_v2`; on `zˤ`/`zˤː`, sets `x[pharyngealized]=0`, runs `feat_mlp(x)`. | **Floor-confounded on held-out `zˤ`**: `flat_v2` baseline recall on held-out `zˤ` is already near 0, so necessity cannot be tested here (valid only on trained emphatics like `sˤ`). | Negative/floor check on held-out `zˤ` (check wav/logit shift rather than recall drop). |
| 4 | `null` | `hybrid_v3`; `select=[]`, `front_null=True`, `out_patch=None`; returns `base`/`out` unchanged (`is_null=True`). | **Yes** — proves launcher wrapper adds zero perturbation. | Parity gate only (`iv_compare.py parity`). |
| 5 | `z_inject_pharyngeal` | `hybrid_v3`; on `z`/`zː`, sets `x[mod_pharyngealized]=1`, turning on BOTH `v_phar` in modifier lane AND `Δinter` in `inter` (`front(z)` becomes identical to `front(zˤ)`). | **Valid for feature-bit sufficiency, confounded for lane-only sufficiency** (also activates `inter`). Must run on a **plain-`z` panel**, not a `zˤ` panel. | **Scorer expects `z`**: read **`z → zˤ` conversion rate** (or score against counterfactual `z→zˤ` manifest), vs `zx_random_vector` on same panel. |
| 6 | `zx_base_swap_voiceless` | `hybrid_v3`; on `zˤ`/`zˤː`, sets `e1_voiced=0, e2_voiced=0`, changing `core`, `mod_gate(core)`, and `inter`, keeping `mod_pharyngealized=1`. | **UNVERIFIED / HIGH RISK**: valid only if `schema_v3` has NO explicit `voiceless` (or other) bit differing between `zˤ` and `sˤ` (Finding 1). Also swaps to *trained* `sˤ`. | **Scorer expects `zˤ`**: `zˤ` recall must drop AND target-position confusion must shift specifically to **`sˤ`** (not `z`, `s`, or deletion). |
| 7 | `zx_interaction_zero` | `hybrid_v3`; on `zˤ`/`zˤː`, multiplies entire `inter` by `0.0` (`new = core + mod`). In-distribution due to `interaction_dropout=0.3`. | **Yes**, with minor confound: removes base + length interactions in `inter`, not only `mod_pharyngealized` (control against `inter=0` on plain `z`/`sˤ` if recall dips). | **Scorer expects `zˤ`**: high `zˤ` recall shows `inter` is unnecessary; a drop indicates `inter` contributes (check `zˤ→z` vs general degradation). |
| 8 | `zx_modifier_lane_zero` | `hybrid_v3`; on `zˤ`/`zˤː`, zeroes ONLY `mod_pharyngealized` column of `lane = g * x[a:b]`. Preserves `mod_long` on geminates and leaves `mod_pharyngealized=1` in `inter_in(x)`. | **Yes — surgical "1a" lane ablation** (cleanest test of explicit modifier-lane necessity). | **Scorer expects `zˤ`**: drop to floor (~0.04, shifting to `z`) proves modifier lane is necessary and `inter` alone cannot carry `zˤ`; gap vs `zx_remove_feature` measures `inter`'s independent contribution. |
| 9 | `zx_out_half` | `hybrid_v3`; `front` untouched; in `forward_iv`, slerps target `zˤ`/`zˤː` output vector halfway (`alpha=0.5`) toward `alt(zˤ→z)` at constant norm `|out_gain|`; neighbours untouched. | **Yes** — norm-preserving spherical midpoint; also the only spec exercising `slerp`'s trig body. | **Scorer expects `zˤ`**: dose-response between baseline (`alpha=0`) and `zx_out_target` (`alpha=1`); smooth vs cliff drop. |
| 10 | `zx_out_neighbours` | `hybrid_v3`; `front` untouched; replaces output vectors of non-target tokens within distance `≤ 3` (exact `ctx_blocks` receptive field) with `alt(zˤ→z)`; target untouched. | **Yes** (minor edge case: two `zˤ` within ≤3 segments do not patch each other). Norm preserved (`|out_gain|`). | **Scorer expects `zˤ`**: tests necessity of `ctx_blocks`-spread pharyngeal signal on neighbours (compare with `zx_out_target` and `zx_remove_feature`). |
| 11 | `zx_out_target` | `hybrid_v3`; `front` untouched; replaces ONLY target `zˤ`/`zˤː` output vector with `alt(zˤ→z)` (`alpha=1.0`, norm `|out_gain|` preserved); neighbours keep `zˤ` context. | **Yes** (short-circuits `slerp` at `a=1.0`). | **Scorer expects `zˤ`**: tests necessity of target-position output vector; residual recall above `zx_remove_feature` reflects neighbour-carried signal. |
| 12 | `zx_random_on_marked` | `hybrid_v3`; on `zˤ`/`zˤː`, keeps `front(zˤ)` intact and ADDS `||v_phar|| * rv_dir` (`rv_dir ⊥ modifier[phar]`, single seed `20261212`). | **Mostly yes, with caveats**: adds norm on top of intact `+v_phar` (disruption control, not removal); single random direction; matches `||v_phar||` (1a), not `||v_phar + Δinter||` (1b). | **Scorer expects `zˤ`**: recall should remain high (close to baseline), ruling out generic perturbation fragility as the cause of `zx_modifier_lane_zero`'s drop. |
| 13 | `zx_random_vector` | `hybrid_v3`; on plain `z`/`zː`, keeps `front(z)` intact and ADDS `||v_phar(core(z))|| * rv_dir` (`rv_dir ⊥ modifier[phar]`, single seed `20261211`). | **Valid as paired control for `z_inject_pharyngeal`**, with caveats: filename prefix `zx_` is misleading (selects `"z"`, must run on **plain-`z` panel**); matches `||v_phar||` only, not `||v_phar + Δinter||`; single seed. | **Scorer expects `z`**: `z → zˤ` rate must stay at FA floor (~0.04), ruling out generic norm-matched perturbation inducing `zˤ`. |
| 14 | `zx_remove_feature` | `hybrid_v3`; on `zˤ`/`zˤː`, sets `x[mod_pharyngealized]=0`, removing it from BOTH modifier lane and `inter` (`front(zˤ)` becomes identical to `front(z)`; `mod_long` preserved). | **Yes — gold-standard "1b" feature-level necessity test**. | **Scorer expects `zˤ`**: recall should collapse to FA floor (~0.04) and recognized phone shift cleanly to `z`. Residual above FA floor measures intrinsic vowel/context predictability. |
| 15 | `zx_whole_lane_zero` | `hybrid_v3`; on `zˤ`/`zˤː`, sets `modifier_scale=0.0`, zeroing ALL active modifiers in modifier lane (`inter` untouched). | **Valid only when stratified by singleton vs geminate**: identical to `zx_modifier_lane_zero` on singletons (if no other modifier bit is set), **confounded with length** (`mod_long`) on geminates. | **Scorer expects `zˤ`**: stratify singleton `zˤ` vs geminate `zˤː`; difference from `zx_modifier_lane_zero` on geminates measures gemination's contribution. |
| 16 | `zx_wrong_modifier` | `hybrid_v3`; on `zˤ`/`zˤː`, sets `mod_pharyngealized=0, mod_labialized=1` in `x` (changes both modifier lane and `inter`). | **Potentially norm-confounded**: if `mod_gate(core(z))` suppresses `mod_labialized` on alveolar `z`, `||v_lab|| ≈ 0` and this collapses into `zx_remove_feature` (verify `||v_lab|| / ||v_phar||` offline). | **Scorer expects `zˤ`**: specificity test — `zˤ` recall should collapse to FA floor (~0.04), shifting to `z`/`zʷ` rather than `zˤ` or collapse. |

---

### 4. Decisive Causal Table & 3-Way Pathway Analysis

#### Minimal causal table to claim "held-out `zˤ` is composed from trained base `z` + trained modifier `mod_pharyngealized`"

| Panel / Rows | Spec / Cell | Controls paired with it | Required result to support claim |
|---|---|---|---|
| **Held-out `zˤ` panel** (stratified: singleton `zˤ` vs geminate `zˤː`; prompts verified free of `zˤ`) | Baseline `hybrid_v3` | `null`, `active_identity_front`, `active_identity_out` (parity); `flat_v2` / `shuffled` / `atomic` baselines | High `zˤ` recall (~0.73) on singletons & geminates; bit-parity on identity specs; other arms at floor. |
| Held-out `zˤ` panel | **`zx_modifier_lane_zero`** (1a) & **`zx_remove_feature`** (1b) | **`zx_random_on_marked`** (≥2–3 seeds); **`zx_wrong_modifier`** (with verified non-trivial `||v_lab||`) | Both 1a and 1b collapse `zˤ` recall to FA floor (~0.04) with clean `zˤ → z` shift; `zx_random_on_marked` stays high; `zx_wrong_modifier` collapses to floor. |
| Held-out `zˤ` panel | **`zx_interaction_zero`** | Same panel baseline (and `inter=0` on `sˤ` or plain `z` if needed) | `zˤ` recall stays high (~baseline), confirming composition does not depend on `inter`. |
| **Plain-`z` panel** (Kabyle `z` rows with no `zˤ` in text or prompt) | **`z_inject_pharyngeal`** (+ recommended **`z_inject_pharyngeal` with `interaction_scale=0`**) | Plain-`z` baseline; **`zx_random_vector`** (≥2–3 seeds) on same panel | High `z → zˤ` conversion rate (approaching held-out `zˤ` recall), while baseline & `zx_random_vector` stay at FA floor (~0.04). |
| Held-out `zˤ` panel | **`zx_base_swap_voiceless`** (only after verifying exact match to `sˤ` features) | Baseline `zˤ` + `zx_remove_feature` | `zˤ` recall drops AND target-position recognition shifts specifically to **`sˤ`** (not `z`, `s`, or deletion). |
| Held-out `zˤ` panel | **`zx_out_target`** & **`zx_out_neighbours`** (+ `zx_out_half`) | Baseline `zˤ` + `zx_remove_feature` | Localizes where the backbone reads the composed representation (target vs ±3 contextualized neighbours; not required to be target-only for composition, but required to state *where* the cue sits). |

#### Result patterns that REFUTE the compositional claim
1. **Context-driven refutation**: `zx_remove_feature` leaves `zˤ` recall substantially above the ~0.04 FA floor, OR `z_inject_pharyngeal` on plain-`z` rows fails to raise `z → zˤ` conversion well above FA floor → the backbone/encoder is predicting `zˤ` from surrounding vowels/context rather than from `mod_pharyngealized`.
2. **Non-lane (`inter`) refutation**: `zx_modifier_lane_zero` leaves `zˤ` recall high while `zx_remove_feature` and `zx_interaction_zero` collapse it → `mod_pharyngealized` is carried through the interaction residual, not the explicit gated modifier lane.
3. **Nonspecificity / fragility refutation**: `zx_random_on_marked` collapses `zˤ` recall similarly to `zx_modifier_lane_zero`, OR `zx_random_vector` induces `zˤ` on plain `z`, OR `zx_wrong_modifier` preserves `zˤ` recall → perturbation sensitivity or generic "any modifier" trigger, not specific composition.
4. **Base-independence / collapse refutation**: `zx_remove_feature` causes deletion/unintelligible audio instead of `z`, OR `zx_base_swap_voiceless` (once feature-verified) fails to produce `sˤ` → modifier is not cleanly factorized from the base.
5. **Geminate-length confound**: Effects hold only on geminate `zˤː` and fail on singleton `zˤ`, or `zx_whole_lane_zero` drops recall much more than `zx_modifier_lane_zero` on geminates.

#### Analysis distinguishing the 3 mechanisms (modifier lane vs interaction term vs neighbouring-vowel context)
Use a **2×2 pathway ablation on `zˤ` + counterfactual injection on plain `z`**, measuring target-position `zˤ` recognition rate $R(\cdot)$ (plus offline vector norms `||v_phar||` vs `||inter(zˤ) - inter(z)||`):
- **A**: Baseline `zˤ` (lane ON, `inter` sees `mod_phar=1`, `zˤ` vowel context)
- **B**: `zx_modifier_lane_zero` (lane OFF for `mod_phar`, `inter` sees `mod_phar=1`, `zˤ` vowel context)
- **C**: `zx_interaction_zero` (lane ON, `inter` OFF, `zˤ` vowel context)
- **D**: `zx_remove_feature` (lane OFF, `inter` sees `mod_phar=0`, `zˤ` vowel context *only*)
- **E / F**: `z_inject_pharyngeal` on plain-`z` panel with `inter` ON (**E**) and `interaction_scale=0` (**F**, missing spec to add)
- **G**: `zx_modifier_lane_zero` + `interaction_scale=0` on `zˤ` (missing spec to add, controls base-`inter` removal)

Then the three mechanisms separate orthogonally:
1. **Intrinsic context of neighbouring vowels** = **`R(D) - FA(plain z)`** (how much `zˤ` is produced from the `zˤ` panel's real vowel context when `front(zˤ)` is made identical to `front(z)`) AND **`R(A) - R(E)`** (drop when moving `mod_pharyngealized=1` from `zˤ` contexts into plain-`z` contexts). *(Keep this distinct from `zx_out_neighbours`, which tests whether `mod_pharyngealized` read at `front` is subsequently spread by `ctx_blocks` onto neighbouring output positions.)*
2. **Modifier bit read through the modifier lane** = necessity **`R(A) - R(B)`** (and `R(C) - R(G)` with `inter` off) + sufficiency without `inter` or `zˤ`-context **`R(F) - FA(plain z)`**.
3. **Modifier bit read through the interaction term** = sufficiency of `inter` alone **`R(B) - R(D)`** (in `B`, `mod_pharyngealized` enters *only* through `inter`; in `D`, it enters neither) + necessity **`R(A) - R(C)`** (controlled against `interaction_scale=0` on plain `z`/`sˤ`).

---

### 5. What You Would Still Not Claim (Even If All Planned Runs Pass)

1. **How the *backbone* (`flow_lm`) or Mimi computes pharyngeal acoustics**: `front` and encoder `out` are upstream of `flow_lm`; these interventions show necessity, sufficiency, specificity, and encoder-output locality at the text encoder, not the internal backbone circuit.
2. **Generalization to arbitrary held-out base × modifier pairs**: Testing only `zˤ` (plus a swap to *trained* `sˤ`) proves composition for one held-out pair (`z` + `mod_pharyngealized` in Kabyle), not universal compositional generalization across other modifiers, places/manners, or unseen languages.
3. **Modifier-lane sufficiency on plain `z` without adding a `z_inject_pharyngeal + interaction_scale: 0` spec**: Current `z_inject_pharyngeal` activates both the modifier lane and `inter`.
4. **Pure base-swap compositionality until `schema_v3.py` is audited**: Without confirming `e1_voiced`/`e2_voiced` are the sole features separating `zˤ` from `sˤ`, `zx_base_swap_voiceless` cannot be claimed to inject the exact core of `s`.
5. **That `zx_wrong_modifier` rules out all other modifiers**: One wrong modifier (`mod_labialized`, potentially gate-suppressed on `z`) is not a sweep over active/comparable-norm modifiers, and single-seed random vectors do not bound direction variance.
6. **Listener / acoustic ground truth beyond the phone recognizer**: All readouts rely on the automated recognizer (and its label inventory/biases, e.g. whether it distinguishes `zˤ`, `sˤ`, `z`, `zʷ`, and whether neighbouring vowel lowering biases it toward `zˤ`).
7. **Token-level within-utterance locality from GPU smoke alone**: Until `tests/test_intervene_torch.py` is verified alongside the GPU runs, `iv_compare.py` only proves utterance-level locality.
