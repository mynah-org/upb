# Adversarial Implementation Audit — Revision-3 (R3) Trainer and Execution Paths

## 1. Verdict

**NOT FIT TO RUN THE R10 BRIDGE NOW.** Core R3 forward/backward math in [objective3.py] and [acquire3.py] is structurally sound on the happy path, but R10 must stay HELD until five blocking items are resolved:
1. **Unverified resume & R10 paths (D-01, D-02, D-03)**: [run_acq3_smoke.sh] compares `str(rng_flow)` (always `True` due to `...` truncation), accepts `resume_close` (`<1e-4`, no loss/optimizer check, blind to missing EMA/Adam/`_skip_rng`), never verifies `FixedLogVar == 0.0` or active anchor/twin/history-noise numerically, and never smoke-tests `--scope joint` or `--donor-share 0` (the actual R10 configs; `R9d-ACQ3-SMOKE-FLAT1` is also still `PENDING`).
2. **Fail-open cross-worker gate (D-04)**: [wait_files.sh] checks only `-s`, launching R10 even when peer gate `results.json` files report `SCORING_FAILED`/`FAILED`.
3. **Fail-open mid-job crash/reboot & queue deadlock (D-05, D-07, D-08)**: power-cut restart into a partial `--out` duplicates logs and mixes stale `checkpoint_000500.pt` with new `checkpoint_001000.pt`; [queue_worker.py] leaves dependents of `FAILED` entries `PENDING` forever and deadlocks [serial_gate.py]; resume clobbers provenance and crashes on `step == last_step`.
4. **Undeclared 1.24–1.33× contrast margin/weight scale shift vs R2 A4K (D-10)**: [objective3.py] drops `p_equal = 0.75`, confounding G3 bridge attribution.
5. **Pre-C5/parent blockers (D-06, D-09)**: [train3.py] leaks R2 `w_s_t` into `ema` on `--init-from` and breaks step/clip telemetry; [acquire3.py] refuses to fork from a `kab`-registered checkpoint (blocking C5 `R3-CONS`).

---

## 2. Item-by-Item Audit (1–13)

### 1. LSD weighting — **DEFECT** (`train3.py` + `r2/upbn/train.py`; `acquire3.main` is **CORRECT**)
- **Initialisation & mechanism**: [samplers.py] creates `model.flow.w_s_t = MLP(2, [32, 32, 32, 1])` with `zero_init`. [FixedLogVar] pops every parameter of direct children (`0, 2, 4, 6`) and registers them as inert buffers under identical state-dict keys (`flow.w_s_t.{0,2,4,6}.{weight,bias}`), returning constant `0.0` (`exp(0)=1`, offset `0`) with `assert not list(flow.w_s_t.parameters())` ([objective3.py:65]).
- **Trace in `acquire3.main`** ([acquire3.py:238-245, 339-360, 485-492]):
  1. `T.make_model` creates `MLP` `w_s_t` (L238).
  2. `weights_of(ck, "raw" if a.resume else a.parent_weights)` selects raw (resume) or EMA-overlaid (fresh fork) weights (L242).
  3. `model.load_state_dict(model_state, strict=True)` loads `flow.w_s_t.*` into `MLP` (L243).
  4. `O.fix_flow_weight(model)` converts `w_s_t` to `FixedLogVar(0.0)` and records pre-fix `abs_max_before` (L244).
  5. `set_scope` (L339), `AdamW` (L344), `named` + assert (L345-L347), `EMA` (L348), and `clip_grad_norm_` (L485) iterate `model.parameters()`/`named_parameters()`, so `w_s_t` is excluded from all four. Verified in [checkpoint_schemas.json]: `r3_smoke_step3` / `r3_smoke_step6` have `w_s_t.ema == {}`, 128 optimizer tensors, and smoke step-1 telemetry confirms `flow = 0.336946 ≈ 0.75 * 0.449262 = 0.75 * flow_diag` and step-3 `flow = 0.364169 ≈ 0.75 * 0.478390 + 1.0 * 0.005377`.
  6. On resume of an R3 checkpoint: `ck["model"]` loads into `MLP`, `fix_flow_weight` converts to `FixedLogVar(0.0)`, `opt.load_state_dict` matches (no `w_s_t`), `ck["ema"]` has no `w_s_t`.
- **Trace in `train3.py`** ([train3.py:51-94], [train.py:304, 344, 371-399]):
  1. `make_model` calls `O.fix_flow_weight(model)` **before** `train.py:344` loads `ck["model"]`, so `revision3.json` always logs `abs_max_before = 0.0` (fresh base model), not the loaded checkpoint's `w_s_t`.
  2. `train.py:344` `model.load_state_dict(ck["model"], strict=True)` copies stored values into `FixedLogVar`'s buffers (still inert, 0 parameters; excluded from `backbone`, `opt`, `clip_grad_norm_`, `ema.named`).
  3. **DEFECT (D-06)**: on `--init-from <R2_checkpoint.pt>`, [train.py:397-398] overwrites `ema.shadow = {k: v.to(device).float() for k, v in ck["ema"].items()}`, **re-injecting all 8 `model.flow.w_s_t.*` keys from the R2 parent into `ema.shadow`**, where they sit un-updated and are saved into every R3 checkpoint's `ema` dict! On `--resume <R2_checkpoint.pt>`, `opt.load_state_dict` crashes (266 vs 274 backbone params).

### 2. Can loading a parent checkpoint overwrite/re-enable fixed weight or differ across parents? — **DEFECT** (in `train3.py --init-from` EMA pollution; `eval_upb_native.py` **NOT VERIFIABLE FROM BUNDLE**)
- **Raw vs EMA parent (`0.0752` vs `0.0675`), fresh vs resume, strict load, `weights_of`**: [FixedLogVar.forward] ignores all child buffers and returns `input.new_full((*input.shape[:-1], 1), 0.0)`. `load_state_dict(..., strict=True)` copies into buffers without converting them back to parameters. Thus the **effective forward/backward objective in `acquire3.py` and `train3.py` is strictly independent** of stored values (`0.0675` vs `0.0752`).
- **Teacher deepcopy + load** ([acquire3.py:295-296]): `copy.deepcopy(model)` runs after `fix_flow_weight`, so `t_model.flow.w_s_t` is already `FixedLogVar(0.0)`, and `t_model.flow` is never even invoked during anchoring ([objective3.py:143-145]).
- **EMA shadow restore**: in `acquire3.py:360`, R3 checkpoints carry no `w_s_t` in `ema`; in `train3.py --init-from <R2_ckpt>`, `train.py:397-398` copies R2's 8 `model.flow.w_s_t.*` keys into `ema.shadow` (inert in `train3` because `ema.update`/`ema.swap` iterate `self.named`, but exported into R3 checkpoints' `ema` dict and picked up by downstream `weights_of`).
- **Evaluation / inference path**: [weights_loading.py:11-18, 107] explicitly drops `flow.w_s_t.*`; [samplers.py:170-171] (`LSD.decode`) never reads `w_s_t`; [retro_terms.py:89-90] calls `fix_flow_weight(model)` (idempotent across the loop); [interp_ckpt.py:13] linearly interpolates `w_s_t` buffers (inert at inference/R3, active only if fed back to R2 dev-loss scripts). Note: `eval_upb_native.py` invoked by [run_acq_eval.sh:16] is not in the bundle (cannot verify directly).

### 3. `flow_diag`-only contrastive objective (`contrast_terms3`) — **DEFECT**
- **Upstream match & scale shift (D-10)**: [flow_diag_frames] computes `x_t = t*target + (1-t)*noise`, `pred = flow_net(z_sel, t, t, x_t)`, `(pred - (target - noise)).square().mean(-1)` with `t = model.flow.sample_t(target)`. This matches the unweighted per-dimension `flow_diag` in [samplers.py:126-130] (`metrics["flow_diag"] / D`), **without** `p_equal = 0.75`. Because R2 [row_flow_loss] called `model.flow.loss` (`0.75 * exp(w_s_t) ≈ 0.808` on skip steps), keeping `--twin-margin 0.05 --twin-weight 1.0` in R3 makes the effective `flow_diag` margin threshold 25% tighter (`0.05` vs `0.062–0.067`) and gradient weight **1.24–1.33× larger** than R2.
- **Sign, gradient direction, detach**: `gap = mean_frames(e_twin - e_true)` and `twin = F.relu(margin - gap).mean()` ([objective3.py:218-219]). Minimizing `twin` pushes `e_true` down and `e_twin` up; **neither pass is detached**, so gradients flow into `flow_net`, trainable backbone layers, and `enc` through both `z_true` and `z_twin` (bounded by hinge at `margin`).
- **Masking & normalisation**: per-dimension (`mean(-1)`), then averaged per row over selected valid frames (`index_add_(0, rows, e_twin - e_true) / sel.sum(1).clamp_min(1)`), then averaged over the `B` contrast rows (utterance-balanced, unlike frame-pooled `native_loss3`). Padded frames and the terminal EOS slot (`mask == False`) are excluded.
- **Frame selection** ([objective3.py:175-186]): computed on detached `z_true.detach().float() - z_twin.detach().float()`, padding filled with `-1.0` (strictly below `norm >= 0`), top `min(n, max(1, ceil(frac * n)))` per row, intersected with `& mask`. Ties (`d == 0`, e.g., when encoder outputs are identical) break arbitrarily via `torch.topk` among valid frames only.
- **Twin symmetry & minor length bug**: [twin_text] swaps tokens simultaneously in one pass (so `q:k,k:q` works without double-swapping; default `--twin-pairs` at [acquire3.py:81] is still asymmetric). [contrast_terms3:202-208] passes `lens = batch["pack"]["lengths"]` to `run(twin_emb)` instead of `twin_pack["lengths"]` (safe inside `acquire3.main` because of the segment-count assert at [acquire3.py:330], fragile for direct callers). Also `contrast_terms3` always uses clean `normalized`, not `history_noise`.

### 4. Synchronisation of stochastic elements — **DEFECT** (latent backbone-dropout desync + vacuous `rng_flow` smoke check; `flow_lm.py` **NOT VERIFIABLE FROM BUNDLE**)
- **True vs twin** ([objective3.py:196-215]):
  - Encoder dropouts (`lang_dropout` at [encoder.py:99-100], `interaction_dropout` at [encoder.py:265-267], `unk_dropout` at [encoder.py:254-256]): synced via `rng_snapshot(dev)` / `rng_restore(state)` (both CPU and CUDA RNGs) over identical `(B, L)` shapes.
  - Voice dropout: drawn once on CPU (`keep_voice`), shared. Text dropout: disabled (`ones`), shared. Noise `randn_like(target)` and `t = sample_t(target)`: drawn once on CUDA, shared. `_skip_rng`: untouched by `contrast_terms3`.
  - **Latent defect**: `z_true, z_twin = run(true_emb), run(twin_emb)` ([objective3.py:208]) does NOT restore RNG between the two `_backbone_z` calls.
- **Student vs anchor teacher** ([objective3.py:109-146]):
  - `enc_rng` is snapshotted before `enc`, restored before `anchor["enc"]`, and `after` is restored after the anchor block. `keep_text`, `keep_voice`, and `history` (including `history_noise`) are passed identically.
  - **Latent defect**: `keep_text`/`keep_voice` (CPU) and `history_noise` (CUDA) advance RNG *between* `enc` and student `_backbone_z`, whereas teacher `_backbone_z` runs immediately after `anchor["enc"]` with pre-`history_noise` CUDA RNG! On `english24l`, step-1 smoke telemetry (`anchor_z == 0.0`, `anchor_eos == 0.0` with `history_noise=0.15` in [ACQ3-SMOKE-HYBRIDA/train_telemetry.jsonl:1] and [ACQ3-SMOKE-FLATA/train_telemetry.jsonl:1]) proves empirically that `flow_lm.transformer` currently consumes 0 dropout in train mode, though `flow_lm.py` is absent from the bundle.
- **Branch-to-branch RNG draws**:
  - Anchor on/off: zero stream shift (`after` snapshot restored; startup `t_enc` init RNG draw is wiped by `torch.manual_seed(a.seed+1)` at [acquire3.py:436-438] on fresh runs and checkpoint restore at L355-L358 on resume).
  - `voice_dropout == 0` with `voice_dropout_rows` set ([objective3.py:115-118]): consumes `torch.rand(B)` on CPU when `voice_dropout_rows is not None` even if scalar `voice_dropout == 0`.
  - Contrast on/off: consumes `random`, CPU, CUDA (not `_skip_rng`), expected; note R3 advances `_skip_rng` once/step vs R2's twice/step under contrast.
  - Logging step: zero RNG consumption.
  - Eval step ([acquire3.py:174-187]): saves/restores CPU, CUDA, and `_skip_rng`; never calls `random`.
  - Resume: saves/restores `random`, CPU, CUDA, `_skip_rng` — **but** [run_acq3_smoke.sh:39] checks `str(rng_flow)` vacuously (D-01).

### 5. Tests vs production paths & smoke blind spots — **DEFECT**
- **Test coverage**:
  - [test_objective3.py] (16 tests): **zero** tests exercise `acquire3.main`, `train3.main`, real `FlowLMModel`, or real `pocket/samplers.py:LSD.loss`. All use toy `FlowLM` (3-layer cumsum, 1-linear `FlowNet`) and toy `Flow` (`w_s_t(torch.cat([t,t],-1))` 1-arg call vs real 2-arg `w_s_t(t,t)`, fake `flow_distill = 0.5*d` without `jvp`), with real `UPBEncoder` (`hybrid_v3`/`flat_v2`, never `atomic_fixed`), `assemble`, and `collate`. Two tests have broken/missing assertions (D-12): `test_history_noise_touches_inputs_only_and_only_in_training` (L231-L240) never checks targets stay clean; `test_flow_loss_gets_no_gradient_from_the_weight_and_logs_unweighted_terms` (L130-L137) never calls `.backward()`.
  - [test_upbn_acquire.py] (4 tests): R2 helpers `parse_layers`, `twin_text`, toy `backbone_states`.
  - [test_reuse_table.py] (2 tests): `content_summary` only.
  - [test_serial_gate.py] (1 test): `--once` happy path only (no failed dependency test).
- **Untested production paths**: `train3.py` (entire file, never run on GPU), `acquire3.main` end-to-end (CLI guards, `weights_of`, save/resume, stratified replay, `eval_terms`, `--donor-voice-dropout` wiring, `--scope joint`/`encoder`, `--donor-share 0`), real `LSD.loss` + `FixedLogVar`, `retro_terms.py`, `interp_ckpt.py`, `split_table.py`, `twin_separation.py`, `queue_worker.py`, `qretry.py`, `rewire_smoke_hybrid2_20261210.py`, `wait_files.sh`, `power_recover.sh`.
- **GPU smoke blind spots (D-01, D-02, D-03)** ([run_acq3_smoke.sh:76-80]): `ok` can PASS while: (1) `w_s_t` is merely frozen at `0.0675` instead of returning `0.0` (never checks `flow == 0.75*flow_diag + distill_w*flow_distill`); (2) `anchor_z == anchor_eos == 0.0` at every step (only checks keys exist); (3) `twin_frames == 1.0` or `twin_dropped_voice == 0` or `twin == 0` (only checks keys exist); (4) `history_noise` is off (never checked); (5) frozen layers leak gradient or trainable groups get 0 gradient (checks `"flow_net" in groups_with_gradient`, not `set(groups_with_gradient) == set(trainable_by_group)`); (6) `--scope joint` and `--donor-share 0` are never run at all.

### 6. Trainable scopes — **DEFECT** (minor in `acquire3.py` & `train3.py`; core isolation is sound)
- **Exact parameter sets in `acquire3.py`** ([acquire3.py:50-51, 129-149, 336-348], verified against [checkpoint_schemas.json] 279 model tensors = 4 buffers + 8 `w_s_t` buffers + 1 frozen `conditioner.embed.weight` + 266 selectable backbone params):
  - `encoder`: `backbone = []`; only `enc.parameters()` (36 tensors hybrid / 34 flat).
  - `selective`: `enc.parameters()` + `fl.transformer.layers[i]` for `i in parse_layers(selective_layers)` (default `""`, changed from R2's `"0-3,8-15"`) + `MODULES[m]` for `m in selective_modules` (default `"out_eos"`).
  - `joint`: `enc.parameters()` + all 266 `model.flow_lm` params minus `conditioner.embed.weight` (bypassed) minus `MODULES[m]` for `m in freeze_modules` (default `""`).
- **Exclusions & consistency**: `flow.w_s_t` (buffers), `conditioner.embed.weight`, `mimi` (L336-L337), and `teacher` (L299-L300) are all excluded. In `acquire3.py`, optimizer groups (L341-L344), clipped sets (L485-L486), `EMA` (L348), and `grad_report` (L484) are built from the exact same `backbone` / `encoder_params` / `named` sets.
- **Defects**:
  1. `MODULES` ([acquire3.py:50-51]) maps `"bos": "bos_emb"` and `"speaker_proj": "speaker_proj_weight"` but omits `flow_lm.bos_before_voice` (`[1, 1, 1024]`), so `--freeze-modules bos` or `--freeze-modules speaker_proj` in `joint` still trains `bos_before_voice` (D-13).
  2. In [train3.py:81-83], `grad_report` runs **after** clipping (`grad_norm_by_group_after_clip`), contradicting its docstring ("before clipping", L11-L12) and `acquire3.py`'s pre-clip telemetry (D-06).

### 7. Functional parent anchoring — **DEFECT**
- **What is correct**:
  - Detach: `requires_grad_(False)` ([acquire3.py:299-300]) + `with torch.no_grad():` ([objective3.py:140]).
  - Row selection: `anchor_rows = torch.arange(a.batch_size) >= n_donor` ([acquire3.py:447]) anchors replay rows only; full batch runs through `t_enc` so dropout tensor shapes match student.
  - Alignment after `add_language`: both `enc` and `t_enc` use `fresh_encoder` (deepcopy of config) and append `donor_language` at the same index; existing rows `0..N` of `lang_film.w` are untouched ([encoder.py:181]).
  - `.train()` mode on teacher: `UPBEncoder` and `flow_lm` contain only stateless `LayerNorm` (zero `running_mean`/`running_var` buffers in [checkpoint_schemas.json]); `t_enc.train()` is required to replay student dropout draws.
  - Comparison & masking ([objective3.py:154-165]): `a_z` is scale-normalized MSE on backbone `z` over `mask & rows[:, None]` (valid replay audio frames only, padding & terminal EOS excluded); `a_eos` is MSE on `eos_logits` over `shifted & rows[:, None]` (valid replay frames + terminal EOS slot, padding excluded).
  - EMA vs raw & resume: loads `a.parent` using `a.parent_weights` on both fresh and resume ([acquire3.py:293-298]).
- **Defects**:
  1. **Blocks Stage C5 (`R3-CONS`) (D-09)**: [acquire3.py:287-289] exits and [acquire3.py:298] raises `ValueError` if `--parent` already registered `--donor-language` (as every C2–C3 checkpoint does).
  2. **Unvalidated `--parent`/`--parent-weights` on resume (D-08)**: resume loads `a.parent` without checking `parent_sha == ck["parent"]["sha256"]` or `a.parent_weights == ck["parent"]["weights"]`.
  3. **Silent no-op when `--donor-share 1.0` (D-09)**: allocates full teacher on GPU, then `anchor["rows"].any()` is always `False`.
  4. **Latent backbone-dropout desync** (Item 4): `t_model.train()` would desync if `flow_lm.transformer` ever had dropout > 0.

### 8. History corruption (`history_noise`) — **CORRECT**
- Applied at [objective3.py:119-121]: `history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)` guarded by `if history_noise > 0 and model.training:`.
- **Inputs only, never targets**: `history` goes only to `assemble` (L123, L143); `target = normalized[mask].float()` (L127) is clean.
- **BOS / shift / EOS / padding / voice / space / train-only**: `assemble` ([train.py:155]) shifts `cat([bos, history[:, :-1]], dim=1)`, so BOS is clean, valid frames `1..n-1` and the terminal EOS slot `n` see noised previous valid frames (`mask[:, j-1] == True`), padding beyond `n` gets zero noise (`mask[:, j-1] == False`), voice prefix is untouched, noise is in normalised latent space, disabled in `eval()` (and shared with the anchor teacher). (Unit test [test_objective3.py:231-240] is defective — see D-12 — but the implementation itself is correct.)

### 9. Checkpoint restoration — **DEFECT**
- **Correctly restored**: `model` and `cpe` weights (encoder parameter order after `add_language` is preserved because `self.lang_film.w = new` updates `_parameters["w"]` in place in Python 3.7+ dict order, matching fresh `LowRankLanguageFiLM.__init__` on resume), `opt.load_state_dict`, schedule LR (recomputed from `step` at [acquire3.py:462-464]), `ema.shadow` (`ema_decay_at(step)` is stateless), `acq_sampler` (including `replay_languages` and `replay:<lg>` keys), and Python/CPU/CUDA/flow RNGs.
- **In-memory state NOT in checkpoint & restoration defects**:
  1. `clip_stats` ([acquire3.py:446]): lost on resume (D-13).
  2. `first_step` ([acquire3.py:441, 483]): resets to resumed `step`, logging every step `S+1..S+9` and resetting `clip_stats` each step.
  3. `history` ([acquire3.py:431, 506, 509]): lost on resume (see [ACQ3-SMOKE-HYBRIDB/results.json:15-35]: only step 6, missing steps 0 and 3), and **crashes with `IndexError` on `history[-1]`** if resumed at `step == last_step` (D-08).
  4. `t0` ([acquire3.py:393]): `elapsed_s` resets to 0.
  5. Provenance clobber & unvalidated CLI args ([acquire3.py:361-364, 392]): overwrites `config.json` with `parent.step = None` and `parent.mode = "resume"` (visible in [ACQ3-SMOKE-HYBRIDB/config.json:5-7]), and never checks resumed hyperparameters match `ck["config"]` (D-08).
  6. Eval-at-save interaction ([acquire3.py:432-438, 500-503]): `save(step)` runs before `evaluate(step)` (`eval_terms` restores RNGs), so a crash between `save(S)` and `evaluate(S)` permanently skips step `S`'s eval on resume; resuming from `checkpoint_000000.pt` re-runs `evaluate(0)` and duplicates step 0 in `progress.jsonl`.
  7. In [train3.py:33, 76-87]: `STATE["calls"]` and `STATE["clip"]` are not persisted; step labels in `train_terms.jsonl` restart from 1 on resume (D-06).

### 10. The numerical resume discrepancy — **NOT VERIFIABLE FROM BUNDLE** (evidence consistent with CUDA nondeterminism, but insufficient to rule out every restoration defect)
All five smoke attempts across `evidence_w1` and `evidence_w2`:

| Attempt | `resume_model` | `resume_cpe` | `resume_ema` | `rerun_model` | `rerun_cpe` | `rerun_ema` | `post_resume_loss` | `rerun_loss` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [HYBRID fail 11:26] | `7.45e-8` | `1.03e-6` | `9.09e-7` | — | — | — | — | — | FAILED |
| [HYBRID pass 11:46] | `5.96e-8` | `2.09e-7` | `1.19e-7` | `5.96e-8` | `2.78e-7` | `1.96e-7` | `0.0` | `2.98e-8` | COMPLETE |
| [FLAT fail 11:25] | `2.79e-7` | `7.15e-7` | `7.12e-7` | — | — | — | — | — | FAILED |
| [FLAT fail 11:31] | `3.85e-7` | `1.15e-6` | `1.15e-6` | `5.96e-8` | `1.19e-7` | `1.19e-7` | `5.96e-8` | `0.0` | FAILED |
| [FLAT pass] | `1.19e-7` | `6.58e-7` | `6.54e-7` | `1.49e-7` | `6.58e-7` | `6.54e-7` | `0.0` | `2.98e-8` | COMPLETE |

- **Evidence separating CUDA nondeterminism from missing state**:
  - In `FLAT fail 11:31` (the `9.6×` outlier), [FLATA] vs [FLATB] **already diverge at step 1** (`grad_norm_encoder`: `0.143754452467` vs `0.143754437566`, diff `1.49e-8`) — 2 steps **before** resume — while `FLATA` vs `FLATC` happened to match at steps 1–2 (`rerun = 1.19e-7`).
  - Conversely, in `HYBRID pass`, [HYBRIDA] vs [HYBRIDB] are **bit-identical through step 4 (across the step-3→4 resume boundary)**, and `resume < rerun` on `cpe` (`2.09e-7` vs `2.78e-7`) and `ema` (`1.19e-7` vs `1.96e-7`); in `FLAT pass`, `resume <= rerun` on all 3 groups. Backward passes through `index_add_`, `gather`, `scatter` (`assemble`), and `Conv1d` use non-deterministic fp32 `atomicAdd` on GB10 (sm_121), explaining `1e-7..1e-6` drift.
- **Why available evidence is NOT sufficient**: (1) `str(rng_flow)` was vacuous (D-01); (2) `optimizer["state"]` and `param_groups` were never compared; (3) `A` vs `B` at step 3 was never compared against step 6; (4) `n=1` rerun reference has 6× variance; (5) no CPU or deterministic-CUDA run was performed.
- **Exact settling experiments**:
  1. Single-threaded CPU run (`acquire3.main --device cpu`, `torch.set_num_threads(1)`, 6 vs 3+3): require exact `0.0` diff on `model`, `cpe`, `ema`, `optimizer["state"]`, and `torch.equal` on all RNG byte tensors.
  2. CUDA `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` (6 vs 3+3) to isolate non-deterministic ops.
  3. Immediate post-load state comparison (`B` right after load vs `checkpoint_000003.pt`) plus `K ≥ 5` straight reruns vs `K ≥ 5` resumes from the **same** `checkpoint_000003.pt`.

### 11. Is the CLOSE acceptance criterion (`< 1e-4`) scientifically justified? — **DEFECT**
**No.** In the smoke (`warmup=2`, `lr_backbone=1e-5`, `lr_encoder=2e-4`, `ema_decay=0.999`, 3 post-resume steps 4–6 where `lr_factor=1.0`, `ema_decay_at(4..6) = 5/14, 6/15, 7/16`):
- **Lost EMA restoration (`ema.shadow` re-init from live step-3 weights)**: at step 3, `|ema_3 - θ_3| ≤ 0.40 * lr` (`4e-6` backbone, `8e-5` encoder). Over steps 4–6, that error decays by `(5/14)*(6/15)*(7/16) = 0.0625` → **`~2.5e-7` backbone, `~5e-6` encoder** (`20×` below `1e-4`!). **UNDETECTED by `CLOSE`.**
- **Lost backbone Adam moments**: AdamW step size is bounded by `|Δθ| ≤ lr_backbone = 1e-5`; sign flips over 3 steps give `≤ 3 * 2e-5 = 6e-5 < 1e-4`. **UNDETECTED by `CLOSE`** (and under production `warmup=100`, even encoder moment loss gives `~2e-5 < 1e-4`).
- **Wrong LR schedule step**: restarting warmup (`0.5×` at step 4) or 2× wrong backbone LR gives `5e-6..3e-5 < 1e-4` backbone and `~1e-4` borderline encoder. **UNDETECTED by `CLOSE`.**
- **Lost `_skip_rng` restoration**: `str(rng_flow)` is vacuous (D-01), `flow_distill` is only ~1.3% of loss (`0.005`), moving weights by `< 1e-4`, and `resume_close` ([run_acq3_smoke.sh:74-75]) **does not even check `post_resume_loss_max_abs_diff`**! **UNDETECTED by `CLOSE`.**
- **Strict, non-flaky replacement**:
  1. Mandatory **CPU bit-exact (`== 0.0`)** resume gate in unit/CI tests on `acquire3.main` covering `model`, `cpe`, `ema`, `optimizer["state"]`, `param_groups`, `torch.equal` on `rng_cpu`/`rng_flow`, and `rng_python`/`acq_sampler`.
  2. On GPU smoke: **remove `resume_close` completely**; fix `rng_equal` to `torch.equal` on `rng_flow` and non-empty `rng_cuda`; add `optimizer["state"]` (`step` exact, `exp_avg`/`exp_avg_sq` diff) and `param_groups` checks; run `K = 3` straight reruns (`A, C1, C2`) to bound rerun noise `R_g = max_{i<j} diff_g` per group `g`, and require `resume_diff_g <= max(5 * R_g, 5e-7)` **AND** `resume_diff_model < 5e-7` (`0.05 * lr_backbone`), `resume_diff_cpe < 1e-5` (`0.05 * lr_encoder`), `resume_diff_ema < 2e-6` (or test resume at step `≥ 12` / assert `ema.shadow` directly after load), plus `post_resume_loss_max_abs_diff <= max(5 * R_loss, 1e-6)` across all terms (`flow`, `eos`, `twin`, `anchor_z`, `anchor_eos`).

### 12. Queue recovery, dependencies, fail-closed behaviour — **DEFECT** (`qrecover.py`, `start_worker.sh`, `cache_guard.sh`, `auto_retry.sh`, `SOURCES.sha256` **NOT VERIFIABLE FROM BUNDLE**)
- **`queue_worker.py` (`depends`, `allow_dependency_status`)** ([queue_worker.py:392-397]): checks only `missing` dependencies; if a dependency is in a **terminal** disallowed status (`FAILED`, `BLOCKED`, etc.), `admission()` executes `continue` and leaves the dependent `PENDING` forever instead of transitioning it to `BLOCKED` (unlike `requires` at L367-L378). Also `DEFAULT_ALLOW` (L52) includes `FAIL`/`INCONCLUSIVE`.
- **`serial_gate.py`** ([serial_gate.py:31-55]): `release_next()` releases entries without checking whether their `depends` are satisfied; combined with `queue_worker.py`'s zombie-`PENDING` bug, a released entry behind a failed dep keeps `busy() == True` forever (stalled worker 2 11:27–11:56 UTC in [serial_gate_dgx2.log:13-15]). Also has no singleton flock, ignores non-gated runnable `PENDING` entries across lanes, and races with [power_recover.sh] on reboot ([crontab_worker2.txt:1-2]: workers start at +90s, gate at +150s).
- **`qretry.py`** ([qretry.py:17-27]): caps at 2 retries, **but** allows retrying `HELD` entries (can unhold AUDIT-held R10 arms!), fails to clear `held_reason`/`blocked_reason`/`preflight_rc`/`killed`/`gate` (retrying a gated entry while another lane runs causes concurrent GPU jobs), and leaves partial `--out` dirs behind.
- **`rewire_smoke_hybrid2_20261210.py`** ([rewire_smoke_hybrid2_20261210.py:22-34]): `json.dump(q, open(tmp, "w"), ...); os.replace(tmp, path)` omits `close`/`flush`/`fsync` (queue truncation risk); rewires `BLOCKED` entries without resetting `status` to `PENDING`; misses `ACQ3-SMOKE-HYBRIDC`; drops optional fields like `env`/`requires`/`expect`.
- **`power_recover.sh` & mid-job power cut** ([power_recover.sh:16-22], [acquire3.py:203, 408]): restarting an interrupted training job without `--resume` passes preflight (`test ! -e .../results.json`), appends duplicate rows to `progress.jsonl`/`train_telemetry.jsonl`, and skips overwriting any existing `checkpoint_000500.pt` (D-07). Also `auto_retry.sh` has no `pgrep` guard in `power_recover.sh`.
- **Preflights, partial outputs, `wait_files.sh`**:
  - Zero R9d/R10 entries define `expect`/`requires`/`source_identity` (all run `UNVERIFIED`).
  - Smoke preflights omit `HYBRIDC` ([entries_worker1_R9d_R10.json:111]) and `FLAT1B`/`FLAT1C` ([L235]).
  - [wait_files.sh:7-10] accepts any non-empty file (`-s`), failing open on `SCORING_FAILED`/`FAILED` peer `results.json` (D-04); consumes up to 28,800s of the 43,200s job timeout in 300s sleeps; exits 0 vacuously if given 0 file args.
  - [run_acq_eval.sh:46-49] checks only `os.path.exists` (not non-empty/valid JSON) for `host_readout.json` and `preserve/recognition.json`; [acquire3.py:392, 420, 508] writes JSON files non-atomically.

### 13. R10 arms as configured — **DEFECT** (and historical `A0K` CLI flags **NOT VERIFIABLE FROM BUNDLE**)
Comparing [entries_worker1_R9d_R10.json:241, 319] + [run_acq3_train.sh] against R2 `acquire.py` and `r2_A4K_hybrid_1000.config` in [checkpoint_schemas.json]:
- **R3 default changes vs R2**: `--parent-weights` (`raw` → `ema`), `--flow-batch-multiplier` (`4` → `1`), `--selective-layers` (`0-3,8-15` → `""`), `--recipe` (`acq` → `acq3`). Both `R10-FLAT-A4K-TRAIN` and `R10-FLAT-A0-TRAIN` **explicitly pass** `--parent-weights ema --flow-batch-multiplier 4`, avoiding the first two default changes (warning: later C1–C6 commands omitting `--flow-batch-multiplier` will silently get `1`).
- **Unintended / undeclared differences in `R10-FLAT-A4K-TRAIN`**:
  1. **1.24–1.33× contrast margin & gradient weight shift** (D-10): `flow_diag_frames` omits `p_equal = 0.75` (and `exp(0.075)`), so `--twin-margin 0.05 --twin-weight 1.0` is stronger/tighter than R2 A4K's skip-step margin.
  2. **`_skip_rng` cadence halved**: R2 advanced `_skip_rng` twice/step (main + contrast); R3 advances it once/step (main only), changing which training steps compute `flow_distill`.
  3. **Untested execution path**: `--scope joint` has never been GPU smoke-tested under `acquire3.py`.
  4. **Fail-open launch gate**: `wait_files.sh` does not verify peer gate `"status": "COMPLETE"` (D-04).
- **`R10-FLAT-A0-TRAIN`**: with `--donor-share 0 --batch-size 4 --scope joint --flow-batch-multiplier 4 --parent-weights ema`, `use_contrast`, `use_anchor`, `history_noise`, and `vd_rows` are all off, and `draw("donor", ..., 0)` consumes no RNG, so the **trainer code path** truly differs from R2 `acquire.py` (with identical flags) in the fixed `w_s_t = 0.0` only — **however**, historical `A0K`'s exact R2 command line is not in the bundle (cannot verify whether `A0K` matched `--parent-weights ema --flow-batch-multiplier 4 --batch-size 4`), `--donor-share 0` has never been smoke-tested on GPU, and `R10-FLAT-A0` has no `-EVAL-EMA` entry (asymmetric vs `R10-FLAT-A4K`).

---

## 3. Defects

### Summary Table (sorted by severity)

| ID | Severity | Class | Status | Location | Summary |
|---|---|---|---|---|---|
| **D-01** | HIGH | TEST-HARNESS / check | CONFIRMED | [run_acq3_smoke.sh:39-40] | `str(rng_flow)` comparison is always `True` due to `...` truncation; empty `rng_cuda` vacuously passes `all(zip(...))` |
| **D-02** | HIGH | TEST-HARNESS / check | CONFIRMED | [run_acq3_smoke.sh:74-76] | `resume_close` (`<1e-4`, no loss/optimizer check) lets missing EMA, backbone Adam, LR, and `_skip_rng` restoration pass |
| **D-03** | HIGH | TEST-HARNESS / check | CONFIRMED | [run_acq3_smoke.sh:59-80] | Smoke passes with `w_s_t=0.0675` frozen, anchor/twin/history-noise inactive, or leaked grads; never tests R10 `--scope joint` / `--donor-share 0` |
| **D-04** | HIGH | QUEUE / ops | CONFIRMED | [wait_files.sh:7], [entries_worker1_R9d_R10.json:241,319] | `wait_files.sh` checks only `-s`, launching R10 even when peer gate `results.json` has `SCORING_FAILED`/`FAILED` |
| **D-05** | HIGH | QUEUE / ops | CONFIRMED | [queue_worker.py:396], [serial_gate.py:31-55], [crontab_worker2.txt:1-2] | Dependents of `FAILED` entries stay `PENDING` forever; `serial_gate.py` releases them and deadlocks the machine; reboot race (90s vs 150s) |
| **D-06** | HIGH | TRAINER | CONFIRMED | [train3.py:51-94], [train.py:397-398] | `train3.py` leaks R2 `w_s_t` into `ema` on `--init-from`, crashes on `--resume <R2>`, resets `calls` on resume, logs post-clip norms vs pre-clip docstring, overwrites `terms` under `--accum>1` |
| **D-07** | HIGH | TRAINER / QUEUE | CONFIRMED | [acquire3.py:203,408,427,498], [entries_worker1_R9d_R10.json:266,334] | Mid-job power cut + restart without `--resume` duplicates logs and mixes stale `checkpoint_000500.pt` with new `checkpoint_001000.pt` |
| **D-08** | HIGH | TRAINER | CONFIRMED | [acquire3.py:352-365,392,505-509] | Resume crashes (`history[-1]` `IndexError`) if `step==last_step`; clobbers `config.json`/`parent.step`; skips resume arg/parent validation; prints `"COMPLETE"` on `--stop-at` |
| **D-09** | MEDIUM | TRAINER | CONFIRMED | [acquire3.py:287-298,447] | Refuses `--parent` that already registered `donor_language` (blocks C5 `R3-CONS`); silent anchor no-op under `--donor-share 1.0` |
| **D-10** | MEDIUM | TRAINER | CONFIRMED | [objective3.py:109-145,168-173,202-208] | 1.24–1.33× contrast scale shift vs R2 (`p_equal=0.75` dropped); `twin_emb` uses `batch["pack"]["lengths"]`; latent backbone-dropout desync if `flow_lm` dropout > 0 |
| **D-11** | MEDIUM | QUEUE / ops | CONFIRMED | [qretry.py:17-27], [rewire_smoke_hybrid2_20261210.py:22-34], [entries_worker1_R9d_R10.json:111,235] | `qretry.py` unholds `HELD` & keeps `gate`/stale error fields; `rewire` omits `close/fsync` before `os.replace`, leaves `BLOCKED` stuck, misses `HYBRIDC`; smoke preflights omit `B`/`C` dirs |
| **D-12** | MEDIUM | TEST-HARNESS / check | CONFIRMED | [test_objective3.py:84,130-137,231-240] | `test_history_noise_*` never asserts clean targets; `test_flow_loss_gets_no_gradient_*` never calls `.backward()`; toy `Flow` calls 1-arg `w_s_t` |
| **D-13** | LOW | TRAINER / ops | CONFIRMED | [acquire3.py:50-51,181,446,508], [retro_terms.py:84], [run_acq3_train.sh:11] | `MODULES` omits `bos_before_voice`; `eval_terms` hardcodes `eos_weight=0.1`; `ClipStats` not checkpointed; non-atomic JSON writes; `retro_terms` crashes on `@ema` with `ema=None`; `run_acq3_train.sh` breaks on `--resume=PATH` |

---

### Per-Defect Detail Blocks

#### D-01 — Vacuous `rng_flow` and `rng_cuda` equality checks in smoke script
- **Severity / Class / Status**: HIGH / **TEST-HARNESS / check defect** / CONFIRMED
- **Location**: [r3/v3/run_acq3_smoke.sh:39-40]
- **Failing scenario**: `torch.Generator.get_state()` returns a 5056-byte `uint8` tensor whose first 3 and last 3 bytes are `0` at every step (confirmed in [checkpoint_schemas.json]: steps 3, 6, 1000, and 8000 all stringify to `"tensor([0, 0, 0,  ..., 0, 0, 0], dtype=torch.uint8)"`). `str(x["rng_flow"]) == str(y["rng_flow"])` always returns `True`, even if `set_flow_rng_state` is deleted. Similarly, `zip(x.get("rng_cuda") or [], y.get("rng_cuda") or [])` returns `True` if either list is `None`/`[]` or of different length.
- **Minimal reproducer**:
```python
g1 = torch.Generator().manual_seed(0)
s0 = g1.get_state()
torch.rand((), generator=g1)
s1 = g1.get_state()
assert not torch.equal(s0, s1)
assert str(s0) == str(s1)  # True! Both print "tensor([0, 0, 0,  ..., 0, 0, 0], dtype=torch.uint8)"
```
- **Proposed correction**:
```diff
-rng_equal = lambda x, y: bool((x["rng_cpu"] == y["rng_cpu"]).all()) and x["rng_python"] == y["rng_python"] and str(x.get("rng_flow")) == str(y.get("rng_flow")) \
-    and all(bool((u == v).all()) for u, v in zip(x.get("rng_cuda") or [], y.get("rng_cuda") or [])) and x.get("completed_passes") == y.get("completed_passes") and str(x.get("acq_sampler")) == str(y.get("acq_sampler"))
+def rng_equal(x, y):
+    rfx, rfy = x.get("rng_flow"), y.get("rng_flow")
+    rcx, rcy = x.get("rng_cuda") or [], y.get("rng_cuda") or []
+    return (torch.equal(x["rng_cpu"], y["rng_cpu"]) and x["rng_python"] == y["rng_python"]
+            and (rfx is not None and rfy is not None and torch.equal(rfx, rfy))
+            and len(rcx) == len(rcy) > 0 and all(torch.equal(u, v) for u, v in zip(rcx, rcy))
+            and x.get("completed_passes") == y.get("completed_passes") and x.get("acq_sampler") == y.get("acq_sampler"))
```
- **Regression test**: `test_smoke_rng_equal_rejects_diverged_flow_rng_and_empty_cuda`: construct two mock checkpoints differing only by 1 draw on `torch.Generator().manual_seed(0)`; assert `rng_equal(a, b) is False`. Also pass `rng_cuda=[]` on one checkpoint; assert `rng_equal(a, b) is False`.

#### D-02 — Overly loose `resume_close` (`< 1e-4`) OR-branch with no loss or optimizer check
- **Severity / Class / Status**: HIGH / **TEST-HARNESS / check defect** / CONFIRMED
- **Location**: [r3/v3/run_acq3_smoke.sh:74-76]
- **Failing scenario**: Deleting EMA restoration (`acquire3.py:359-360`) yields step-6 `resume_ema_max_abs_diff ≈ 5e-6 < 1e-4`. Deleting backbone Adam moment restoration yields `resume_model_max_abs_diff ≤ 6e-5 < 1e-4`. Deleting `_skip_rng` restoration (paired with D-01) leaves `rng_equal == True` and `resume_close` never checks `post_resume_loss_max_abs_diff` (`~0.005`). All three pass `ok`.
- **Minimal reproducer**:
```python
# Comment out acquire3.py:359-360 (ema.shadow restore), run run_acq3_smoke.sh:
# At step 3: |ema_3 - theta_3| <= 0.4 * 2e-4 = 8e-5; after steps 4..6 (d=5/14, 6/15, 7/16):
# residual = 0.0625 * 8e-5 = 5.0e-6 < 1e-4 -> checks["resume_close"] == True -> status == "COMPLETE"
```
- **Proposed correction**:
```diff
-checks["resume_close"] = (checks["resume_generators_and_sampler_equal"]
-                          and all(checks[f"resume_{k}_max_abs_diff"] < 1e-4 for k in parts))
-ok = ((checks["resume_exact"] or checks["resume_close"] or checks["resume_equals_rerun"])
+opt_diff = lambda x, y: max(
+    [float((x["state"][i][k].double() - y["state"][i][k].double()).abs().max())
+     for i in x["state"] for k in ("exp_avg", "exp_avg_sq")] or [0.0])
+checks["resume_opt_max_abs_diff"] = opt_diff(a["optimizer"], b["optimizer"])
+checks["rerun_opt_max_abs_diff"] = opt_diff(a["optimizer"], c["optimizer"])
+checks["resume_opt_steps_equal"] = (
+    {i: int(s["step"]) for i, s in a["optimizer"]["state"].items()}
+    == {i: int(s["step"]) for i, s in b["optimizer"]["state"].items()}
+    and a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"])
+checks["resume_within_lr_cap"] = (
+    checks["resume_model_max_abs_diff"] < 5e-7
+    and checks["resume_cpe_max_abs_diff"] < 1e-5
+    and checks["resume_ema_max_abs_diff"] < 2e-6)
+ok = ((checks["resume_exact"] or (checks["resume_equals_rerun"] and checks["resume_within_lr_cap"]))
+      and checks["resume_opt_steps_equal"]
+      and checks["resume_opt_max_abs_diff"] <= 5 * max(checks["rerun_opt_max_abs_diff"], 1e-7)
```
- **Regression test**: `test_smoke_checker_rejects_lost_ema_and_lost_optimizer_moments`: run `acquire3.main` on CPU (6 vs 3+3) with (a) `ema.shadow` restore skipped and (b) backbone `opt` state cleared on resume; assert the smoke evaluator returns `status == "FAILED"` in both cases.

#### D-03 — GPU smoke passes while corrected paths are inactive and omits R10's actual configs
- **Severity / Class / Status**: HIGH / **TEST-HARNESS / check defect** / CONFIRMED
- **Location**: [r3/v3/run_acq3_smoke.sh:18-26, 59-80]
- **Failing scenario**: (a) If `fix_flow_weight` merely froze `w_s_t` (`requires_grad_(False)`) at `0.0675` without replacing `forward` by `0.0`, `loss_weight_in_ema == []`, `loss_weight_changed_vs_loaded_parent == 0`, and `"flow_objective" not in groups_with_gradient` all pass; (b) if `anchor_z`/`anchor_eos` stayed `0.0` at step 6, `twin_frames == 1.0`, `twin_dropped_voice == 0`, or `history_noise` were ignored, `telemetry_missing == []` still passes; (c) `"flow_net" in groups_with_gradient` allows frozen layers to leak gradients; (d) R10 bridge runs `--scope joint` (`R10-FLAT-A4K`) and `--scope joint --donor-share 0 --batch-size 4` (`R10-FLAT-A0`), neither of which is exercised by the smoke.
- **Minimal reproducer**:
```python
# In objective3.py: replace FixedLogVar.forward with `return self._orig(input, *rest)` (frozen at 0.0675),
# and set frame_frac=0.0, voice_dropout=0.0 in contrast_terms3, history_noise=0.0 in native_loss3.
# run_acq3_smoke.sh still outputs status == "COMPLETE" (exit 0).
```
- **Proposed correction**:
```diff
-ok = ((checks["resume_exact"] or checks["resume_close"] or checks["resume_equals_rerun"])
+last = tel[-1]
+exp_flow = 0.75 * last["flow_diag"] + (0.0 if last["flow_distill"] is None else 1.0 * last["flow_distill"])
+checks["fixed_weight_flow_identity_err"] = abs(last["flow"] - exp_flow)
+checks["anchor_active"] = (tel[0]["anchor_z"] == 0.0 and tel[0]["anchor_eos"] == 0.0
+                           and last["anchor_z"] > 0.0 and last["anchor_eos"] > 0.0)
+checks["twin_active_and_local"] = (0.0 < last["twin_frames"] < 0.5
+                                   and sum(t["twin_dropped_voice"] for t in tel) > 0)
+ok = ((checks["resume_exact"] or checks["resume_equals_rerun"])
+      and checks["fixed_weight_flow_identity_err"] < 1e-5
+      and checks["anchor_active"] and checks["twin_active_and_local"]
       and not checks["loss_weight_in_ema"] and checks["loss_weight_changed_vs_loaded_parent"] == 0 and not checks["telemetry_missing"]
-      and "flow_objective" not in checks["groups_with_gradient"] and "flow_net" in checks["groups_with_gradient"]
+      and set(checks["groups_with_gradient"]) == set(checks["trainable_by_group"])
       and set(checks["trainable_by_group"]) == {"flow_net", "layer_00", "layer_01", "layer_23", "out_eos", "upb_encoder"})
```
Also add a 2-step smoke case for `--scope joint` and `--scope joint --donor-share 0 --batch-size 4`.
- **Regression test**: `test_smoke_checker_rejects_frozen_nonzero_logvar_and_inactive_terms`: feed smoke evaluator synthetic telemetry with `flow = 0.75 * flow_diag * exp(0.0675) - 0.0675`, or `anchor_z = 0.0` at step 6, or `twin_frames = 1.0`, or extra `layer_02` in `groups_with_gradient`; assert `status == "FAILED"` in every case.

#### D-04 — `wait_files.sh` fails OPEN on failed peer gate jobs
- **Severity / Class / Status**: HIGH / **QUEUE / ops defect** / CONFIRMED
- **Location**: [r3/v3/wait_files.sh:7], [entries_worker1_R9d_R10.json:241, 319]
- **Failing scenario**: Peer job `R9c-ACQ-FLAT-A0C-EVAL` fails scoring and writes `{"status": "SCORING_FAILED", ...}` ([run_acq_eval.sh:47]). `peer_sync.sh` rsyncs it. `wait_files.sh` sees `[[ -s "$f" ]]` is true, exits 0, and immediately starts `R10-FLAT-A4K-TRAIN` despite the failed G0 gate. Also exits 0 if 0 files are passed.
- **Minimal reproducer**:
```bash
echo '{"status":"SCORING_FAILED"}' > /tmp/fake_results.json
bash r3/v3/wait_files.sh 5 /tmp/fake_results.json  # exits 0!
```
- **Proposed correction**:
```diff
-T=${1:?}; shift; t0=$(date +%s)
+T=${1:?}; shift; (( $# > 0 )) || { echo "no files listed" >&2; exit 2; }; t0=$(date +%s)
 while true; do
-  missing=0; for f in "$@"; do [[ -s "$f" ]] || missing=$((missing + 1)); done
+  missing=0
+  for f in "$@"; do
+    if [[ ! -s "$f" ]]; then missing=$((missing + 1)); continue; fi
+    st=$(jq -r '.status // empty' "$f" 2>/dev/null || true)
+    case "$st" in
+      COMPLETE|PASS|SMOKE_OK|INTEGRITY_OK) ;;
+      "") missing=$((missing + 1)) ;;
+      *) echo "gate file $f failed with status=$st" >&2; exit 8 ;;
+    esac
+  done
   (( missing == 0 )) && exit 0
```
- **Regression test**: `test_wait_files_fails_closed_on_failed_result_json`: create a JSON file with `{"status": "SCORING_FAILED"}`, invoke `wait_files.sh 5 <file>`, assert exit code `8` (and exit code `2` with no file args, exit code `0` on `{"status": "COMPLETE"}`).

#### D-05 — Terminal failed dependencies leave dependents `PENDING` forever and stall `serial_gate.py`
- **Severity / Class / Status**: HIGH / **QUEUE / ops defect** / CONFIRMED
- **Location**: [evidence_w1/queue/queue_worker.py:392-397], [r3/ops/serial_gate.py:31-55], [evidence_w2/crontab_worker2.txt:1-2]
- **Failing scenario**: Observed in production on worker 2 ([serial_gate_dgx2.log:13-15]): `R9d-ACQ3-SMOKE-FLAT` ended `FAILED`; `serial_gate.py` released its dependent `R9d-RETRO-FLAT` (`status="PENDING"`, `gate="released_by_gate:SERIAL"`); `queue_worker.py:396` neither ran nor blocked `R9d-RETRO-FLAT`, so `serial_gate.py:busy()` returned `True` indefinitely and stalled all 15 independent queued jobs. Additionally, `serial_gate.py` has no singleton lock and starts 60s after `power_recover.sh` on reboot, allowing concurrent GPU jobs across lanes.
- **Minimal reproducer**:
```python
q = [{"id": "A", "status": "FAILED"},
     {"id": "B", "status": "PENDING", "depends": ["A"], "allow_dependency_status": ["PASS"], "gate": "released_by_gate:SERIAL"},
     {"id": "C", "status": "HELD", "held_reason": "SERIAL"}]
entry, blocked = queue_worker.admission(q)
assert entry is None and blocked == []  # B stays PENDING forever -> serial_gate.busy() == True forever!
```
- **Proposed correction**:
```diff
--- a/evidence_w1/queue/queue_worker.py
+++ b/evidence_w1/queue/queue_worker.py
@@ -393,6 +393,10 @@ def admission(queue):
         missing = [d for d in deps if d not in statuses]
         if missing:
             blocked.append((entry, f"dependency {missing} does not exist in this queue")); continue
-        if not all(statuses.get(d) in set(entry.get("allow_dependency_status", DEFAULT_ALLOW)) for d in deps):
+        allow = set(entry.get("allow_dependency_status", DEFAULT_ALLOW))
+        failed_deps = [f"{d}={statuses[d]}" for d in deps if statuses[d] in TERMINAL and statuses[d] not in allow]
+        if failed_deps:
+            blocked.append((entry, f"dependency terminal and disallowed: {failed_deps}")); continue
+        if not all(statuses.get(d) in allow for d in deps):
             continue
--- a/r3/ops/serial_gate.py
+++ b/r3/ops/serial_gate.py
@@ -44,6 +44,9 @@ def release_next() -> str | None:
             fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
             q = load(path)
+            statuses = {x["id"]: x.get("status", "PENDING") for x in q}
             for e in q:
                 if e["id"] == eid and e["status"] == "HELD" and e.get("held_reason") == tag:
+                    allow = set(e.get("allow_dependency_status", ["PASS"]))
+                    if not all(statuses.get(d) in allow for d in e.get("depends", [])):
+                        break
                     e["status"], e["gate"] = "PENDING", released_marker
```
(Also add a non-blocking singleton flock on `ORDER.json.lock` in `serial_gate.py`.)
- **Regression test**: `test_serial_gate_skips_unsatisfied_dependents_and_worker_blocks_failed_dep`: queue with `A=FAILED`, `B=HELD(SERIAL, depends=[A])`, `C=HELD(SERIAL)`; assert `serial_gate` releases `C` (not `B`), and if `B` is `PENDING`, `queue_worker.admission` returns `B` in `blocked`.

#### D-06 — `train3.py` leaks R2 `w_s_t` into `ema` on `--init-from`, breaks resume/accum/clip telemetry
- **Severity / Class / Status**: HIGH / **TRAINER defect** / CONFIRMED
- **Location**: [r3/upbn/train3.py:33, 48, 51-94], [r2/upbn/train.py:387-398]
- **Failing scenario**: (1) Running `train3.py --init-from <W2_R2_ckpt.pt>` triggers `train.py:397-398`, replacing `ema.shadow` with all 310 keys of `ck["ema"]`, including all 8 `model.flow.w_s_t.*` tensors, which are written into every saved R3 checkpoint's `ema`; (2) `--resume` restarts `STATE["calls"]` at `0`, mislabeling all post-resume steps in `train_terms.jsonl` (`1..10, 50`); (3) `grad_report` runs *after* `clip_grad_norm_` contrary to docstring (`:11-12` "before clipping"); (4) `--accum > 1` overwrites `STATE["terms"]` per micro-batch instead of averaging; (5) `revision3.json` records `abs_max_before = 0.0` before loading `--init-from`; (6) `finally` omits restoring `T.native_loss`; (7) `--out=PATH` or `--help` crashes at `argv.index("--out")`.
- **Minimal reproducer**:
```python
# In train3.py with --init-from W2-HYBRID/checkpoint_008000.pt:
# ema = EMA(named, 0.999)  # 302 keys, no w_s_t
# train.py:398: ema.shadow = {k: v.to(device).float() for k, v in ck["ema"].items()}  # 310 keys!
assert any("w_s_t" in k for k in ema.shadow)  # True -> leaked into R3 checkpoint!
```
- **Proposed correction**: Filter `ema.shadow` via a wrapped `T.EMA` (or monkeypatch `torch.load` to strip `model.flow.w_s_t.*` from `ck["ema"]` and read initial `step` into `STATE["calls"]`), capture pre-clip `grad_report` *before* calling `original_clip`, accumulate micro-batch terms, and restore `T.native_loss`:
```diff
--- a/r3/upbn/train3.py
+++ b/r3/upbn/train3.py
@@ -45,11 +45,21 @@ def pop_option(argv: list[str], name: str, default: float) -> float:
 def main() -> int:
     argv = sys.argv
     STATE["noise"] = pop_option(argv, "--history-noise", 0.0)
     STATE["out"] = Path(argv[argv.index("--out") + 1])
-    original_make, original_clip = T.make_model, torch.nn.utils.clip_grad_norm_
+    original_make, original_loss, original_clip, original_load = (
+        T.make_model, T.native_loss, torch.nn.utils.clip_grad_norm_, torch.load)
+
+    def load_clean(*args, **kw):
+        ck = original_load(*args, **kw)
+        if isinstance(ck, dict) and isinstance(ck.get("ema"), dict):
+            ck["ema"] = {k: v for k, v in ck["ema"].items() if "w_s_t" not in k}
+        if isinstance(ck, dict) and "--resume" in argv and "step" in ck:
+            STATE["calls"] = int(ck["step"])
+        return ck
@@ -71,7 +81,9 @@ def main() -> int:
     def clip_grad_norm_(parameters, max_norm, *args, **kw):
         params = list(parameters)
-        norm = original_clip(params, max_norm, *args, **kw)
         ids = {id(p) for p in params}
         is_backbone = STATE["model"] is not None and any(id(p) in ids for p in STATE["model"].parameters())
+        if is_backbone and ((STATE["calls"] + 1) % 50 == 0 or STATE["calls"] < 10):
+            named = {f"model.{k}": p for k, p in STATE["model"].named_parameters() if p.requires_grad} | (STATE["enc_params"] or {})
+            STATE["pre_clip"] = O.grad_report(named)
+        norm = original_clip(params, max_norm, *args, **kw)
@@ -89,9 +101,9 @@ def main() -> int:
-    T.make_model, T.native_loss, torch.nn.utils.clip_grad_norm_ = make_model, native_loss, clip_grad_norm_
+    T.make_model, T.native_loss, torch.nn.utils.clip_grad_norm_, torch.load = make_model, native_loss, clip_grad_norm_, load_clean
     try:
         return T.main()
     finally:
-        T.make_model, torch.nn.utils.clip_grad_norm_ = original_make, original_clip
+        T.make_model, T.native_loss, torch.nn.utils.clip_grad_norm_, torch.load = original_make, original_loss, original_clip, original_load
```
- **Regression test**: `test_train3_init_from_r2_strips_w_s_t_from_ema_and_preserves_resume_step`: run `train3.main` on CPU with toy `make_model` and an R2 checkpoint containing `model.flow.w_s_t.6.bias` in `ema`; assert saved R3 checkpoint has no `"w_s_t"` in `ema`, and resuming from step 3 logs step `4` (not `1`) in `train_terms.jsonl`.

#### D-07 — Non-fail-closed restart after mid-job crash/power cut corrupts logs and mixes checkpoints
- **Severity / Class / Status**: HIGH / **TRAINER + QUEUE defect** / CONFIRMED
- **Location**: [r3/upbn/acquire3.py:203-204, 408-409, 427, 498], [entries_worker1_R9d_R10.json:266, 334]
- **Failing scenario**: Power cuts at step 700 of `R10-FLAT-A4K-TRAIN` (after `checkpoint_000500.pt`, `config.json`, `progress.jsonl`, and `train_telemetry.jsonl` exist, before `results.json`). `power_recover.sh` requeues the entry as `PENDING` without `--resume`. Preflight checks only `test ! -e .../results.json` (passes); `acquire3.py:203` checks only `results.json` (passes); `acquire3.py` appends duplicate step 0..700 rows to `progress.jsonl`/`train_telemetry.jsonl`, and at step 500 `save(500)` hits `if path.exists(): return` ([L408]), leaving the crashed run's `checkpoint_000500.pt` next to the new run's `checkpoint_001000.pt`.
- **Minimal reproducer**:
```python
# Run acquire3.main with --out /tmp/d --steps 6 --save-every 3,6 and kill after step 4.
# Re-run identical command without --resume:
# -> progress.jsonl now has two step-0 lines; checkpoint_000003.pt is from killed run, checkpoint_000006.pt from new run.
```
- **Proposed correction**:
```diff
--- a/r3/upbn/acquire3.py
+++ b/r3/upbn/acquire3.py
@@ -200,8 +200,10 @@ def main(argv=None) -> int:
     a = parse(argv)
     device = torch.device(a.device)
+    if not a.resume and a.out.exists() and any(a.out.iterdir()):
+        raise SystemExit(f"refusing to write fresh run into non-empty directory: {a.out}")
     a.out.mkdir(parents=True, exist_ok=True)
-    if (a.out / "results.json").exists() and not a.resume:
-        raise SystemExit(f"refusing to write into a finished run directory: {a.out}")
```
And change R10 preflights from `test ! -e .../train/results.json` to `test ! -e .../train`.
- **Regression test**: `test_fresh_run_refuses_nonempty_partial_out_dir`: create `tmp_path / "train_telemetry.jsonl"` without `results.json`; call `acquire3.main` without `--resume`; assert `SystemExit`.

#### D-08 — Resume crash on `step == last_step`, provenance clobber, unvalidated resume args, misleading stdout
- **Severity / Class / Status**: HIGH / **TRAINER defect** / CONFIRMED
- **Location**: [r3/upbn/acquire3.py:352-365, 392, 505-509]
- **Failing scenario**: (1) Resuming a checkpoint already at `last_step` (`step == last_step`) skips the `while` loop so `history == []`, crashing at `history[-1]` (`IndexError`) on L509; (2) `--stop-at 3` writes `"status": "STOPPED"` to `results.json` (L505) but prints `"status": "COMPLETE"` to stdout (L509); (3) resuming overwrites `config.json` with `parent.step = None`, `parent.mode = "resume"` (destroying original fork step/provenance, seen in [ACQ3-SMOKE-HYBRIDB/config.json:5-7]) and drops pre-resume evals from `results.json["history"]`; (4) resuming with a mismatched `--parent` or `--parent-weights` silently anchors to the wrong teacher without error.
- **Minimal reproducer**:
```python
# Run acquire3.main with --resume checkpoint_000006.pt --steps 6 ->
# while step < last_step: (6 < 6 is False) -> history = [] -> L509 history[-1] raises IndexError!
```
- **Proposed correction**:
```diff
--- a/r3/upbn/acquire3.py
+++ b/r3/upbn/acquire3.py
@@ -351,6 +351,10 @@ def main(argv=None) -> int:
     sampler = {"donor": [[], 0, 0], "replay": [[], 0, 0], "contrast": [[], 0, 0]}
     if a.resume:
+        orig_parent = ck.get("parent") or {}
+        if orig_parent.get("sha256") and parent_sha != orig_parent["sha256"]:
+            raise SystemExit("resume --parent sha256 differs from checkpoint's original parent")
+        if orig_parent.get("weights") and a.parent_weights != orig_parent["weights"]:
+            raise SystemExit("resume --parent-weights differs from checkpoint's original parent_weights")
         opt.load_state_dict(ck["optimizer"])
@@ -361,3 +365,3 @@ def main(argv=None) -> int:
-    parent = {"path": str(a.parent), "sha256": parent_sha, "step": int(ck["step"]) if not a.resume else None,
+    parent = ck["parent"] if a.resume and ck.get("parent") else {"path": str(a.parent), "sha256": parent_sha, "step": int(ck["step"]),
               "weights": a.parent_weights, "mode": "resume" if a.resume else "donor_admission_fork",
               "arm": ck["cpe_config"]["arm"]}
@@ -505,5 +509,5 @@ def main(argv=None) -> int:
     result = {"schema": "upb-native-acquisition-result/3", "status": "COMPLETE" if step == a.steps else "STOPPED",
               "steps": step, "scope": a.scope, "elapsed_s": time.time() - t0, "parent": parent, "history": history,
               "config": config, "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt")}
     (a.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
-    print(json.dumps({"status": "COMPLETE", "scope": a.scope, "steps": step, "last": history[-1]}, indent=2))
+    print(json.dumps({"status": result["status"], "scope": a.scope, "steps": step, "last": history[-1] if history else None}, indent=2))
```
- **Regression test**: `test_resume_at_last_step_does_not_crash_and_preserves_parent_provenance`: resume from `checkpoint_000006.pt` with `--steps 6` (assert exit 0, `parent["step"] == 8000` preserved) and resume with a wrong `--parent` (assert `SystemExit`).

#### D-09 — Cannot fork from a `kab`-registered checkpoint (blocks Stage C5 `R3-CONS`); silent anchor no-op at `--donor-share 1.0`
- **Severity / Class / Status**: MEDIUM / **TRAINER defect** / CONFIRMED
- **Location**: [r3/upbn/acquire3.py:287-289, 298, 447]
- **Failing scenario**: Stage C5 (`R3-CONS`, [CORRECTED_CAMPAIGN.md:82]) starts a fresh 500-step consolidation run from the best C2–C3 checkpoint (which already has `"kab"` in `enc.cfg.languages`) with `--anchor-z-weight > 0`. Both L287 (`SystemExit: kab is already a language of the parent`) and L298 (`ValueError: language 'kab' already registered`) fail. Separately, `--donor-share 1.0 --anchor-z-weight 0.5` allocates the full teacher GPU copy and silently anchors 0 rows.
- **Minimal reproducer**:
```python
# acquire3.main(["--parent", "ACQ3_C2_ckpt.pt", "--donor-language", "kab", "--anchor-z-weight", "0.5", ...])
# -> SystemExit: kab is already a language of the parent
```
- **Proposed correction**:
```diff
--- a/r3/upbn/acquire3.py
+++ b/r3/upbn/acquire3.py
@@ -63,6 +63,7 @@ def parse(argv=None) -> argparse.Namespace:
     p.add_argument("--donor-language", required=True)
+    p.add_argument("--allow-existing-donor-language", action="store_true")
@@ -212,6 +213,8 @@ def main(argv=None) -> int:
     use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0
+    if use_anchor and int(round(a.batch_size * a.donor_share)) >= a.batch_size:
+        raise SystemExit("anchor enabled with zero replay rows (--donor-share too high)")
@@ -286,9 +289,11 @@ def main(argv=None) -> int:
     if not a.resume:
         if a.donor_language in enc.cfg.languages:
-            raise SystemExit(f"{a.donor_language} is already a language of the parent")
-        enc.add_language(a.donor_language, init_from=init or None, profile=profile)
+            if not a.allow_existing_donor_language:
+                raise SystemExit(f"{a.donor_language} is already a language of the parent")
+        else:
+            enc.add_language(a.donor_language, init_from=init or None, profile=profile)
@@ -297,7 +302,8 @@ def main(argv=None) -> int:
         t_enc = fresh_encoder(pck["cpe_config"], t_cpe_state).to(device)
-        t_enc.add_language(a.donor_language, init_from=init or None, profile=profile)
+        if a.donor_language not in t_enc.cfg.languages:
+            t_enc.add_language(a.donor_language, init_from=init or None, profile=profile)
```
- **Regression test**: `test_consolidation_fork_from_existing_donor_language_and_anchor_zero_replay_rejected`: fork with `--allow-existing-donor-language` and anchor on (assert `anchor_z == 0.0` at step 1); also pass `--donor-share 1.0 --anchor-z-weight 0.5` (assert `SystemExit`).

#### D-10 — Contrast margin scale shift vs R2 (`p_equal = 0.75`), `twin_pack` lengths mismatch, and latent backbone-dropout desync
- **Severity / Class / Status**: MEDIUM / **TRAINER defect** / CONFIRMED
- **Location**: [r3/upbn/objective3.py:109-145, 168-173, 202-208]
- **Failing scenario**: (1) `flow_diag_frames` computes unweighted `mean(-1)` while R2 `row_flow_loss` included `p_equal = 0.75`, making R3's margin/gradient 1.33× stronger than R2 skip steps at identical `--twin-margin 0.05 --twin-weight 1.0`; (2) `contrast_terms3` uses `batch["pack"]["lengths"]` for `twin_emb` instead of `twin_pack["lengths"]`; (3) if `flow_lm.transformer` ever had dropout > 0, `native_loss3` runs teacher `_backbone_z` with pre-`history_noise` RNG while student runs with post-`history_noise` RNG, and `contrast_terms3` runs `z_true` and `z_twin` with consecutive RNG states.
- **Minimal reproducer**:
```python
# Add nn.Dropout(0.5) inside toy Layer.forward in test_objective3.py:
# test_contrast_shares_every_random_draw_between_true_and_twin FAILS (twin_gap != 0.0)!
# test_anchor_is_zero_against_an_identical_parent FAILS when history_noise > 0 (anchor_z > 0.0)!
```
- **Proposed correction**: Snapshot/restore RNG around `_backbone_z` for both `native_loss3` and `contrast_terms3`, use `twin_pack["lengths"]` in `run(twin_emb)`, and document (or scale by `getattr(model.flow, "p_equal", 1.0)`) the margin factor explicitly for G3 bridge:
```diff
--- a/r3/upbn/objective3.py
+++ b/r3/upbn/objective3.py
@@ -122,6 +122,7 @@ def native_loss3(...):
     lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
     x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
+    bb_rng = rng_snapshot(normalized.device)
     z = _backbone_z(fl, x, prefix, T)
@@ -142,6 +143,7 @@ def native_loss3(...):
             t_emb = anchor["enc"](batch["pack"])
             tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
+            rng_restore(bb_rng)
             tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
@@ -202,9 +204,11 @@ def contrast_terms3(...):
-    lens = batch["pack"]["lengths"]
-    def run(emb):
-        x, prefix = assemble(fl, normalized, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
+    def run(emb, lens):
+        x, prefix = assemble(fl, normalized, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
         return _backbone_z(fl, x, prefix, Ta)
-    z_true, z_twin = run(true_emb), run(twin_emb)
+    bb_state = rng_snapshot(dev)
+    z_true = run(true_emb, batch["pack"]["lengths"])
+    rng_restore(bb_state)
+    z_twin = run(twin_emb, twin_pack["lengths"])
```
- **Regression test**: `test_backbone_dropout_is_synchronized_for_contrast_and_anchor`: insert `nn.Dropout(0.5)` into toy `Layer.forward`; assert `contrast_terms3(..., twin_pack=batch["pack"])` gives `twin_gap == 0.0` and `native_loss3(..., history_noise=0.2, anchor=...)` gives `anchor_z == 0.0`.

#### D-11 — Queue tooling hazards: `qretry.py` unholds `HELD`/preserves `gate`; `rewire_smoke_hybrid2` non-atomic write & stuck `BLOCKED`; incomplete smoke preflights
- **Severity / Class / Status**: MEDIUM / **QUEUE / ops defect** / CONFIRMED
- **Location**: [evidence_w1/queue/qretry.py:17-27], [r3/ops/rewire_smoke_hybrid2_20261210.py:22-34], [entries_worker1_R9d_R10.json:111, 235]
- **Failing scenario**: (1) `qretry.py` rejects only `("PENDING", "RUNNING", "PASS")`, so calling it on an AUDIT-`HELD` entry moves it to `PENDING`! And retrying a `FAILED` gated entry keeps `"gate": "released_by_gate:SERIAL"` and moves it to `PENDING` while another lane may be running; (2) `rewire_smoke_hybrid2_20261210.py:34` calls `json.dump(q, open(tmp, "w"), ...); os.replace(tmp, path)` without closing/fsyncing `tmp` (risking a 0-byte queue file), leaves rewired `BLOCKED` entries in `BLOCKED`, and omits `HYBRIDC`; (3) `R9d-ACQ3-SMOKE-FLAT1` preflight checks only `FLAT1A` (not `FLAT1B`/`FLAT1C`).
- **Minimal reproducer**:
```python
# qretry.py on {"id": "R10-FLAT-A4K-TRAIN", "status": "HELD", "held_reason": "AUDIT"}:
# "HELD" not in ("PENDING", "RUNNING", "PASS") -> sets status="PENDING" and leaves held_reason attached!
```
- **Proposed correction**:
```diff
--- a/evidence_w1/queue/qretry.py
+++ b/evidence_w1/queue/qretry.py
@@ -14,7 +14,7 @@ with open(path + ".lock", "a+") as lock:
-        if e["status"] in ("PENDING", "RUNNING", "PASS"):
+        if e["status"] in ("PENDING", "RUNNING", "PASS", "HELD"):
             sys.exit(f"{e['id']} is {e['status']}: not retried")
@@ -21,4 +21,5 @@ with open(path + ".lock", "a+") as lock:
-        for k in keep[1:] + ("result_sha256", "artifact_state"):
+        for k in keep[1:] + ("result_sha256", "artifact_state", "blocked_reason", "blocked_at",
+                             "preflight_rc", "source_identity_rc", "killed", "error", "note", "verified", "verify_report"):
             e.pop(k, None)
--- a/r3/ops/rewire_smoke_hybrid2_20261210.py
+++ b/r3/ops/rewire_smoke_hybrid2_20261210.py
@@ -30,5 +30,9 @@ with open(path + ".lock", "a+") as lock:
             e["depends"] = [NEW if d == OLD else d for d in e["depends"]]
+            if e["status"] == "BLOCKED":
+                e["status"] = "PENDING"
     tmp = path + ".tmp"
-    json.dump(q, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, path)
+    with open(tmp, "w") as f:
+        json.dump(q, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
+    os.replace(tmp, path)
```
- **Regression test**: `test_qretry_refuses_held_and_clears_error_fields`: run `qretry.py` on a `HELD` entry (assert non-zero exit) and on a `BLOCKED` entry with `preflight_rc=1, blocked_reason="x"` (assert both keys popped).

#### D-12 — Vacuous unit tests in `test_objective3.py`
- **Severity / Class / Status**: MEDIUM / **TEST-HARNESS / check defect** / CONFIRMED
- **Location**: [tests/test_objective3.py:84, 130-137, 231-240]
- **Failing scenario**: (1) `test_history_noise_touches_inputs_only_and_only_in_training` only checks `eval` invariance and `train` non-equality — corrupting `target` as well as `history` still passes; (2) `test_flow_loss_gets_no_gradient_from_the_weight_and_logs_unweighted_terms` never calls `.backward()`; (3) toy `Flow.loss` calls 1-arg `w_s_t(torch.cat([t,t],-1))` instead of real 2-arg `w_s_t(t, t)` ([samplers.py:132]).
- **Minimal reproducer**:
```python
# In objective3.py:121 change `history = normalized + ...` to `normalized = normalized + ...` (corrupting targets too!)
# pytest tests/test_objective3.py::test_history_noise_touches_inputs_only_and_only_in_training -> PASSES!
```
- **Proposed correction**:
```diff
--- a/tests/test_objective3.py
+++ b/tests/test_objective3.py
@@ -135,3 +135,5 @@ def test_flow_loss_gets_no_gradient_from_the_weight_and_logs_unweighted_terms():
     assert abs(m["total"] - (m["flow"] + 0.1 * m["eos"])) < 1e-6
     assert abs(m["flow"] - (0.75 * m["flow_diag"] + 0.25 * m["flow_distill"])) < 1e-5
+    loss.backward()
+    assert all(b.grad is None for b in model.flow.w_s_t.buffers())
@@ -238,3 +240,8 @@ def test_history_noise_touches_inputs_only_and_only_in_training():
     model.train()
     torch.manual_seed(2); _, c = O.native_loss3(model, enc, batch, assemble=assemble, history_noise=0.5)
     assert c["total"] != a["total"]
+    seen_targets = []
+    orig_loss = model.flow.loss
+    model.flow.loss = lambda v_t, x0, x1: (seen_targets.append(x1.clone()), orig_loss(v_t, x0, x1))[1]
+    O.native_loss3(model, enc, batch, assemble=assemble, history_noise=0.5)
+    assert torch.equal(seen_targets[0], batch["latents"][batch["mask"]].float())
```
- **Regression test**: The updated `test_history_noise_touches_inputs_only_and_only_in_training` itself fails immediately if `normalized` is mutated instead of `history`.

#### D-13 — Minor scope/eval/atomicity/tooling defects
- **Severity / Class / Status**: LOW / **TRAINER + ops defect** / CONFIRMED
- **Location**: [acquire3.py:50-51, 181, 392, 420, 446, 508], [retro_terms.py:84], [run_acq3_train.sh:11]
- **Failing scenario**: (1) `MODULES` omits `bos_before_voice`, so `--freeze-modules bos` leaves it trainable; (2) `eval_terms` hardcodes `eos_weight=0.1` ignoring `--eos-weight`; (3) `ClipStats` is not saved in checkpoints (clip counts lost on mid-window resume); (4) `config.json`/`checkpoint_*.json`/`results.json` are written non-atomically; (5) `retro_terms.py` crashes with `AttributeError` on `@ema` if `ck["ema"] is None`; (6) `run_acq3_train.sh:11` exits 6 if `--resume=PATH` is passed with `=`.
- **Minimal reproducer**: `retro_terms.py out.json ... INTERP=interp_0500.pt@ema` → `AttributeError: 'NoneType' object has no attribute 'items'` (interpolated checkpoints have `"ema": None`).
- **Proposed correction**: Add `"bos_before_voice": "bos_before_voice"` to `MODULES`; pass `eos_weight` into `eval_terms`; guard `if not ck.get("ema"): raise SystemExit(...)` in `retro_terms.py:84`; match `--resume[ =]` in `run_acq3_train.sh:11`; write JSON via `.tmp` + `os.replace`.
- **Regression test**: `test_retro_terms_rejects_missing_ema_cleanly_and_freeze_bos_before_voice`: assert `set_scope(model, "joint", [], [], module_list("bos_before_voice"))` freezes `bos_before_voice`, and `retro_terms` exits with a clean `SystemExit` when `@ema` has `ema=None`.

---

## 4. Review of Today's Three Fixes and the Current Smoke Check

1. **Commit `1d07427` (`fresh_encoder` + `split_table.py`)**:
   - **What worked**: Fixed the real mutation bug where `enc.add_language` grew `ck["cpe_config"]["languages"]` in place before teacher construction.
   - **Incomplete**: Still leaves `acquire3.py:287-298` unable to fork from a `kab`-registered checkpoint (D-09); its regression test only calls `fresh_encoder` in isolation and still never runs `acquire3.main`.
2. **Commit `ef96475` (`run_acq3_smoke.sh`: rerun reference `C`, EMA `w_s_t` comparison)**:
   - **What worked**: Fixed the false failure comparing against raw parent `w_s_t` (`0.0752`) instead of loaded EMA parent (`0.0675`), and added rerun reference `C`.
   - **Broken**: Introduced vacuous `str(rng_flow)` comparison (D-01) and empty-list-safe `zip(rng_cuda)` bug; omitted `optimizer` state comparison; omitted `C` from queue preflight checks (D-11); omitted noise floors (causing the 3rd flat smoke failure when `C` had lucky `1.19e-7` noise).
3. **Commit `cf586fb` (`run_acq3_smoke.sh`: `resume_close` + floors; `rewire_smoke_hybrid2_20261210.py`)**:
   - **Weakened**: Adding `or checks["resume_close"]` (`< 1e-4`, no loss check, no optimizer check, vacuous `rng_flow`) degraded G1 so badly that completely broken EMA, backbone Adam, LR, or `_skip_rng` restoration all pass (D-02).
   - **Buggy**: `rewire_smoke_hybrid2_20261210.py` writes the live queue without `close`/`flush`/`fsync` before `os.replace`, leaves rewired `BLOCKED` entries stuck in `BLOCKED`, and omits `HYBRIDC` (D-11).
4. **Current smoke check overall**: Still misses numerical verification of `FixedLogVar == 0.0`, active `anchor`/`twin`/`history_noise`, exact `groups_with_gradient == trainable_by_group`, and never executes R10's `--scope joint` or `--donor-share 0` paths (D-03).

---

## 5. Missing Tests on Production Paths (ordered by risk, max 12)

1. **`acquire3.main` CPU bit-exact resume (6 vs 3+3)** with `torch.set_num_threads(1)`, asserting `0.0` diff on `model`, `cpe`, `ema`, `optimizer["state"]`, exact `param_groups`, `torch.equal` on `rng_cpu`/`rng_flow`, exact `acq_sampler` (stratified & unstratified), and `parent` provenance preservation (guards D-01, D-02, D-08).
2. **`acquire3.main` R10 bridge config smoke (`--scope joint` + `--scope joint --donor-share 0 --batch-size 4`)** on real `FlowLM` + real `pocket.samplers.LSD` (2–3 steps), verifying `FixedLogVar` identity `flow == 0.75 * flow_diag + distill_w * flow_distill` on both skip and non-skip (`jvp`) steps, 266 backbone params (no `w_s_t`), and zero donor draws when `donor_share == 0` (guards D-03, D-10).
3. **Mutation-power test of `run_acq3_smoke.sh` checker**: deliberately break (a) EMA restore, (b) backbone Adam restore, (c) `_skip_rng` restore, (d) `FixedLogVar` forward (frozen `0.0675`), (e) `anchor_z=0` at step 6, (f) `twin_frames=1.0`; assert the checker fails on all six (guards D-01, D-02, D-03).
4. **`train3.main` end-to-end CPU test (fresh, `--init-from <R2_ckpt>`, `--resume`, `--accum 2`)**: assert zero `w_s_t` in saved `ema`, monotonically continuing `step` in `train_terms.jsonl`, pre-clip group norms, and accumulated micro-batch terms (guards D-06).
5. **`wait_files.sh` fail-closed test**: assert non-zero exit on `{"status": "SCORING_FAILED"}`, `{"status": "FAILED"}`, truncated JSON, and empty arg list, and exit 0 only on `COMPLETE`/`PASS` (guards D-04).
6. **`queue_worker.admission` + `serial_gate.py` failed-dependency integration test**: `A=FAILED`, `B` depends on `A` (`allow=["PASS"]`), `C` independent; assert `admission` transitions `B` to `BLOCKED` and `serial_gate` releases `C` without stalling (guards D-05).
7. **`acquire3.main` partial-directory / power-cut restart test**: run 4 steps, kill before `results.json`, re-invoke without `--resume`; assert fail-closed `SystemExit` rather than appending duplicate logs or keeping stale `checkpoint_000003.pt` (guards D-07).
8. **`acquire3.main` resume edge-case tests**: resume at `step == last_step` (no `IndexError`), resume with mismatched `--parent` / `--parent-weights` (`SystemExit`), and `--stop-at` stdout `"status": "STOPPED"` (guards D-08).
9. **Real `pocket/samplers.py:LSD.loss` + `FixedLogVar` test**: run `LSD(distill_prob=1.0)` (exercising `torch.func.jvp` and `f_grad_x_only`) with drifted `w_s_t.6.bias = 0.0752` vs `0.0`; assert identical loss and gradients after `fix_flow_weight` and `0` gradients on `w_s_t` buffers (guards Items 1–2, D-12).
10. **`acquire3.main` Stage C5 consolidation & `--donor-voice-dropout` wiring test**: fork from a `kab`-registered checkpoint with `--donor-voice-dropout 0.8` and anchor on; verify donor rows use `0.8` in both passes while replay rows use `0.2`, and `anchor_z == 0.0` at step 1 (guards D-09).
11. **`contrast_terms3` on `atomic_fixed` (`unk_dropout > 0`) + backbone-dropout sync test**: assert `twin_gap == 0.0` for `twin_pack == pack` across all 4 encoder arms and with active transformer dropout (guards Item 4, D-10).
12. **`qretry.py` + `rewire_smoke_hybrid2_20261210.py` safety tests**: assert `qretry.py` refuses `HELD`, clears `blocked_reason`/`preflight_rc`/`killed`, and does not bypass `serial_gate.py`; assert rewire writes atomically with `fsync` and unblocks rewired `BLOCKED` dependents (guards D-11).
