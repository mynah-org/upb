# r8 anchor-velocity trainer change — implementation report (2026-12-17)

Status: **implemented and unit-tested; NOT independently reviewed, NOT deployed, NOT queued.**
No training run was executed. No trainer-revision registry / audit ledger edit was made (coordinator,
after the Neon/Muse implementation review). Worker deployed trees were not modified; tests ran on a
labelled staging copy only.

Spec: `reviews/20261217_neon7/NEON_RAW7_20261217.txt` Q4. Files changed (local checkout, uncommitted):

| file | sha256 (final) | pre-change sha256 |
|---|---|---|
| `upbn/objective3.py` | `d9810c57a5fed8ae5afc15a817ac377ed52c34637be98190083c11cbc1ba5bb8` | `615d5e46fdf5dce53d87bcb3bea3ea847fe30d3c480677415db2a73cf38ca0c8` |
| `upbn/acquire3.py` | `cc6f8161003b215857a53d85ab1c53fc89b2aa7c5aebeb489bd650f5ec987097` | `232add332ae6b7893bc95c94b2849c60e26043cbd4500a591e8e9f7bd1403963` |
| `tests/test_anchor_vel.py` (new, 490 lines) | `b3ade705753c10b6084ae8ec0a228b8b4bf3ef55e750d70881479217047c53ee` | — |

Both DGX staging copies
(`grad_audit_phaseA2_20261217/upbn/`) still hash to the pre-change values after this work (deployed
trees untouched, verified by sha256sum at the end).

## Diff summary

### `upbn/objective3.py`
- `anchor_vel_term(model, t_model, z, tz, normalized, mask, rows, *, noise, t)` at **objective3.py:253**,
  immediately below `anchor_terms`. Selection `mask & rows[:, None]`; `x_t = t*x1 + (1-t)*noise`;
  student `model.flow_lm.flow_net(z_sel, t, t, x_t)`; teacher under `no_grad` on `tz`, same `x_t`.
  Returns `(term, rel)`, `rel = term / mean(v_teacher^2)`, `None` when the denominator is exactly 0 or
  the selection is empty (empty → `(z.new_zeros(()), None)`).
- `native_loss3` anchor block (**objective3.py:166-236**): optional `vel_weight` / `vel_null_prob`
  from the anchor dict via `.get(..., 0.0)` (pre-r8 dicts unchanged), validated (`ValueError` on
  negative/non-finite weight or prob outside [0,1]) before any RNG snapshot is consumed.
  Velocity noise/time (and the null-row draw + its noise/time) are drawn bracketed by
  `rng_restore(after)` … `rng_restore(after)`; the `vel_weight == 0` path restores `after` exactly as
  pre-r8. EOS anchor term now guarded by `anchor.get("eos_weight", 0.0) > 0`, mirroring the existing
  `z_weight > 0` discipline. When `vel_weight > 0`: `total += vel_weight * a_vel` and metrics
  `anchor_vel`, `anchor_vel_ratio` (= a_vel/flow, 0.0 on zero denom), `anchor_vel_weighted_ratio`,
  `anchor_vel_rel` (None on zero teacher velocity). When `vel_weight == 0` **no r8 keys are added**,
  so the returned dict is key-identical to pre-r8.
- `vel_null_prob > 0` (proper implementation, not a stub): the null-row subset is drawn inside the
  pre-restore block; a second student+teacher pair of passes runs with `keep_text` forced False on
  exactly those rows (`keep_voice` unchanged), both starting from `body_rng` so backbone draws match
  the conditioned passes; metric `anchor_vel_null` (+ ratio/rel/row-count), weighted by `vel_weight`.
  Text embeddings are reused from the conditioned pass — exact, because `assemble`
  (`upbn/train.py:214-225`) writes no text token for a dropped row (`t_len = 0`), so the embedding
  content cannot affect those rows. Cost is paid only when `vel_null_prob > 0` and at least one row
  is drawn. z/EOS anchors remain conditioned-only; the guided combination itself is still not anchored
  (docstring LIMIT updated accordingly).

### `upbn/acquire3.py`
- CLI: `--anchor-vel-weight` (default 0.0) at **acquire3.py:127**, `--anchor-vel-null-prob`
  (default 0.0) at **acquire3.py:130**.
- Validation (**acquire3.py:418-425**, before checkpoint loading): weights finite and ≥ 0;
  `0 ≤ vel_null_prob ≤ 1`; `vel_null_prob > 0` requires `vel_weight > 0`. `use_anchor` now includes
  `vel_weight > 0`, so the existing replay-row refusals apply unchanged (`donor_share` outside [0,1]
  refused; `round(batch_size*donor_share) >= batch_size` refused — new tests cover both).
- Resume contract: both keys added to `RESUME_LOCKED`; `options_diff` (**acquire3.py:389**) reads a
  missing r8 key in a pre-r8 checkpoint as `0.0` (`ANCHOR_VEL_KEYS`, acquire3.py:63), so pre-r8
  checkpoints resume with vel off, and resuming a vel run with a different weight is refused.
- Teacher dict carries `vel_weight`/`vel_null_prob` (**acquire3.py:589**); frozen-teacher assert added
  (**acquire3.py:581-582**). **Deviation from Neon Q4's literal ".eval()" wording, deliberate:** the
  teacher stays in `train()` mode (pre-existing design) because frozen = `requires_grad_(False)` +
  `no_grad` passes, while train mode is what lets the teacher take the student's dropout draws
  (`enc_rng`/`body_rng` restores) and keeps the anchor exactly zero at the fork — `eval()` would
  disable teacher dropout and silently break fork identity (guarded by
  `test_anchor_is_zero_against_an_identical_parent_and_positive_after_a_change` in test_objective3,
  which passes). Recorded in a code comment at the site.
- Anchor rows verified (**acquire3.py:782-787** comment): marked **by position** in the mixed main
  batch — `anchor_rows = arange(batch_size) >= n_donor`, batch built donor-first then replay
  (`rows = [donor…] + [replay…]`, acquire3.py:832 area). There is no per-row manifest flag; a mixed
  replay-manifest row is an anchor row iff drawn from the replay pool into the tail positions.
  The step-0 calibration record now also carries `anchor_vel*` fields (via `.get`, absent when off).
- Run-config records `anchor_vel_pass` / `anchor_vel_null_pass` when on; the pre-existing
  `anchor_cfg_limitation` string was reworded (no consumer parses it — grepped `experiments/`,
  `scripts/`, `tests/`).

### Design deviations / decisions for the reviewer
1. **Velocity draws** are bracketed `rng_restore(after)` → draw → `rng_restore(after)`, i.e. drawn
   from the pre-teacher snapshot itself rather than from the post-teacher stream. The guarantee the
   spec cares about (student stream and native flow/EOS bit-identical, vel on or off) is identical,
   and the draws do not depend on how much RNG the teacher pass consumed.
2. **`rel` zero-denominator → `None`** (then `anchor_vel_rel: None` in metrics), following the
   existing `flow_distill: None` diagnostic convention rather than `anchor_terms`' clamped scale,
   where a clamp would manufacture a huge finite ratio from an exact zero.
3. **`RECIPE_REVISION` left at 3** (revision-6 terms set the precedent of guarding resume instead of
   bumping). Coordinator to confirm whether r8 should bump it.
4. `anchor_eos_weighted_ratio` now reads `anchor.get("eos_weight", 0.0)` (identical value for every
   existing caller, which always sets the key) so the new `> 0` guard cannot KeyError on a dict
   without the key.

A bug was caught in self-review of the first draft (the unconditional `rng_restore(after)` after the
teacher pass had been dropped on the `vel_weight == 0` path) and fixed before the first test run
(`else: rng_restore(after)`); the bit-identity tests below guard exactly that path.

## Test evidence (where run, exact counts)

Staging copy `~/fable-upb-staging/r8test_20261217/` on dgx (worker 1, spark-950f): full `upbn/`
rsync + the four test files; hashes on the worker verified identical to local. Run via
`~/fable-upb-staging/cpu.sh` (CUDA hidden, memory-capped) with `UPB_MODEL_TESTS=1`,
`PYTHONPATH=<staging>`, `python -m pytest -q -p no:cacheprovider`. No torch test was run on the
development machine. **No GPU was used.**

| suite | result |
|---|---|
| `tests/test_anchor_vel.py` (new) | **27 passed** |
| `tests/test_anchor_eos28.py` + `tests/test_objective6.py` | **31 passed** |
| `tests/test_objective3.py` | **34 passed** |
| all four together | **92 passed**, 1 warning (pre-existing style `float(tensor-with-grad)` in a mutation test) |

Backward compatibility evidence: the unchanged pre-existing suites pass, including
`test_anchor_does_not_shift_the_training_random_stream` and
`test_flag_off_is_numerically_unchanged_at_the_loss_dict_level` (test_objective3 / test_anchor_eos28);
new `test_vel_zero_is_bit_identical_to_the_pre_r8_anchor_dict` compares total, the **full** metrics
dict, and the post-call RNG draw across (a) a pre-r8-shaped anchor dict (no vel keys), (b) explicit
`vel_weight=0.0`, (c) both keys 0.0 — bit-identical. `test_vel_positive_…` shows native
flow/eos/anchor_z/anchor_eos and the post-call stream bit-identical with vel on, and
`total = base + vel_weight * anchor_vel`.

Coverage in `test_anchor_vel.py`: zero-at-identity (helper: term < 1e-6, zero grads; integration:
`anchor_vel == 0` with dropouts on); `rel` recomputed independently; zero-teacher-velocity → `rel is
None`; empty selection; grad attribution by on-minus-off diff on identical seeded copies (enc,
transformer, out_norm, z_proj, flow_net nonzero; out_eos exactly zero; a_z contrast zero on flow_net);
frozen teacher grads None; row isolation bit-exact incl. power check; null pass (keep_text recorder:
anchor rows False, donor row untouched; zero at identity; conditioned terms/stream bit-identical);
objective-level `ValueError`s; CLI defaults/resume-lock, pre-r8 options compat, negative weight,
`donor_share ≥ 1` / out-of-range refusals, null-prob refusals.

### Mutation outcomes (monkeypatched in-test; each must be caught — all were)
| mutation | guarding assertion | outcome |
|---|---|---|
| teacher reads a flipped-noise interpolant (desync noise/t) | zero-at-identity | `anchor_vel > 0` at identity → assertion raised as required |
| `.detach()` on student z in `anchor_vel_term` | grad attribution | enc/transformer diffs vanish → assertion raised |
| selection ignores `rows` | row isolation (helper level, with real-helper control) | donor-row perturbation moves the term → assertion raised |
| post-draw `rng_restore(after)` skipped (draw after restore) | stream bit-identity | post-call draw differs → assertion raised |
| all `after` restores skipped (restore removed) | stream bit-identity (vel=0 path) | post-call draw differs → assertion raised |
| assemble never drops text (null forcing undone) | null-pass recorder | recorder shows all-True → assertion raised |

(Mutation tests pass by demonstrating the assertion fires under the mutation; the unmutated
counterparts pass normally in the same file.)

## Smoke command for the coordinator (6-step GPU, after independent review + symmetric deployment)

Placeholders are worker-local paths (parent = the DE@500 checkpoint, ES donor = the matched s11
screen's manifests/flags; keep every other flag identical to the matched control):

```bash
python3 upbn/acquire3.py \
  --parent <DE500_CKPT> --parent-weights ema \
  --model-dir <MODEL_DIR> --pocket-root <POCKET_ROOT> \
  --donor-manifest <ES_MANIFEST> --donor-dev-manifest <ES_DEV_MANIFEST> --donor-language es \
  --replay-manifest <REPLAY_MANIFEST> --replay-dev-manifest <REPLAY_DEV_MANIFEST> \
  --replay-languages <S11_REPLAY_LANGS> \
  --out <SMOKE_OUT> --scope joint --steps 6 \
  --anchor-vel-weight 1.0 --anchor-eos-weight <SECTION28_LAMBDA> \
  [--anchor-vel-null-prob 0.2] \
  <... all other s11-matched flags unchanged ...>
```

Inspect (exit 0 is not a pass): `train_telemetry.jsonl` — step-0/1 `anchor_vel` ≈ 0 at the fork and
finite thereafter; `anchor_vel_weighted_ratio` in the Neon-suggested [0.1, 2.0] band (calibrate
`--anchor-vel-weight` from this before any 500-step screen); `grad_norm_by_group` shows flow_net
participation; no NaN; wall-time overhead vs the matched control < 40%; parent checkpoint sha256
unchanged; `anchor_calibration.json` carries the vel fields. GPU run itself goes through the queue /
budget guard per `docs/dgx.md` — not launched by this subagent.

## NOT verified
- Real pocket-tts `flow_net` argument shapes/devices beyond the `flow_diag_frames` pattern the helper
  copies (tests use toy fakes on CPU); CUDA RNG behaviour (all runs CPU via cpu.sh); VRAM and
  wall-time overhead; any training efficacy / retention claim (no GPU run).
- `acquire3.main()` end-to-end past early validation (no training executed; CLI refusals tested at
  the validation point only, resume tested at `options_diff` level only).
- `train3.py`'s anchor-less `native_loss3` call and `eval_terms` — covered only by inspection
  (anchor=None path untouched) plus the passing suites.
- Symmetric deployment to both workers (deliberately not done; coordinator step).
  `docs/RESEARCH_TOOLS.md` documentation update (that file currently carries unrelated uncommitted
  changes from another session; not touched here — coordinator to fold in).
- Whether `RECIPE_REVISION` should bump for r8 (decision left to coordinator/reviewer).

---

## 9. Addendum — Neon #8 fix pass (2026-12-17, same ownership, still uncommitted/undeployed)

Spec: `reviews/20261217_neon8/NEON_RAW8_20261217.txt` Q1/Q4. Final hashes: `upbn/objective3.py`
`2750ad38fa3eece1759906c23eb64f93a72509e8dac66837d444a2633a29819d`, `upbn/acquire3.py`
`9dc709db3732d4798f70115b9b0d30b01ff0b71cec63c8a6d87133a721f76fa9`, `tests/test_anchor_vel.py`
`95ea965a8d4edca78a69346ea55baf2f325121b77cbaae780163e97780d6f4ea` (644 lines).

### Real-code verification (item 1 — measured, not toys)
- **(a) `flow_loss` units: per-dimension.** Real LSD loss (dgx pocket copy
  `~/upb-remote-evacuation-20261129/upb-pocket-tts/training/modules/samplers.py`, `LSD.loss`):
  `flow_diag = (v_t - v).square().sum(dim=-1)`, then under `normalize=True` (default, `w_s_t` present)
  `flow_diag * exp(logvar)/x_0.shape[-1] - logvar`. UPB replaces `w_s_t` by the constant 0
  (`FixedLogVar`), so the returned loss is the dim-**summed** error divided by `dim` — per-dimension
  MSE, exactly `anchor_vel_term`'s `.square().mean()` and the `flow_diag_frames` precedent
  (`native_loss3` likewise divides reported `flow_diag`/`flow_distill` by `dim`).
  **λ calibration guidance therefore stands**: at `vel_weight = 1.0`, `anchor_vel` and `flow` are in
  the same per-dim units and `anchor_vel_weighted_ratio` is the true added/native ratio. (Caveat,
  unchanged: this holds under the fixed-weight contract; a hypothetical `normalize=False` flow with
  no `w_s_t` would leave `flow_loss` dim-summed — not the UPB base model, whose LSD defaults
  `normalize=True`.)
- **(b) `rng_snapshot`/`rng_restore` cover CPU RNG on CUDA** (`objective3.py:77-85`): snapshot always
  calls `torch.random.get_rng_state()` (CPU) and adds CUDA states only when `device.type == "cuda"`;
  restore always sets CPU. No fix needed; the domain-separated generator (below) additionally removes
  vel draws from both global streams except the single rewound seed draw.
- **(c) `flow_net` stochasticity:** real head is `SimpleMLPAdaLN` (`pocket_tts/modules/mlp.py:136`,
  no dropout modules found) — deterministic today. Guarded anyway: `anchor_vel_term` now snapshots
  RNG before the student call and restores it before and after the teacher call (objective3.py:287+),
  so identity/non-interference hold even if a stochastic layer appears. `keep_text` is CPU bool in
  `native_loss3` (lines 138-144, verified); sliced-pass indexing additionally uses
  `vel_null_rows.to(keep_text.device)` / per-tensor device indexing.

### Fix mapping
| Neon #8 item | fix | where |
|---|---|---|
| Q1.3 cross-step RNG aliasing | One int64 seed drawn from the restored `after` stream (rewound), XOR `0x5EED5EED`; all vel draws (noise, t, null rows/draws) from a private `torch.Generator(device=normalized.device)` seeded by it. Student stream bit-identical; vel draws alias no later global segment. Seed advances per step as native draws advance the stream. Draw order: cond noise/t first, then null — conditioned term unchanged by null draws. | objective3.py:188-210 |
| Q1.1 null effective weight `1-(1-p)^n` | Contribution scaled by drawn fraction `n_null/n_anchor` (`anchor_vel_null_frac` logged): expected weight `p * vel_weight` × per-row term, invariant to replay row count; telemetry keys emitted on **every** `vel_null_prob>0` step (0-row step: `anchor_vel_null=None`, ratio 0.0, rows/frac 0). | objective3.py:229-266 |
| Q1.2 full-batch null pass | Null pass **sliced** to drawn rows before `assemble`/`_backbone_z` (history/text_emb/voice on dev, lens/vframes/keep on CPU, `keep_text_sub` all-False); compute+activations scale with `n_null`. Embedding reuse remains exact (dropped rows write no text token). | objective3.py:229-255 |
| Q1.4(c) keep_text device | `vel_null_rows.to(keep_text.device)` via `keep_text_sub` construction + per-tensor device indexing. | objective3.py:240-242 |
| Q1.5 minors | `native_loss3` now raises `ValueError` for `vel_null_prob>0, vel_weight=0` (aligned with CLI); CLI finite-check message names all four flags (acquire3.py:421); `z_weight` read via `.get` like eos (objective3.py:213). | objective3.py:174, acquire3.py:418-421 |
| Q2.1 dropout tests | Dedicated dropout world (`nn.Dropout(0.5)` wrapping enc/transformer/flow_net, train mode): identity exact for cond+null, stream neutral; new mutation (unguarded flow_net calls) breaks identity as required. | tests: `_dropout_world`, `test_dropout_active_identity_is_exact_and_rng_neutral`, `test_mutation_unguarded_flow_net_calls_break_dropout_identity` |
| Q2.2 null attribution/isolation | Diff-grads: `cpe.lin.weight` exactly 0 (text dropped), transformer/out_norm/z_proj/flow_net > 0, out_eos 0; donor-row perturbation leaves `anchor_vel_null` bit-identical, anchor-row perturbation moves it; null ≠ conditioned value asserted. | tests: `test_anchor_vel_null_grad_attribution_text_dropped`, `test_anchor_vel_null_isolation_and_differs_from_conditioned` |
| Q2.3 fractional p / 0-row | 20-seed sweep at p=0.5: keys always present, `frac == rows/n_anchor`, 0-row branch (`None`/0.0, total unchanged) and positive branch (total = off-total + vel·frac·term) both exercised deterministically. | tests: `test_anchor_vel_null_fractional_prob_keys_and_weight_scaling` |
| Q2.3 sliced≡full | Captured sliced draws replayed through an independent full-batch null computation → term bit-identical to the sliced metric. | tests: `test_anchor_vel_null_sliced_term_equals_full_batch_reference` |
| Q2.4 nan/inf | Objective `ValueError` and CLI `SystemExit` for nan/inf on both vel keys. | tests: extended `test_objective_rejects_bad_vel_keys`, `test_cli_refuses_nan_and_inf_vel_weights` |

Correction to §Q3 of the first pass: `anchor_calibration.json` keys are present with `None` values
when vel is off under `use_anchor` (via `cm.get(...)`), not absent — code behavior unchanged, statement
corrected here. Test count accuracy (Neon Q2.5): the file now holds **34 tests total** (27 first-pass
including its 6 mutations, +7 fix-pass tests including 1 new mutation).

### Re-test evidence (item 4)
Worker CPU suite re-run on dgx staging (`r8test_20261217`, copies updated by rsync, hashes above
verified on the worker) via `cpu.sh`, `UPB_MODEL_TESTS=1`: `tests/test_anchor_vel.py` **34 passed**;
full set (`test_anchor_vel` + `test_anchor_eos28` + `test_objective3` + `test_objective6`)
**99 passed**, 1 benign `float(grad-tensor)` warning in a mutation test (same style pre-exists in
test_objective3/6). No torch test was run on the development machine (repo rule); local checks were
`py_compile` only — there is no torch-free subset of this file to run locally (`acquire3` imports
torch at module level). Deployed/staging worker trees untouched (grad_audit staging still hashes to
pre-r8 values, re-verified).

### Exact 6-step smoke (coordinator; conditioned-only, `vel_null_prob=0`)
Unchanged from §Smoke above except the null flag is explicitly 0 for the first smoke:
`--anchor-vel-weight 1.0 --anchor-eos-weight <SECTION28_LAMBDA> --anchor-vel-null-prob 0.0`, all other
flags identical to the matched s11 control, `--steps 6`. Inspect `train_telemetry.jsonl`
(anchor_vel ≈ 0 at fork, finite after; `anchor_vel_weighted_ratio` in [0.1, 2.0] for λ calibration —
units now verified per-dim, §9(a) above), `grad_norm_by_group`, wall-time vs control, parent sha256.
`--anchor-vel-null-prob > 0` only after the sliced/frac path is eyeballed in the same smoke's
telemetry on a second 6-step entry if desired; it is no longer blocking-fix-first per Neon Q4 item 3,
but conditioned-only remains the recommended first entry.

### Still NOT verified
GPU execution/CUDA Generator behaviour, VRAM/wall-time, efficacy, end-to-end training/resume,
symmetric deployment, `RECIPE_REVISION` bump decision. Nothing committed.
