# UPB - Neon High fix-confirm review #8b (2026-12-17, read-only) - r8 fixes

Confirm review only. First line: confirm END OF INPUT + file count (2). Per blocking item: ADDRESSED/PARTIAL/NOT-ADDRESSED, overall APPROVE-FOR-SMOKE or BLOCKED.

Fix pass claims (verify in FILE 1 report sec9 + FILE 2 diff): (1) real-code units verified: flow_diag dim-summed then /dim under constant logvar matches anchor_vel_term .mean(); rng_snapshot always saves CPU RNG (+CUDA when cuda) - no fix needed there; flow_net calls in anchor_vel_term snapshot/restore bracketed. (2) Domain-separated RNG: one int64 seed drawn from restored stream XOR 0x5EED5EED seeds private Generator for vel draws - no cross-step aliasing, student stream bit-identical. (3) vel_null: weight scaled by drawn fraction n_null/n_anchor (expected weight p*vel_weight invariant to n_replay); null pass sliced to drawn rows only; telemetry keys emitted on 0-row steps. (4) Tests: dropout-active identity, null grad attribution (enc grad 0), null isolation, fractional-p 20-seed sweep, sliced==full bit-exact, nan/inf refusals; 34 test_anchor_vel + 99 total with existing suites on dgx staging. Smoke (6-step GPU, conditioned-only --anchor-vel-null-prob 0) NOT yet run - planned after your verdict.

Q1: Any blocking item still wrong in a way that can silently corrupt training or no-op?
Q2: Any remaining scope beyond minimal diff (objective3/acquire3 only) or r7 behaviour change with vel off?
Q3: Overall APPROVE-FOR-SMOKE (symmetric deploy + registration + 6-step smoke) or BLOCKED?

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 r8impl report sec9: reviews/20261217_r8impl/REPORT.md (sec9) =====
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

===== FILE 2 commit stat: git show --stat HEAD =====
commit beb8673e825bfd71596ac18dc2afd38c0f042ab9
Author: Gabriele Mastrapasqua <gabriele.mastrapasqua@gmail.com>
Date:   Thu Dec 17 20:16:15 2026 +0100

    Add r8 velocity distillation anchor term
    
    anchor_vel_term matches frozen parent instantaneous velocity on replay rows with domain-separated RNG draws bit-identical to r7 when disabled; CLI wiring with validation and resume-locked options. Thirty-four new tests including mutation guards pass on worker staging; not yet deployed or registered pending Neon fix-confirm review.

 reviews/20261217_r8impl/REPORT.md | 251 +++++++++++++++
 tests/test_anchor_vel.py          | 644 ++++++++++++++++++++++++++++++++++++++
 upbn/acquire3.py                  |  74 ++++-
 upbn/objective3.py                | 146 ++++++++-
 4 files changed, 1090 insertions(+), 25 deletions(-)


END OF INPUT
