# PLAST DE->ES plasticity matrix — trainer-code audit (step-size confounder)

Date: 2026-12-27. Scope: Mac-only code audit of the current checkout (`upbn/acquire3.py`,
`upbn/train.py`, `upbn/objective3.py`, `upbn/encoder.py`, `upbn/schema_v3.py`), which the
night notes record as == trainer revision r9 / stage PLAST9 pin (`PLAN.md` §13.36;
`reviews/20261226_night/NIGHT_NOTES.md` PLAST gate-defect section). No SSH, no GPU, no worker
files were touched. Every worker-side fact that the Mac checkout cannot show is labelled
**BLOCKED-absent** with a LAN retrieval item in §6.

Measured matrix under audit (`PLAN.md` §13.36, `NIGHT_NOTES.md` PLAST readouts): parent
DEACQ-S{11,23} `checkpoint_000500`, `--parent-weights ema`, 500 steps, donor es, share 0.25.
L4 joint: ES .0889/.0890, DE .1113/.1202. L3 selective (layers 0,13-23): ES .0881/.0922,
DE .1060/.0978 (DE superiority vs L4 met at seed 23 only: −0.0209 [−0.0312,−0.0112]; seed 11
−0.0040 CI includes 0). L1 encoder-only: ES .1287/.1281 (acquisition fails), DE .0835/.0843
(best retention). Adoption gates NOT fully met; step-size confounder check owed.

## 1. Exactly which parameters train under each scope

Scope handling is `set_scope` (`upbn/acquire3.py:183-203`), called at `acquire3.py:639-640`
after the codec is frozen (`acquire3.py:637-638`). It returns `[p for p in model.parameters()
if p.requires_grad]` — that list, and only that list, enters the backbone optimizer group
(`acquire3.py:643-645`). The encoder is handled separately and is **always fully trainable in
every scope**: `encoder_params = list(enc.parameters())` (`acquire3.py:641`) and the
`upb_encoder` group is inserted unconditionally (`acquire3.py:642`). "L1 encoder-only" therefore
means: backbone entirely frozen + the whole UPB encoder trainable. It does not mean a reduced
encoder.

- **encoder (L1):** `set_scope` freezes every model parameter first (`acquire3.py:186-187`) and
  neither the `joint` nor the `selective` branch runs, so the returned backbone list is empty
  (`acquire3.py:196-203`). The backbone optimizer group is then omitted entirely
  (`acquire3.py:643-644`: `if backbone:`). Trainable = all encoder parameters only, including
  the FiLM row added for es before the optimizer is built (`acquire3.py:537-544`;
  `upbn/encoder.py:257-284` — the new `lang_film.w` row replaces the old parameter object
  inside the not-yet-built optimizer, zero-init or `init_from` mean).
- **selective (L3 = layers 0,13-23 + default modules):** only `fl.transformer.layers[i]` for the
  listed layers (`acquire3.py:197-199`; ranges parsed by `upbn/acquire.py:109-117`) plus the
  `--selective-modules` backbone modules (`acquire3.py:200-202`; default `"out_eos"`,
  `acquire3.py:102-103`; module→attribute map at `acquire3.py:60-61`: flow_net, input_linear,
  out_norm, out_eos, speaker_proj_weight, bos_emb/bos_before_voice). Everything else in the
  backbone stays frozen: layers 1–12, `flow_net`, `input_linear`, `out_norm`, `speaker_proj`,
  `bos_*`, `z_proj`, `conditioner.*`. Note `flow_net` is frozen in L3: the flow head that
  consumes the conditioning vector `z` does not move.
- **joint (L4):** every model parameter is unfrozen (`acquire3.py:189-191`), then
  `conditioner.embed.weight` is re-frozen because the encoder bypasses it (`acquire3.py:192`;
  same in `upbn/train.py:497`), and any `--freeze-modules` are frozen (`acquire3.py:193-195`;
  default empty, `acquire3.py:104`). So L4 trains the entire backbone except the bypassed text
  embedding table. One correction to the naive reading: the learned flow loss weight
  `model.flow.w_s_t` is **not** a parameter in this trainer at all —
  `objective3.fix_flow_weight` (`upbn/objective3.py:62-74`, called at `acquire3.py:497`)
  replaces it with constant buffers (`objective3.py:40-59`), so it can never enter an optimizer,
  a clipped group, or the EMA; an assert guards this (`acquire3.py:648`).
- **Frozen-but-optimizer-registered: none.** Unlike a naive "mask the gradients" implementation,
  frozen backbone tensors are excluded from the optimizer at construction (the group is built
  from the `requires_grad` list). They receive no AdamW moments, no weight decay, and no EMA
  shadow (EMA `named` = trainable backbone + all encoder, `acquire3.py:646-649`). There is no
  scope in which a frozen tensor silently decays or drifts. The anchor teacher, when used, is
  likewise fully frozen and asserted (`acquire3.py:581-584`); PLAST entries' anchor settings are
  worker-side (BLOCKED-absent, §6).
- Encoder internals that train in all arms (`upbn/encoder.py:169-202` for hybrid_v3:
  `additive`, `modifier`, `mod_gate`, `mod_scale`, `inter_in/out`, `front_norm`,
  `lang_film.{w,basis_gamma,basis_beta}`, `ctx_blocks`, `out_norm`, `out_proj`, `out_gain`).
  The atomic PAD row has zero gradient by `padding_idx` (`encoder.py:176`); <unk> trains.

## 2. Learning rates, schedules, weight decay, AdamW hyperparameters (from code)

Optimizer construction (`acquire3.py:642-645`): two groups —
`backbone`: lr=`--lr-backbone` (default **1e-5**, `acquire3.py:141`), weight_decay=`--weight-decay`
(default **0.0**, `acquire3.py:145`); `upb_encoder`: lr=`--lr-encoder` (default **2e-4**,
`acquire3.py:142`), weight_decay hard-coded **0.0** (`acquire3.py:642`). AdamW is constructed
with `betas=(0.9, 0.95)` and nothing else (`acquire3.py:645`), so eps is the PyTorch default
**1e-8**, amsgrad off, maximize off. (The joint trainer `upbn/train.py:502-505` uses the same
betas; its CLI defaults differ — lr_backbone 5e-5, lr_encoder 5e-4, weight-decay 0.01 backbone
only, `train.py:76-82` — but PLAST arms ran `acquire3`, so acquire3 defaults are the reference.
Whether the PLAST entries overrode any of these is worker-side: BLOCKED-absent, §6.)

Two consequences matter for the confounder analysis. First, the encoder's per-parameter step is
nominally **20× the backbone's** at defaults (2e-4 vs 1e-5), in every arm identically — the
encoder is the fast-moving part even in L4. Second, AdamW's update is `lr · m̂/(√v̂+eps)`
per parameter: after bias correction the per-parameter step magnitude is ~lr regardless of how
many parameters are trainable. Freezing layers does **not** shrink the step of the parameters
that remain trainable; it shrinks the *support* of the update (and thus its total norm,
roughly ∝ √N_trainable for comparable per-parameter steps).

Schedule: each step sets group lr = base · `lr_factor(step, steps, warmup, lr_min_ratio)`
(`acquire3.py:830-832`; `upbn/train.py:165-173`): linear warm-up over `--warmup` steps
(default 100, `acquire3.py:144`), then cosine decay to `lr_min_ratio` × peak (default **1.0**,
`acquire3.py:143` — i.e. **constant** after warm-up unless the entry overrode it). The schedule
is a function of global step only, identical across scopes. EMA decay default 0.999 with the
standard early-step ramp `min(decay, (1+step)/(10+step))` (`train.py:176-177`; `acquire3.py:147,649`).

## 3. Gradient clipping: per-group, and how freezing changes whether it binds

PLAST does **not** use one joint global-norm clip. Each step clips the backbone list and the
encoder list **separately**, each to the same `--clip` threshold (default **1.0**,
`acquire3.py:146`): `clip_grad_norm_(backbone, clip)` and `clip_grad_norm_(encoder_params, clip)`
(`acquire3.py:866-870`; same pattern in `train.py:623-624`, whose docstring states the per-group
contract, `train.py:10`). `clip_grad_norm_` computes the L2 norm over the listed tensors only
and rescales all of them by `clip/(norm+1e-6)` iff the norm exceeds the threshold. Frozen
tensors are not in the list and carry no `.grad` (`requires_grad=False`), so clipping never
rescales frozen gradients — there are none.

The interaction with scope is the opposite of the usual worry. The backbone clip norm is the
norm over the *trainable backbone subset*: L3's subset (12 of 24 layers + out_eos) has a
structurally smaller total norm than L4's full backbone at comparable per-tensor gradients, so
the clip binds **less often** in L3; in L1 the backbone clip is skipped entirely
(`gn_b = 0.0`, `acquire3.py:866`). The encoder clip is the same list and threshold in all arms,
but the encoder's gradients are not the same: they flow backward through a frozen backbone in
L1/L3 and through a moving backbone in L4, so their norms can differ by arm. Telemetry records
exactly the needed evidence, per group, before clipping — `grad_norm_backbone`,
`grad_norm_encoder`, `grad_norm_by_group` (per-layer norms via `objective3.py:516-537`), and
`clipping` shares/maxima since the last report (`acquire3.py:206-227, 864-879`, logged at steps
≤10 and every 50) — but those logs are worker-side (BLOCKED-absent, §6).

One AdamW subtlety the analysis must respect: a *constant* rescaling of a group's gradients
mostly cancels in `m̂/(√v̂+eps)` once √v̂ ≫ eps=1e-8, so steady-state per-parameter steps are
nearly clip-invariant; clipping mainly bites during transients, direction changes, and whenever
the clip factor varies step to step. "L4 clips more, therefore takes smaller steps" is therefore
not, by itself, a valid quantitative story under AdamW — it must be checked in measured update
norms (§5), not inferred from clip shares.

## 4. Effective exposure: identical by construction across arms

The step loop (`acquire3.py:828-885`) is scope-independent. Rows per step:
`n_donor = round(batch_size × donor_share)` donor rows drawn first, then
`batch_size − n_donor` replay rows (`acquire3.py:674, 834`), recorded in the run config as
`donor_rows_per_step`/`replay_rows_per_step` (`acquire3.py:694`). With share 0.25 the donor and
replay counts per step are the same integers in L1, L3, and L4 given the same `--batch-size`
(entry value worker-side, BLOCKED-absent). Sampling is permutation-with-replacement-cycle per
pool (`acquire3.py:720-729`) driven by Python `random` seeded with `--seed` (`acquire3.py:453`),
and all arms at seed 11 (resp. 23) consume the streams identically: scope changes no RNG draws
(the forward graph, dropout, flow noise are the same; frozen parameters are still in the
graph). So arms at the same seed see the same batches in the same order — well matched, and
not a confounder source.

Forward/backward cost and graph are also scope-independent: every arm computes the full
transformer + flow-net forward (`objective3.py:105-168`) and backpropagates through it; in
L1/L3, gradients still flow through frozen layers as activations (parameter grads are simply
not materialised where `requires_grad=False`). `flow_batch_multiplier` (default 1 in acquire3,
`acquire3.py:135`; the target repeat is at `objective3.py:158-159`) multiplies flow draws per
row identically across arms. Twin/contrast and retain passes, if the entries enabled them
(`acquire3.py:633, 841-860`), would likewise be scope-independent in count — their PLAST
settings are worker-side (BLOCKED-absent). Checkpoint saves: `--save-every` default
`"250,500,1000"` plus the final step (`acquire3.py:150, 452`); whether 100-step saves exist
depends on the entry override (BLOCKED-absent, §6) — the auditor in §5 handles whatever saves
are present.

## 5. Step-size confounder analysis: can reduced effective step size alone explain L3's DE edge?

Short answer: the naive form of the confounder ("L3 moves less, so DE survives") is **not**
well-defined under this optimizer, and the refined form is testable only with measured update
norms. Three facts from the code discipline the argument:

1. **Per-parameter step size is the same on shared parameters.** L3 and L4 use the identical
   `--lr-backbone`, schedule, clip threshold, and AdamW state size per trained tensor
   (§2–§3). A layer-13 tensor in L3 takes the same ~lr-sized AdamW steps as the same tensor in
   L4 (gradients differ only because the rest of the network around it moves differently).
   Freezing layers 1–12 and `flow_net` removes their displacement; it does not scale down the
   displacement of layers 0, 13–23, or `out_eos`. So "reduced effective step size" cannot mean
   per-parameter step size on the trained subset — that is unchanged by construction.
2. **What does shrink is total backbone displacement** ‖Δ_backbone‖₂ (support ∝ √N) and,
   functionally, the drift of the DE conditioning path through the frozen middle stack. The
   observed DE-retention ordering L1 (.0835) < L3 (.0978–.1060) < L4 (.1113–.1202) is monotone
   in backbone support, which is consistent with **both** hypotheses: (H-size) DE retention is
   a function of how much the backbone moved in total; (H-loc) DE retention benefits
   specifically from keeping the middle layers + `flow_net` fixed while adapting layer 0, the
   late layers, and the EOS head. L1's ES failure at the *fast* encoder LR (20× backbone,
   §2) already shows pure step-size stories are incomplete on the acquisition side: the arm
   with the largest per-parameter steps (encoder at 2e-4) still cannot acquire ES, while L3
   matches L4 on ES with half the backbone support. Acquisition evidently needs backbone
   movement in specific places, not just enough movement somewhere.
3. **The measured edge itself is seed-fragile.** The DE superiority criterion was met at seed
   23 (−0.0209, CI excludes 0) and not at seed 11 (−0.0040, CI includes 0) (`PLAN.md` §13.36).
   Any confounder explanation must also explain why the edge appears in one seed only — a pure
   dose effect (half support in both seeds) predicts a same-signed edge in both seeds, with
   seed 11 merely noisier; the audit cannot resolve this from code. That is a measurement
   question for §6–§7, not a code fact.

**Discriminating predictions (to be settled by measurement, §7):** Under H-size, a joint arm
whose backbone LR is scaled so its *measured* total backbone update norm matches L3's should
reproduce L3's DE retention (and roughly L3's ES). Under H-loc, that dose-matched joint arm
should retain DE like L4 (worse than L3) despite equal total movement, because its movement is
spread over all layers including the ones L3 freezes. The auditor (`plast_update_audit.py`,
this directory) supplies the measured norms the scaling is computed from, per seed, at saves
100/250/500; it also verifies the scope contract directly (frozen tensors bit-identical to the
parent — any `frozen_but_moved` entry would invalidate the arm's scope claim independent of
this analysis).

What the worker-side progress/telemetry logs need to show (all currently BLOCKED-absent, §6):
(a) `progress.jsonl` donor_dev vs replay_dev trajectories (`acquire3.py:751-761`): L3 should
reach L4's donor_dev flow level at a similar step (acquisition not slowed by freezing), while
its replay_dev drift stays smaller — the loss-space analogue of the PER result; if instead L3's
donor_dev lags L4's early and only catches up, part of the DE edge may be "less trained overall
by step 500", which the PER snapshot alone cannot separate. (b) `train_telemetry.jsonl`
`grad_norm_backbone`/`clipping.backbone.clipped_share` (`acquire3.py:866-879`): if L4's backbone
clip binds on a large share of steps while L3's rarely binds, the *effective gradient* dose
differs beyond support size and must be folded into the §7 scaling (the auditor's measured
‖Δ‖ already includes all such effects, which is why the control is scaled on measured Δ, not
on clip shares). (c) `grad_norm_by_group` per layer (`objective3.py:530-537`): if L4's layers
1–12 carry large gradient norms, their freezing in L3 removes a large-magnitude displacement
direction (supporting a localization reading); if they carry negligible gradient, H-size and
H-loc become nearly indistinguishable at this dose and the control's expected separation shrinks.

## 6. BLOCKED-absent (worker-only) unknowns and LAN retrieval checklist

Not available on the development Mac; every item below is required before the §7 control's
scaling factor and the §5 log readings can be computed. Retrieve on the worker (dgx1) via
`$STAGE/cpu.sh` for Python, read-only file copies/summaries only — no checkpoint bytes need to
move for items 1–4; item 5's auditor run reads checkpoints in place on the worker.

1. **BLOCKED-absent — exact PLAST train entry commands/configs.** For each of the 6 arms:
   `exp/nc1/PLAST-L{1,3,4}-S{11,23}/train/config.json` (records every locked option:
   `--lr-backbone`, `--lr-encoder`, `--warmup`, `--lr-min-ratio`, `--clip`, `--weight-decay`,
   `--batch-size`, `--donor-share`, `--flow-batch-multiplier`, twin/anchor weights,
   `save_every`, `trainable_backbone_parameters`, `layers_trained`, `modules_trained` —
   `acquire3.py:676-714`). This settles whether acquire3 defaults held or were overridden.
2. **BLOCKED-absent — `train_telemetry.jsonl` and `progress.jsonl` per arm** (same dirs;
   schemas at `acquire3.py:751-761, 864-885`). Extract the §5(a–c) series; do not retrain.
3. **BLOCKED-absent — checkpoint inventory per arm** (`checkpoint_*.pt` present: 0/100/250/500?)
   and the parent DEACQ-S{11,23} `checkpoint_000500` paths/SHAs (`config.json` `parent` block).
4. **BLOCKED-absent — deployed-tree hashes.** SHA-256 of the worker's deployed
   `upbn/{acquire3,train,objective3,encoder,schema_v3}.py` vs this Mac checkout, to confirm
   the r9 pin equality this audit assumes (`PLAN.md` §13.36 records PLAST9 pinning HEAD;
   symmetric-deployment rule: hash + environment fingerprint, not commit alone).
5. **BLOCKED-absent — auditor run on worker checkpoints** (CPU, `$STAGE/cpu.sh`):
   `python3 plast_update_audit.py --parent <DEACQ-S{seed}/checkpoint_000500.pt> --parent-weights ema --arm L3-S{seed}-500=<path>:scope=selective:layers=0,13-23:modules=out_eos --arm L4-S{seed}-500=<path>:scope=joint --arm L1-S{seed}-500=<path>:scope=encoder --out <receipt>.json`
   for every available save (100/250/500). Outputs needed: backbone ‖Δ‖ and per-module
   update-to-weight per arm/seed/save (the §7 α), encoder ‖Δ‖ comparability across arms, and
   empty `frozen_but_moved`/`missing_in_arm` (accounting for the `lang_film.w` shape growth,
   reported under `shape_mismatch`).

## 7. Matched-update control design (minimal discriminating arm)

**One arm, not a sweep: L4-LRA** — the L4 joint configuration with only `--lr-backbone` scaled
by a factor α chosen from measured update norms so that the control's total backbone
displacement matches L3's. Encoder LR, schedule, clip, batch, share, seed, steps, and readout
protocol are cloned verbatim from the PLAST-L4 entry. Why this direction and not the mirror
(L3 with compensated LR): raising L3's LR to reach L4's total ‖Δ‖ would overshoot the
per-parameter steps on L3's already-shared layers (the very quantities §2 shows are currently
equal), confounding support with dose on the trained subset; scaling L4 down keeps every
per-parameter step ≤ the original and changes exactly one thing — total backbone dose at full
support. α per seed s ∈ {11, 23}:

    α_s = ‖Δ_backbone(L3, s, step 500)‖₂ / ‖Δ_backbone(L4, s, step 500)‖₂

from `plast_update_audit.py` (raw weights vs `--parent-weights ema` parent; backbone =
checkpoint `model` state only). Sanity bound: α should land near √(N_L3/N_L4) ≈ 0.7 if
per-parameter steps are comparable; a value far outside [0.3, 1.0] signals clip/schedule
overrides in the entries and must be resolved from `config.json` (§6 item 1) before queueing —
it is not itself evidence.

Dose validity gate (pre-registered): after training, re-run the auditor on L4-LRA. If its
measured ‖Δ_backbone‖ at 500 deviates from L3's target by >20%, the arm is **dose-invalid**
(AdamW/clip nonlinearity absorbed the scaling) — record it as such; it neither confirms nor
refutes either hypothesis, and no α re-tuning sweep is authorised by this design.

Entry-command template (clone shape from the PLAST-L4 TRAIN entry under gate PLAST9; replace
the bracketed values with that entry's verbatim flags — exact manifests/paths are
BLOCKED-absent, §6 item 1):

    env UPB_GATE_STAGE=PLAST9 <run.sh train invocation of SA-E1-DGX-PLAST-L4-S{11,23}-TRAIN, verbatim except:>
      --scope joint \
      --parent <DEACQ-S{seed}/checkpoint_000500.pt> --parent-weights ema \
      --donor-language es --donor-share <PLAST value, 0.25> \
      --steps 500 --seed <11|23> \
      --lr-backbone <α_s × PLAST --lr-backbone> \
      --out exp/nc1/PLAST-L4LRA-S{seed}/train

followed by the standard readout chain cloned as in
`reviews/20261226_night/plast_readout_entries.py` (ES500-GEN/SCORE + DE500-GEN/SCORE,
GEN → TRAIN, SCORE → GEN, EMA weights, n=100 panels, PLAST9 gate). Runs: 2 (seeds 11 and 23,
same seeds as the matrix — matched seed is what makes the paired comparisons below paired).
Cost: 2 × 500-step trains + readouts, same order as one PLAST seed set (~0.7 GPU-h by the
night's budget snapshots, `PLAN.md` §13.36); zero if §6 item 1 shows `--lr-backbone` was
already scope-dependent (it must not be — if it was, the matrix itself is confounded and this
control is replaced by a config correction, escalated to the coordinator, not silently run).

**Stage-0 screen (0 train GPU-h, precedes any L4-LRA queueing; Neon Q3 amendment):**
read `config.json`/`progress.jsonl` and run this auditor on worker checkpoints first
(Seed-23-only norm/clip spike check, §6); then read existing L4@250 and post-hoc
backbone interpolation θ₀+α_s·Δ_L4 (WiSE-FT, exact ‖Δ‖ match). If either matches or
dominates L3 on (ES, DE), selective freezing is falsified on Pareto grounds and
L4-LRA is not queued. Interpolation failing ES alone does not prove H-loc
(encoder–backbone co-adaptation break) — that failure is what earns L4-LRA its cost.

**Decision rule (pre-registered, paired per-item deltas on the n=100 panels, same bootstrap
as `plast_paired_delta.py`):** Let ΔDE(X,Y) = DE PER(X) − DE PER(Y), negative = better retention.

- **H-loc NOT supported (dose-matched joint matches L3)** if the full 90% CI of
  ΔDE(L4-LRA, L3) lies inside [−0.015, +0.015] at both seeds, **and** L4-LRA ES is
  noninferior to L4 (paired point ≤ +0.015) at both seeds: at matched total backbone
  dose, joint support buys nothing on DE. (Amendment, Neon Q3: a CI merely including
  0 is INCONCLUSIVE, never equivalence — repo rule 1. The original "point within
  ±0.015 with CI including 0" form is withdrawn.)
- **H-loc supported** if ΔDE(L4-LRA, L3) > +0.015 point with paired CI-lo > 0 at seed 23 **and**
  same-signed point at seed 11 (the mirror of the matrix's adopted both-seeds bar, `PLAN.md` §13.36), with
  L4-LRA ES noninferior to L4: equal total movement, worse retention when the movement is
  spread over the layers L3 freezes — the benefit is where the updates are, not how big they are.
- **Else inconclusive** (including any dose-invalid outcome, §7 gate): no Track-S adoption claim
  for selective scope on DE-retention grounds; L3 remains usable only where its ES
  noninferiority alone justifies it. No gate threshold in this rule may be moved after seeing
  results; a failed verdict is kept and the corrected reading appended, per repo rules.

Secondary reads (same runs, no extra GPU): encoder ‖Δ‖ comparability across L1/L3/L4/L4-LRA
(excludes an encoder-dose path to the DE ordering); per-layer ‖Δ‖ at 100/250/500 (does L3's
edge open early, while layers 1–12 in L4 are still near-init, or grow with dose?); the §5
telemetry series for L4-LRA vs L4 (clip-share change under scaled LR).

## 8. Auditor deliverable and verification status

`plast_update_audit.py` (this directory): CPU-only, streams one checkpoint at a time (mmap
load, state dicts released between arms), computes per-module ‖Δ‖ and update-to-weight for
backbone and encoder, checks trainable coverage against the scope spec by name (mirroring
`acquire3.py:183-203` and `objective3.py:516-527` grouping), applies the `--parent-weights ema`
overlay (`acquire3.py:460-469`), and tolerates the `lang_film.w` growth from `add_language`.
Verified on this Mac: `python3 plast_update_audit.py --selftest` → 9 PASS lines + `PASS all`
(synthetic tensors: layer/module classification, frozen-moved flagging, update-to-weight
identity, encoder-always-trains, joint/encoder classification, spec parsing); plus an
end-to-end synthetic-checkpoint run (parent EMA overlay, selective spec, frozen layer flagged,
`lang_film.w` shape mismatch recorded) — the auditor's measured layer norm 0.2 = 0.1·√4 matched
the hand computation (an initial hand expectation of 0.4 in the probe was the probe's error,
not the auditor's).

NOT verified here: everything worker-side (§6); whether PLAST entries overrode any acquire3
default; the actual α values; GPU-path behaviour of the trainer (CPU code reading only —
`requires_grad`/optimizer semantics are PyTorch contracts read from source, not executed on
GPU); and the PER matrix itself, taken as recorded in `PLAN.md` §13.36 / `NIGHT_NOTES.md`.
