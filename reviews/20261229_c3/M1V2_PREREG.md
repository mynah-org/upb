# M1 v2 on-manifold free-running supervision — pre-registration (2026-12-29)

Status: DESIGN-ONLY. No training, capture, or queue entry is authorised by
this document. Implementation (label builder, head training, any trainer
change) needs independent review of the actual code before any run, per
AGENTS.md rule 7, and trainer-revision registration following the r10/r11
pattern. This document freezes the question, arms, labels, controls,
endpoints and kill criteria before any M1 v2 result exists.

## 0. Evidence base (why this experiment, why this form)

Three measured negatives define the problem; none is re-litigated here.

| Source | Measured fact | Consequence for M1 v2 |
|---|---|---|
| M0/D3 pilot (`stage0/PILOT_RECEIPT.md`) | Teacher-forced guided-EOS (weight 0.1, cfg 2, 500 steps, parent D3A3000-EMA) vs plain controls: trail>2s point estimate adverse vs C0 (+2.13pp), ties plain-weight C2 everywhere; `eos_null` flat; dev EOS BCE already ~0.0055–0.0063 in all arms (parent converged on the TF term) | TF EOS-logit supervision is saturated at this dose. Do not raise guided weight; do not re-tune TF EOS. |
| C2 shootout (`stage0/C2_READOUT_RECEIPT.md`, `C2_ARMS_RECEIPT.md`) | Joint TF progress+ending heads (1.0/1.0, heads lr 1e-3, 500 steps, D1-clean pools): TF fit strong (progress MSE 0.0995→0.0026) but battery trail>2s diff −1.06pp CI [−4.26,+1.60] includes 0 (kill ii fired); caps 3 vs 4. Afterwards measured free-running: head MAE 0.039 vs clock 0.144, CI excludes 0 on 83/94 items | The progress representation is present free-running but stopping behaviour does not use it (heads were diagnostics-only). Two competing explanations remain: (H-wire) the head only lacks stop authority + FR calibration; (H-backbone) FR backbone states need adaptation before any readout can stop safely. |
| Track A / torture (`stage0/TRACKA_RECEIPT.md`) | RMS-activity controller v1 (hangover 12f): served trail>2s 0/616 on torture but 11/616 (1.79%) adjudicated content cuts; gates (2)/(3) FAIL, v1 not adopted. ONF trades tails for fewer cuts but still cuts. No RMS config meets boundedness + content safety jointly | A zero-training frontier already exists and is measured. Any learned stop must beat that frontier on the same captures, paired — not merely improve raw trails. Calibration-only control (Arm E) is therefore mandatory. |

Adopted ordering (`review2/HELIUM_RECONCILIATION.md`, PLAN §13.45–13.46):
controller frontier → D1 hygiene → progress shootout (done, negative as
tested) → **M1 v2 on-manifold only**. PLAN §13.46 names the next mechanisms
exactly as here: M1 v2 on-manifold EOS supervision, or a head-wired bounded
controller variant, each with frozen falsifiers before training. This
preregistration tests them in one staged design (§3) instead of choosing
between them by argument.

## 1. Question and hypotheses

Question: does supervision on **free-running (FR) states** — states the
backbone actually visits during serving, including silence tails, babble
and premature stops — labelled by evidence independent of the model,
improve stopping behaviour beyond (a) the same supervision on
teacher-forced (TF) states and (b) the best zero-training calibration of
existing signals?

- H1 (distribution): FR-state head training beats matched-dose TF-state
  head training on held-out FR trajectories (progress MAE, ending
  accuracy). Falsifier: no paired improvement over init and TF control.
- H2 (wiring): a stop rule built from FR-adapted heads beats the RMS
  frontier (trails without cuts) on held-out captures. Falsifier: cuts
  or trails not better than RMS v1 replayed on identical captures.
- H3 (backbone, contingent): if H1/H2 fail at head level, minimal
  late-layer backbone adaptation on FR histories (Arm C) improves raw
  (controller-OFF) battery tails vs the matched plain continuation.
  H3 is not tested in the first experiment (§3).

Explicitly out of scope: blind guided-EOS weight increases
(`--guided-eos-weight` tuning), labels derived from the model's own EOS
trace/stop frame, and any threshold/dose tuning on the locked torture
slice (§4, §12).

## 2. Arms A–E (full design space; §3 picks the first experiment)

All arms share: parent lineage D3A3000-EMA (`checkpoint_003000.pt`,
`SEQSTEP5D3AAR-S23/train/`) → C2 arms (500 steps, seed 23, D1-clean pools;
A0 plain, A1 +TF progress/ending heads carried in the checkpoint payload
key `progress_heads`, `upbn/acquire3.py:815-816`); serving cfg=2,
eos-threshold −1.0, countdown 1.

| Arm | Backbone | Heads | Data states | Can change raw trails? |
|---|---|---|---|---|
| A — fresh heads on FR | frozen | progress+ending, random init | FR captures only | No (diagnostics only) |
| B — C2 heads fine-tuned on FR | frozen | progress+ending, init from A1 payload | FR captures only | No (diagnostics only) |
| C — minimal backbone adaptation | late layers + `out_eos`/`out_norm`, low lr | progress+ending (+ FR EOS term on `out_eos(z_guided)`) | FR histories (second pass) + native TF pass | Yes — the only arm that can |
| D — factorised FR losses | as B (stage 1) / as C (contingent) | progress-only vs ending-only vs both | FR captures | Via B: no; via C: yes |
| E — calibration only | frozen (no training) | none trained; threshold selection on existing heads / native EOS / RMS | FR captures (replay) | Served only, by construction |

Gradient contracts (who updates, where gradients stop):

- A/B/D-stage1: model and encoder fully frozen (`requires_grad=False`);
  cached `z_cond` is a detached tensor (float16 cache → float32). Only the
  two linear head rows update. `out_eos` is read for readout comparison
  only, never trained — no separate "eos-readout" head in stage 1: a third
  readout on `z_guided` would duplicate the progress+ending composite,
  add a serving-incompatible parameter, and is rejected for the first
  experiment (revisit only inside Arm C, where the FR EOS term trains the
  real `out_eos`).
- C (contingent, §7): late transformer layers + `out_eos` + `out_norm`
  update at backbone lr; `flow_net` frozen; encoder receives gradient
  only from the native TF pass (FR pass uses detached text embeddings);
  heads update at heads lr; generation/labels fully detached (offline
  latents, no backprop through rollout or Mimi decode); anchor teacher
  under `no_grad` with RNG restore (existing pattern,
  `upbn/objective3.py:260-300`).
- E: no parameters update. Thresholds are selected by a frozen grid rule
  on the calibration split only (§9).

## 3. Recommended first experiment: M1v2-1 (B + E, with A/D/TF controls)

**Run first: Arm B (existing C2 heads fine-tuned on FR states, backbone
frozen) + Arm E (calibration-only controls on the same captures), with
Arm A (fresh FR heads) and Arm D (progress-only / ending-only ablations)
as offline analyses on the identical frozen dataset. Arm C is
pre-designed (§7) but gated: it starts only if M1v2-1 kills H1/H2.**

Justification — cheapest design that discriminates the live explanations:

1. C2 left exactly two explanations (H-wire vs H-backbone). B+E separates
   them for ~0.3 GPU-h: if FR-adapted heads + a calibrated rule beat the
   RMS frontier, the TF→FR shift was a head-calibration problem and
   backbone surgery is unnecessary; if heads improve but the frontier
   still fails, or heads do not improve at all, H-wire is falsified and
   Arm C is the justified next spend. Jumping straight to C would waste
   its larger implementation risk (second-pass parity, §7) and a positive
   C result would be unattributable (heads? wiring? backbone? dose?).
2. B needs **no trainer change and no rollout code**: it trains two
   linear rows on cached `z_cond` trajectories — the exact objects the
   s0gate3/factorial forks already record and `c2_auc.py` already scores.
   The TF-matched control (§6) is the same code on TF-cached states.
3. E is free except captures, and non-optional: Track A proved a
   zero-training rule already reaches 0% served trails (at 1.79% cuts).
   Without E, a B "win" over native EOS would prove nothing.
4. A and D cost no GPU (same dataset, minutes of linear-head training)
   and answer attribution questions (init value; which factorised head
   carries the stop) that would otherwise need a second capture round.
5. Honest endpoint scoping: with the backbone frozen, **raw battery
   trails cannot move** for A/B/D-stage1. Their primary endpoints are
   held-out FR head accuracy and served (replay) frontier (§9).
   Claiming raw-trail improvement for a frozen backbone would be
   vacuous; raw trails become primary only for Arm C.

Rejected as first experiment: C-first (above); A-only (cannot attribute
to FR vs init, and fresh heads discard the TF representation already
measured at FR MAE 0.039); E-only (already answered in shape by Track A —
RMS frontier known; head-rule calibration needs B's FR heads to be a new
test, though E on the TF heads is included as control E-TF).

## 4. Trajectory generation protocol (M1v2-1 captures)

Generator checkpoint: **C2 A1** — `exp/nc1/N28C2A1-S23/train/checkpoint_000500.pt`,
EMA weights (`--weights ema`), the checkpoint whose `progress_heads`
payload Arm B initialises from and whose battery baseline already exists
(`c2_battery.json`, 188 gens). Captures, head training and all within-
experiment comparisons share this one backbone; Track-A numbers are cited
for frontier shape only, never as paired controls here. (Arm C's parent
differs — §7.)

Fork: `s0gate3_gen.py` generation lane as deployed for SA-N28-C2CAP-S12
(`stage0/build_c2cap_entry.py`): pinned evaluator with recording loop,
per-frame `z_cond`/`z_null` (float16), guided `z`, `eos`/`eos_cond`/
`eos_null` traces and generated latents in each diag `.npz` (factorial
fork contract, `stage0/factorial_branch_gen.py:248-260`). Coordinator
must hash-verify the deployed fork file SHA-256 against the locally
tested revision and record evaluator bundle rev + encoder hash in the
capture receipt (A1 was trained with encoder `0c97d8cf…`; the C2CAP entry
pins the matching bundle — reuse that pin, do not re-derive it).
Generation settings, identical to C2CAP except seeds/panel:
`--cfg 2 --lang-mode true --unknown-language null --weights ema
--min-seconds 0 --max-seconds 30 --max-frames 375 --eos-threshold -1.0
--eos-countdown 1`. The 375-frame cap (vs battery 175) is deliberate for
captures: FR tails past 14 s are training signal here; battery endpoints
keep their own protocol unchanged. Temperature is the evaluator default
(recorded in the entry config; not overridden).

Panel and splits (frozen before any capture): base panel is the torture
panel `panel_torture.jsonl` (308 held-out items, deduped; `TORTURE_SPEC.md`),
split **by item** with a deterministic hash rule recorded in the pool
receipt (sha256 of filename; DEV if first byte < 128, stratified sanity
reported per language). Within DEV, TRAIN if the second hash byte < 158
(≈62%, expected ≈95 items), else HOLDOUT (expected ≈59). Top-up rule if
TRAIN < 80 items: add DEV-HOLDOUT items in hash order until 80 — the rule
is frozen here, the realised lists are frozen by file hash in the receipt
before generation. LOCKED (≈154 items) is never generated, labelled,
calibrated or threshold-tuned on in M1v2-1; it is reserved for the
contingent confirmation (§9) and Arm C guardrail.

Seeds (generation noise): TRAIN captures seed **101** (one per item,
≈94 gens); HOLDOUT captures seed **202** (one per item). Battery seeds
11/29 and training seed 23 are never used for M1v2-1 captures. Item, not
seed, is the split unit everywhere: no item appears in both TRAIN and
HOLDOUT, so head generalisation is measured on unseen texts/speakers.

Symmetric deployment: capture + labelling scripts deployed to dgx1/dgx2
with identical code/env fingerprint recorded (AGENTS rule 11); the two
capture entries (101/202) may run in parallel on different workers —
identical environment, partitioned work. Queueing goes through
`clone_guard.verify_entry_before_queue` on every entry; a wrapper never
run before is smoke-released on ONE entry first and its output files read
(exit 0 is not a pass). The readout chain (labelling → head metrics →
frontier replay) must run on a worker after each generation stage, not
only on the development machine.

## 5. Label construction (independent evidence only)

Labels derive from the generated **wav + reference IPA** only. The model's
EOS trace, stop frame and `ended` flag are stored for readout comparison
and are **never read by the label builder** (audited in review; the
builder takes wav path + panel row as inputs, mirroring
`stage0/build_progress_labels.py`).

Per trajectory, two independent label streams at latent-frame resolution
(12.5 fps; frame *t* starts at *t*/12.5 s; frame-start semantics as in
`upbn/progress_labels.py:51-58`):

1. **Acoustic ending** (STIT `speech_bounds.measure_file` on the wav, the
   estimator `analyze_battery.py` already uses): `speech_end_s =
   total_s − trail_s_est`. `acoustic_done[t] = 1` iff *t*/12.5 ≥
   `speech_end_s`. `speech_found=False` → reject trajectory entirely.
2. **Linguistic completion** (XLSR-53 CTC forced alignment of the wav to
   the target phones — same recogniser/vocab path as
   `build_progress_labels.py`/`c2_auc.py`): phones via
   `stit.phonetics.segment` per word → `map_phones` → `viterbi_states` →
   phone-owner states → `remaining_fraction` (frame-start remaining
   phones / total). `content_done[t] = (remaining[t] == 0)`.

Frame alignment gate: truncate all streams (`z_cond`, labels) to the
common minimum length with the excess masked out; reject the trajectory
if truncation exceeds 5% of frames or `len(z_cond)` differs from kept
latent frames by >1 (fork invariant: one `z_cond` row per kept frame,
plus the terminal row — coordinator asserts the exact row accounting in
the builder tests on the C2CAP precedent, 83/94 items scored).

Trajectory classes and per-head masks (the factorisation is in the masks,
not only in Arm D): a trajectory may supervise one head and not the other.

| Class (measured, frozen rules) | Progress mask | Ending mask | Rationale |
|---|---|---|---|
| Complete: alignment reaches last phone; `speech_span/ref_dur ≤ 1.8` | all frames | all frames | Both labels trustworthy |
| Silence/babble tail to cap: complete, then long post-completion audio | all frames | all frames | The money class: frames after `content_done` (silence) or with spurious speech (babble) teach ending ≠ content |
| Omission / premature stop: alignment incomplete (never reaches last phone) | **0 everywhere** | per `speech_bounds` | Forced alignment cannot localise unconsumed phones; renormalising would fabricate labels (fail-closed contract, `progress_labels.py:11-14`) |
| Babble/repetition-long: alignment completes but `effective_speech_s_est / ref_duration > 1.8` or `total_s/ref_dur > 2.2` | **0 everywhere** | per `speech_bounds` (done=0 through babble) | Monotone alignment over repeated material does not identify which pass consumed a phone |
| Unmapped phones (inventory-bound, e.g. xh clicks) / `viterbi_states=None` | 0 everywhere | per `speech_bounds` | Same as C2 label QA: report coverage per language, exclude, never guess |
| No speech found / missing wav / frame mismatch > gate | 0 | 0 (rejected) | No independent evidence exists |

Partial-consumption accounting for classification only: the builder
records consumed-fraction-at-end from raw Viterbi states (max target
index + 1) / total **before** calling the fail-closed
`remaining_fraction`; incomplete alignments are classified, never repaired.

QA gates (pool receipt, before any training — a failed gate stops the
experiment as INCONCLUSIVE, §9):

- G-L1: usable progress trajectories ≥ 80 in TRAIN and ≥ 40 in HOLDOUT;
  per-language counts reported; a language with < 5 usable progress
  trajectories is reported INCONCLUSIVE for that language and excluded
  from pooled metrics by the pre-registered rule (no silent pooling).
- G-L2: ending positives (frames with `acoustic_done=1`) reported per
  trajectory; median positives/row ≥ 2 in TRAIN (degenerate-lane check
  inherited from `SHOOTOUT_PREREG.md`), else the ending lane is flagged
  before training, not after results.
- G-L3: spot-check — coordinator listens to / inspects ≥ 10 TRAIN
  trajectories stratified by class (complete, tail, babble, omission)
  with wav + labels overlaid; CTC content-complete agreement with the
  audible completion claimed; disagreement > 10% of checked items →
  labels invalid, stop (falsifier F2, §11).
- G-L4: builder audit — no read of `eos*` arrays, stop frame or `ended`
  in label code paths (grep + unit test with permuted EOS arrays proving
  label invariance).

Output: one FR manifest jsonl (per trajectory: item, language, seed,
checkpoint/latent/z file refs + SHA-256, `T`, `remaining` or null,
`acoustic_done`, masks, class, `speech_end_s`, durations, phone counts)
plus the pool receipt (counts by class/language, rejects with reasons —
never repaired, following `build_progress_labels.py`).

## 6. M1v2-1 head training (offline, frozen hyperparameters)

Deliberately **no trainer change** for M1v2-1: the backbone is frozen, so
an offline training script over the cached manifest (§5) is the smallest
correct implementation and reuses the `progress_heads` payload format
(`c2_auc.py:27-31` loading pattern: `Linear(d,1)` rows, `d =
out_eos.in_features`). The script is new code requiring review + tests
(masked rows, class masks, init strict-load, label-invariance G-L4) — it
does not touch `upbn/` or `tests/` in this design step; the coordinator
places and registers it at implementation time.

Frozen training contract (identical for B, TF control, A, D ablations —
only init/data/mask differ as tabled):

- Loss: progress masked MSE on `sigmoid(head(z_cond))` and ending masked
  BCE-with-logits, weights 1.0/1.0 — bit-for-bit the C2 loss forms
  (`upbn/objective3.py:233-248`), masks from §5 classes. No frame
  oversampling: natural frame distribution (tail/positive rates reported
  in the pool receipt, not reweighted — reweighting would be a tuning knob).
- Optimiser: AdamW lr 1e-3, betas (0.9, 0.95), weight-decay 0 (the
  `progress_heads` group of `upbn/acquire3.py:698-699`), warmup 25 steps
  linear then constant (scaled analogue of the C2 `lr_factor` pattern,
  `acquire3.py:909-910`), grad-clip 1.0 on head params, batch = 8
  trajectories (variable length, masked), **250 steps** frozen.
- Checkpoints saved at steps 0/50/250 in payload format. Primary readout
  uses step 250 only; 0/50 exist solely for the dose diagnostic (§11) —
  no early-stopped checkpoint may be promoted post hoc.

| Run | Init | States | Masks/loss | Role |
|---|---|---|---|---|
| B (primary) | A1 `progress_heads` (strict load) | FR captures, TRAIN seed 101 | §5 masks, both heads 1.0 | H1/H2 test |
| TF control | same A1 init | TF states from **reference audio of the same TRAIN items** | C2-style reference-alignment masks, both heads | Matched-dose control: same items/prompts, optimiser, steps, batch; only state distribution differs |
| A | random (torch seed 7 frozen) | FR captures | §5 masks, both heads | Init-value ablation (offline, no GPU) |
| D-prog / D-end | A1 init | FR captures | progress-only / ending-only | Factorisation ablation (offline) |
| Init (step 0) | A1 as-is | — | — | Zero-cost control already measured FR at MAE 0.039 vs clock |

TF-control dataset: teacher-forced `z_cond` pass over the reference
latents of TRAIN items with the frozen A1 backbone/encoder (one pass,
GPU-minutes; implementation via the same `assemble`/`_backbone_z` route
as `native_loss3`, `objective3.py:88-93,198-199`, under `no_grad`), labels
from the existing reference-alignment builder path
(`build_progress_labels.py`). Trajectory-batch steps are the matched unit
(primary); frame-presentation counts are reported in the receipt. If the
TF capture proves infeasible at smoke, the pre-registered downgrade is:
B-vs-init only, and any positive claim is downgraded to "FR fine-tuning
vs no fine-tuning" — FR-vs-TF attribution is then explicitly not credited.

## 7. Contingent Arm C — trainer integration sketch (only if §9 gate fires)

Parent: D3A3000-EMA `checkpoint_003000.pt` (fresh start, not stacked on
A1, so C is attributable against the existing matched control below).
Matched control: existing **C2 A0** (plain 500-step continuation from the
same parent, seed 23, D1-clean pools, `c2_battery.json` readout) — reuse
only after config identity is diffed field-by-field (`config.json`)
between A0 and the C entry; every field matches except the FR/scoped
fields listed here, and the diff is recorded in the entry receipt.

New objective code in `upbn/objective3.py`, following the guided-EOS and
C2 patterns exactly (weights 0 ⇒ bit-identical to today):

- `fr_terms3(model, enc, batch, *, assemble, fr_heads, fr_cfg=2.0,
  fr_eos_weight, fr_progress_weight, fr_ending_weight)`:
  second pass over **generated latents** (`batch["fr_latents"]`, raw
  space converted from the manifest's stored normalised `lat` via
  `emb_std/emb_mean`, cf. factorial fork `lat_raw` conversion): cond pass
  (`keep_text=keep_voice=True` rows only) and null pass sliced to the same
  rows, under `rng_restore(body_rng)` snapshot/restore exactly as the
  guided pass (`objective3.py:213-228`), then
  `z_guided = z_null + fr_cfg*(z_cond − z_null)`. Losses, all masked by
  §5 masks carried in the FR manifest:
  (a) BCE on `out_eos(z_guided)` vs per-frame `should_stop`
  (= `content_done ∧ acoustic_done`, detached label tensor);
  (b) masked MSE on `fr_heads["progress"](z_cond)` vs `remaining`
  (frame-start semantics);
  (c) masked BCE on `fr_heads["ending"](z_cond)` vs `acoustic_done`.
  **No flow term on FR latents** (self-target flow would collapse);
  flow/EOS TF terms come only from the unchanged `native_loss3` pass.
  Text embeddings in the FR pass are detached copies, so FR losses cannot
  train the encoder (encoder still trains from the native pass, matched
  to A0).
- Gradient contract: (a) → `out_eos` + backbone both branches;
  (b),(c) → heads + backbone (that is H3); `flow_net` frozen by scope;
  teacher/anchor `no_grad` + RNG restore as today. `fr_heads` defaults to
  the existing `progress_heads` dict (same payload key, same strict
  resume checks, `acquire3.py:709-718`).

`upbn/acquire3.py` changes, mirroring C2 (`acquire3.py:65,158-165,682-699`):

- Flags: `--fr-eos-weight` (0.1), `--fr-progress-weight` (1.0),
  `--fr-ending-weight` (1.0), `--fr-cfg` (2.0), `--fr-manifest` (required
  iff any FR weight > 0), `--fr-batch` (2 trajectories/step). All weights
  finite ≥ 0 validated; all added to `RESUME_LOCKED` (`acquire3.py:66-74`)
  with an `FR_DEFAULTS` dict (absent in old checkpoints = off, cf.
  `GUIDED_DEFAULTS`/`C2_DEFAULTS`).
- Coverage gate mirroring C2 (`acquire3.py:687-691`): any FR weight > 0
  with no sampled FR row carrying the corresponding labels → refuse
  (fail-closed, never a silent no-op head).
- Batch mixing: native batch unchanged (batch 8, `donor_share` 0.25,
  `flow_batch_multiplier` 4, pilot-identical anchors
  `anchor_vel_weight=1.0, anchor_eos_weight=0.01, anchor_z_weight=0`);
  FR trajectories drawn per step via the existing `draw()` helper under a
  new `"fr"` sampler key (persisted automatically in
  `payload["acq_sampler"]`, `acquire3.py:810`). FR draws use a
  domain-separated local Generator seeded by one draw from the restored
  stream (anchor-vel pattern, `objective3.py:286-298`) so the native RNG
  stream is unshifted when FR is on, and bit-identical when off.
- Scope: `--scope selective --selective-layers 20,21,22,23
  --selective-modules out_eos,out_norm` (last 4 of 24 layers via existing
  `set_scope`, `acquire3.py:200-219`); `--lr-backbone 1e-5` (warmup 100,
  as C2 arms), `--lr-progress-heads 1e-3`, `--lr-encoder 2e-4` (native
  pass only), 500 steps, seed 23 for both training and FR sampling streams
  as recorded in config. Heads excluded from EMA as today
  (`acquire3.py:701-704`); backbone EMA carries the adaptation (battery
  reads EMA weights, as all prior arms).
- Save/resume: `payload["progress_heads"]` unchanged; config gains
  `fr_manifest_sha256` + `fr_label_coverage` block mirroring
  `c2_label_coverage` (`acquire3.py:769-776`) inside the existing
  `manifests_sha256` pattern; resume refuses on FR-weight/manifest-hash
  mismatch via `RESUME_LOCKED` + heads-key strict checks. Telemetry gains
  `fr_eos/fr_progress/fr_ending/fr_frames` keys (one schema, cf. C2).
- Registration: new trainer revision (r12) + stage name registered and
  pinned (sources list refreshed) before any arm — the r10→r11 refusal
  sequence in `C2_ARMS_RECEIPT.md` is the cautionary precedent: pin every
  new/changed file first, expect refusals, never train on a refusal.

Parity gate for C (blocking, before training): recomputed `z_cond` from
generated latents (second pass) vs captured `z_cond` on ≥10 HOLDOUT
items: median cosine ≥ 0.99 required to proceed (per-item values
reported). S0 gate (iii) already showed strict 1e-3 full-trajectory
fidelity fails on en at bf16 (`TRACKA_RECEIPT.md`), so this gate is
cosine-level, not absolute-error. If parity fails, Arm C in this form is
INCONCLUSIVE-implementation (not a mechanism negative) and stops; an
online-rollout variant would need its own preregistration.

6-step smoke on ONE entry first (steps=6, same flags), output files read,
then the 500-step entry via `clone_guard`. Entry IDs, run dirs and bundle
rev are assigned at LAN time from the registered revision — not guessed here.

## 8. Matched controls (summary)

| Comparison | Matched on | Control |
|---|---|---|
| B vs TF control (§6) | parent A1, head init, optimiser, steps (250), batch (8 traj), TRAIN items/prompts | TF states + reference labels, same items |
| B vs init | parent, heads at step 0, HOLDOUT items/seeds | A1 heads unmodified (existing C2CAP-style readout, recomputed on HOLDOUT captures) |
| Any head vs clock | HOLDOUT items | Elapsed-time clock from panel reference duration (`c2_auc.py:78-79`) |
| E rules vs each other | identical HOLDOUT captures, paired by item | E-TF (TF heads, same grid), E-N (native guided-EOS threshold sweep), E-R (RMS hangover-12f v1 replay) |
| Arm C vs A0 (contingent) | parent D3A3000-EMA, data order recipe, seed 23, 500 steps, anchors, native TF terms | Existing C2 A0 checkpoint + battery after config diff (§7) — the "A0 plain TF continuation control" |

No arm shops across parents, seeds or panels after seeing results; any
control that cannot be matched is declared, and the affected claim is
downgraded in the readout (§6 TF downgrade is the pre-registered example).

## 9. Endpoints and frozen kill criteria

### M1v2-1 primary endpoints (HOLDOUT captures, seed 202, paired by item)

- **P1 — head accuracy:** progress MAE (overall and tail-slice: frames
  from first `content_done` onward, where TF→FR shift concentrates) for
  B vs init vs TF control vs clock; ending-head AUC/BCE vs
  `acoustic_done`. Item bootstrap, 2000 resamples, rng seed 7 (the
  `c2_auc.py:93-102` pattern). Per-language results reported; pooled
  metrics exclude languages failing G-L1 by the frozen rule. Note the C2
  caveat: content-complete AUC saturated at 1.0 for every signal — AUC is
  secondary; MAE (the discriminating C2 metric) is primary.
- **P2 — served frontier (offline replay):** stop rules applied to the
  captured trajectories/wavs. Replay is exact for trail/cut purposes
  because stopping does not alter the emitted prefix (Track A in-loop
  prefix identity, max diff ≤ 9.2e-5). Rules:
  - **H-rule (primary):** stop when `progress_head ≤ τp` **and**
    `ending_prob ≥ τe`, both sustained 3 consecutive frames (0.24 s).
    Grid frozen: τp ∈ {0.05, 0.10, 0.20}, τe ∈ {0.5, 0.8}. Selection on
    TRAIN replay only, lexicographic: fewest adjudicated cuts, then
    lowest trail>2s rate, then lowest trail p95. Selected (τp, τe) frozen
    before HOLDOUT readout; the same rule form is used for E-TF with TF
    heads (own grid selection on TRAIN, same lexicographic rule).
  - **E-N:** native `eos_guided` threshold sweep {−4,−2,−1,0,1,2},
    countdown-1 semantics, same selection rule on TRAIN.
  - **E-R:** RMS hangover 12f hysteresis v1 exactly as `torture_readout.py`
    (no selection).
  Metrics per rule, paired vs E-R and vs native: served trail>2s rate,
  trail p50/p90/p95/max, cap rate (stop never fires → FAILED_BOUNDED
  counted, never silent), and **adjudicated content cuts**: at stop
  frame *s*, cut iff CTC `remaining[s] > 0.10` **and** post-stop OFF-wav
  activity ≥ 3 hysteresis frames (torture-readout adjudication form);
  remaining>0.10 with incomplete alignment → AMBIGUOUS_OMIT (counted
  separately, neither safe nor cut); post-stop activity with
  `remaining==0` → babble/empty tail (safe stop, counted separately).
  Cut items are listed by name, never only aggregated.

### M1v2-1 kill / gate criteria (frozen)

- **K1 (labels):** G-L1/G-L2/G-L3/G-L4 fail → INCONCLUSIVE, stop. No
  training on a failed label pool.
- **K2 (H1):** B tail-MAE not better than init (paired 95% CI includes
  ≥ 0) **and** not better than TF control → FR head adaptation falsified
  in this form; Arm C gate assessed with E results.
- **K3 (H2):** H-rule (B) adjudicated cuts ≥ E-R cuts on HOLDOUT, or
  H-rule trail>2s ≥ native trail>2s on HOLDOUT → head-wired stop does not
  beat the zero-training frontier; do not proceed to locked confirmation
  with this rule.
- **Gate to locked confirmation** (all required): K2 not fired (B beats
  init **and** TF control on tail-MAE, CI excluding 0), H-rule cuts <
  E-R cuts paired on HOLDOUT, H-rule trail>2s < native. Confirmation
  (contingent, §10) then runs the H-rule in the controller fork on the
  permanent battery (188 gens, seeds 11/29) and TORTURE-LOCKED slice,
  with frozen adoption bars: served trail>2s ≤ 1% observed item-level,
  trail p95 < 1.04 s (beats the v1 structural floor), adjudicated cuts
  ≤ 0.5%. DEV/HOLDOUT sizes (≈59 items) cannot support adoption-grade
  rates — they support only this gate; rule-of-three bounds are reported,
  zero observed is never reported as zero probability (Helium Q4 form).

### Guardrails

- Flow degradation: not applicable to M1v2-1 (backbone frozen — raw
  generations are bit-identical by construction; asserted by wav SHA
  comparison on replay inputs). For Arm C: flow dev loss degradation
  > 2% relative at matched steps vs A0 telemetry kills C (C2 kill iii form).
- Content-cut guardrail (Arm C): premature-stop proxy `dur_ratio < 0.6`
  and CTC-remaining-at-stop on the battery (pilot form), **plus**
  torture-style adjudication on a DEV torture slice generations for C
  vs A0 before any promotion talk. Guardrail breach (> +2pp premature
  vs control, paired CI > 0 — pilot guardrail form) rejects the arm
  regardless of trail improvement.
- Arm C primary (contingent, frozen now): raw (controller-OFF) battery
  trail>2s and cap rate, C vs A0 paired (188 gens/arm, item bootstrap).
  Kill: trail>2s CI includes 0 and caps not improved (C2 kill ii form),
  or flow kill above, or guardrail breach.

## 10. GPU cost and LAN dependency order

Estimates from prior stage estimates (pilot: 500-step plain arm ≈0.25 h,
battery 188 gens ≈0.3 h; C2CAP-style 94-gen capture entry precedent;
task convention 500-step arms ≈0.3 h stage estimate each). Re-read the
budget guard at LAN start (PLAN §13.45 snapshot: 146.4 GPU-h remaining
of 380); figures below are stage estimates, guard accounting is authoritative.

| Stage | GPU-h (est.) | Notes |
|---|---|---|
| TRAIN captures ≈94 gens (seed 101) | ~0.15 | s0gate3 fork entry |
| HOLDOUT captures ≈59 gens (seed 202) | ~0.10 | parallelisable on dgx2 |
| TF-control capture pass (94 ref encodes, `no_grad`) | ~0.05–0.10 | coordinator confirms at smoke |
| Head training B/TF/A/D (offline, cached z) | <0.05 | CPU-feasible; worker CPU via `cpu.sh` |
| Labelling CTC+`speech_bounds` ≈155 wavs | 0 (CPU) | ~0.5–1 h wall CPU on worker; gates §5 |
| **M1v2-1 subtotal** | **≈0.3–0.4** | |
| Contingent locked confirmation (battery 188 + torture-locked ≈154, fork gens) | ~0.55 | only if §9 gate passes |
| Contingent Arm C: smoke + 500-step arm (~0.3) + battery (~0.3) + DEV guardrail gens (C+A0, ≈308 gens ~0.5) | ~1.1 | only if K2/K3 fire with labels valid |

Dependency order (each step reads the previous step's output files):

0. Freeze split lists (hash rule §4) + this preregistration reviewed.
1. Register/deploy capture + labelling + head-training scripts on both
   workers (SHA-256 + env fingerprint recorded); unit tests incl. G-L4.
2. Smoke ONE capture entry (few items); verify npz fields, row accounting.
3. GPU captures seed 101 (TRAIN) and seed 202 (HOLDOUT), clone-guard verified.
4. Worker CPU labelling → pool receipt; QA gates G-L1…G-L4 adjudicated.
5. TF-control capture pass; offline head trainings (B, TF, A, D) + P1 readout.
6. E-rule calibration on TRAIN replay; HOLDOUT P2 readout; K2/K3 adjudicated.
7a. Gate pass → locked confirmation fork generations + adoption readout.
7b. Gate fail (labels valid) → Arm C: r12 registration, tests, parity gate,
    6-step smoke, 500-step entry, battery + guardrail readouts.
8. Receipts + ledger/STATE updates at whichever terminal step fires;
   no promotion or publication from any step without owner GO.

## 11. Falsification: whole direction vs this form

Falsifies the **whole FR-supervision direction** (at any practicable dose,
pending new justification — not merely "tune further"):

- **F1:** B+E fails K2/K3 **and** Arm C (500 steps, late layers, clean
  flow telemetry, parity passed) fails its battery kill (§9). Then
  on-manifold FR supervision at this scale does not fix stopping; the
  binding constraint lies elsewhere (e.g. the inherited duration/cliff
  prior, flow sampling itself, or genuinely requires optimisation
  through the rollout). Reopening needs a new mechanism hypothesis, not
  a dose/weight sweep.
- **F2:** G-L3 spot-check shows independent labels disagree with audible
  completion on > 10% of checked items. The FR *signal* is invalid;
  the direction is blocked until the measurement instrument improves.
  This is INCONCLUSIVE for the mechanism, negative for the instrument.
- **F3:** Oracle replay (stop at true `content_done ∧ acoustic_done`
  from §5 labels) still fails the frontier — i.e. long babble/silence
  is already generated before completion. Stopping supervision cannot
  repair upstream generation; the problem is content generation, not
  termination. (Oracle numbers are reported from HOLDOUT replay
  regardless of outcome — free, and they bound every rule.)

Falsifies only **this form** (direction survives, next form must change
a named variable):

- B fails K2 but learning curve (step 0/50/250 checkpoints) still
  improving at 250 → dose form, not distribution form.
- B improves P1 but fails K3 while C passes → backbone must move (H3).
- Excluded classes (babble-long, omission) dominate TRAIN rejects →
  progress-mask bias form: the hardest FR states never supervise;
  a form that labels them (e.g. segment-level or RL reward) is a
  different mechanism, needing its own preregistration.
- Arm C parity gate fails → second-pass implementation form only (§7).

## 12. Explicit-avoid compliance

- No blind guided-EOS weight increase: `--guided-eos-weight` untouched;
  M1v2-1 trains no EOS logit at all; Arm C's FR EOS term is at the frozen
  0.1 on externally labelled FR states — a different variable, changed once.
- No self-generated labels from native EOS: §5 builder inputs are wav +
  reference IPA; G-L4 audits + permutation test; EOS traces are readout-only.
- No tuning on the torture panel: TORTURE split DEV/LOCKED by item hash
  (§4); all training/calibration/selection on DEV only; LOCKED touched
  once, only by the contingent confirmation with frozen rules/thresholds.
- No threshold/weight/layer shopping after results: grids, doses,
  layers, weights and selection rules above are the frozen set; anything
  else is a new preregistration.

## 13. Top risks and implementation checklist for the coordinator

Top risks (ordered):

1. **Label validity on generated audio** (babble/repetition/omission):
   forced CTC alignment can hallucinate completion; mitigations are the
   class masks (§5), G-L3 spot-check, and F2/F3 diagnostics. Residual
   risk: progress loss biased toward easy complete trajectories.
2. **Small DEV numbers:** HOLDOUT ≈59 items → wide served-rate CIs.
   Mitigated by making P1 (paired MAE, high-power as in C2) primary and
   P2 a gate, with locked confirmation for adoption-grade claims.
3. **float16 cached `z_cond`:** quantisation noise floor (~0.003 on the
   guided path per fork verification) vs C2 FR MAE 0.039 — acceptable,
   but the builder must load as float32 and never train on bf16-rounded
   targets.
4. **Arm C second-pass parity** may fail (S0 strict fidelity already
   failed on en): gated in §7; M1v2-1 is immune (cached states).
5. **Inventory-bound coverage:** languages with unmapped phones
   (xh clicks in LABEL_SMOKE) may drop out of progress metrics —
   per-language INCONCLUSIVE reporting, never silent pooling (G-L1).

Implementation checklist (future step, not this document): capture entry
builder (C2CAP clone pattern) → label builder + pool receipt → offline
head trainer + TF capture → replay/frontier readout (`c2_auc.py` +
`analyze_battery.py`/`torture_readout.py` reuse, no new evaluators) →
reviews at each new component → clone-guard queueing → receipts. Reuse
existing measurement code before writing any new evaluator (AGENTS rule 9).



