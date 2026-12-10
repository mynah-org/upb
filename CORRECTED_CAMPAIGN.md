# Corrected training campaign (R10) — roadmap, gates and budgets

Status: **PREPARED, NOT LAUNCHED.** Owner GO of 2026-12-10 covers the corrective phase (infrastructure fixes,
retrospective evaluation, reclassification, this design). No arm below starts before gates G0-G2.

Objective (unchanged): one compact shared backbone that acquires, retains, composes and reuses phonetic
capabilities across languages and speakers, with no inference-time module and no per-language model.

Sources: `reviews/20261210_neon_training_review/` (review, VERIFICATION.md, RECLASSIFICATION.md).

## 1. What is fixed and how it is versioned

| Item | Where | Test |
|---|---|---|
| Constant loss weight (log-variance 0.0), outside optimiser / clipping / EMA, checkpoint keys unchanged | `upbn/objective3.py` `fix_flow_weight` | `tests/test_objective3.py` (3 tests) |
| Separate terms: flow_diag, flow_distill, EOS, twin, anchor; gradient norm per module; clip statistics | `objective3.native_loss3`, `grad_report`; `acquire3.ClipStats` | idem |
| True / twin share encoder dropouts, voice decision, noise, flow time | `objective3.contrast_terms3` | exact-zero gap test, both encoders |
| Configured voice dropout in the contrast pass | idem (`--voice-dropout`, `--donor-voice-dropout`) | idem |
| No replay draw for a disabled objective | `upbn/acquire3.py` (invariance term not present) | by construction |
| flow_diag-only margin, optional frame selection | `contrast_terms3`, `frame_selection` | idem |
| Module scopes (flow head, input projection, voice projection) | `acquire3.set_scope` | idem |
| Function-space anchor to the frozen parent; history noise | `native_loss3` | idem |
| Reuse tables: deletion rate, missing values | `experiments/r9/acq/reuse/reuse_table.py` | `tests/test_reuse_table.py`; tables regenerated under `summaries/reuse_r2/` |
| One GPU workload per machine across lanes, restart after reboot | `experiments/r9/ops/serial_gate.py` | `tests/test_serial_gate.py` |

Revision-2 trainers (`upbn/train.py`, `upbn/acquire.py`) and everything they produced are untouched. Revision 3
is deployed in a separate directory on each worker (`.../upb_native_r9/v3/`, hashes in `SOURCES.sha256`, checked
by every job's preflight). Running and queued revision-2 jobs keep their configuration.

Not yet done (needed before the stage that uses it): parent trainer wrapper with the fixed weight (stage C6
parents are the existing ones, so not needed earlier); per-row voice dropout for donor rows of the main batch
(stage C5); STIT cases for the data-contract defects (section 6).

## 2. Gates

| Gate | Condition | Evidence |
|---|---|---|
| G0 pending evidence reconciled | stratified / batch-multiplier / replay-only controls (A4KS, A4KF, A4KC, A0C, A0K), parent host cells and A2K2 of the reuse panel, REPA zero-weight arm: read and recorded | readouts in `reviews/20261209_r9_recovery/` |
| G1 preflight | `R9d-ACQ3-SMOKE-{FLAT,HYBRID}` PASS: all corrected paths on, bit-exact resume, loss weight inert, telemetry complete; unit tests pass on a worker | `runs/ACQ3-SMOKE-*A/smoke.json` |
| G2 retrospective | fixed-weight dev terms of existing checkpoints and the interpolation points read | `runs/RETRO/*_terms.json`, `runs/INTERP-FLAT-A4K/` |
| G3 bridge | revision-3 replication of A4K reproduces its acquisition within the paired interval, or the difference is explained | C0 |
| G4 retention | replay-only control within ±.010 mean PER of the parent and ≤ +.015 on each calibrated language | C1 |
| G5 acquisition | q ≥ .60 with twin false alarm ≤ .06 and G4's retention bound on the acquisition arm | C2-C3 |

A failed gate is recorded as failed and stops the stages that depend on it; criteria are not revised after the
readout.

## 3. Selection and reporting

- Every panel is split once into SELECT and REPORT halves by the parity of the first hex digit of
  `sha256("upb-select-report-20261210:" + key)` (key = sentence file name, or pair unit for host-text pairs),
  before any revision-3 or interpolation result is read. Amended 2026-12-10 10:22 UTC, still before any such
  result existed: the first wording used the unsalted digest, which cannot split panels that were built by
  taking the rows with the smallest unsalted digest (found on a dry run over existing revision-2 readouts).
  Tool: `experiments/r9/v3/split_table.py`. Choices (interpolation alpha, anchor weight, scope, margin variant)
  are made on SELECT; the effect is reported on REPORT. The same split serves the interpolation sweep.
- Every transferred contrast is reported as target recall **and** twin false alarm; a non-validated probe cell is
  INCONCLUSIVE.
- Screening arms: one training seed, read as direction only. A finalist gets four evaluation seeds per item and the
  12-cell reuse panel with the parent's floor on the same cells.
- A smaller donor-host gap obtained by lowering donor performance is not voice independence.

## 4. Experiments (one change per arm)

Common to all arms unless stated: flat parent W2-FLAT EMA (the parent of the existing screen, so every arm has a
revision-2 counterpart), Kabyle donor, 1K steps, batch 4 donor + 4 replay, standard readout
(`acq/run_acq_eval.sh`). Batch multiplier and replay stratification are set once from G0. Cost unit: one arm
≈ 0.3 GPU-h training + 0.4 GPU-h readout when the GPU is not shared.

| Stage | Arm | Differs from its control in | Control | Hypothesis | Advances if | Falsified if | GPU-h |
|---|---|---|---|---|---|---|---|
| C0 bridge | R3-A4K | revision-3 corrections only (A4K settings otherwise) | A4K (rev. 2) | the corrections do not remove the acquisition | G3 | q < .45 or FA > .10: corrected margin changes the result, diagnose before going on | 0.7 |
| | R3-A0 | revision-3, replay only, matched batch | — | baseline drift of the corrected trainer | — | — | 0.7 |
| C1 retention | R3-A0-ANC | + anchor (z 0.5, EOS 0.2) | R3-A0 | the anchor removes replay drift | G4 | drift > +.02 on sw or xh with the anchor: drift is not a function-space effect (next suspect: optimiser restart) | 0.7 |
| | R3-A4K-ANC | + anchor | R3-A4K | acquisition survives the anchor | q within .08 of R3-A4K and G4's bound | q loss > .15: anchor too stiff, one retry at half weight (declared now) | 0.7 |
| C2 scope | R3-S-HEAD | selective: flow head + EOS head + encoder | R3-A4K-ANC (joint) | the flow head suffices for q | q ≥ .50 | q ≤ .30: head alone does not carry it | 0.7 |
| | R3-S-BODY | joint, flow head frozen | idem | q needs the head | q ≤ .35 confirms the head; q ≥ .50 refutes it | — | 0.7 |
| | R3-S-NOSPK | joint, voice projection frozen | idem | voice binding passes through the voice projection | host-voice q on Kabyle text ≥ +.15 over control | no change: binding is elsewhere | 0.7 + 1.4 reuse |
| C3 margin | R3-M-SYM | twin pairs in both directions | best of C2 | protects plain twins | FA ≤ control and recall not lower by > .05 | recall drops > .10 | 0.7 |
| | R3-M-LOC | margin on the top 25 % frames | idem | sharper contrast per unit of margin | recall + .05 or FA lower | no difference | 0.7 |
| C4 history | R3-A0-HN | + history noise σ 0.15, replay only | R3-A0(-ANC) | less exposure bias | cfg-1 PER gap − .02 or caps lower, cfg-2 PER not worse by > .010 | cfg-2 worse by > .015 | 0.7 |
| C5 two-stage | R3-CONS | from the best C2-C3 checkpoint: 500 steps, donor voice dropout 0.8 in both passes, anchor on | that checkpoint | consolidation raises host-voice access without lowering donor-voice performance | host-voice q + .15 with donor-voice q within .08 | no gain: needs matched-timbre data (gated direction) | 0.5 + 2 × 1.4 reuse |
| C6 composition | R3-X-{FLAT,HYBRID,SHUF,ATOMIC} | ðˤ held out, dose chosen so that seen zˤ / sˤ ≥ .75 | each other | the backbone composes an unseen combination with true features only | held-out ðˤ ≥ .50 / FA ≤ .10 and ≥ .25 above shuffled and atomic, four evaluation seeds | within .10 of the controls with seen emphatics acquired: no backbone composition under this objective | 4 × 1.2 |

Order and machines: worker 2 (flat parent) runs C0 → C1 → C2 → C3; worker 1 runs the retrospective jobs, C4 and
the hybrid replication of the arm that passes G5, then C6 on its two parents while worker 2 runs the other two.
C5 follows G5. Total ≈ 20 GPU-h of arms + ≈ 6 GPU-h of finalist readouts: about 13 h of wall time on two machines
at one job each.

Encoder diagnostics bearing on the design (2026-12-10, audited; `ACQ_READOUT.md` 10:20): the analogy result is
vacuous for the flat encoder and built into the architecture for the hybrid one; it says nothing about acoustics.
What the audit did establish: in the flat encoder only the twin margin separates a marked phone from its plain twin,
the invariance term collapsed that separation, and flat A2X never had it. Consequences: (a) every R10 arm reports
the encoder twin cosine (`v3/twin_separation.py`, CPU) next to recall and false alarm; (b) C6 requires seen twins
separated (cosine ≤ .75) before the held-out phone is read, and uses the twin margin on the seen pairs; (c) C2 reads
the flow-head arms together with the encoder separation, since a frozen-encoder effect could be mistaken for a
scope effect.

## 5. Gated directions (not established, not scheduled)

Voice conversion or timbre perturbation of donor data; articulatory auxiliary supervision; `hybrid_v4`;
multi-donor acquisition; CFG distillation; a corrected invariance term; the 2 × 2 of prompt normalisation and
target trimming; historical prompt-normalisation regression. Each needs a named failure of the stages above (or a
separate owner decision) before it is designed.

## 6. Regression coverage of the confirmed defects

| Defect | Regression | Status |
|---|---|---|
| trainable loss weight | `test_objective3.py::test_fixed_weight_*`, smoke check (weight inert, absent from EMA) | done |
| unsynchronised true / twin dropout | `test_contrast_shares_every_random_draw_*` (+ power test) | done |
| voice kept in the contrast pass; margin through self-distillation | `test_contrast_respects_voice_dropout_and_never_calls_the_full_objective` | done |
| anchor / history noise side effects on the random stream | `test_anchor_does_not_shift_*`, `test_history_noise_*` | done |
| scope leaks | `test_scopes_isolate_modules_*` | done |
| deletion column, missing values | `test_reuse_table.py` | done |
| serial execution | `test_serial_gate.py` | done |
| pool targets with untrimmed tail; prompt cut from the target's recording | STIT, existing: EOS-target trailing-silence validation (`pocket_tts_phonemic` profile); `stit training-contract` relation class `continuation` (`case:replay-self-prompt`) | covered before this phase |
| trainable loss weight; logged losses not comparable; report key never written | STIT `stit.loss_audit` (`case:trainable-loss-weight`, `case:common-loss-drift`, `case:report-missing-key`), integration branch, local | done (494 STIT tests pass) |

## 7. Operations

One GPU workload per worker (worker 2: serial gate over its lanes; worker 1: single active lane). Queues, gate and
recovery run on the workers; nothing depends on the laptop. Historical readouts stay held. Listening packs are
rebuilt for every finalist together with its control. Nothing is pushed or published; provenance archives and
existing checkpoints are not modified.

## Status 2026-12-10 14:55 UTC

- Implementation audit of the revision-3 trainer: `reviews/20261210_neon_r3_audit/` (two external reviews, a second
  review, 114 findings in `AUDIT_LEDGER.md`). Stages start only through the ledger's release gate (`AGENTS.md`).
- G0 / G1 / G2: reconciled (`ACQ_READOUT.md` 13:25); preflight = unit tests + mutations, GPU smokes with check v2 on
  both parents, CPU bit-exact resume and power-cut experiments, all on source digest 3195989e….
- **G3 PASS** for the twin-margin arm (`ACQ_READOUT.md` 14:55): q .62 / .00 against .60 / .00, paired difference
  +.03 [−.11, +.16]. Replay-only pair (isolation of the fixed weight) training; then the historical control's EMA
  readout.
- Before C1: ledger findings that block later stages (`C4`: NA-D03H, NA-I03; `C5`: NA-D09a, NQ-F12;
  `LATER_ARMS`: NA-I13a, every arm command must state multiplier, parent weights and scope explicitly).
