# C2 progress-head shootout — pre-registration (2026-12-29, CPU-first)

Status: DESIGN-ONLY. No training authorized by this document; the
implementation step needs independent review (Neon/Helium) of the
actual code before any run, per AGENTS.md rule 7.

## Question

Does an auxiliary monotonic-progress head on the conditioned backbone
state (`z_cond`, the tensor `objective3.native_loss3` already feeds to
`out_eos`) learn a usable representation of *what remains to be
spoken*, such that (a) it beats clock/duration baselines on held-out
free-running trajectories, and (b) joint training improves raw
terminal-silence metrics vs a matched plain continuation?

## Arms (matched: same parent, data order, seed, steps)

- Parent: D3A3000-EMA (checkpoint_003000). Data: D1-clean pools
  (trailing silence ≤0.25 s at encoded end, verified per row — the
  hygiene variable is held constant, not tested here).
- A0 plain: ordinary flow + EOS (eos_weight 0.1), 500 steps.
- A1 progress: A0 + progress-head losses (below), 500 steps.
- Controller OFF for mechanism endpoints; controller ON reported
  secondarily (served metrics) once the readout pipeline exists.

## Progress labels (Stage-0 CPU prerequisite, QA-gated)

Per training row, per latent frame t (12.5 fps): remaining-content
fraction = 1 − (IPA units acoustically consumed by t)/(total IPA
units), from forced alignment of the reference audio (STIT CTC
alignment, offline only). Frame-level phoneme localization is NOT
assumed: labels are syllable/word-hierarchy fractions interpolated
between word boundaries. QA gate before any training: alignment
coverage measured and reported per language in the pool receipt;
rows failing alignment (or with unmapped phones) are excluded from
the progress loss only (never from flow/EOS). Smoke on the torture
panel: 262/308 aligned under default rules (`LABEL_SMOKE_RECEIPT.md`)
— coverage is inventory-bound (xh clicks, pt nasals), so the gate is
coverage-reporting + exclusion, not a blanket ≥99% requirement.
Label builder implementation + its tests are part of the reviewed
implementation step; no label code exists yet — this is the owed
CPU work, not a detail to improvise during training.

## Heads and losses (implementation contract)

- Progress head: linear row(s) on `z_cond` (same shape class as
  `out_eos`), predicting remaining fraction per frame; loss =
  masked MSE on valid frames (mask excludes padding and rows failing
  alignment QA), weight `progress_weight` (default 1.0, frozen before
  runs — no tuning after seeing endpoints).
- Acoustic-ending head: linear row on `z_cond` predicting
  STIT-bounds-derived acoustic completion (frame ≥ speech_end);
  masked BCE. This is the factorized half that distinguishes
  "content done, acoustics still ringing" from silence-as-babble.
- Frozen hyperparameters (Neon review 2026-12-29): progress_weight
  1.0, ending_weight 1.0, heads lr 1e-3 (`--lr-progress-heads`,
  resume-locked; fresh heads do not share the backbone lr).
- Label-frame contract: labels are built on the SAME trimmed audio
  the trainer encodes (`cache_audio_rows` applies `trim_edges`);
  collate fails closed unless label length matches encoded latent
  length within 1 frame. The pool receipt reports the
  `acoustic_done` positive-frame fraction; if median positives per
  row < 2 frames the ending lane is flagged degenerate before any
  training (D1-clean trimming makes positives rare by construction).
- Gradient contract: heads train jointly (backbone receives both
  losses; stop-gradient variants are a follow-up arm only if the
  joint form degrades flow metrics — pre-registered here to avoid
  post-hoc arm shopping).
- Serving: heads are read-only diagnostics in the shootout; no stop
  authority is wired to them in this experiment. Any future stop use
  needs its own falsifier (cursor-complete but CTC-missing tails).

## Endpoints and kill criteria (frozen)

Primary (permanent battery, 188 gens/arm, paired, controller OFF):
raw trail>2s rate and cap rate, A1 vs A0 with paired bootstrap CI.
Secondary: progress-head free-running AUC/MAE on held-out captures
vs two baselines (elapsed-time clock; duration-ratio prior).
Kill criteria (any): (i) progress MAE not better than the clock
baseline on held-out speakers; (ii) A1−A0 trail>2s CI includes 0 and
caps not improved; (iii) flow-loss degradation >2% relative at
matched steps (the head is eating the backbone). A kill ends the
progress-head line; M1 v2 (on-manifold) becomes the next mechanism —
no threshold tuning of the controller in between.

## Cost and prerequisites

GPU estimate: 2 arms × 500 steps + battery gens ≈ 0.5–1.0 GPU-h
(M0 pilot scale). Prerequisites in order: (1) alignment label
builder + QA receipt; (2) head/loss implementation in
`upbn/objective3.py` + `acquire3.py` flags, unit tests incl. masked
rows and label-QA exclusion; (3) independent review of (1)+(2);
(4) 6-step smoke ONE entry; (5) shootout entries via clone_guard.
Every arm then runs the permanent battery before any promotion talk.
