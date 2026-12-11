# UPB plan (priorities; detail and decision rules in the files named)

Earlier plans: `docs/history/PLAN_20261205.md`, `reviews/20261211_morning/NEXT_STAGE_PLAN.md`.

## P0 — keep the evidence chain intact (always)
Ledger consistent; every result with its controls, coverage and evidence class; nothing VERIFIED without evidence.

## P1 — is the held-out result composition? (the central open claim)
Measured, one seed at the time of writing: with zˤ held out of acquisition the hybrid arm realises it
(recall 0.73, twin false alarm 0.04); flat 0.20, shuffled 0.22, atomic with an analogical row 0.27.
Milestones, each with a written decision rule (`reviews/20261211_afternoon/TONIGHT_PLAN.md`):
1. Replication on seeds 2 and 3 (running 2026-12-11).
2. Necessity and sufficiency of the modifier at inference (causal table; prepared, 1.5 GPU-h).
3. Not interpolation from the nearest trained emphatic: joint holdout {zˤ, ðˤ} (prepared, 1.35 h).
4. Beyond the modifier lane: core-lane holdout q (prepared, 1.75 h).
5. Base-consonant identity of what is produced: calibration on real and copy-synthesised speech (CPU; not done).
6. Does the base need phonetically true features: relational shuffled parent (prepared; needs budget).
Stop rule: if removing the feature at inference does not bring the marked rate to the false-alarm level, stop 3-6.

## P2 — stopping (EOS) after any continuation
Frame caps rise after every continuation, also replay-only. Head refit on free-running states with the existing fit
tool (prepared: dumps, adapter, derivation with proof). Confirmation free-running on speakers held out of the fit.

## P3 — access to an acquired capability from other voices and languages
Partial today (q: 0.61-0.79 with donor-language voices, 0.26-0.47 with host voices). Before any training variant:
probe validity under voice shift on real speech and a speaker-similarity readout (`experiments/r9/next/access_gate.py`
refuses a verdict without them). Then, in order: timbre-perturbed donor data; speaker projection frozen; the
same-speaker counterfactual-shift objective (`docs/IDEA_INVENTORY.md`, section 2026-12-11).

## P4 — research without the development machine
Stages and what is untested: `docs/coordinator.md`.

## Not funded now (reasons in `docs/IDEA_INVENTORY.md`)
Representation alignment on seen-language error, one-stage anchor variants, guidance distillation, inference
schedules, language-tag-only calibration on Kabyle, multi-donor acquisition (blocked on an admitted second donor).
