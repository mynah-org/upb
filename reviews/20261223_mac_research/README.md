# Mac research dossier — 2026-12-23 (no-DGX window)

Local-Mac-only research day: NeuTTS audit, Pocket Duplex cross-project
analysis, measurer root-cause, dataset/timing audit, architecture
verification, progress-tracking design, Neon #3 consultation, roadmap.
No SSH, no downloads of models/datasets, no DGX changes.

## Contents

- `NEUTTS_AUDIT.md` — NeuTTS Mini 1 source audit (subagent). Key:
  word timings = model-generated START/DUR/END event tokens under a
  hard Grammar FSM; timings are intentions, never acoustically
  verified; licence incompatible with adoption (ideas only).
  Correction (Neon #3): symbolic enforcement does NOT make acoustic
  omissions/repetitions impossible; "Pocket cross-attention" phrase
  is wrong (single causal prefix stream).
- `DUPLEX_CROSSPROJECT.md` — Pocket Duplex read-only analysis
  (subagent). Key: no monotonic tracker exists to import (falsified/
  unbuilt); importable = masked scoring, K-surrender causality audits,
  complete-trace eval contract, pseudo-gold distillation. Its sec.9b
  lv60 paragraph is a pre-fix snapshot superseded by S69-04.
- `MEASURER_RECOVERY.md` — root cause of sec.69-family failures
  (subagent): state-encoding bug (verified independently by
  coordinator against pinned STIT blob 8b9631f) + CTC peakiness +
  lv60 vocab gaps; sec.69d design (D0/D1/D2) + human A/B protocol.
- `DATASET_TIMING_AUDIT.md` — omni_align words[] exist upstream,
  dropped by current builders; re-join recovery path.
- `ARCHITECTURE_NOTES.md` — verified Pocket-TTS/UPB architecture:
  single causal prefix stream, z_pre_eos, available hooks; no
  cross-attention module (Neon #2 Q4 design adapted accordingly).
- `PROGRESS_TRACKING_DESIGN.md` — families A-I evaluated against
  sec.71b evidence, with universal content-vs-clock control.
- `ROADMAP.md` — P0-P4 experiment queue for tonight's DGX return,
  per Neon #3 verdict (HOLD on building; diagnostics first).
- `build_listening_pack.py` — blind A/B pack builder (smoke-tested;
  real pack needs DGX wavs tonight).
- `reviews/20261223_neon3/` — Neon #3 bundle, answer, reconciliation.

## Headline scientific outcomes of the day

1. **Measurer bug found and fixed** (ledger S69-04): sec.69/69b/69c
   verdicts stand as no-claims but reasons superseded; Part A trigger
   INVALID pending calibrated rerun. Fix + regression test in tree.
2. **NeuTTS Mini 1 mechanism understood**: event-token FSM progress
   enforcement is real but symbolically unverified; transferable
   ideas identified, adoption rejected (licence + wrong problem).
3. **Pocket Duplex**: no tracker to import; several measurement
   protocols importable; UPB sec.71b mechanism reading offered back.
4. **Roadmap consensus (Neon #3)**: D0/D1 measurer recovery, calibrated
   Part A autopsy + oracle EOS-suppression test, prefix-attention head
   scan — before ANY verifier/FSM/training investment.
