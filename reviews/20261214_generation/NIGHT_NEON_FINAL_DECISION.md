# Neon High final decision — 2026-12-14

This is the independent read-only co-investigator assessment of the current
UPB consolidation. Neon read the live state, findings, plans, generation and
measure reports, the dose and context-geometry sources, and the recorded Neon
reviews. It did not modify files, access credentials, launch work or consume
GPU time.

## Decision

- **Geodesic / G-ctl:** **HOLD**. The pre-context launcher, negative controls,
  calibrated identity/twin readout and M000 alignment gate are not complete.
- **Training:** **HOLD**. The mechanism is not identified and the owner has
  not authorised training in this window.
- **ZS1 T/C-core:** **INCONCLUSIVE**. The repaired generation is execution-
  valid, but the free-CTC floor is broken for `lg`, own-voice prompts are not
  a controlled cross-speaker test, and the paired/twin evaluator is not valid.
- **Dose mechanism:** **INCONCLUSIVE**. zˤ moves with dose, but plain z also
  moves at every strength; this is a negative-control/instrument failure for
  the host-entanglement interpretation.
- **Context geometry:** **PROVISIONAL**. The target displacement and local
  context propagation are measured, but there are no W2 untrained-parent,
  trained-host or output-projection controls.

## Highest-value next actions

1. Re-read the existing dose exports with arm-own alignment sensitivity,
   drift stratification and PXZS1 cross-worker reconciliation.
2. Build and independently review the contract-valid paired ZS1 readout:
   target recall, twin and non-target false alarms, readability, paired
   intervals and missing-sample bounds.
3. Run CPU-only identity/codec fixtures, VAD completion checks for M2b caps,
   and W2/trained-host/context-projection geometry controls.

Only if these gates pass should a generation-only geodesic or G-ctl block be
pre-registered and queued. No new training recommendation is justified.

## Corrections applied after review

The live documents now withdraw the exploratory `GOOD` label from the broken-
floor T table, remove the dose claim of measured host entanglement, correct
the context-leakage maximum to 15–23% at scale 1.0 and 17–26% at scale 1.25,
and reconcile the ZS1 status and night GPU accounting. The full dose audit is
`DOSE_AUDIT.md`.
