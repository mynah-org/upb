# R0 — continuity and mechanism readout proposal

Status: **OWNER-GO / PRELOCK PASS / CPU PHASE READY**. This document requests no new training, upload or deployment.
It is the concrete follow-up to the historical recovery and Neon High review. GPU stages require a
the instrument gate below; the owner GO for the cumulative R0 is recorded in the session request. The
technical receipt is `R0_PRELOCK_RECEIPT_20261215.md`.

## Question

Can the existing G1 continuation checkpoints add or expose phonetic capabilities without the observed
EOS/trailing-silence and host-confounding effects, and is the cheapest next step continuation, host/tail
selection or a new anchor?

## Inputs reused

- Parent G1/W2-HYBRID, with exact parent SHA and weight basis recorded per entry.
- French `FX3/FX3b` at 0.5k, 2k and 4k; Kabyle `K0L/K0Lb` at 2k and `K0X/K0Xb` at 4k.
- Existing `PXZS`/`PFZS`/`PYZS` audio where receipts match; B11 and TAE2 only as a separate Tamil EOS diagnostic.
- A0/A1/G1 audio only for the prosody/EOS appendix; it is not a gate for historical checkpoint promotion.

## Pre-lock requirements

1. Fill the exact SHA-256 and RAW/EMA mapping for every parent and checkpoint; reject any missing or
   divergent worker copy.
2. Freeze the codec round-trip validity threshold and the real-speech/codec calibration rule for each
   recognizer cell before scoring. A failed cell is `INCONCLUSIVE`, never a model failure.
3. Freeze the strata from the saved manifest: utterance-length tertiles, prompt-tail buckets and
   target-tail buckets, with row counts and deterministic IDs written before generation.

## Stages and budget

### R0-CPU — 0 GPU-h

Run through the worker CPU wrapper. Rebuild the row roster, verify receipts, calibrate the real-speech
and codec cells, and produce the paired evaluator tables for existing audio. Include `missing=attempted`,
alignment coverage and speaker-clustered intervals. Do not regenerate audio when a receipt is valid.

### R0-GEN — 5.5–7.0 GPU-h lean ceiling

Generate only missing or stale cells on the identical pinned runner:

- parent W2-HYBRID EMA (and RAW if the hash-verified checkpoint exists);
- French FX3/FX3b at 0.5k/2k/4k and Kabyle K0L/K0Lb/K0X/K0Xb at 2k/4k, both weight bases when available;
- saved PXZS arms plus an auditable strength-zero `M000` and plain-z injection panel;
- a small donor-voice/host-voice matched pair, only after the real-speech voice-shift calibration passes.

The lean plan is 20–24 panel generations for R0-GEN plus 12–15 for the causal `M000`/injection/voice
appendix. Existing valid audio is reused first; the queue must stop before the 7.0 GPU-h ceiling.

## Primary outcomes

Report separately, by language and stratum:

- cap rate, STIT stop class, no-phone/premature-end rate, active speech duration, internal pauses,
  trailing silence and EOS latency;
- paired parent retention PER with item/speaker bootstrap intervals and missing-sample bounds;
- French PER against both real-speech and codec-round-tripped floors, plus speaking-rate/active-duration ratio;
- Kabyle calibrated `zˤ` joint identity and `q` only if its identity/acoustic cell passes calibration;
- RAW versus EMA for every outcome.

## Decision tree

1. Instrument or codec gate fails: stop model interpretation, repair/calibrate the cell, and classify it
   `INCONCLUSIVE`.
2. EMA-only `SILENT TAIL` regression with preserved active speech and phonetic scores: prioritize EOS/
   completion supervision or stop-head diagnostics; do not train a new donor subset.
3. Both RAW and EMA degrade with exposure and parent PER worsens: continuation schedule/replay is the
   blocker; do not promote FX3/FX3b or K0X/K0Xb.
4. Existing checkpoints preserve parents but show calibrated host collapse: prepare one matched
   host/tail-balanced continuation proposal, not a generic context-coverage selector.
5. Both plain continuation and host/tail balancing hit a calibrated retention/composition ceiling:
   only then prepare a new English-foundation anchor with multi-host feature coverage.

## Scientific status

No result from R0 may promote a checkpoint automatically. A later training proposal must identify the
parent, donor/replay manifests, seeds, exact weight basis, cost, preservation/EOS gates and Neon review.
