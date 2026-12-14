# Prosody recipe proposal — owner GO required

Date: 2026-12-14
Status: proposal only; no training is authorised by this file.

## Why this is the next useful test

G1 is a seven-language `hybrid_v3` anchor from the original Pocket TTS English
24-layer foundation. Its worker receipt reports 11,412 rows, 22.2547203 target
audio hours, 8,000 steps, batch 8, 64,000 row exposures and 1.9014766 hours of
trainer wall-clock GPU time. The receipt reports 0 punctuation rows, while
stress and tone features are present. 11,012 rows are self-prompt continuation
rows. Thus G1 tests phonetic conditioning under a largely continuation-based,
punctuation-free contract; it does not test explicit clause timing.

The exact GPU time excludes setup, evaluation and readout. The public listening
pack's energy estimates are exploratory only: real references had mean total /
active durations 9.626 / 8.097 s, while generated defaults had 8.807 / 6.675 s;
generated final-silence estimate was 2.166 s versus 0.693 s for references.
These are confounded by prompts and panel size and are not calibrated VAD or
ground-truth completeness.

## Stage 0 — cheap diagnosis, no training

Run the existing CPU/worker analysis and fixed-seed inference probes:

- audit source WAVs for internal pauses, final silence, articulation rate and
  target cuts, with language and speaker strata;
- compare prompt-rate swaps and native versus cross-lingual prompts;
- compare raw versus EMA and fixed guidance/temperature/EOS settings;
- stratify generated completion by IPA prefix length and construct a small
  human-labelled complete/cut/wrong-final/babble-tail fixture;
- produce a focused listening pack: same text and seed, prompt-rate swap,
  raw/EMA, boundary-rich versus boundary-poor sentences, and long near-cap
  sentences.

Expected budget: 0 GPU-h for CPU analysis; reserve at most approximately 0.2
GPU-h aggregate for inference probes if the existing worker queue/ledger admits
it. This stage is exploration and calibration, not evidence that the model
learns prosody.

## Stage 1 — two fresh anchors, one causal recipe comparison

Only after Stage 0's data receipt and the implementation changes are reviewed:

| arm | foundation | data/conditioning | purpose |
|---|---|---|---|
| A0 | exact original G1 foundation hash | same admitted rows, prompts, order, seed, 8k steps, batch, optimiser, dropout, EOS and trim policy; boundary-free | matched plain control |
| A1 | exact same foundation hash | byte-matched A0, plus receipt-backed typed minor/major/question-exclamation boundary features and annotation-state coverage | test boundary information |

This is a fresh-anchor pair, not a G1 continuation. Use one GPU per DGX in
parallel only if both queue entries pass the existing gates. If speaker metadata
cannot support independent prompts for complete targets, keep the continuation
stratum explicit or stop; do not silently create overlapping self-prompts.

Do not combine boundary features with trimming changes, duration/F0 losses,
architecture changes or inference-time silence insertion. If a schema expansion
is needed, it must be append-only/function-preserving with strict load and
round-trip tests. If the first pair is positive, a later G1-continuation pair
can test transfer, but it needs its own matched no-boundary control.

Estimated training cost: 1.90 GPU-h per 8,000-step arm from the measured G1
trainer wall-clock, approximately 3.80 GPU-h for A0+A1. Reserve approximately
0.40 GPU-h for readout, giving a requested ceiling of 4.4 GPU-h including the
Stage-0 inference allowance. This is an estimate, not a queue commitment; the
owner's GO is required before any training or budget reservation.

## Decision criteria, written before results

A1 is a useful candidate only if it satisfies all hard non-regressions and at
least one boundary improvement:

- boundary-pause recall improves by ≥15 percentage points or closes ≥40% of the
  human reference gap;
- non-boundary false pauses are no more than human rate +3 percentage points;
- stalls over 1.2 s are <1%;
- speech-rate ratio moves toward 1.0 and is in [0.92, 1.08] as a target band;
- long-sentence completion is ≥95% or its error is halved;
- phonetic error worsens by no more than 0.5 percentage points and speaker
  similarity falls by no more than 0.02.

Failure means the tested recipe is not sufficient; it does not prove that UPB
cannot model prosody. A positive exploratory result remains provisional until
the confirmation and publishable/release contracts in
`docs/PROSODY_AND_DURATION.md` are met.

## Explicit GO request

GO is requested only for the staged block above, capped at 4.4 GPU-h aggregate,
with no checkpoint release, deployment, upload or architecture change. Before
queueing, the coordinator must show the Stage-0 receipt, reviewed builder/schema
changes, matched manifests and current queue/budget/disk checks.

## Recovery gate update — 2026-12-14

The data-recovery prerequisite is now closed for the historical population: the
exact `data_N` sidecar builder reconstructed 11,412/11,412 train rows and
464/464 dev rows, including the 400 no-split Italian train rows, with two
byte-identical builds of each split. Train sidecar SHA-256 is
`ffc45c66e1297ca7cd04fba08a8b37121433cd8a9bf038f18f03f83b7eb92153`; its
receipt is `003a4a43038f5da72f0756da730574eccd5d36f8dc56eac00dd2bb4649cf0d03`.
The immutable pool remains the only membership definition.

This does **not** open the GPU gate. The current schema, encoder and trainer do
not yet consume the external sidecar or distinguish `boundary_known=false` from
a verified no-boundary position. A0/A1 therefore remain **NO-GO** until that
append-only contract is implemented, independently reviewed and worker-tested.
