# Muse/Ember — implementation review of the prosody proposal

Date: 2026-12-14
Model: `opencode/muse-ember-1.1-free#max`
Mode: read-only exported checkout; no worker access and no repository changes.

## Review conclusion

The proposed direction is implementable through the existing conditioning path,
but a new boundary experiment needs a stricter data and configuration contract
than “turn punctuation on”. The review agrees that a fresh matched pair is the
cleanest test, and that a G1 continuation alone would bundle too many causes.

## Confirmed implementation details

- `SegmenterConfig.keep_punctuation` defaults to true, but the trainer and
  `EncoderConfig` do not expose or persist the policy. Training, holdout and
  serving can therefore drift if a future launcher changes it.
- All entries in `PUNCTUATION` map to the same `is_punctuation` feature. Typed
  comma/period/question behaviour requires a schema extension or another
  explicitly tested representation. `.` must be disambiguated from the IPA
  syllable-break use.
- Word flags are assigned after segmentation, so trailing punctuation can take
  the final flag from the final phone. This is a real contract edge case, not a
  prosody result.
- `UPB_TRIM_SILENCE` changes target edges only, leaves internal pauses intact,
  and is not persisted in the checkpoint config. It must become a recorded
  argument before it is used in a comparison.
- The 20-second limit drops long rows before caching; it does not truncate them.
  Prompt audio is head-truncated to the configured prompt duration before MIMI
  encoding. The trainer checks path identity but not arbitrary interval overlap.
- The self-prompt pool is a disjoint continuation split by file, but a future
  complete-target/self-prompt construction could overlap the target under a
  different path. Interval/source overlap must be part of the receipt audit.
- EOS is a frame-pooled terminal-label loss. There is no explicit duration,
  pause, F0 or speech-rate supervision. The audio target can contain silence,
  but the loss does not label its structure separately.

## Required controls before implementation

1. Persist segmenter policy, trim policy and per-role trimmed seconds in the
   receipt/configuration.
2. Build the punctuation-to-IPA alignment receipt, exclude ambiguous
   abbreviations/decimals/hyphen cases, and report coverage by language.
3. Add tests for typed punctuation, trailing punctuation and `word_final`, IPA
   syllable-break `.`, unknown symbols and stress before punctuation.
4. If feature dimensions change, implement a function-preserving hybrid
   expansion and strict checkpoint round-trip tests. Do not use partial loads.
5. Match data subset, row order, prompt roster, seed, optimiser and schedule in
   the plain control. Evaluate both arms on held-out speakers/sentences.
6. Add interval/source-overlap checks for prompt and target, not only path
   equality, and record long-row drops by language.

## Review limits

The reviewer did not inspect the remote G1 manifest or audio, Pocket's external
flow implementation, MIMI internals or worker runtime state. Exact remote
receipt values in the companion proposal come from the coordinator's separate
read-only worker inspection.
