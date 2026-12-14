# Neon High review — ZS1 preflight attempt (2026-12-14)

The proposed `zs1_contract_audit.py` was reviewed before it was run against a
worker. **Decision: REVISE; do not run or commit it as a gate.** It was removed
because it could have returned a schema pass for an invalid four-way C-core
readout.

The decisive problems were:

- the existing free-recognition JSON is produced after `phone_string()` strips
  diacritics/modifiers and splits tied segments, so it cannot support the
  registered no-stripping exact/nearest/other/deletion outcome;
- the proposed audit used the wrong segmenter and did not verify each
  `zs_classes` segment text, could duplicate a class onto a length mark or
  affricate component, and hardcoded C-core rather than deriving core/modifier
  lanes from `schema_v3`;
- it did not audit all seeds, all arm manifests, panel equality, recogniser
  provenance, language/condition mismatches, capped sensitivity, English
  leakage, or the same-language unseen-S negative control;
- it counted readability without enforcing the 20-token/5-word/5-sentence
  floor and could pass empty input.

## Consequence

The current ZS1 generation artifacts remain usable for exploratory T/per-
language descriptions and listening. They do **not** have a valid C-core/twin
evaluator. The correct repair is to score raw segment-preserving recogniser
output (or add a reviewed adapter with a proof of one-to-one canonical mapping)
and to fail closed until the complete registered contract is present. No ZS1
scientific conclusion was changed by this attempt, and no worker readout was
run from the defective preflight.

This is a deliberate stop at the validation boundary, not a lowering of the
gate. The paired-recognition and completion-calibration modules still pass
their pure tests; their limits are recorded in `VALIDATION_WORKSTREAM.md`.
