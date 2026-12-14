# Neon High final gate review — prosody smoke prerequisites

Read-only review of the actual files in this bundle. No edits, commands, jobs or GO.

The previous reviews accepted the typed schema/encoder, matched receipt builder and
generation wiring with changes. This bundle contains the final changes before a
10-step A0/A1 worker smoke:

- known boundary metadata now fails closed if a known position has no phonetic
  word-final token (including punctuation-only IPA words);
- the manifest builder applies the same check before emitting the receipt;
- the queue launcher has an explicit, validated `UPB_PROSODY_STEPS` override for
  the bounded smoke and defaults to the reviewed 8000-step recipe.

Read every source and test file, check legacy compatibility, matched A0/A1
initialisation, fail-closed behaviour, and whether the smoke can safely be used
before the full training. Classify facts versus hypotheses and end with:
`NEON_PROSODY_FINAL_END` followed by `GO`, `GO_WITH_CHANGES`, or `NO_GO`.
