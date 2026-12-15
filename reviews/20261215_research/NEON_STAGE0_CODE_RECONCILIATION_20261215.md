# Neon reconciliation — stage-0 historical manifest compatibility

Reviewer: Neon High (`gemini-4-neon-high`), read-only headless run.
Bundle: `/tmp/NEON_STAGE0_CODE_BUNDLE.md`, 13,397 bytes, two files, with the
required `END OF INPUT` confirmation. The exact prompt is
`PROMPT_STAGE0_CODE_REVIEW_20261215.md`; the exact answer is
`NEON_STAGE0_CODE_REVIEW_20261215.md`.

## Review history

1. Initial parser compatibility patch: **HOLD**. Neon correctly identified that
   the structured branch had no mutation-protecting test and that unknown
   metadata was being conflated with known negatives.
2. Hardened parser plus four pure tests: **PASS** for the bounded use in this
   R0 CPU pre-lock. The remaining suggestions concern broader provenance
   hardening and are not needed to interpret this run.

## Material findings

| Finding | Classification | Resolution |
|---|---|---|
| Legacy string `split` crashed the stage-0 reader | CONFIRMED NEW | Accept legacy strings as explicit `legacy_string` rows with no inferred timing fields. |
| Structured `split` needed a regression guard | CONFIRMED NEW | Added exact structured-field test and mixed-format test. |
| Unknown `self_prompt` must not count as `False` | CONFIRMED NEW | `None`/missing is unknown; only booleans are accepted and counted. |
| Malformed split/self-prompt/boundary metadata must fail closed | CONFIRMED NEW | Added type validation and regression cases. |
| Output provenance was insufficient for a pre-lock receipt | CONFIRMED NEW | Manifest hash, schema v2, split-format counts, known-row counts and sample rate are recorded. |
| Wider consumer compatibility with schema v2 | UNVERIFIED HYPOTHESIS | This artifact is used only by the new R0 pre-lock; prior v1 outputs remain preserved. No release consumer is changed. |
| Audio-path root and full per-audio provenance | UNVERIFIED HYPOTHESIS | The actual historical manifests are tested before scientific interpretation; this is not promoted as a general provenance pack. |

The final PASS is an implementation review of the bounded CPU pre-lock, not a
scientific validation of the energy instrument or a GO for training.
