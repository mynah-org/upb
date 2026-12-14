# Muse/Ember implementation review — Stage 0 / A0-A1

Read the actual exported checkout and tests, read-only. Review the same scope as
`PROMPT_NEON_CODE.md`: the typed boundary schema and encoder, corrected
`word_final`, matched manifest/receipt builder, training and inference wiring,
and the budget guard stdout diagnostic fix.

Check tensor shapes, old-config compatibility, typed event indexing at word
boundaries, missing/extra event handling, source/IPA alignment, fail-closed
receipt semantics, generation parity, and atomic budget verdict writes. Look for
tests that pass while a real mutation would survive. This review is a gate for
the authorised A0/A1 training; do not run jobs or modify files. End with a
severity-classified list and GO, GO_WITH_CHANGES or NO_GO.
