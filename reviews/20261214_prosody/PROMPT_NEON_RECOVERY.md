# Neon High review prompt — G1 metadata recovery

Perform a read-only scientific and methodological review of the G1 metadata
recovery in the UPB checkout and adjacent historical `mynah-s2s` checkout. Do
not edit files, run training, upload, or launch GPU work. Read the actual
prosody builder, schema, encoder, trainer, release configuration, historical
`build_pool.py`, and the current recovery evidence.

Assess whether the original seven-language G1 train pool can be joined to
source metadata without changing its IPA. Specifically review:

- exact recording/path identity, the 400 Italian audio-fallback rows, and the
  Swahili `sw`/`sw.cv` organization split;
- equal word counts versus source-IPA equality, timestamp/split geometry,
  duration and base-phone correspondence;
- the safety of `transcript_orig` tokenization and fail-closed punctuation
  handling;
- how unannotated or punctuation-free rows must be represented;
- whether a diagnostic subset can be used without confounding language,
  corpus, speaker or hours against A0/A1;
- treatment of the historical 23-language MLS23 dev manifest without inventing
  a new dev corpus;
- exact checks needed before a definitive receipt and an authoritative GPU
  launch;
- one or more low-cost tests distinguishing a data/recipe issue from an
  IPA/backbone issue.

Return evidence versus hypothesis, classify the 10,417-row figure, and give a
`NO_GO`, `GO_WITH_CHANGES`, or `GO` verdict for authoritative A0/A1 training.
