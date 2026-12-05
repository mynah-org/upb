# Data, model-lineage and reproducibility addendum — 5 December 2026

This addendum is a staging document for the next private report revision. It does not change historical checkpoints,
manifests or release cards.

## Historical published line

| artifact | immutable lineage to preserve | role |
|---|---|---|
| Mixed23 v3 | `v3-mixed23-n-14250`, commit `ebb705dbc77a81ec9cc59cdb121852c38ac5ee68`, model SHA recorded in the release manifest | historical phoneme-TTS backbone |
| UPB v0.1.0 | commit `155e5a7c63ac3bb7872c93f0f35d5dbd0e9bc122`; encoder and base hashes in the release manifest | historical encoder preview |
| v1/frontend labels | historical AfricaTTS / eSpeak-ng and repository rule-table lineage as listed in the published cards | training and serving labels of historical models |

The v2 rule frontend is a candidate for later training. It is not the frontend of the published weights, and its changes
must never be back-projected into historical model provenance.

## Data roles and terms to retain

- Mixed23 combines MLS-derived sources, FLEURS-derived rows, Common Voice rows and African-language sources. The exact
  source revision, row weighting, speaker split and label generator must be read from the historical manifest and training
  record; aggregate hours are not unique-audio hours.
- Tamil evaluation/training data has a CC BY-SA 4.0 notice in the staged source. Tamil calibration uses held-out real
  recordings and must remain speaker/content disjoint from training and replay.
- Kabyle evaluation-only staging remains conditional on source/version/license verification and speaker/transcript
  exclusion checks. It is not a training source by default.
- The unofficial Common Voice Tamil mirror remains conditional. CC0 metadata from a mirror is not sufficient evidence of
  source provenance or redistribution eligibility.
- eSpeak-ng, phonemizer, AfricaG2P, source datasets, generated labels and model weights have separate terms. The fact
  that a GPL tool generated an output does not by itself determine the output's data or model license.

## Candidate v2 frontend lineage

- The v2 tables and postprocessors are authored in the local G2P worktree and versioned separately from v1.
- v2 clean-room packs (`zu`, `yo`, `ha`, `lg`, `rw`) retain their per-pack provenance and ambiguity files. Their current
  implementation is not promoted to a broad independence claim where prior tuning history is unresolved.
- Swahili and Amharic postprocessors are source-owned code/rules. They are structurally tested and STIT-checked, but
  the current postprocessor revisions are not acoustically or training validated. The earlier `sw.csv`/`am.csv` table
  revision has matched 2,000-step compatibility results; those results do not transfer automatically to the new
  stress and sixth-order postprocessors.
- Historical eSpeak-ng and AfricaG2P outputs were used for measurement and compatibility checks only where documented;
  they were not copied into the new postprocessors.

## Reproducibility requirements for the next revision

Record the exact git revision, table-version field, manifest SHA, checkpoint SHA, run ID, scorer version, calibration
registry and fixed denominator for every new result. Preserve the original audio, labels and preregistered verdicts;
corrected manifests and repaired labels are new candidates, never in-place edits.
