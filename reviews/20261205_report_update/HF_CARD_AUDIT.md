# Hugging Face card audit — local only

No Hugging Face repository is modified by this audit. Historical weights keep their actual lineage and labels.

## `gabrione/pocket-tts-phonemes-multilang`

- Keep the v3 Mixed23 card tied to `v3-mixed23-n-14250` and its historical training frontend. Do not replace its
  tables with the current v2 tables.
- Keep the known-label-error paragraph because those errors are properties of the historical weights, not a reason to
  rewrite the historical provenance.
- Add a dated development note only if the owner wants the card to point to the v2 candidate frontend; state clearly
  that v2 is not the frontend of the v3 weights. The exact v2 revision has matched compatibility measurements, but
  those are mixed per-language results, do not validate changed acoustic contrasts, and do not validate the current
  SW/AM postprocessors.

## `gabrione/pocket-tts-upb`

- Keep the UPB preview's backbone and encoder hashes, model lineage and current evaluator limitations unchanged.
- Add A20P only as a research result: piece-level learning contribution supported; not universal new-capability
  acquisition and not a production promotion.
- Do not describe G2P-CROSS, AMX, Tamil probe calibration or B10 as model-card quality claims until their exact artifacts
  and status taxonomy are complete.
- Add the STIT/scorer-v2 limitation note and the cell-specific Tamil calibration table from `REPORT_UPDATE_BRIEF.md`.

## Mixed23 versioned and historical cards

- Preserve the v3 manifest, checksums, license attribution, source dataset roles and historical label provenance.
- Record later independent v2 rules under a new frontend/version section, never as a correction to historical weights.
- Separate software licenses, source-data terms, generated labels and model weights. Do not infer a table or dataset license
  from the license of eSpeak-ng or from a mirror's metadata.

## Release gate

No public card, revision, checkpoint replacement or upload is authorized by this audit. Owner approval is required after
the B10 CPU readout and the PDF/provenance revision have been reviewed.
