# Third-party material and what the licence covers

The MIT licence in `LICENSE` covers the original UPB code, tests and documentation in this repository.

Not included in this repository, each under its own terms:
- **Pocket TTS** (the backbone and its codec) and its pretrained weights: obtained separately from their publisher.
  UPB's code imports it at run time; no source file of it is copied here.
- **Speech datasets** used for training and evaluation, and every recording: not redistributed. Evidence exports
  under `reviews/` hold phone strings, short transcripts, file names and scores of evaluation items, as records of
  the measurements; the datasets' own licences apply to the underlying data.
- **Model weights and checkpoints** of any kind: none is in this repository.
- **Recognisers and tools** used for scoring (the phone recogniser behind the probes, the STIT toolkit): separate
  projects with their own licences.

Included, with their origin:
- `integration/`: experiment packages written for this project by several independent coding agents under the
  owner's direction; original work, same licence.
- `reviews/**/evidence/**`: copies of this project's own scripts as they ran on the lab machines, and of G2P code of
  the sibling mynah-s2s project (same owner, see that repository for its licence and the provenance of its tables).
- Documents that QUOTE licence notices of other projects (model cards, provenance notes) keep those notices
  unchanged.

If you find material here that should not be redistributed, open an issue: it will be removed.
