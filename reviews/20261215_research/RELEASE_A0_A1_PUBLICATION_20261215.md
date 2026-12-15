# A0/A1 preview publication receipt — 2026-12-15

Status: `PUBLISHED_VERIFIED`.

The owner-authorised A0/A1 preview was published to
`gabrione/pocket-tts-upb` under the new immutable revision/tag
`v0.2.0-preview.2-rev3`. G1-original (`v0.2.0-preview.1`) and all earlier
tags remain unchanged.

## Release-integrity sequence

The final README, licence/provenance text, configurations, checkpoint exports,
receipts and code were frozen in the worker staging directory before
`RELEASE.json` and `SHA256SUMS` were regenerated. The complete candidate passed
checksum, manifest, expected-file, cache/secret/path and loader-smoke checks.
The staging bundle contained 17 files, including the two model exports.

The bundle was uploaded without creating the immutable tag first. The remote
revision was then checked file by file against the staging hashes, including
the large-file LFS hashes and downloaded hashes for small files:

- Hub commit: `fa1fa08a204b25dcb9e4ce67295d7293c9711d5c`
- Expected/checked: `17/17`
- Missing: none; mismatches: none; extra files: none
- `RELEASE.json` tag/status: `v0.2.0-preview.2-rev3` /
  `PUBLISHED_VERIFIED_2026-12-15`
- README SHA-256:
  `9afd8266dea3d3c48ac1038e018f226d5ab0baf5cd202b7ca7a6cf317e20d90e`
- `SHA256SUMS` SHA-256:
  `90849714d6d89f17e1fdaac08768214cc7d74ada96a68ec751ab226b82b0afc0`
- A0 model SHA-256:
  `213c5def51f039d5dd851452d88357b0d973238c7073f29099f84bce60f6ca0a`
- A1 model SHA-256:
  `91ac6428b2d01493af9be9f0c5b84527149c9fe706d17f7d995868504d766fb7`

Only after that remote PASS was the immutable tag created. A second check of
the tag resolved to the same Hub commit and repeated the 17/17 hash PASS.

## Independent public-Hub recheck

After the publication receipt was written, the public Hub API was queried
directly (not via the local staging directory). The tag resolves to the same
Hub commit `fa1fa08a204b25dcb9e4ce67295d7293c9711d5c`, is public, and exposes
exactly 17 files in the release subtree. The downloaded remote
`SHA256SUMS` has SHA-256
`90849714d6d89f17e1fdaac08768214cc7d74ada96a68ec751ab226b82b0afc0`; its
README, A0 and A1 hashes match the recorded values above. This recheck is
recorded as an additional remote-integrity PASS, not as a new release.

Public URL:
`https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3`

## Dataset & Sources

The HF card now distinguishes sources actually used from sources used only for
evaluation. It records FLEURS with its exact Hub revision, Common Voice 17 and
MLS with their historical filename-join limitations, the foundation revision,
tokenizer/codec identity, historical eSpeak frontend routes, UPB code links,
the non-authoritative status of the MIT candidate route, and the G1 → A0/A1
genealogy. No raw dataset, transcript, corpus speaker prompt or unreleased MIT
table was added to the Hub bundle.

The exact historical Common Voice archive revision/hash, MLS archive
revision/hash and per-row historical IPA generation receipt remain explicit
limitations in the card and `SOURCE_CATALOG.json`; no URL, revision or licence
was invented to fill them.

## Scope and non-claims

A0 is the recommended conservative preview and A1 is the experimental typed
boundary variant. The card reports the preliminary cap reduction and the
long-tail regression, the exploratory human listening feedback, and the
negative tested boundary-relocation result. It makes no claim of semantic
prosody control, universal composition, zero-shot acquisition or production
readiness.

The prior immutable preview.2/rev1/rev2 revisions are preserved but superseded
by rev3 because rev3 is the canonical card with the required provenance
section. The offline listening pack remains separate from the public model
bundle.
