# UPB G1 reproducibility pack — manifest-only public companion

Status: **PUBLISHED as `v0.2.0-preview.1-repro.1`** in the separate companion path
`reproducibility/v0.2.0-preview.1-repro.1/`. Hub commit/tag: `9f5c9669ef7128ae61d4e07bd7ded082bedb8f7c`.
This companion is separate from the immutable model tag and does not modify the published checkpoint, pool or G1 tag.

This pack identifies the exact G1 data contract without redistributing audio, model weights or raw source text.
The worker-local sidecar and receipts are the effective metadata artefacts. The HF companion contains their
sanitized, public-safe forms together with `SOURCE_CATALOG.json`, `RIGHTS_MATRIX.json` and a verification command.
It contains no audio, weights, raw transcript, voice prompt or private worker path.

## Identities

- **G1-original**: immutable train pool `data/r9pool7s/train.jsonl`, 11,412 rows, 22.2547203 target-audio hours,
  SHA-256 `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`.
- **G1-recovered**: G1-original plus the deterministic `data_N` orthographic/prosodic sidecar. It preserves
  pool row order, IPA, audio references, speaker fields, splits, stress/tone fields and provenance. Train sidecar
  SHA-256 `ffc45c66e1297ca7cd04fba08a8b37121433cd8a9bf038f18f03f83b7eb92153`; receipt SHA-256
  `003a4a43038f5da72f0756da730574eccd5d36f8dc56eac00dd2bb4649cf0d03`.
- **G1-original dev**: historical `data/mls23clean/dev.jsonl`, 464 rows, SHA-256
  `5c1523ee478c9721af1ee6ad229bb93415efece39d25484de32db7715efab38d`. Its sidecar SHA-256
  `352147906c3f9a1feae38c048811c9041b3b0090fb8282a70bd189fa324c92d4`; receipt SHA-256
  `acc44f3b3ce9722d31ca402acd02eed5746b33403411fcccf22b53fdf25e9bff`.
- **G1-enhanced**: reserved for future data or metadata additions; it is not part of this pack.

## Immutable model link

The model artefact is `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.1`, Hub commit
`846c73a40092692f89363f4965b639d8d3119a52`. The published export `model.safetensors` has SHA-256
`0cb301cc3dc027a613ceac1c5b4d4f9f7d80f4fff9f1e9a398a8c7fbea4ebe06`; its research anchor is W2-HYBRID,
SHA-256 `0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5`, from foundation
`kyutai/pocket-tts` revision `db04f0e`. The companion pack must use a separate immutable path/tag such as
`v0.2.0-preview.1-repro.1`; it must never modify the 41 files already under the model tag.

## Source and rebuild

- Exact source manifest: `pilot_xhsn/data_N/train_ipa.jsonl`, SHA-256
  `cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2`.
- Source manifest contains 469,352 lines; the train receipt records 11,412 matched unique paths. Repeated source
  records are accepted only when byte-equivalent after canonical JSON comparison; conflicts fail closed.
- Effective IPA provenance: the 11,412 pool labels are the original `data_N` labels, not the later MIT-relabeled
  manifest. The frozen arm-N frontend receipt is recorded in
  `reviews/20261214_prosody/G1_IPA_PROVENANCE.md` (frontend 2, `espeak-ng` 1.51, Yoruba rules, Swahili/Xhosa
  espeak branch, `FRONTEND.json` SHA-256 `004c64d2…19205`). The public-safe claim remains “labels of the original
  Mixed23 `data_N` manifest”; a future clean-room rebuild must pin the actual rule files and command receipt.
- Historical dev source: `data/mls23clean/dev.jsonl`, SHA-256
  `5c1523ee478c9721af1ee6ad229bb93415efece39d25484de32db7715efab38d`, 464 rows; its sidecar and receipt are
  named above. The dev pack is not a new seven-language split, and its corpus/licence rows require the same rights
  audit before redistribution.
- Pool genealogy evidence: `data/r9pool7/pool_audit.json`, SHA-256
  `0218650a6f71c8a08e403c6da0525a523b3dbc97f9b4f617bcfbcaf915d10edd`, and
  `v3_060/data_a70/train_ipa.jsonl`, SHA-256
  `75cce25c894db6ee8e134b94479387a3375f6f98464cbaa876d4fd2bbe8b86ae`.
- Builder: `experiments/prosody/build_g1_sidecar.py`, UPB commit `b295beb`, builder SHA-256
  `dc77a49081adfa1dd8bf80f5b021fcd8f54e32a1d971d5085d5bd74a76aaf7bf`.
- Deterministic rebuild: two clean CPU builds of train and dev on `dgx2` produced byte-identical sidecars and
  receipts. The historical pool files were not rewritten.

The sidecar schema is `upb-g1-recovered-sidecar/1`; the public companion receipt maps it to the STIT
`stit.dataset-receipt/1` dataset layer. It records row-level `boundary_state` and `unannotated_reason` separately
from token-level `boundary_known` and `boundary_events`. Rows whose stored orthography has no punctuation, has a
token-count mismatch or has an ambiguous token remain in the population as `unannotated`; they are not encoded as
verified no-boundary negatives.

The 100% claim is **historical-manifest recovery**, not an upstream clean-room rebuild: the join recovers all
11,412 rows from the preserved DGX `data_N` source. The pack is therefore labelled
`HISTORICAL_DGX_SOURCE_DEPENDENT` until the upstream retrieval/revision/licence records support an independent
rebuild.

## Licence and publication boundary

`SOURCE_CATALOG.json` and `RIGHTS_MATRIX.json` are the machine-readable source and rights index. FLEURS is pinned
to the public Hub revision and split-metadata hashes recorded there. Common Voice 17 and MLS/OpenSLR 94 are
identified by corpus/version and the historical filename convention, but the exact historical archive revision
and archive hash used for the old DGX pool were not recovered. That limitation is explicit: the companion is a
metadata and provenance release, not a claim of a clean-room rebuild of every upstream byte.

Training permission, redistribution permission and speaker voice/prompt consent are three separate gates. The pack
publishes hashes, retrieval identifiers, deterministic builder code and licence references where permitted; it does
not bundle private paths, audio, raw source text or speaker prompts. The source licences below do not grant any
additional right to redistribute source recordings or clone a speaker.

The pack is therefore a historical, metadata-only companion to G1, not a new model and not evidence for an A0/A1
training claim. It is labelled `HISTORICAL_DGX_SOURCE_DEPENDENT` until the missing upstream archive receipts are
recovered. Training still requires the reviewed `boundary_known` schema/trainer contract and an explicit owner GO.

## Proposed companion-pack contents

The separate companion tag contains only the public-safe index (this file), the sanitized train/dev sidecar JSONL,
STIT-compatible receipts, the deterministic builder and dependency/provenance records, `SOURCE_CATALOG.json`,
`RIGHTS_MATRIX.json`, `LICENSE` and a checksum index. It must contain no private DGX path, raw audio, raw transcript,
voice prompt or restricted dataset file. The index, builder and derived metadata follow the UPB repository's MIT
licence, with upstream attribution in the rights matrix. A companion-pack publication is not permission to retrieve,
redistribute or clone any upstream speaker.

## Reconstruction command and declared limitation

From a clean checkout of this companion, verify the package with:

```bash
python3 verify_pack.py
```

The command checks every published checksum, scans for absolute/private paths and raw-audio extensions, and validates
both STIT receipts in fresh output-independent form. Rebuilding the historical 11,412-row join itself still requires
the declared upstream sources and their exact historical revisions. The preserved `data_N` manifest and the exact
join evidence are therefore referenced by hash, not redistributed. The two original DGX sidecar receipts are retained
as `RECEIPT_REBUILD2.json` comparisons; the public STIT receipts validate the sanitized companion outputs.

## Publication verification

The public-safe bundle passed on both DGX workers with SHA-256
`8b6abb6932408a6539f09ad8ee9d96e58a061d896602457ffaca69d8c2e04344` for `SHA256SUMS`. The published pack was
downloaded from the companion tag and passed the same checksum, public-boundary, row-count and STIT receipt checks.
The companion commit is `9f5c9669ef7128ae61d4e07bd7ded082bedb8f7c`; the G1 model tag still resolves to
`846c73a40092692f89363f4965b639d8d3119a52`. Public index:
`https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1-repro.1/reproducibility/v0.2.0-preview.1-repro.1`.
