# UPB G1 reproducibility pack — manifest-only staging

Status: **prepared locally; not uploaded or added to the published HF release**.

This pack identifies the exact G1 data contract without redistributing audio, model weights or raw source text.
The worker-local sidecar and receipts are the effective metadata artefacts; this file is the public-safe index for
the future HF companion pack.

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

## Source and rebuild

- Exact source manifest: `pilot_xhsn/data_N/train_ipa.jsonl`, SHA-256
  `cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2`.
- Source manifest contains 469,352 lines; the train receipt records 11,412 matched unique paths. Repeated source
  records are accepted only when byte-equivalent after canonical JSON comparison; conflicts fail closed.
- Pool genealogy evidence: `data/r9pool7/pool_audit.json` and
  `v3_060/data_a70/train_ipa.jsonl`; their hashes are recorded in the worker receipt.
- Builder: `experiments/prosody/build_g1_sidecar.py`, UPB commit `b295beb`.
- Deterministic rebuild: two clean CPU builds of train and dev on `dgx2` produced byte-identical sidecars and
  receipts. The historical pool files were not rewritten.

The sidecar records `boundary_known` separately from typed `boundary_events`. Rows whose stored orthography has
no punctuation, has a token-count mismatch or has an ambiguous token remain in the population as `unannotated`;
they are not encoded as verified no-boundary negatives.

## Licence and publication boundary

This index does not establish upstream dataset download revisions or commercial/redistribution rights for source
audio and raw orthography. Those records must be completed from the original dataset licence receipts before this
pack is uploaded. The pack may publish hashes, retrieval identifiers, deterministic builder code and licence
references where permitted; it must not silently bundle private paths, audio or restricted source text.

The pack is therefore a release-preparation artefact, not a new HF upload and not evidence for an A0/A1 training
claim. Training still requires the reviewed `boundary_known` schema/trainer contract and an explicit owner GO.
