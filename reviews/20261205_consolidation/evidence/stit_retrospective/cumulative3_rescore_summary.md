# Bounded retrospective STIT comparison — cumulative3

Date: 2026-12-05. This is a rescore of existing audio-recognition artifacts;
no training, generation or recognizer run was repeated.

## Inputs and identity

- Existing generation readout: `reviews/20261205_overnight/evidence/workerB/cumulative3/out_cmerge/combined/gen/results.json`, SHA-256 `8ee0a6b217cec56cef8c9436e9bb54f5e22c08b76aea6e27993a7a7537a52822`.
- Existing original PER readout: `.../combined/gen/per.json`, SHA-256 `00d6050606e943c628ac55b09e1f791a14f3ec4e161b446d5f5318026dd6937e`.
- Existing raw recognizer records: `.../combined/stit/rec.jsonl`; only the item key was normalized from `role/file#seed` to STIT's documented `system@role|file|seed` key. Phone tokens were not changed.
- Recognizer vocabulary: the actual DGX wav2vec2 `vocab.json`, converted to one token per line; derived vocabulary SHA-256 `702ecb891e8686f307af5898fbac1e17d70bef6b9279207e206657e1c2b1175d`.
- STIT report: [`cumulative3_rescore.json`](./cumulative3_rescore.json), SHA-256 `98da47906b612227b2ece04f623e8e94ed2b5d194acb68e75aee8f08cc9a2152`.

STIT rescored 87 condition/language rows under `stit.ipa-seg/1`, with the
original scorer's PER retained as `per_old` and the STIT value as `per_new`.
The report identified recognizer-blind marks `ʱ ʷ ʼ ᵑ ᶢ` and bases
`ǀ ǁ ǂ ǃ ɓ ɗ ɦ ɮ`; those positions are explicitly unsupported, not counted as
validated successes or failures.

## Matched replay parity sample

The cmerge-minus-base replay deltas below are the existing audio cells, not a
new G2P result. They show that STIT's rescore preserves the direction of the
old scorer while making the segmentation and unsupported-symbol policy
explicit:

| language | base `per_new` | cmerge `per_new` | cmerge-base |
|---|---:|---:|---:|
| am | 0.6805 | 0.6919 | +0.0114 |
| ha | 0.5383 | 0.5617 | +0.0234 |
| lg | 0.3524 | 0.4247 | +0.0723 |
| rw | 0.4389 | 0.4611 | +0.0222 |
| sn | 0.3879 | 0.4310 | +0.0431 |
| sw | 0.3728 | 0.2888 | -0.0840 |
| xh | 0.5026 | 0.5000 | -0.0026 |
| yo | 0.7027 | 0.7187 | +0.0160 |
| zu | 0.4942 | 0.4640 | -0.0302 |

This is a scorer-parity and provenance result only. It is not an independent
acoustic calibration, and it does not upgrade the African evaluator status or
validate the current SW/AM G2P postprocessors.

