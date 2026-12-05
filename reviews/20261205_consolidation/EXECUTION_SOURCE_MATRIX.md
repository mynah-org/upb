# Execution source matrix — 2026-12-05

This matrix records what was actually present on the two DGXs. Paths and
hashes are evidence of execution identity; directory names and `SOURCE_COMMIT`
markers are not treated as proof.

## Canonical components

| component | canonical local source | DGX1 | DGX2 | decision |
|---|---|---|---|---|
| STIT | official local repo worktree `integration/2026-12` at `986d85379f77aab498ef5d83f3a22edce0c46ca2` | staged/imported at `/home/gabriele/fable-upb-staging/stit-baselines/986d853`; identity PASS | same staged/imported path; identity PASS | canonical future evaluator; old `/home/gabriele/stit-integration` trees preserved |
| UPB remote research source | `upb-remote` commit `daf8d3e4824ea0ce048f8ecd58d079df26aa6f53` | same commit; only generated untracked directories | same commit; only generated untracked directories | shared immutable source anchor; artifacts remain separate |
| Pocket TTS runtime used by U7/common jobs | `upb-pocket-tts` commit `9c26eb08dcdc4b2bcec88036f0e97f55db676610` | same clean Git checkout | same clean Git checkout | canonical runtime path from `u7_env.sh` |
| G2P candidate | local G2P worktree commit `ab7f155a0559f554da55158af19ddbf4f0e8a019` | not deployed; historical jobs retain their recorded inputs | not deployed; historical overnight result remains parent `3cab5b8` | future runs must pin the candidate explicitly |
| historical overnight G2P frontend | composite execution: `code-phon-060` runtime (`ipa_words.py` `9bfbdca968c53a7ebbeaf86b4a7785cff7599c26f158b9621ca1883f68f74245`, marker `6e074bb`) plus explicit `code-g2p-3cab5b8` table snapshot | key runtime/table hashes match DGX2; source-only runtime archive is persistent | same key hashes; source tree has one additional helper/staging difference | preserved as source evidence; exact table/manifest hashes, not the operational marker, identify the measured labels |
| coordinator worker | UPB commit `3a86c76730f5cac93a6f9ec33f9648ab0a5352a1` plus installed worker hash `2b77e86dc8a011d37a6adbd0331e7e102cba80ddd66b6fe2e193fa99fa84fd9c` | installed at the existing coordinator path; new PID after restart | installed at the existing coordinator path; new PIDs after restart | source-identity admission is active for entries using `source_identity` |

The DGX Python environments do not import `pocket_tts` from site-packages by
default. Jobs inject an explicit source path (`P=$E/upb-pocket-tts` for the
common U7 path). The held B20 interface prototype instead names the DGX2-only
`/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts` checkout at commit
`a4a6054db281f0f34f3d44d626a972a44560dc83`; DGX1 does not have that checkout.
It remains an explicitly pinned experimental exception, not the universal
runtime baseline.

## UPB coordinator and experiment tooling

| file / role | local hash | DGX1 actual hash | DGX2 actual hash | semantic reconciliation |
|---|---|---|---|---|
| `train_interface_atomic_factorized.py` | `18b657ed2113d20749e26a90b62ef7549eaf759ccc839a89dc14c6be3319b15e` | `6b807d38052a91a3e994e9cb86012f4206414e80c60ee855e1b82f9d04bfa185` | `2512d5d867f4c380ff61732d1fa4e44488d67db6230e00b0df378ff7841bec7d` | DGX1 lacked `/root/upb-remote` manifest-audio remapping; DGX2 had it. Local keeps the DGX2 fix and preserves `atomic_ids` metadata. |
| `phonetic_interface.py` | `a88f0b4996e2131b4035cb0989aa4fcb30f59fbd9ac7c7bbcd6bbe0b14f4915c` | absent | same as local | recovered to canonical local source; DGX1 must not be used for this tool until synchronized |
| `segmentation_inference_probe.py` | `d1c412ee1c55ef577cf9d312a015b5a53ae53ff1c6778bd3e0c4941084075092` | `ee30453cc27fdfc3931926521d036cf7547415ae8a8b0320be6c3a6ddc583f38` | same as local | DGX1 lacked `default=str` in JSON serialization; DGX2/local fix is canonical |
| `train_timeline_conditioner.py` | `681a68ae50897391f970d768e52f5a96de655096cddf03c15839e4a666103ee6` | `8f07c31c4516085725c44c2dd7995f3432341d8a2fe6fd2bafa36dded537e0c0` | same as DGX1 | only default path policy differed (`.`/env versus `/root/...`); local portable/env-pinned version is canonical |
| `evaluate_decoded_audio.py` | `52920dbdb96ed8dac444b68ed96e3c441838605193a4649473854cbc171727d5` | same as local | same as local | no drift |
| `fable-experiments/r1_acquisition/train_r1.py` | staging hash only | `81023e64d40e98b74a60e1e07e48c39e630875fbd4dfd049582d51b3696f1bc1` | same | common staging source; historical provenance remains path/hash based |
| `fable-experiments/bin/generate_free_running.py` | staging hash only | `50f423f91c26c035d8daef1b082d70072ea78e2dd234407cde4d4bbcde79d45e` | same | common staging source |
| `fable-experiments/bin/train_interface.py` | staging hash only | `dfba81ac03fe078d7b233167ae9198c91a400143d457185d49ec35c69b3531d6` | same | common staging source |
| `fable-experiments/p5_composition/feature_steering.py` | staging hash only | `d28032e7d0e29aaa2036b9541788526068ba366ef739fa11a3c2052ba8e6d2ae` | same | common staging source |

The local `research/upb/scripts` copies are the versioned source for UPB-
specific adapters. The staging-only files above are retained as actual
execution evidence and are not silently relabelled as local Git history.

On 2026-12-05 the four core coordinator adapters in the table were copied
from the versioned local source to the existing coordinator path on both DGXs
and passed remote `py_compile`. This was a targeted synchronization; no queue
entry or checkpoint was changed.

## G2P, feature and tokenizer inputs

| input | actual identity |
|---|---|
| overnight G2P model result | actual source snapshot `code-phon-060` (`FRONTEND.json` marker `6e074bb (phon-v2)`); matched manifests were retained under the `3cab5b8` preparation namespace | do not attribute it to the later SW/AM commit or silently replace its source identity |
| current independent G2P candidate | commit `ab7f155`; 826 tests; Swahili stress opt-in and Amharic sixth-order/ejective changes are not yet release-validated |
| legacy DGX release G2P | `/home/gabriele/fable-upb-staging/release/pocket-tts-upb/g2p_espeak.py` hash `d5703cc67d9d2dc8a4af7fdb006679a4aef828ec0deb5ec9ed868cc71662535b`, identical on both DGXs |
| legacy UPB phonetics encoder | `/home/gabriele/fable-upb-staging/release/pocket-tts-upb/upb_encoder/phonetics.py` hash `de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f`, identical on both DGXs |
| feature schema for interface prototype | `FEATURES` list in the versioned local `train_interface_atomic_factorized.py`; the DGX2 implementation had the same 26-feature schema |
| tokenizer | `upb-remote/hf_v3/tokenizer.json` hash `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`, identical on both DGXs |

No historical checkpoint provenance is rewritten. The canonical source copies
should be installed on both DGXs only for future jobs; old results retain the
actual source identities recorded in the historical evidence, including
missing identities.
