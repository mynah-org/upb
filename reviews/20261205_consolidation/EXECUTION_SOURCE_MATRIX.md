# Execution source matrix — 2026-12-05

This matrix records what was actually present on the two DGXs. Paths and
hashes are evidence of execution identity; directory names and `SOURCE_COMMIT`
markers are not treated as proof. The public publication baseline is now
complete: `mynah-s2s` main `8b6cc4b`, UPB model-card README `821d426`, and
multilang model-card README `7066fc3`.

## Final integrated baseline

This is the identity to use for new work after the 2026-12-05 consolidation.
No new research checkpoints or private evidence were pushed. The reviewed
public code and model-card changes listed above were published; future
experimental publication still requires owner approval.

| target | `mynah-s2s` | STIT | UPB evidence/tooling | runtime verification |
|---|---|---|---|---|
| Mac official checkout | `main` `8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`; runtime hashes unchanged; release-content is published | official repo `main` `986d85379f77aab498ef5d83f3a22edce0c46ca2` | current source manifests `source_identity_dgx*_main_8b6cc4b.json` | 1472 passed, 2 skipped; STIT 490 passed, 1 skipped |
| DGX1 | archive `source-baselines/mynah-s2s-8b6cc4b` (old `c6b6f4b` retained) | `stit-baselines/986d853/src` | current manifest PASS | Python 3.12.3; actual imports, SW/AM smoke and Mixed23 hashes PASS |
| DGX2 | archive `source-baselines/mynah-s2s-8b6cc4b` (old `c6b6f4b` retained) | `stit-baselines/986d853/src` | current manifest PASS | Python 3.12.16; actual imports, SW/AM smoke and Mixed23 hashes PASS |

Both DGXs now have a versioned archive from the exact current `main` commit:
`mynah-s2s-8b6cc4b`, `SOURCE_COMMIT=8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`.
The previous `mynah-s2s-c6b6f4b` and `mynah-s2s-5b915d5` archives and their
manifests are retained as historical provenance and remain the source identity
of completed or running historical jobs. The new deployment tarball has
SHA-256 `24d8ee752bc7d302e9d1e0554fe5221309930273b1f8d2eecd1bb4649be4ff1c`.

Pinned source hashes are `ipa_words.py` `035f451efb8ef9592fcc051e88d958687192ab56af4f010caa274e49be5a8602`,
`hybrid/tts/phonemes/frontend.py` `643664e68415e745e579677c3c335b63726fbb949f3898568aa397a9014cbdaf`,
`g2p/v2/sw.csv` `1db853aa47dcc376621e5300f5525d57946cd6d66193a3ccd9365bf681609307`, and
`g2p/v2/am.csv` `d458ab928add336b0964eed80138616de5f2c8db570565c63b8056ef4eb16a6a`.
The source capability probe is `PASS`, version `0.1.0`; its JSON SHA-256 is
`73879a2a617497721a52eb121a7c31b9886d4be8b23c7d7e14dc6370dc3ee099` on both
DGXs. The new archive imports the same G2P/frontend hashes as the historical
runtime; it is the source for the next safe job boundary.

The commercial baseline activates or distributes no AfricaG2P or AfricaTTS runtime, dependency, installer, profile,
or release input. African serving uses eSpeak-ng or repository-authored MIT rule tables only. Historical non-commercial
measurements remain provenance evidence and are not an allowed source for new jobs or public release.

The DGX runtime smoke imported STIT, `ipa_words`, and the phoneme frontend from the paths above and produced
`sw keep_stress=True -> ˈm̩ɟi mvˈua n̩dˈio` and `am keep_stress=False -> bəβetəsəb` on both hosts.
The worker venvs were missing the declared `phonemizer==3.6.0` dependency; it was
installed on both hosts, and `libespeak-ng 1.51` was verified in both runtime
environments before the smoke passed.
The DGX1 targeted CPU evidence is in `evidence/g2p_final_targeted_eval_dgx1.md`; the DGX2 final compatibility
evidence is in `evidence/g2p_final_compat_dgx2.md`.

## Canonical components

| component | canonical local source | DGX1 | DGX2 | decision |
|---|---|---|---|---|
| STIT | official local repo `main` at `986d85379f77aab498ef5d83f3a22edce0c46ca2` | staged/imported at `/home/gabriele/fable-upb-staging/stit-baselines/986d853`; identity PASS | same staged/imported path; identity PASS | canonical future evaluator; old `/home/gabriele/stit-integration` tree preserved |
| UPB remote research source | `upb-remote` commit `daf8d3e4824ea0ce048f8ecd58d079df26aa6f53` | same commit; only generated untracked directories | same commit; only generated untracked directories | shared immutable source anchor; artifacts remain separate |
| Pocket TTS runtime used by U7/common jobs | `upb-pocket-tts` commit `9c26eb08dcdc4b2bcec88036f0e97f55db676610` | same clean Git checkout | same clean Git checkout | canonical runtime path from `u7_env.sh` |
| G2P candidate | official `mynah-s2s` `main` `8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`; runtime hashes unchanged; commercial runtime implementation `634a816e8a7455c9967e0b1f17e4bc20b88e62eb` | deployed as versioned `mynah-s2s-8b6cc4b` archive; historical jobs retain their recorded inputs | same archive; final compatibility cell R3 passed | future runs pin the final main commit and source manifest explicitly |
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
| current independent G2P candidate | commercial runtime commit `634a816e8a7455c9967e0b1f17e4bc20b88e62eb`; full hybrid suite 1472 passed, 2 skipped; Swahili stress opt-in and Amharic sixth-order changes remain bounded/conditional release gates |
| legacy DGX release G2P | `/home/gabriele/fable-upb-staging/release/pocket-tts-upb/g2p_espeak.py` hash `d5703cc67d9d2dc8a4af7fdb006679a4aef828ec0deb5ec9ed868cc71662535b`, identical on both DGXs |
| legacy UPB phonetics encoder | `/home/gabriele/fable-upb-staging/release/pocket-tts-upb/upb_encoder/phonetics.py` hash `de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f`, identical on both DGXs |
| feature schema for interface prototype | `FEATURES` list in the versioned local `train_interface_atomic_factorized.py`; the DGX2 implementation had the same 26-feature schema |
| tokenizer | `upb-remote/hf_v3/tokenizer.json` hash `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`, identical on both DGXs |

No historical checkpoint provenance is rewritten. The canonical source copies
should be installed on both DGXs only for future jobs; old results retain the
actual source identities recorded in the historical evidence, including
missing identities.
