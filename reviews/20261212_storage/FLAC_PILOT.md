# Lossless WAV → FLAC pilot (machine 2, 2026-12-12 09:26 UTC; nothing converted in place)

`manual/flac_pilot.py`: 300 files per tree, evenly spaced over the sorted file list; encode to FLAC of the same
subtype in a scratch directory, decode, compare. Data: `operations/flac_pilot_machine2.json`.

| tree | WAV files | subtype | rate | converted | sample-identical | FLAC / WAV | encode CPU s per GiB |
|---|---|---|---|---|---|---|---|
| source recordings `disk/mix/nl_yg2` | 394,322 | PCM 16 | 16 kHz | 300 | 300 | 0.576 | 6.1 |
| source recordings `disk/mix/es_d2` | 107,698 | PCM 16 | 16 kHz | 300 | 300 | 0.551 | 5.9 |
| source recordings `disk/ft-audio/ar_a2` | 236,974 | **FLOAT** | 16 kHz | 0 | — | not convertible | — |
| Italian training mix snapshot | 69,033 | PCM 16 | 16 kHz | 300 | 300 | 0.592 | 5.7 |
| generated audio, current campaign tree | 103,208 | PCM 16 | 24 kHz | 300 | 300 | **0.319** | 5.4 |
| generated audio, pre-R9 tree (protected archive) | 180,422 | PCM 16 | 24 kHz | 300 | 300 | 0.390 | 5.6 |
| `phon/recipe_africa` (dataset + generated) | 49,180 | PCM 16 (236), FLOAT (64) | mixed | 236 | 236 | 0.318 | 5.4 |
| `phon/v3_060` (generated) | 46,289 | PCM 16 (297), FLOAT (3) | 24 kHz | 297 | 297 | 0.315 | 5.4 |

Measured: every converted file decodes to the same integer samples, frame count, rate, channels and subtype (1,733
of 1,733). Generated audio shrinks to about a third, recorded speech to 55-59 %. CPU cost is negligible (about 6 CPU
seconds per GiB to encode, less to decode). No WAV with an inconsistent header was met in the sample.

Not convertible without loss, and therefore left as WAV: **floating-point WAV** (all of `ar_a2`, 75 GiB on machine 2;
a fifth of the `recipe_africa` sample). FLAC stores integers; converting these would quantise them.

What a conversion in place still needs (not done):
1. Per tree, the list of records that name `.wav` paths (dataset manifests, token exports, listening packs, result
   files) and the decision for each: regenerate with provenance, or leave the path and resolve `.wav` → `.flac` in the
   loader. Historical result files are not rewritten.
2. Loader check per consumer: the trainer's data loader, the evaluators and the listening lab read through
   libsndfile (FLAC supported); the phoneme recipes' latent caches do not read the audio again. To verify per tool
   before its tree is converted.
3. Bounded batches: encode beside the source, verify sample identity of the batch, record (path, sha256 of the WAV,
   sha256 of the decoded PCM, FLAC sha256), only then remove the batch's WAVs; a batch never needs more than its own
   size in free space.
4. The protected archive is not rewritten.

Estimated gain where conversion is unproblematic (generated audio outside the archive): about 18 GiB (campaign tree)
plus the generated part of the historical lines on machine 2; with the integer-PCM source recordings and their
manifests updated, up to about 45 GiB more for `nl_yg2` + `es_d2`. These are estimates from the sample ratios, not
recovered space.

Default for new generated audio: FLAC (PCM 16) — to be set in the evaluation generators with the next evaluator
revision (independent review required for the evaluation contract).
