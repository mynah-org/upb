# Training data and licences of `v0.2.0-preview.1` (verification record, 2026-12-12; Xhosa closed 2026-12-13)

What was checked: the training manifest of the anchor (11,412 rows, 22.3 h, sha256 `44005561…bd09`) was read row by
row on the worker; each row's corpus was taken from its audio path and file-name convention, and the corpora were
matched with the data record of the phoneme line (`docs/phoneme-tts-training.md` of the runtime repository, which
the pool was built from). Licence TEXTS were not re-downloaded today: the licences below are the ones recorded
there and published by the corpora; "VERIFIED" means "the rows are from this corpus by path and name", not a legal
review.

| language | rows | corpus (by path / file name) | licence of the corpus | status |
|---|---|---|---|---|
| it | 2,000 | 400 Multilingual LibriSpeech (reader-id file names), 1,600 from the pool built on MLS + FLEURS | MLS: CC BY 4.0; FLEURS: CC BY 4.0 | VERIFIED for the 400 MLS rows; pool rows: corpus by build record, per-row source id NOT kept in the manifest |
| en | 1,816 | FLEURS (numeric ids) | CC BY 4.0 | corpus by build record |
| hi | 1,518 | FLEURS | CC BY 4.0 | corpus by build record |
| cs | 1,991 | Common Voice 17 (file names `common_voice_cs_*`) + FLEURS | CV: CC0; FLEURS: CC BY 4.0 | VERIFIED for the Common Voice rows by name |
| sw | 2,000 | Common Voice 17 (`common_voice_sw_*`) + FLEURS | CC0; CC BY 4.0 | VERIFIED for the Common Voice rows by name |
| yo | 1,739 | FLEURS | CC BY 4.0 | corpus by build record |
| xh | 348 | FLEURS `xh_za`, train split (numeric ids) | CC BY 4.0 | **VERIFIED 2026-12-13**: every one of the 348 ids is a row of the `train.tsv` downloaded with the audio on 2026-11-27 from the corpus's hub repository (revision `70bb2e84…`; the file's SHA-256 equals the download record's); the dataset card saved with the download states `license: cc-by-4.0`. The pool row keeps the path of the extracted source file |
| foundation | — | `kyutai/pocket-tts`, `languages/english_2026-09_24l` | CC BY 4.0 (gated download: its terms must be accepted) | recorded in every training configuration |

Consequences for a release:
- CC BY 4.0 corpora and foundation require ATTRIBUTION in the card (Multilingual LibriSpeech, FLEURS, Kyutai Pocket
  TTS) and a statement of changes; CC0 (Common Voice) requires none, and Mozilla asks not to try to identify
  speakers.
- The weights are a derivative of a CC BY 4.0 foundation: the weights' own licence must be compatible (the earlier
  releases of this line used CC BY 4.0).
- **Voices**: the corpora license the recordings, not a consent to publish cloned voices of their speakers. The
  card's audio examples and default voices must use consented voices only (the rule of the earlier releases); no
  clone of a FLEURS / Common Voice / MLS speaker is published as a sample.
- Speakers per recording are not identified in FLEURS / Common Voice rows (the pool records "per recording"): no
  per-speaker cap can be stated for them.

CLOSED 2026-12-13: the xh source and licence (row above).
OPEN before publication: a per-row source id for the pool rows of it, en, hi, cs, sw, yo that came through the
pool (the build record states the corpus per language, the manifest does not carry it — the numeric FLEURS ids
and the Common Voice / MLS file names identify the corpus, which is how xh was verified; the same check against
the downloaded metadata is owed for the other FLEURS languages); the owner's choice of the weights' licence
(the earlier releases of the line and the foundation are CC BY 4.0).
**Listening samples of this release** use two voices donated for speech synthesis (`kyutai/tts-voices`,
`voice-donations`, CC0), never a corpus speaker; the sentences are 11 rows of the preservation panel (texts of
FLEURS, Common Voice, MLS). Record: `SAMPLES.json` beside the audio.
