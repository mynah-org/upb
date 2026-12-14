# Training data and licences of `v0.2.0-preview.1` (verification record, 2026-12-12; row check completed 2026-12-13)

What was checked: the training manifest of the anchor (11,412 rows, 22.3 h, sha256 `44005561…bd09`) was read row by
row on the worker; each row's corpus was taken from its audio path and file-name convention, and the corpora were
matched with the data record of the phoneme line (`docs/phoneme-tts-training.md` of the runtime repository, which
the pool was built from). Licence TEXTS were not re-downloaded today: the licences below are the ones recorded
there and published by the corpora; "VERIFIED" means "the rows are from this corpus by path and name", not a legal
review.

| language | rows | FLEURS train split, checked by row | Common Voice 17, by file name | Multilingual LibriSpeech, by file name |
|---|---|---|---|---|
| cs | 1,991 | 1,046 | 945 | — |
| en | 1,816 | 1,816 | — | — |
| hi | 1,518 | 1,518 | — | — |
| it | 2,000 | 792 | — | 1,208 |
| sw | 2,000 | 362 | 1,638 | — |
| xh | 348 | 348 | — | — |
| yo | 1,739 | 1,739 | — | — |
| all | 11,412 | 7,621 | 2,583 | 1,208 |
**Row check of 2026-12-13** (`reviews/20261213_release/data_rows_check.json`): the split metadata of FLEURS
(`google/fleurs`, hub revision `70bb2e84…`, train / dev / test of the seven languages; file hashes recorded) was
downloaded to the worker and every training row's id was looked up in it: 7,621 rows are files of the TRAIN split
of their language, none is in dev or test, none is unmatched. The other 3,791 rows carry the corpus's own
file-name convention (`common_voice_<lang>_<n>`; `<reader>_<book>_<utterance>` of Multilingual LibriSpeech) and
were NOT looked up in those corpora's metadata: "by file name". No row is left unidentified.
Licences as published by the corpora: FLEURS CC BY 4.0; Multilingual LibriSpeech CC BY 4.0; Common Voice 17 CC0.
**Foundation** `kyutai/pocket-tts`, `languages/english_2026-09_24l` (training revision `db04f0e`): the hub record
read on 2026-12-13 states `license: cc-by-4.0` and a gate with a prohibited-use statement (no impersonation or
cloning without explicit and lawful consent, no deception, no unlawful or harmful content); it does not restrict
redistributing derived weights beyond CC BY 4.0's attribution. The statement is repeated in the card. This is a
reading of the published terms, not legal advice.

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

CLOSED 2026-12-13: the Xhosa source; the row check of every FLEURS language; the foundation's published terms;
the samples' voices (two CC0 voice donations of `kyutai/tts-voices`, never a corpus speaker) and texts (11 rows of
the held-out panel: 6 FLEURS, 2 Multilingual LibriSpeech, 3 Common Voice — `reviews/20261213_release/sample_texts_check.json`).
OPEN before publication: **the owner's choice of the weights' licence** (the earlier releases of the line and the
foundation are CC BY 4.0) and the `LICENSE` file that goes with it in the upload directory.
NOT DONE, stated: a lookup of the Common Voice and Multilingual LibriSpeech rows in those corpora's own metadata.

IPA provenance was checked separately on 2026-12-14. The G1 pool is byte/join-identical to the original Mixed23
`data_N` labels; the later MIT-relabeled manifest is not in G1 genealogy. Arm N's frozen frontend receipt identifies
frontend 2 with Yoruba rules and the espeak branch for Swahili and Xhosa. This resolves the historical-label versus
MIT-relabel ambiguity, but does not replace the still-open upstream metadata/licence lookup or prove a clean-room
rebuild from source archives. See `reviews/20261214_prosody/G1_IPA_PROVENANCE.md`.

## Refreshed owner-review listening pack (2026-12-14)

The owner-review artifact `UPB_G1_public_listening_pack_20261214.zip` is not an HF upload and is kept separate
from the model's `samples/` directory. It contains 12 selected real-reference rows (8 FLEURS, 2 Multilingual
LibriSpeech, 2 Common Voice 17) and 24 default renders, with source IDs and hashes in its manifest. The source
recordings are copied losslessly for the listening comparison under the corpus terms above; the pack does not
claim that a corpus licence is consent to clone a speaker.

The two prompts in the pack and in `samples/voices/` are the two `voice-donations` recordings from
`kyutai/tts-voices`, recorded as CC0 donations. They are used as cross-lingual demonstration prompts; their
language nativeness is not established by the available metadata. No FLEURS, Common Voice or Multilingual
LibriSpeech speaker recording is used as a public cloning prompt. A native, language-tagged, consented prompt set
was not verified, so it is an explicit limitation rather than an implied property of this release.
