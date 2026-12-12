# UPB G1 — experimental preview `v0.2.0-preview.1` (DRAFT CARD — NOT PUBLISHED)

> Draft prepared on 2026-12-12 for the owner's review. No file of this candidate is public. Sentences marked
> **[TO MEASURE]** must be replaced by a measurement or kept as a stated gap before publication.

## Limitations first
- **Experimental research preview.** Not production-ready. It does NOT demonstrate universal or compositional
  phonetics: in our experiments a sound held out of training is marked but its base consonant is not reliably kept,
  and a new place of articulation is not composed. Those experiments use separate checkpoints, not this one.
- **Input is IPA**, in the segment inventory of the UPB feature schema v3 (NFC, `ɡ` not `g`, tie bars and length
  marks as in the examples). There is no text front end in this release; IPA from other tools may contain symbols
  the parser does not know (they are reported, not guessed).
- **Seven training languages: cs, en, hi, it, sw, xh, yo.** Intelligibility by an automatic phone recogniser is at
  that recogniser's real-speech floor for cs, en, it, sw. For hi, xh and yo the recogniser itself is too weak on
  real speech (error 0.37-0.55) to certify anything. Lexical tone (yo) is not evaluated at all.
- **Yoruba stopping is unreliable**: about one generation in three does not stop before the length cap.
- Use the EMA weights (these files). The non-EMA weights of the same step stop much less reliably.
- Utterances longer than about 19 s were never generated. **[TO MEASURE]** speed and memory.
- **[TO MEASURE]** naturalness (no listening test), speaker similarity of cloned voices, comparison with the earlier
  models of the family (`v0.1.0` encoders over Mixed23; Mixed23 itself). We do not know whether this model is better
  or worse than those on any language.
- A language conditioning vector is part of the model: pass one of the seven language codes. Behaviour with another
  code is undefined (an untrained language was tried once with the null language; not a supported use).
- Voice cloning needs the consent of the speaker. Do not use it to impersonate anyone.

## What it is
A flow-matching TTS backbone (Pocket-TTS FlowLM, 24 layers, 316.0 M parameters) TRAINED together with the UPB hybrid
phonetic encoder (0.86 M parameters) from the open English 24-layer foundation (`kyutai/pocket-tts`, revision
`db04f0e`). The encoder maps each IPA segment to articulatory features (a core lane, a gated modifier lane, a
low-rank interaction) instead of a learned symbol per phone. 8,000 steps on 11,412 rows of seven languages. Voice
from a 5-second prompt. This is generation 1 of UPB; generation 0 (`v0.1.0`) is a set of encoders that drive the
frozen Mixed23 backbone and covers 23 languages.

## What it claims
- It synthesises cs, en, it and sw from IPA with a phone error rate at the level the same recogniser gets on real
  recordings (0.19-0.27 against 0.19-0.26), and stops reliably on six of the seven languages (0-2 of 42-60
  generations at the cap).
- Its backbone was trained with the feature encoder, so — unlike generation 0 — it is the starting point from which
  new sounds can be acquired (shown in separate research checkpoints, with the limits above).

## What it does not claim
Universality, composition of unseen sounds, support of any language outside the seven, quality above the earlier
models, production readiness, streaming.

## Evaluation (2026-12-10, EMA weights, guidance 2, two seeds; free phone recognition)
| language | phone error [95 % CI] | real-speech floor | generations at the cap |
|---|---|---|---|
| it | 0.191 [0.178, 0.202] | 0.191 | 0 of 56 |
| en | 0.171 [0.153, 0.203] | 0.202 | 1 of 60 |
| cs | 0.224 [0.204, 0.268] | 0.207 | 0 of 46 |
| sw | 0.271 [0.244, 0.345] | 0.263 | 0 of 42 |
| hi | 0.524 [0.507, 0.544] | 0.547 | 1 of 60 |
| xh | 0.416 [0.355, 0.473] | 0.366 | 2 of 60 |
| yo | 0.441 [0.407, 0.460] | 0.446 | **19 of 60** |
An error below the floor (en) means the recogniser finds synthetic speech easier than real speech, not that the
model is better than a human.

## Files and identity
`model.safetensors` (1,267,527,004 bytes, sha256 `0cb301cc…be06`): EMA weights, backbone under `model.`, encoder under
`cpe.`; `cpe_config.json` (sha256 `b6a2b03d…04b9`). Derived from the research anchor W2-HYBRID step 8,000 (sha256
`0eedf70c…29e5`) by `tools/release/export_inference.py`; every tensor verified equal to the anchor's EMA.
Full manifest: `RELEASE.json`.

## Inference example
**[NOT READY]** The only loader today is the research evaluator of the UPB repository
(`standalone/run_generate.sh OUT inference.pt PANEL.jsonl 2`), which needs the lab's Pocket-TTS source tree. A
self-contained script (as `upb_tts.py` of `v0.1.0`) is required before publication.

## Licences and attribution
**[TO CONFIRM]** weights licence and the redistribution terms of the seven training sets; foundation
`kyutai/pocket-tts` (CC-BY-4.0); code MIT.
