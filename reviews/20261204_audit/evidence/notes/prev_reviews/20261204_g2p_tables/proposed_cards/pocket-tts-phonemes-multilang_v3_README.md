---
license: cc-by-4.0
language: [it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko, sw, am, zu, yo, ha, lg, rw, xh, sn]
base_model: kyutai/pocket-tts
pipeline_tag: text-to-speech
tags: [tts, pocket-tts, ipa, phonemes, multilingual, voice-cloning]
---

# Pocket TTS, phoneme input, 23 languages (Mixed23)

Revision `v3-mixed23-n-14250`. One [Pocket TTS](https://huggingface.co/kyutai/pocket-tts) model (24-layer FlowLM +
Mimi, 24 kHz, voice cloning from a few seconds of audio) that reads **IPA with word stress** instead of spelling.
A single shared acoustic backbone, no per-language weights, for:

Italian, Spanish, French, German, English, Dutch, Portuguese, Polish, Czech, Russian, Turkish, Estonian, Hindi,
Korean, Swahili, Amharic, Zulu, Yoruba, Hausa, Luganda, Kinyarwanda, Xhosa and Shona.

This is the latest and recommended model of this repository. It is also the frozen backbone of the UPB research
preview ([gabrione/pocket-tts-upb](https://huggingface.co/gabrione/pocket-tts-upb)), which drives it with a
phonetic-feature encoder instead of the tokenizer.

## Revisions of this repository

| revision | model | notes |
|---|---|---|
| `v3-mixed23-n-14250` | 23 languages, step 14250 | **recommended**; frontend 2, 4,006-piece tokenizer |
| `v1-eu14-s9-15000` (= `main` today) | 14 languages | frontend 1, 4,000-piece tokenizer; what unpinned downloads get |

`main` still carries the 14-language model so that existing unpinned users are not broken; it will move to the
23-language model once the serving code pins revisions. Download this revision explicitly:

```bash
hf download gabrione/pocket-tts-phonemes-multilang --revision v3-mixed23-n-14250 --local-dir mixed23
```

## Files

| file | what |
|---|---|
| `model.safetensors` | weights, pocket-tts inference format (sha256 `08d0698a0efc…`, full value in `manifest.json`) |
| `model.yaml` | pocket-tts model config (`n_bins: 4006`) |
| `tokenizer.json` | IPA tokenizer, 4,006 pieces (see Licences) |
| `manifest.json`, `FRONTEND.json`, `SHA256SUMS` | languages, G2P per language, training step, front-end settings, checksums |
| `lexicon/`, `rules/` | word → IPA tables and learned letter-to-sound rules (21 languages) |
| `g2p/xh.csv`, `g2p/sn.csv` | experimental rule tables for Xhosa and Shona |

## Input

IPA words separated by spaces, with the stress marks `ˈ ˌ`, affricates with tie bars. The G2P is part of the
model: espeak-ng 1.51 with stress for most languages (sw and am included), and for zu, yo, ha, lg, rw, xh, sn the
rule tables of this revision (`manifest.json`, field `g2p`). Numbers must be written as words first.

Label provenance of this revision: the training IPA of zu, yo, ha, lg and rw was produced by africa-g2p 0.3.5 in the
first African stages; our MIT rule tables reproduce it word for word (agreement 0.998 or more) and are what serving
uses, together with the word tables in `lexicon/`. xh and sn were labelled directly with our rule tables
(`g2p/xh.csv`, `g2p/sn.csv`, as shipped here). The rule tables in mynah-s2s were later corrected after an
independent review (2026-12: e.g. Nguni implosive b, velar ng, the Zulu lateral click, Yoruba onset n and tone-bearing
nasal vowels, Hausa ts and 'y, Swahili syllabic m, Amharic ejective ts). Those corrected tables are for the next
model: **do not use them with this revision**; use the tables and word tables of this revision.

## Use

Serving code: `hybrid/tts/phonemes/` in [mynah-s2s](https://github.com/mynah-org/mynah-s2s). Loading this
revision through that code (`PhonemeBatchTTS.load(dir, tokenizer=dir/tokenizer.json, n_bins=4006)`) and
generating on CPU is exercised by the UPB repository's minimal script (`upb_tts.py --baseline`).

## Evaluation

Free-running generation, 1310 utterances over the 23 languages, scored by a phone recogniser against the input
IPA: phone error rate 0.349 overall (best: de 0.09, fr 0.11, es 0.11, en 0.17, cs 0.19, it 0.21; hardest: ko 0.67,
hi 0.53, am 0.52). These values include the recogniser's own errors and are comparable between systems on the same
set, not across languages. Xhosa and Shona, 32 native sentences each, ASR: WER 0.309 / 0.220, CER 0.055 / 0.038.

## Limitations

- Quality differs by language; the large European languages are the strongest.
- Xhosa and Shona rule tables are experimental; phonetic correctness beyond ASR is not confirmed.
- Known label errors inherited by this revision (fixed in the next labels, not in these weights): Zulu `x` clicks
  labelled with the palatal ǂ instead of the lateral ǁ; Nguni plain b labelled b (not ɓ); ng labelled nɡ in zu, xh, sn,
  rw; Yoruba prevocalic n labelled ŋ or merged into a nasal vowel; Hausa ts labelled without ejection; Amharic ጸ / ፀ
  labelled without ejection; Hausa and Kinyarwanda sh labelled as s + h; Luganda nny as nɲ.
- The voice reference matters: a quiet or silent reference gives quiet or unstable output. Use clean speech in
  the first 5 seconds.
- No punctuation in the input, so no question intonation. Stress follows the G2P.
- Long texts: speak them sentence by sentence.
- The front end (2) and tokenizer differ from the 14-language model on `main`: do not mix files of the two.

## Licences and attribution

Weights: **CC-BY-4.0**, a derivative of [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) (CC-BY-4.0,
Kyutai). `tokenizer.json`: from the [AfriSpeech/africa-tts](https://github.com/AfriSpeech/africa-tts) training
recipe (MIT, Copyright (c) 2026 AfriSpeech / Ghana NLP). `lexicon/`, `rules/`: CC-BY-SA-4.0 (word lists include
[wordfreq](https://github.com/rspeer/wordfreq) data; pronunciations from espeak-ng 1.51 or our rule tables).
`g2p/xh.csv`, `g2p/sn.csv`: MIT (mynah-s2s rule tables at the commit used to label this revision).
espeak-ng and phonemizer (GPL-3.0) are not included. No voice is distributed; bring your own reference audio, with
the speaker's consent.
