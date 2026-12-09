---
license: cc-by-4.0
library_name: pocket-tts
pipeline_tag: text-to-speech
base_model: gabrione/pocket-tts-phonemes-multilang
tags: [pocket-tts, tts, ipa, phonemes, multilingual, phonetic-features, research]
language: [it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko, sw, am, zu, yo, ha, lg, rw, xh, sn]
---

# UPB — Universal Phonetic Backbone (research preview)

UPB replaces the text front of a multilingual phoneme TTS model with a small **phonetic-feature encoder**.
The acoustic model is the unchanged, frozen **Mixed23** backbone
([gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang),
revision `v3-mixed23-n-14250`). The encoder (0.89 M parameters, about 3.6 MB) reads IPA as a sequence of segments,
describes each segment by articulatory features (place, manner, voicing, height, backness, length, …), adds
context with a small convolutional network and a language conditioning, and writes the embeddings the backbone
expects. It runs once per utterance, before generation starts; the decoding loop is untouched.

The research question is whether phones can be reached **by composition of features** instead of one learned
symbol per phone, so that phonetic knowledge is learned once and reused across languages.

**This is a research preview, not a finished universal TTS.** It does not add acoustic capabilities to the
backbone; it changes how the existing ones are addressed.

## What is in this repository

| path | what | use |
|---|---|---|
| `encoders/upb-23` | 23-language encoder, training seed 1 | **recommended** |
| `encoders/upb-23-seed2` | same recipe, training seed 2 | replication |
| `encoders/upb-7` | 7-language encoder (de, es, fr, it, nl, pl, pt) | first full-inventory encoder |
| `research/strict-holdout-factorized` | trained without any row containing ɡ, ɲ or ʒ, or any variant of them | evidence only |
| `research/strict-holdout-shuffled` | the same data with shuffled phonetic features (control) | evidence only |
| `upb_encoder/` | encoder, feature definitions (`phonetics.py`), generation bridge | code |
| `upb_tts.py`, `g2p_espeak.py` | minimal inference script, text → IPA through libespeak-ng (espeak languages only; for zu, yo, ha, lg, rw, xh, sn pass `--ipa` made with the backbone revision's rule / word tables) | code |
| `manifest.json`, `SHA256SUMS` | exact checkpoint hashes and the backbone dependency | reproducibility |

Every encoder directory holds `cpe_checkpoint.safetensors`, `cpe_config.json` and `info.json` (languages, steps,
training rows, held-out segments, hashes). The `research/` encoders lack phones by construction: they exist so
the holdout result below can be reproduced, not to be used.

`upb-23` is recommended on evidence, not on language count: it matches the backbone's own phone error rate over
23 languages (0.345 against 0.349), ends its utterances more reliably, and two training seeds agree.

## Minimal inference

```bash
pip install torch safetensors soundfile huggingface_hub          # plus libespeak-ng for --text
git clone https://github.com/mynah-org/mynah-s2s                  # phoneme serving code
git clone https://github.com/kyutai-labs/pocket-tts              # tested at commit 9c26eb0
hf download gabrione/pocket-tts-phonemes-multilang --revision v3-mixed23-n-14250 --local-dir mixed23
hf download gabrione/pocket-tts-upb --local-dir upb

python upb/upb_tts.py --backbone mixed23 --engine-root mynah-s2s --pocket-root pocket-tts \
    --text "Buongiorno, come stai oggi?" --language it --voice reference.wav --out out.wav
# direct IPA:      --ipa "dˈiko ɡˈara adˈɛsːo"
# another encoder: --encoder upb/encoders/upb-7
# same IPA through Mixed23's own tokenizer, for comparison: --baseline
```

CPU is enough. The script refuses a backbone whose `model.safetensors` hash differs from `manifest.json`. The
voice reference should be clean, normally loud and contain speech in its first 5 seconds: near-silent references
produce near-silent or unstable output (see limitations). There is no server, batching or engine integration here
on purpose; UPB is still changing.

## Evidence so far

All numbers are free-running generation scored by a phone recogniser whose accuracy on real speech is measured per
language and phone first (languages where it cannot hear the phone in real speech are excluded). "Teacher" is
Mixed23 with its own tokenizer on the same IPA, voice reference and seed.

**Retention (23 languages, 1310 utterances per system).** Phone error rate: Mixed23 0.349, `upb-23` 0.345,
`upb-23-seed2` 0.344. Utterances that never end: 1.4 %, 0.2 %, 0.4 %.

**Composition of phones the encoder never saw.** Encoders were trained with ɡ, ɲ and ʒ removed, then asked to
speak them. Rate at which the recogniser hears the intended phone:

| held-out phone | Mixed23 (teacher) | feature encoder, seed 1 / 2 | shuffled-feature control, seed 1 / 2 |
|---|---|---|---|
| ɡ (14 languages) | 0.78 | 0.79 / 0.80 | 0.07 / 0.04 |
| ɲ (7 languages) | 0.72 | 0.59 / 0.59 | 0.05 / 0.07 |
| ʒ (11 languages) | 0.89 | 0.88 / 0.86 | 0.41 / 0.41 |

In that first version the holdout removed exact segments only, so variants such as d͡ʒ or ɡʲ stayed in training
(this is why the control reaches 0.41 on ʒ). The **strict** version removes every training row containing any
ɡ, ɲ or ʒ character (2185 of 8718 rows remain), one training seed:

| held-out phone | Mixed23 (teacher) | `research/strict-holdout-factorized` | `research/strict-holdout-shuffled` |
|---|---|---|---|
| ɡ | 0.82 | 0.80 | 0.07 |
| ɲ | 0.77 | 0.63 | 0.00 |
| ʒ | 0.89 | 0.88 | 0.01 |

The feature encoder reaches phones it never saw at or near the teacher's level; the same network with scrambled
features does not. ɲ is only partly reached, and the result depends on the training seed: three further seeds of
the same strict recipe reached 0.40 to 0.45 for ɲ (0.86 to 0.92 for ʒ); the released research encoder is the best
of the four on ɲ.

**Read this correctly.** A phone unseen by the *encoder* is not unseen by the *backbone*: Mixed23 already
produces ɡ, ɲ and ʒ. These results show compositional **access** to existing acoustic capabilities, not the
acquisition of new sounds.

## Known limitations

- **No new sounds.** The encoders only access what the backbone can already produce; they add no acoustic
  capability. For a language outside the backbone (Tamil was tested) no gain on retroflex consonants was measured,
  but the evaluation used at release could not measure that contrast (the phone recogniser does not label Tamil
  retroflexes even on real speech), so that result is inconclusive rather than negative.
- **Partial composition.** Held-out ɲ stays below the teacher. Ongoing work (contrastive phonetic guidance and
  its distillation into the encoder) repairs part of the gap in experiments; it is not part of these encoders.
- **Evaluation depends on a phone recogniser.** Its content measures were later checked on real read speech and
  are reliable as absolute values only for Czech, German, English, Spanish, French and Italian; in the other
  languages phone error rates are valid for comparing systems on the same items, not as absolute accuracy.
  Native-speaker listening is limited so far.
- **Voice reference quality matters.** Quiet or silent references caused silent output and missing ends of
  speech in our tests.
- **Feature coverage.** A few symbols (for example ç, some click and prenasalisation marks) are not parsed as
  proper segments in these encoders.
- **Same data and biases as Mixed23**; quality differs by language (best on the large European languages).
- Trained on small sets (3,071 rows for `upb-7`, 8,718 for `upb-23`) by distillation from the backbone.

## Licences and attribution

Encoder weights: CC-BY-4.0. Code: MIT. The encoders only work with the Mixed23 backbone, which is a CC-BY-4.0
derivative of [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts); its tokenizer comes from the
AfriSpeech / africa-tts project (MIT). Voice cloning needs the consent of the speaker.
