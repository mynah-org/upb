---
license: cc-by-4.0
library_name: pocket-tts
pipeline_tag: text-to-speech
base_model: kyutai/pocket-tts
tags: [pocket-tts, tts, ipa, phonemes, multilingual, phonetic-features, research]
language: [it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko, sw, am, zu, yo, ha, lg, rw, xh, sn]
---

# UPB — Universal Phonetic Backbone (research preview)

UPB replaces the text front of a speech-synthesis model with a small **phonetic-feature encoder**: IPA segments
are described by articulatory features (place, manner, voicing, height, backness, length, …), given context by a
small convolutional network and a language conditioning, and written into the embeddings the acoustic backbone
expects. The research question is whether phones can be reached by **composition of features** instead of one
learned symbol per phone, so phonetic knowledge is learned once from a few representative languages and reused
across languages and voices, with no per-language models or inference-time adapters.

**This repository hosts two distinct experimental lines.** They share the Pocket TTS foundation family and the
feature-encoder idea, but they are **not** a weight genealogy: no checkpoint of one line is the parent of the
other. Read the labels carefully.

| line | what it is | where |
|---|---|---|
| **Historical line — generation 0** | UPB encoders over the **frozen Mixed23 backbone** (`gabrione/pocket-tts-phonemes-multilang`, revision `v3-mixed23-n-14250`): `upb-23` (recommended in that line), `upb-23-seed2`, `upb-7` (de, es, fr, it, nl, pl, pt) and strict-holdout research encoders. Published as tag `v0.1.0` on this repository's `main` branch (`encoders/`, `research/`). | this page, sections below |
| **Current line — UPB-native** | Full backbones trained from the Kyutai English 24-layer Pocket TTS foundation (`languages/english_2026-09_24l`) on seven languages (cs, en, hi, it, sw, xh, yo): anchor **G1** (W2-HYBRID), then matched derivatives **A0** (recommended preview) and **A1** (experimental typed-boundary variant). French was already inside generation-0 `upb-7`; French/Kabyle continuation experiments on the current line are separate, unreleased research. | tagged folders below |

The optional evaluation workflow uses [STIT (Speech Training Integrity Toolkit)](https://github.com/mynah-org/mynah-stit)
for model-independent speech integrity checks, regression diagnostics and evaluator calibration. STIT is not a
runtime dependency of UPB.

## G1.1 — official UPB-native release on `main` (recommended starting point)

G1.1 is the current reference release of the UPB-native line and lives at the root of this repository's `main`
branch. It is a **frontend consolidation, not a retraining**: the weights are the verified A0/A1 exports first
published in `v0.2.0-preview.2-rev3` (identical hashes, see `RELEASE.json`/`SHA256SUMS`); what G1.1 adds is the
declared per-language frontend — MIT rule tables for `sw/xh/yo` (in `frontend/`), explicit historical eSpeak-ng
routes for `cs/en/hi/it` — with its derivation and serving evidence. Status remains *research preview*.

| release | use | link |
|---|---|---|
| **G1.1 / A0** (this folder, `main`) | **recommended** conservative preview/default (ordinary no-boundary contract) | files at repository root |
| **G1.1 / A1** (`variants/a1`, `main`) | experimental typed-boundary research variant (requires complete typed boundary sidecars; fails closed without them) | [`variants/a1`](https://huggingface.co/gabrione/pocket-tts-upb/tree/main/variants/a1) |
| `v0.2.0-preview.2-rev3` | previous official UPB-native release (same A0/A1 weights), immutable tag | [files](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3) |
| `v0.2.0-preview.1` / **G1-original** | immutable reference anchor (W2-HYBRID step 8,000), unchanged | [files](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1/v0.2.0-preview.1) |
| `v0.2.0-preview.1-repro.1` | G1 reproducibility companion (metadata/hashes; historical reconstruction limits stated there) | [files](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1-repro.1/reproducibility/v0.2.0-preview.1-repro.1) |
| `v0.1.0` | historical generation-0 release (Mixed23 encoders), immutable tag | [files](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.1.0) |

```bash
hf download gabrione/pocket-tts-upb --revision main --local-dir ./upb-g11
python ./upb-g11/inference/upb_tts.py --release ./upb-g11 \
  --foundation /path/to/english24l --device cpu \
  --ipa '...' --language it --voice /path/to/consented_voice.wav \
  --out ./upb-a0.wav --seed 11
# A1: --release ./upb-g11/variants/a1 and additionally --boundary-events JSON list
#     and --boundary-known JSON list (one entry per IPA word).
```

Use only consented voice prompts. Dataset training rights are not blanket consent to clone corpus speakers.

**Matched seed-11 panel (127 rows, cfg 2.0, temperature 0.3):** cap-hit rate G1 2.36%, A0 0.79%, A1 0%;
long-tail (>1.5 s post-speech energy estimate) rate G1 8.66%, A0 11.02%, A1 11.81%. Human listening was positive
but exploratory and unblinded. **No claim is made** of semantic punctuation/boundary control (A1's directed
pause-relocation test was negative for the tested form), reliable stopping, universal composition or zero-shot
acquisition. A0 is recommended as the conservative preview on the simpler, no-boundary recipe; G1-original
remains the immutable reference.

### G1.1 frontend: MIT tables for sw/xh/yo, explicit historical routes for cs/en/hi/it

The `frontend/` folder at the root of this repository ships the G1.1 per-language frontend declaration: MIT
rule tables (`sw.csv`, `sw.rewrites.json`, `xh.csv`, `yo.csv`, `yo.pre.json`) for Swahili, Xhosa and Yoruba,
and the explicit historical eSpeak-ng routes for Czech, English, Hindi and Italian (no MIT tables exist for
those languages; no eSpeak code or data is redistributed — inference input here is IPA, see `frontend/PROVENANCE.md`).
There is no silent fallback between routes.

Lineage (coordinator-verified 2026-12-15, receipt in `frontend/PROVENANCE.md`): the tables originate from this
project's G2P v2 work — Yoruba is an independent clean-room pack (integrated 2026-12-04, per-rule sources
documented), Swahili/Xhosa were written for this repository with review fixes; all are licensed MIT like the
repository. File hashes are pinned in the derivation report and match the repository copies byte-for-byte, and
the 11,412-row sidecar derivation reproduced byte-identically in two independent builds.

Route counts over the G1 pool with these tables: 3,681 candidate-clean, 23 transform-non-identity, 381 unsafe
and 2 word-alignment failures (**quarantined** — never silently repaired or dropped into training), 7,325
historical-route rows for cs/en/hi/it. Strict-IPA serving of the admitted panel passed on G1 (16/16), A0 (16/16)
and A1 (12/12) with zero unknown symbols. Frame-count agreement is a serving observation only: it does not
establish acoustic equivalence, and no prosodic improvement is claimed for the frontend change. The weights are
unchanged from `v0.2.0-preview.2-rev3`; acoustic/phonetic adjudication of the remaining rows is ongoing
research, and future training candidates will start from this G1.1 base.

### Sources, licences and reproducibility (current line)

Training population (11,412 rows, unchanged for G1/A0/A1): cs 1,991, en 1,816, hi 1,518, it 2,000, sw 2,000,
xh 348, yo 1,739.

- **FLEURS** — 7,621 rows, `google/fleurs` train split, Hub revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; recorded licence CC BY 4.0.
- **Common Voice 17** — 2,583 rows (cs, sw); public source [Mozilla Common Voice](https://commonvoice.mozilla.org/en/datasets); recorded licence CC0. The exact historical archive revision/hash was not recovered (explicit reproducibility limitation).
- **Multilingual LibriSpeech** — 1,208 Italian rows; public source [OpenSLR 94](https://www.openslr.org/94); recorded licence CC BY 4.0. Same historical-archive limitation.
- **Foundation/tokenizer/codec:** Kyutai [`pocket-tts`](https://huggingface.co/kyutai/pocket-tts) revision `db04f0e`, `languages/english_2026-09_24l` (CC BY 4.0; codec unchanged and not redistributed separately).
- **Labels:** G1-original historical labels (`pilot_xhsn/data_N/train_ipa.jsonl` lineage; frontend 2 / eSpeak-ng 1.51 with Yoruba rules and eSpeak routes for sw/xh). A0/A1 inherit them unchanged; the MIT candidate route above did not train them.
- **Release integrity:** `RELEASE.json`, `DATA_LICENCES.md`, `requirements.txt`, source hashes and `SHA256SUMS` in each tagged folder identify the exact exports. The rev3 remote `SHA256SUMS` hash was independently reverified at publication (`90849714d6d89f17e1fdaac08768214cc7d74ada96a68ec751ab226b82b0afc0` for the subtree manifest). Model weights: CC BY 4.0. UPB code: MIT ([`mynah-org/upb`](https://github.com/mynah-org/upb)). G1-original, G1-recovered and G1-enhanced are separate identities and are never conflated.

## Historical line — generation 0 (Mixed23 encoders)

The acoustic model is the unchanged, frozen **Mixed23** backbone
([`gabrione/pocket-tts-phonemes-multilang`](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang),
revision `v3-mixed23-n-14250`). The encoder (0.89 M parameters, about 3.6 MB) runs once per utterance, before
generation; the decoding loop is untouched.

| path | what | use |
|---|---|---|
| `encoders/upb-23` | 23-language encoder, training seed 1 | recommended (historical line) |
| `encoders/upb-23-seed2` | same recipe, training seed 2 | replication |
| `encoders/upb-7` | 7-language encoder (de, es, fr, it, nl, pl, pt) | first full-inventory encoder |
| `research/strict-holdout-factorized` | trained without any row containing ɡ, ɲ or ʒ, or any variant of them | evidence only |
| `research/strict-holdout-shuffled` | same data with shuffled phonetic features (control) | evidence only |
| `upb_encoder/` | encoder, feature definitions (`phonetics.py`), generation bridge | code |
| `upb_tts.py`, `g2p_espeak.py` | minimal inference script, text → IPA through libespeak-ng (espeak languages only; for zu, yo, ha, lg, rw, xh, sn pass `--ipa` made with the backbone revision's rule / word tables) | code |
| `manifest.json`, `SHA256SUMS` | exact checkpoint hashes and the backbone dependency | reproducibility |

Every encoder directory holds `cpe_checkpoint.safetensors`, `cpe_config.json` and `info.json`. The `research/`
encoders lack phones by construction: they exist so the holdout result below can be reproduced, not to be used.
`upb-23` is recommended on evidence, not on language count: it matches the backbone's own phone error rate over
23 languages (0.345 against 0.349), ends its utterances more reliably, and two training seeds agree.

Minimal inference (historical line):

```bash
pip install torch safetensors soundfile huggingface_hub          # plus libespeak-ng for --text
git clone https://github.com/mynah-org/mynah-s2s                  # phoneme serving code
git clone https://github.com/kyutai-labs/pocket-tts              # tested at commit 9c26eb0
hf download gabrione/pocket-tts-phonemes-multilang --revision v3-mixed23-n-14250 --local-dir mixed23
hf download gabrione/pocket-tts-upb --local-dir upb
python upb/upb_tts.py --backbone mixed23 --engine-root mynah-s2s --pocket-root pocket-tts \
    --text "Buongiorno, come stai oggi?" --language it --voice reference.wav --out out.wav
```

Tested pins: [mynah-s2s `8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`](https://github.com/mynah-org/mynah-s2s/tree/8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2),
upstream Kyutai Pocket TTS `9c26eb0`, STIT `986d85379f77aab498ef5d83f3a22edce0c46ca2` for optional evaluator checks.
CPU is enough. The script refuses a backbone whose hash differs from `manifest.json`.

### Evidence (generation 0 — numbers belong to that line only)

Free-running generation scored by a phone recogniser calibrated per language/phone on real speech first
(languages where it cannot hear the phone in real speech are excluded; elsewhere comparisons are paired and
exploratory, not absolute claims). "Teacher" is Mixed23 with its own tokenizer on the same IPA, voice and seed.

**Retention (23 languages, 1310 utterances per system).** Phone error rate: Mixed23 0.349, `upb-23` 0.345,
`upb-23-seed2` 0.344. Utterances that never end: 1.4 %, 0.2 %, 0.4 %.

**Composition of phones the encoder never saw** (rate at which the recogniser hears the intended phone):

| held-out phone | Mixed23 (teacher) | feature encoder, seed 1 / 2 | shuffled-feature control, seed 1 / 2 |
|---|---:|---:|---:|
| ɡ (14 languages) | 0.78 | 0.79 / 0.80 | 0.07 / 0.04 |
| ɲ (7 languages) | 0.72 | 0.59 / 0.59 | 0.05 / 0.05 |
| ʒ (11 languages) | 0.89 | 0.88 / 0.86 | 0.41 / 0.41 |

In that first version the holdout removed exact segments only, so variants such as d͡ʒ or ɡʲ stayed in training.
The **strict** version removes every row containing any ɡ, ɲ or ʒ character (released manifest
`research/strict-holdout-factorized/info.json` and top-level `manifest.json` both report `train_rows: 2112`;
`8718` is the full UPB-23 recipe):

| held-out phone | Mixed23 (teacher) | `research/strict-holdout-factorized` | `research/strict-holdout-shuffled` |
|---|---:|---:|---:|
| ɡ | 0.82 | 0.80 | 0.07 |
| ɲ | 0.77 | 0.63 | 0.00 |
| ʒ | 0.89 | 0.88 | 0.01 |

**Read this correctly.** A phone unseen by the *encoder* is not unseen by the *backbone*: Mixed23 already
produces ɡ, ɲ and ʒ. These results show compositional **access** to existing acoustic capabilities, not the
acquisition of new sounds. ɲ is only partly reached and is seed-dependent (three further strict seeds reached
0.40–0.45 for ɲ; the released encoder is the best of four on ɲ).

## Known limitations

- **No new sounds (generation 0).** The encoders only access what the Mixed23 backbone can already produce.
  For a language outside the backbone (Tamil was tested) no gain on retroflex consonants was measured, but the
  evaluation could not measure that contrast (the recogniser does not label Tamil retroflexes even on real
  speech), so that result is inconclusive rather than negative.
- **Partial composition.** Held-out ɲ stays below the teacher; later experiments are not part of these encoders.
- **Evaluation depends on a phone recogniser.** Absolute values are reliable only for languages with a
  validated recogniser cell (historically cs, de, en, es, fr, it); elsewhere phone error rates compare systems
  on the same items only. The recogniser cannot emit clicks, so Xhosa click realisations need acoustic
  inspection, not PER. Native-speaker listening is limited so far.
- **Stopping/EOS (current line).** A0/A1 reduce frame-cap hits versus G1 on the matched panel but their
  long-tail rates remain higher; stopping is not solved and threshold changes are not endorsed fixes.
- **Voice reference quality matters.** Quiet, clipped or silent-leading prompts degrade or destabilise output;
  near-silent references can produce near-silent output. Use clean, consented prompts with speech in the first
  5 seconds.
- **Feature coverage.** A few symbols (for example ç, some click and prenasalisation marks) are not parsed as
  proper segments in the generation-0 encoders.
- **Same data and biases as the backbone**; quality differs by language (historical line: best on the large
  European languages). Generation-0 encoders were trained on small sets (3,071 rows for `upb-7`, 8,718 for
  `upb-23`) by distillation from the backbone.

## Licences and attribution

- Encoder and model weights: **CC-BY-4.0**. UPB code: **MIT**.
- The acoustic stack follows the upstream [Kyutai Pocket TTS architecture](https://github.com/kyutai-labs/pocket-tts):
  a 24-layer FlowLM with Mimi. Upstream Pocket TTS code is MIT and the published upstream/base weights are
  CC-BY-4.0; retain the upstream notices and terms when using those components.
- Generation-0 encoders only work with the independently maintained [Mixed23 backbone](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang/tree/v3-mixed23-n-14250),
  a new evolution of the phoneme-input Pocket TTS line. UPB does not claim that its feature encoder or tokenizer
  is an upstream Kyutai component.
- [STIT](https://github.com/mynah-org/mynah-stit) is optional evaluation/diagnostic tooling, not a runtime dependency.
- Voice cloning needs the consent of the speaker.
