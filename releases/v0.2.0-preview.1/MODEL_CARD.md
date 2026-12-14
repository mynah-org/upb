---
license: cc-by-4.0
language: [cs, en, it, sw]
pipeline_tag: text-to-speech
base_model: kyutai/pocket-tts
tags: [ipa, phonetic, experimental]
---
# UPB G1 — experimental preview `v0.2.0-preview.1` (release candidate; not published until the owner approves the exact files)

> Prepared 2026-12-12, revised 2026-12-14 after two independent reviews and the owner's informal listening. Each number below says which file and
> which code it was measured with; they are not all the same run. What was not measured is listed.

## Limitations first
- **Experimental research preview.** Not production-ready. It does NOT demonstrate universal or compositional
  phonetics: in our experiments a sound held out of training is marked but its base consonant is not reliably kept,
  and a new place of articulation is not composed. Those experiments use separate checkpoints, not this one.
- **No formal human listening score exists.** The owner informally listened to the 2026-12-13 candidate pack (n=1):
  default speech was generally intelligible, while the model was faster than the references with too little pausing
  and emphasis. This is a limitation observation, not a naturalness score. Listen to the refreshed pack before relying
  on the samples.
- **What the automatic evaluation cannot tell.** A phone recogniser's error rate does not measure naturalness,
  prosody, voice similarity or artefacts; it was trained on real speech and can read synthetic speech more easily
  than real speech (an error below the floor is not "better than human"); it is one model, on 12 sentences per
  language from the same corpora as the training data; for three of the seven languages its own error on real
  speech is too high to judge anything. Trailing-silence and completeness figures are level-based estimates.
- **Data provenance, what was and was not checked**: 7,621 FLEURS rows were looked up one by one in the corpus's
  metadata; the 2,583 Common Voice and 1,208 Multilingual LibriSpeech rows were identified by their file-name
  convention only, not looked up in those corpora's metadata (`DATA_LICENCES.md`).
- **Input is IPA**, in the segment inventory of the UPB feature schema v3 (NFC, `ɡ` not `g`, tie bars and length
  marks as in the examples). There is no text front end. A symbol the parser does not know is generated from an
  "unknown" feature and COUNTED in the generation's record (`unknown_symbols`, a warning on the command line;
  `--strict-ipa` refuses it instead).
- **Languages.** Trained on seven: cs, en, hi, it, sw, xh, yo. **Evaluated preview languages (automatic phone
  recognition only, 12 held-out sentences × 2 seeds each): cs, en, it, sw** — there the recogniser's error on the
  synthetic speech is at its error on real recordings. For hi, xh and yo the recogniser is too weak on real
  speech (error 0.35-0.53) to say anything; lexical tone (yo) is not evaluated at all. No other language is
  supported; French and Kabyle are not in this file.
- **Stopping is this generation's measured weakness.**
  - At the 240-frame cap (the generation never stopped): cs 0, it 0, sw 0, en 1, hi 1, xh 1, **yo 7** of 24.
  - After a normal stop the audio still ends with non-speech: mean 1.6 s, median 1.1 s, more than 2 s in a quarter
    of the generations (178 normal stops, all languages; real recordings of comparable sentences: about 0.65 s).
    cs 1.5, en 1.2, it 1.3, sw 1.9 s.
  - The stop time partly follows the random seed, not the text: 32 % of the generations stop at a frame that five
    or more other sentences of the same seed share (the two earlier models on the same sentences: 5-13 %).
  - In 5 of the 178 (three sentences) the audible speech is much shorter than the text implies: probably
    incomplete speech. Not listened to.
  - `--trim-end` (or `trim_end(wav, sr)`) cuts the non-speech after the last audible sound: a plain level rule,
    off by default, **not validated** on soft endings or noisy tails. The 24 public sample renders are NOT trimmed (0.9-3.4 s
    of trailing non-speech, mean 2.1 s).
  - A lower stop threshold is not a fix: replayed offline on the same generations, −2 leaves 4 at the cap with 3
    of 188 predicted early stops; −4 none at the cap but about 7 % cut short.
- These files are the EMA weights. The non-EMA weights of the same step stop much less reliably (34 against 10
  of 188 at the cap, same panel, same day, same code).
- Against the earlier models of the family on the same 94 sentences (table below): the automatic phone error is
  not worse on cs, en, it, sw; **stopping is worse** (10 of 188 at the cap against 2 and 7); this model covers 7
  languages where `v0.1.0` covers 23. It does not replace `v0.1.0`.
- Utterances longer than about 19 s were never generated (240-frame cap).
- **Not measured**: naturalness, speaker similarity of the cloned voice, language-specific contrasts (tone,
  clicks, Czech ř, voicing), batching, streaming, any device but the two named under "Inference".
- **Prosody and completeness line**: punctuation, phrase boundaries, pause timing, stress, duration and tempo are not
  validated capabilities of G1. The public candidate documents the faster/under-paused behaviour; punctuation-split is
  not part of the main demo. Long-sentence completeness still needs a human-labelled length-stratified audit.
- A language code is part of the input: pass one of the seven. Without one the null language row is used (not
  evaluated; the command line warns).
- Voice cloning needs the explicit, lawful consent of the speaker. See "Prohibited use".

## What it is
A flow-matching TTS backbone (Pocket-TTS FlowLM, 24 layers, 316.0 M parameters) TRAINED together with the UPB hybrid
phonetic encoder (0.86 M parameters) from the open English 24-layer foundation (`kyutai/pocket-tts`, revision
`db04f0e`). The encoder maps each IPA segment to articulatory features (a core lane, a gated modifier lane, a
low-rank interaction) instead of a learned symbol per phone. 8,000 steps on 11,412 rows (22.3 h) of seven
languages. The voice comes from a 5-second prompt (speaker similarity not measured). This is generation 1 of UPB;
generation 0 (`v0.1.0`) is a set of encoders that drive the frozen Mixed23 backbone and covers 23 languages.
Background, not a capability of these files: because the backbone was trained with the feature encoder, the full
training checkpoint (not published) is the starting point of our acquisition experiments.

## What it claims
On cs, en, it and sw, IPA input gives speech whose automatic phone error rate is at the level the same recogniser
gets on real recordings of the same sentences (table below). Nothing else.

## What it does not claim
Universality, composition of unseen sounds, any language outside the four evaluated ones, reliable stopping,
quality above the earlier models, naturalness, voice similarity, production readiness, streaming.

## Evaluation
**A. These exact files through the shipped loader** (2026-12-12; 12 held-out sentences per language × seeds 11
and 29, guidance 2; one phone recogniser, `facebook/wav2vec2-xlsr-53-espeak-cv-ft`; "floor" = the same recogniser
on the real recordings of the same sentences; a floor above 0.30 means the recogniser cannot judge the language):
| language | phone error, this release | real-speech floor | Mixed23 | G0 (`v0.1.0`) | at the cap (of 24) |
|---|---|---|---|---|---|
| it | 0.173 | 0.178 | 0.195 | 0.205 | 0 |
| cs | 0.211 | 0.211 | 0.246 | 0.215 | 0 |
| en | 0.206 | 0.239 | 0.217 | 0.230 | 1 |
| sw | 0.261 | 0.298 | 0.374 | 0.307 | 0 |
| xh (not judged) | 0.330 | 0.348 | 0.474 | 0.445 | 1 |
| hi (not judged) | 0.515 | 0.531 | 0.508 | 0.515 | 1 |
| yo (not judged) | 0.479 | 0.454 | 0.486 | 0.479 | **7** |
Intervals per language are about ±0.03-0.05 at 24 utterances: "not worse than the earlier models" is the claim,
not "better". The sentences are held out of training but come from the same corpora. An error below the floor
means the recogniser finds synthetic speech easier than real speech, not that the model is better than a human.
**B. The training checkpoint's EMA weights through the research evaluator** (2026-12-10, 21-30 sentences × 2
seeds; the export equals those weights tensor by tensor and gives byte-identical audio on a 12-item check): it
0.191 [0.178, 0.202] (floor 0.191), en 0.171 [0.153, 0.203] (0.202), cs 0.224 [0.204, 0.268] (0.207), sw 0.271
[0.244, 0.345] (0.263); hi 0.524, xh 0.416, yo 0.441 against floors of 0.37-0.55; yo 19 of 60 at the cap.
**C. Stopping** (the numbers under "Limitations"): the training checkpoint's EMA weights through the research
evaluator, 2026-12-13, 94 sentences × 2 seeds; the trailing non-speech is an energy-based estimate (STIT).

## Files and identity
`model.safetensors` (1,267,527,004 bytes, sha256 `0cb301cc…be06`): EMA weights, backbone under `model.`, encoder under
`cpe.` (the few tensors that have no EMA copy — buffers and the token table — are the raw ones, as in the research
evaluator); `cpe_config.json` (sha256 `b6a2b03d…04b9`); `model.yaml`. Derived from the research anchor W2-HYBRID
step 8,000 (sha256 `0eedf70c…29e5`) by `tools/release/export_inference.py`. Full hashes: `RELEASE.json`,
`SHA256SUMS`. The loader checks the weights, the encoder configuration and the two foundation files against
`RELEASE.json` when it loads (`--no-verify` skips it).

## Inference
Shipped here: `inference/upb_tts.py` and the encoder package `upbn/` (`__init__.py`, `encoder.py`,
`schema_v3.py`, `phonetics_v2.py`). Needed besides: the packages of `requirements.txt` (`pocket-tts==4.0.1` from
PyPI) and the Kyutai English 24-layer foundation directory (`model.safetensors` = codec weights, sha256
`778b53db…9f9a`, and `tokenizer.json`, from `kyutai/pocket-tts`, `languages/english_2026-09_24l`, revision
`db04f0e`; a gated download whose terms you accept there). No research code is needed.
```
pip install -r requirements.txt
python inference/upb_tts.py --release . --foundation /path/to/english_2026-09_24l \
    --ipa "bwɔnˈdʒorno a tˈutti" --language it --voice reference.wav --out out.wav
```
```python
import sys; sys.path.insert(0, "inference")
from upb_tts import UPBTTS, trim_end
tts = UPBTTS.load(".", "/path/to/english_2026-09_24l")            # device: cuda when available, else cpu
wav, info = tts.synthesize("bwɔnˈdʒorno a tˈutti", tts.voice("reference.wav"), "it")   # float32 at tts.sr
```
The command line writes 16-bit PCM and prints the generation's record (frames, stop, unknown symbols, warnings).
Stop rule: the first frame whose stop logit exceeds `--eos-threshold` (default −1) ends the generation; `--max-frames`
(default 240) is the cap. `--dtype bfloat16` exists and changes the generation (not validated).
What was checked: the loader gives the research evaluator's 16-bit samples exactly on 12 test generations (one
GPU, float32, seed 11, 2026-12-12, before the input checks of 2026-12-13 were added); a sample of this directory
regenerated from this directory alone is byte-identical to the shipped one (same machine, CPU). To reproduce a
sample: `--device cpu`, float32, seed 11, the defaults, the voice prompt beside it; identical bytes are expected
only with the same package versions and CPU type.
Speed, incidental: one GB10 GPU, float32, one utterance at a time (voice encoding and loading excluded): 0.17 ×
real time, 24 ms to the first generated frame (not a streaming latency), 1.56 GiB peak GPU memory, 1.1 s to
load. The 24 sample renders on 8 threads of the same machine's Arm CPU: 19-44 s for 4-11 s of audio.

## Samples
`samples/audio/`: 24 files — 1 sentence for cs and xh, and 2 each for en, hi, it, sw and yo, each rendered with
both consented CC0 donor prompts; `samples/voices/`: the two cross-lingual prompts; `samples/SAMPLES.json`:
texts, settings and hashes. The voices are donated for speech synthesis (`kyutai/tts-voices`, voice donations,
CC0), not speakers of the training corpora, and their language nativeness is **NOT VERIFIED**. The refreshed
owner-review listening pack is separate from this HF sample directory: it includes 12 selected real-reference rows
and their metadata, but is not uploaded as model content. The rows are 8 FLEURS (CC BY 4.0), 2 Multilingual
LibriSpeech (CC BY 4.0) and 2 Common Voice 17 (CC0). Two Swahili source transcriptions are unavailable in the
local metadata and are labelled `NOT AVAILABLE`; they are not silently reconstructed. Punctuation-split renders,
private references and corpus-speaker voice prompts are not in the main demo. All renders are generated by the
loader on CPU, float32, seed 11, default settings, and are untrimmed. STIT prompt/level/speech-bound fields in the
listening pack are **estimates**, not calibrated VAD or ground truth. ASR, recognised IPA, WER, CER and phonetic
error are **NOT MEASURED** for this release pack; no recogniser metric is presented as truth.

## Prohibited use
The foundation's terms apply to this derivative: use must comply with applicable law and must not involve voice
impersonation or cloning without explicit and lawful consent, misinformation or deception (including presenting
generated audio as a genuine recording of a real person or event), or unlawful, harmful, harassing, hateful or
privacy-invasive content.

## Licences and attribution
- **Weights: CC BY 4.0** (`LICENSE`; owner's decision of 2026-12-13), as the foundation and the earlier releases
  of this line; every training corpus is CC BY 4.0 or CC0.
- Foundation: Kyutai, `kyutai/pocket-tts` (https://huggingface.co/kyutai/pocket-tts), CC BY 4.0, with the
  prohibited-use terms above. Changes made: the backbone was trained further, together with a new phonetic
  encoder, on the data below; the codec is unchanged and is not redistributed here.
- Training data (`DATA_LICENCES.md`: every one of the 11,412 rows identified): FLEURS (Conneau et al. 2022,
  https://huggingface.co/datasets/google/fleurs, CC BY 4.0) — 7,621 rows, each checked against the corpus's
  metadata; Multilingual LibriSpeech (Pratap et al. 2020, https://www.openslr.org/94, CC BY 4.0) — 1,208 Italian
  rows, by file name; Common Voice 17 (Mozilla, CC0) — 2,583 rows, by file name.
- Sample voices: `kyutai/tts-voices`, voice donations (CC0). Code in this directory: MIT (the UPB repository's licence).
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . None of the parties above endorses this model.
