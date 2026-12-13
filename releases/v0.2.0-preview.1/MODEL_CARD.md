# UPB G1 — experimental preview `v0.2.0-preview.1` (CANDIDATE CARD — NOT PUBLISHED until the owner approves the exact files)

> Prepared on 2026-12-12, completed on 2026-12-13. Everything this card says was measured on the exact file
> listed under "Files and identity". What was not measured is listed as not measured.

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
- These files are the EMA weights. The non-EMA weights of the same step stop much less reliably (34 against 10
  of 188 generations at the length cap on the same panel, same day, same code).
- **Trailing silence, and a stop that partly follows the random seed.** A generation that stops normally still
  ends with about 1.3 s of non-speech on average (real recordings of comparable sentences: about 0.65 s), and
  some end with several seconds of it. With one seed, different sentences often stop at the same frame: 32 % of
  the panel's generations stop at a frame shared by five or more other sentences of the same seed (5-13 % for
  the two earlier models on the same sentences), and those wait in silence for it (median 1.7 s against 0.9 s).
  The speech itself is complete; trim the end of the audio (`--trim-end` of the loader, or `trim_end(wav, sr)`:
  optional, off by default, a plain level rule). This is this generation's main measured weakness. The 22
  samples are NOT trimmed: they end with 0.9-3.4 s of non-speech (mean 2.1 s).
- Utterances longer than about 19 s were never generated (240-frame cap).
- **Not measured**: naturalness (no listening test — judge the samples), speaker similarity of cloned voices,
  language-specific contrasts (tone, clicks, Czech ř, voicing), CPU speed beyond the samples' run (about 3.7 ×
  real time on 8 CPU threads), batching, streaming.
- Against the earlier models of the family on the same 94 sentences (below): not worse on the four languages the
  recogniser can judge; it stops worse than them on Yoruba; it covers 7 languages where `v0.1.0` covers 23.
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

## Inference
Self-contained: `inference/upb_tts.py` and the three files of `upbn/` in this directory, the upstream package
`pocket-tts==4.0.1`, and the Kyutai English 24-layer foundation files (codec and tokenizer; gated download: accept
its terms). No research code is needed.
```
pip install -r requirements.txt
python inference/upb_tts.py --release . --foundation /path/to/english_2026-09_24l \
    --ipa "bwɔnˈdʒorno a tˈutti" --language it --voice reference.wav --out out.wav
```
In Python: `tts = UPBTTS.load(".", foundation); wav, info = tts.synthesize(ipa, language="it", voice=tts.voice("reference.wav"))`.
The loader reproduces the research evaluator exactly (12 of 12 test generations sample-identical); a sample of
this directory regenerated from the directory alone is byte-identical to the one shipped (`SHA256SUMS`,
`samples/SAMPLES.json`). Measured on one GB10 GPU, float32, one utterance at a time: 0.17 × real time, 24 ms to
the first frame, 1.56 GiB peak GPU memory, 1.1 s to load.

## Stopping
Generations at the 240-frame cap, EMA weights, 24 generations per language (12 sentences × 2 seeds), measured
2026-12-13 through the same code as every other number here: cs 0, it 0, sw 0, en 1, hi 1, xh 1, **yo 7**.
The stop rule is a threshold on the model's stop logit (`--eos-threshold`, default −1, the value every number of
this card was measured with). A lower threshold stops earlier and can cut speech: replayed offline on the
same generations, −2 would leave 4 at the cap with 3 of 188 predicted early stops, −4 none at the cap but about
7 % cut short. The default stays −1.

## Samples
`samples/`: 22 files — 2 sentences each for cs, en, it, sw and 1 each for hi, xh, yo (the three languages this
card does NOT certify: listen and judge), each in two voices. The voices are two recordings donated for speech
synthesis (`kyutai/tts-voices`, voice donations, CC0), not speakers of the training corpora. Generated by the
loader above on CPU, seed 11, default settings; texts and hashes in `samples/SAMPLES.json`. Unselected: the
first sentences of the test panel nearest to five seconds, not the best takes.

## Licences and attribution
Training data (`DATA_LICENCES.md`, verified by row): Multilingual LibriSpeech (CC BY 4.0), FLEURS (CC BY 4.0;
cs, en, hi, it, sw, xh, yo), Common Voice 17 (CC0; cs, sw). Foundation: `kyutai/pocket-tts` (CC BY 4.0), changed
by training its backbone with a new phonetic encoder on the data above. Sample voices: `kyutai/tts-voices` voice
donations (CC0). Code: MIT. **Weights licence: [OWNER'S DECISION — the earlier releases of this line and the
foundation are CC BY 4.0].** Voice cloning needs the consent of the speaker; the corpora license recordings, not
the cloning of their speakers.
