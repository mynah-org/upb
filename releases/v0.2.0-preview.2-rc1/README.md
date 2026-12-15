---
license: cc-by-4.0
language: [cs, en, hi, it, sw, xh, yo]
pipeline_tag: text-to-speech
tags: [ipa, phonetic, experimental, research-preview]
---

# UPB A0/A1 — incremental research-preview candidate

This is an owner-review-only candidate. It has not been uploaded. The existing
UPB G1 release remains immutable and is the reference model.

The candidate contains two matched 8,000-step variants trained on the same
11,412-row, seven-language population and foundation as the A0/A1 research
campaign:

- the root model is **A0**, the conservative default with the ordinary
  `boundary_mode=none` serving contract;
- `variants/a1/` is **A1**, retained as a named research variant with typed
  boundary inputs.

## What this preview does and does not claim

The owner reports strong voice cloning, understandable Italian and a slight
subjective preference for A0/A1 rhythm and implicit prosody on three listened
items. This is exploratory, unblinded listening, not a naturalness score.

The matched seed-11 panel has 127 common rows. G1/A0/A1 cap rates are
2.36% / 0.79% / 0%; long-tail rates are 8.66% / 11.02% / 11.81%.
The lower cap rate is promising, but the long-tail rate is not a demonstrated
regression-free improvement. ASR/forced-alignment completeness and calibrated
speech-boundary metrics are not yet available.

This preview does **not** claim semantic punctuation control, directed pause
relocation, universal phonetic composition, zero-shot acquisition, reliable
stopping, or production readiness. A1's typed-boundary causal relocation test
was negative for the tested form; A1 must not be described as providing
controllable prosody.

## Inference

The root directory is loadable with the existing standalone
`inference/upb_tts.py` loader and the pinned UPB encoder modules. Use the same
Pocket-TTS English 24-layer foundation and dependencies documented by the G1
release. A1 additionally requires complete `boundary_events` and
`boundary_known` arrays; missing typed inputs must fail closed.

The default decoder settings used for the matched comparison were CFG 2.0,
temperature 0.3, seed 11 and a 240-frame cap. Changing EOS thresholds or
trimming generated audio is not part of this candidate's evidence.

## Reproducibility and rights

The exact A0/A1 checkpoint lineage, export hashes, trainer/evaluator source
hashes, dataset receipt, frontend routes and license records are in the
candidate manifest and the UPB Reproducibility Pack. G1-original, G1-recovered
and future G1-enhanced identities remain separate. No raw dataset, private
reference, credential or unapproved audio is included.

This candidate is not a public release until the owner approves the exact
staged file manifest and the corresponding Hub destination.
