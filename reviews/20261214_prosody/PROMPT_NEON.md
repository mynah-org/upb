# UPB prosody recipe review — Neon High

Act as an independent ML/scientific co-investigator, not only a critic. This is a
proposal review; do not authorize or launch training. Reconstruct the causal
story from the evidence below and propose the smallest discriminating experiment
before any expensive run.

## Mission and constraints

UPB seeks one compact universal phonetic backbone that acquires, retains,
composes and reuses phonetic identities and modifiers across languages and
speakers, with no per-language model or inference-time module. G1 is the first
UPB-native preview, based on the OSS Pocket TTS English 24-layer foundation.
No new training is authorized yet. Any future comparison must preserve the plain
Track-S baseline, use matched parent/seed/data budgets, and keep Track-C
composition tests separate.

The owner reports that G1 is generally intelligible and phonetic, but faster than
human references, under-paused, less emphatic, and sometimes incomplete on long
sentences. Punctuation-split inference creates artificial multi-second pauses and
is rejected as the primary solution.

## Verified G1 training receipt

- Anchor: W2-HYBRID, `hybrid_v3`, from the original Pocket TTS English foundation.
- 7 training languages: cs, en, hi, it, sw, xh, yo.
- 11,412 training rows; 80,116.993 target-audio seconds = 22.2547 h.
- 8,000 steps, batch 8, 64,000 row exposures, 1 flow draw per row in the
  training loss (8 flow rows per step); measured trainer elapsed time 6,845.316 s
  = 1.9015 wall-clock GPU-hours on a DGX worker.
- Recipe label `old_drop`; text dropout 0.2; voice dropout 0.2; backbone LR
  1e-5; encoder LR 5e-4; warmup 200; constant LR (`lr_min_ratio=1`); EMA 0.999;
  EOS loss weight 0.1; no weight decay; max target seconds 20; prompt seconds 5.
- Train manifest SHA-256:
  `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`.
- Dataset rows: cs 1,991; en 1,816; hi 1,518; it 2,000; sw 2,000; xh 348;
  yo 1,739. Median row duration 6.114 s; min 1.58 s; max 20 s.
- No train rows were dropped for length or prompt assignment. 11,012 rows have
  `self_prompt=true` and an explicit prompt; 400 use another same-language,
  same-speaker mate. The self prompt is the same recording and is truncated to
  its first 5 s.

## Exact text representation path

The canonical segmenter (`upbn/phonetics_v2.py`) has punctuation characters,
stress marks, tone marks, length marks and combining modifiers. Its default
`SegmenterConfig` is `stress="attach", keep_punctuation=True`; segmentation
splits on whitespace, attaches stress/diacritics to segments, and emits
`word_initial` and `word_final` flags. The G1 config uses feature version 3
(`schema_v3`) and stress attach.

`schema_v3`/`encoder.py` expose `is_punctuation`, `word_initial`,
`word_final`, `stress_primary`, `stress_secondary`, tone and quantity groups in
the feature schema. The same encoder path can therefore represent these things.
However, an audit of the exact 11,412-row G1 train manifest found:

- IPA punctuation rows: 0/11,412, punctuation characters: none;
- rows containing stress marks: 9,325;
- rows containing tone marks: 1,441;
- segmented units: 707,650;
- word-initial and word-final flags: 157,172 each;
- punctuation feature tokens after segmentation: 0;
- stress-bearing segments: 102,210.

Thus G1 learned stress and word boundaries as available categorical features,
but it had no punctuation/boundary symbols in the text input. Word boundaries
are only flags on segment vectors, not explicit pause tokens.

## Exact audio/training path

The G1 trainer reads the manifest IPA string, converts target audio to mono
24-kHz float, clamps it to [-1,1], encodes it with Pocket TTS MIMI latents, and
uses the same ordinary flow-matching objective plus EOS classification. The
prompt is also converted to 24 kHz, encoded to MIMI, and truncated to 5 s.
`UPB_TRIM_SILENCE` is an optional energy trim, but it was not set in the G1
receipt, so there is no evidence that target leading/trailing silence was
trimmed. Targets longer than 20 s would be dropped; none were dropped.

The native loss is `flow_loss + 0.1 * eos_loss`. There is no explicit pause,
duration, F0, stress, boundary, speech-rate or prosody loss. EOS is a frame-level
terminal objective, not a calibrated completion contract.

## Scientific question

Could a corrected data recipe materially improve pauses, rhythm, duration,
stress and EOS without a radical architecture change? Consider these competing
causes:

H1 missing punctuation/prosodic boundary information;
H2 same-recording 5-s self-prompt / continuation bias;
H3 target trimming or corpus selection removes natural internal/final silence;
H4 ordinary flow + EMA/guidance compresses temporal variation;
H5 weak EOS/text-length coupling;
H6 architecture/codec limits that a recipe cannot fix.

## Questions

1. Reconstruct which of H1–H6 are genuinely supported, weakened or still open.
2. Design the minimum informative matched experiment: continuation from G1 versus
   a fresh anchor from the same foundation, or another design. State why one is
   preferable and what would make the other necessary.
3. Propose a low-cost two-arm or staged design using both DGX when justified.
   Include exact controls, data contract, step count, expected GPU-hours, and a
   decision rule written before results. Do not use artificial silence or global
   slowdown as a success criterion.
4. Evaluate lightweight mechanisms: explicit boundary tokens, pause/duration
   metadata, a small temporal conditioning path, EOS changes, or a loss term.
   Preserve one universal backbone, few representative languages, voice cloning,
   streaming and efficient serving. Say what must not be added yet.
5. Specify STIT/OSS measures for target versus generated audio: total duration,
   active speech duration, articulation rate, internal pause count/position,
   final silence, completeness, phonetic quality, and prompt-rate dependence.
   Distinguish exploration, confirmation and publishable evidence.
6. Suggest a listening-pack layout that can reveal natural pauses and emphasis.

End with: (a) your recommended next experiment, (b) a concrete GO request with
cost and acceptance/falsification criteria, and (c) alternative mechanisms that
could reveal a new explanation rather than merely patching punctuation.

Confirm that you used the final marker: `END OF NEON PROSODY BUNDLE`.

END OF NEON PROSODY BUNDLE
