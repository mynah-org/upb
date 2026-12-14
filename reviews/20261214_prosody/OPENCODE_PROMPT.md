# UPB prosody implementation audit — read-only

Read the actual source and tests in this exported UPB checkout. Do not run
commands, edit files, access workers, or propose a training authorization.
Audit whether the following reconstruction is accurate and identify concrete
implementation hazards for a prosody recipe experiment.

## Source files to inspect

- `upbn/phonetics_v2.py`
- `upbn/schema_v3.py`
- `upbn/encoder.py`
- `upbn/train.py`
- `runtime/cpe/bin/train_cpe_distill.py`
- `docs/PROSODY_AND_DURATION.md`
- `docs/MODEL_REGISTRY.md`
- `docs/PINS.md`

## Reconstruction to verify

G1/W2-HYBRID is `hybrid_v3`, 8,000 steps, 11,412 rows, 22.2547 target-audio
hours, 64,000 row exposures and 1.9015 measured trainer wall-clock GPU-hours.
It uses the original Pocket TTS English 24-layer foundation, target/prompt audio
converted to 24 kHz MIMI latents, max target 20 s and prompt 5 s. The loss is
ordinary flow matching plus EOS loss weight 0.1; text and voice dropout are 0.2.
The exact manifest contains no punctuation characters, but does contain stress,
tone and whitespace word boundaries. The G1 config has `stress=attach`, feature
version 3, 157,172 word-initial/final flags and no punctuation feature tokens.
11,012 rows use the same recording as a self prompt, truncated to 5 s; 400 use
same-language/same-speaker mates.

## Questions

1. Is punctuation actually discarded, retained but absent from G1 data, or
   represented in a way that could still affect training? Are word boundaries,
   stress, tone and quantity represented in the final conditioning vector?
2. Does the trainer trim target silence, alter duration, or create hidden
   continuation leakage? Verify `UPB_TRIM_SILENCE`, the 20-s cap, MIMI encoding,
   prompt truncation and the self-prompt branch from source, not summaries.
3. Does the ordinary EOS loss supervise complete duration, or only terminal frame
   labels? Identify any existing code that could be reused for explicit prosody
   conditioning without changing the backbone.
4. List exact source/test changes needed for two candidate experiments:
   (A) G1 continuation with a receipt-backed boundary/pause data contract;
   (B) a fresh anchor from the same foundation with the corrected recipe.
   Flag any issue that would make a continuation scientifically confounded or
   any proposal that would violate the universal-backbone and matched-control
   rules.
5. End with `MUST FIX`, `SAFE TO PROPOSE`, and `NOT VERIFIED` sections.

This is an implementation audit, not a scientific result. Do not infer audio
quality from source code.
