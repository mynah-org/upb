# Neon High review: inference-only guidance probes for G1

Date: 2026-12-14. Neon High inspected the repository in read-only plan mode. No
training, generation, upload, or file mutation was performed by the reviewer.

## Independent verdict

The stored G1 measurements support guidance as a primary contributor to the
post-split speed and pause deficit, but not yet as the sole explanation of the
owner's complete-sentence listening result. The evidence is exploratory because
the original instrument is uncalibrated, `cfg=1` has more capped renders, and
complete sentences and prompt-rate transfer were not crossed in the stored
panel. The split rule and the aligner tail remain independent defects.

Neon agrees that `cfg=1` must not become the release default: the slower output
is confounded by more caps and recorded intelligibility loss. Keep the published
G1 default unchanged until a matched probe is complete.

## Minimum probe ladder

1. CPU-only: codec round-trip control, stored EOS traces, cap-censored bounds,
   and PER/deletion stratification. A failed calibration makes the result
   INCONCLUSIVE.
2. Existing evaluator surface, with no code change: G1 EMA, same rows/prompts/
   seeds, `cfg={1,1.25,1.5,1.75,2}`, `temp=0.3`, then a small temperature
   cross at `temp={0.55,0.8}` and `cfg={1.25,1.5}`. Include complete
   multi-clause sentences and a balanced seven-language panel; use development
   seeds `{11,29}` and reserve `{43,67}` for confirmation.
3. Foundation control: matched English rows with the unmodified English
   foundation at `cfg={1,1.5,2}`.
4. Prompt-rate cross: measured slow/fast consented prompts at
   `cfg={1,1.5,2}`, keeping text and seeds fixed.
5. Only if the surface has no acceptable knee, add a reviewed `guidance-mode`
   option for text-only null and one geometry-controlled mode. The mode must be
   included in evaluator and listening-lab fingerprints before any run; the
   current cache keys do not include it.

## Frozen interpretation rules

Use paired common samples and `missing="attempted"`, with capped/missing bounds.
Report intelligibility only on validated cells (`cs,en,it,sw`); `hi,xh,yo`
remain exploratory until their recognizer floors pass. A candidate is not a
prosody success if it raises caps, premature cuts, stalls, or final silence.
Measure speech span and articulation rate separately from total duration;
internal pauses are inter-word inactive runs of at least 160 ms. Require
codec-round-trip span in `[0.97,1.03]`, pause-count bias at most `0.05/item`,
paired rate near human references, no material PER/cap regression, completion
calibration, and blinded listening before recommending a new default.

## Future-training implications

Keep linguistic punctuation, phonetic word boundaries, acoustic breaks, final
silence/EOS, and local speaking rate as separate variables. An audio-derived
break lane can supervise training, but inference must fill it from text-side
punctuation, a text predictor, or null—not from target audio. A new split rule
and an energy-derived stopping target require a new `G1-enhanced` receipt and
must never edit G1-original. Any guidance/dropout or distillation change is a
single-factor matched arm after the inference surface is known.

## Release and provenance blockers still open

- The immutable model tag is already published; the companion reproducibility
  pack is staged but needs its own sanitized STIT receipt, rights matrix and
  explicit owner GO.
- The exact G1 join proves 11,412/11,412 rows against `data_N`, but that is a
  historical-manifest recovery, not an upstream clean-room rebuild. Common
  Voice and MLS row-level upstream metadata/licence lookup remains incomplete.
- The frozen arm-N frontend is now directly verified on `dgx2`: `frontend=2`,
  `espeak-ng=1.51`, `yo=rules`, and `sw`/`xh` use the `* = espeak` branch;
  `FRONTEND.json` SHA-256 is
  `004c64d2a6571a4506faa5f5b7989c2a560eef6dbd43201c81f138ac93719205`.
  This identifies the historical frontend contract, while G1's effective IPA
  remains the immutable `data_N` label. The later MIT relabel is not G1.

This review is methodological input, not a model result and not approval for
training or publication of a new companion artifact.
