# Review reconciliation — prosody recipe

Date: 2026-12-14

## Accepted / confirmed

- The source code supports stress, tone, quantity and word-boundary features,
  but no explicit pause, duration, F0 or speech-rate objective.
- G1's remote receipt reports no punctuation rows and a 96.5% self-prompt
  share. These are properties of the inspected G1 receipt/audit, not inferred
  from README text.
- Punctuation currently has one type-erased feature bit, and trailing
  punctuation changes the location of `word_final`; this is reproducible from
  `upbn/phonetics_v2.py` and `upbn/schema_v3.py`.
- EOS is terminal-frame supervision, not a duration contract. Edge trimming is
  optional, target-only and not persisted as a trainer argument.
- A fresh matched pair is more interpretable than a G1 continuation as the first
  causal prosody test.

## Partially correct / bounded

- Neon's continuation-bias diagnosis is a strong confound and hypothesis. The
  exact amount of cadence copying, and its effect on generated speech rate, was
  not measured and is not promoted to a finding.
- The remote counts for feature flags and precise run cost are valid as a
  worker-side receipt audit, but cannot be independently rebuilt from the local
  public checkout because the manifest and checkpoint are not stored here.
- “Ordinary flow matching” is shorthand: the local trainer invokes the Pocket
  flow implementation, whose external internals were not part of either review.

## Rejected / not adopted

- `keep_punctuation=true` alone is not accepted as a sufficient intervention:
  it loses punctuation type and has unresolved alignment hazards.
- A duration loss, time-progress input, inference punctuation split, per-language
  adapter or radical backbone change is not proposed before the matched recipe
  test.

## Still unverified

- Actual internal-pause and final-silence distributions in the G1 training WAVs.
- Prompt-rate causal effect, raw-vs-EMA/guidance effect and Pocket attention/EOS
  dynamics on free-running generations.
- The calibrated STIT pause/completeness result on a held-out panel.
- Any model-quality improvement from a corrected recipe; no new model has been
  trained.
