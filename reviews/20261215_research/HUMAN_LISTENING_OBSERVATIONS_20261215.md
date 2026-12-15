# Human listening observations — A0/A1 versus G1-original

Status: `HUMAN_EXPLORATORY`, informal single-listener evidence. These notes are
not a calibrated metric, do not promote A0/A1, and do not establish localized
boundary control.

## Observations received

- Voice cloning remains excellent and Italian is comprehensible.
- Across the current listening set, A0 and A1 sound slightly better than
  G1-original for rhythm, pauses and implicit prosody. The human reference
  still carries stronger emphasis/prosodic contrast.
- On `it__1725_1298_000029` and especially
  `it__1725_1298_000067`, A0/A1 sound slightly more natural, with more useful
  slowing and pause behavior. On the second item the saved readout has G1 at
  132 frames and A0/A1 at 148 frames, close to the estimated reference
  duration; this is a lead, not a success criterion by itself.
- On `cs__10360961202165515166`, the human estimate is reference ≈7 s with
  ≈2 s final silence; G1 speaks rapidly and appears to finish near 3 s before
  reaching the 19.2 s cap; A0/A1 appear to speak through roughly 5 s and then
  retain a final tail without hitting the cap. These time estimates require
  acoustic verification.

## Scientific interpretation

The observations are compatible with an A0/A1 recipe effect on global rate,
implicit timing or stopping, even though the causal boundary suite found no
directed relocation of a pause to a shifted boundary. They therefore must be
kept separate from the claim that A1 understands typed boundary semantics.

The competing EOS hypotheses are now explicitly separated:

1. effective speech duration and local articulation rate changed;
2. internal pause count and position changed;
3. pre-boundary lengthening or vowel duration changed;
4. trailing silence in the target distribution changed the stop trajectory;
5. voice-prompt duration/rate/channel conditioned the trajectory;
6. decoder stochasticity or a weak text-to-EOS coupling caused the cap.

The existing G1 recipe has no punctuation rows, and A0/A1's typed boundary
sidecar is an explicit intervention. The next readout must therefore report,
for the same text, prompt and seed: total duration, effective speech span,
internal pauses and their positions, local articulation rate, pre-boundary
duration where alignable, trailing silence after the last voiced segment, EOS
latency/logit trace, cap status, and prompt-side versus target-side trailing
silence. No duration match or inserted silence is sufficient evidence.

The evidence class remains `EXPLORATION`: A0/A1 are not promoted over
G1-original, and no new training is authorized by this observation.

## Input-side check for the reported items

The saved A0/A1 evaluation manifest was read independently. For
`cs__10360961202165515166`, the target has 14 IPA words, `boundary_state` is
`annotated`, `boundary_known` is true for all positions, and the typed list
contains one minor internal event and one final major event. The prompt policy
is `self_split` with a 4.1 s prompt. This makes it a useful boundary-present
case, but its human improvement cannot be attributed to A1 alone because A0 is
the matched no-boundary arm.

For `it__1725_1298_000029` and `it__1725_1298_000067`, the evaluation manifest
marks the rows `unannotated` with `boundary_known=false` at every position and
the explicit reason `no_punctuation_in_orthography`. Their prompts are
independent/speaker-mate prompt references, not typed boundary inputs. The
reported A0/A1 improvement on these Italian items is therefore evidence
against a simple explanation based only on explicit A1 boundary conditioning;
it points instead to the shared recipe/checkpoint, EMA/stopping behavior,
prompt-rate/channel conditioning, or ordinary listening variance. It remains
exploratory until the audio is aligned and scored.
