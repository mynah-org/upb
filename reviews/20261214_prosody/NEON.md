# Neon High — prosody recipe review

Date: 2026-12-14
Role: independent scientific co-investigator
Scope: G1 data/conditioning/stopping reconstruction and a minimum informative
prosody experiment.  No training or worker mutation was requested or performed.

## Review conclusion

The strongest actionable explanation is a recipe problem, not yet an
architecture problem. G1 has a usable phonetic feature path, but its training
contract contains no punctuation or clause-boundary signal, is dominated by
self-prompt continuation rows, and uses an EOS term that supervises terminal
frames rather than duration or pause placement. A fresh matched comparison from
the original foundation is more interpretable than immediately continuing G1.

## Findings reconciled against source and receipts

- `upbn/phonetics_v2.py` retains punctuation by default, but emits only one
  `is_punctuation` bit downstream through `upbn/schema_v3.py`; comma, period,
  question mark and other punctuation types are not distinct features.
- IPA word boundaries are derived from whitespace and become `word_initial` and
  `word_final` bits. With trailing punctuation attached to a word, the final
  emitted segment can be the punctuation token, so the punctuation token receives
  `word_final`. This is a contract hazard that must be tested before using
  punctuation in a new corpus.
- Stress is attached to the following segment, while tone and quantity use the
  existing feature lanes. The encoder has contextual ConvNeXt blocks, but no
  explicit pause, duration, F0, stress-realisation or speech-rate objective.
- `upbn/train.py` assembles voice, text and audio latent prefixes and computes
  ordinary flow loss plus a frame-level EOS loss. EOS is not a duration target;
  internal silence is only present implicitly in the audio latent target.
- The worker-side G1 receipt/audit reports 11,412 rows, 0 punctuation rows,
  9,325 stress rows, 1,441 tone rows, 707,650 segments and 22.2547203 target
  audio hours. These exact counts are remote-receipt evidence, not derivable
  from the public checkout alone.
- The same receipt reports 11,012/11,412 rows with `self_prompt=true` (96.5%).
  The continuation split is disjoint by file in the recorded pool, but it
  carries preceding-context information and does not provide an utterance-
  initial prosody target. The strength of any cadence-copying effect remains
  unmeasured.
- Edge trimming is controlled by the `UPB_TRIM_SILENCE` environment variable,
  defaults to off, and is not recorded in the checkpoint configuration. The G1
  launcher audit found no setting, but a future receipt must record it rather
  than rely on launcher history.

The exact G1 run receipt gives 8,000 steps, batch 8, 64,000 row exposures and
1.9014766 hours of trainer wall-clock GPU time. The latter is not a complete
campaign charge: setup, evaluation and readout time are excluded.

## Hypotheses

H1 (missing boundary representation) is strongly supported as a recipe gap, but
not yet a causal model finding. H2 (continuation/prompt-rate bias) is a strong
confound/risk because of the 96.5% self-prompt share; its acoustic magnitude is
not measured. H3 (target trimming/source cuts), H4 (decoder/EMA variance
compression) and H5 (weak text-to-EOS coupling) remain open hypotheses. A codec
or backbone incapacity claim is not supported by this review.

## Minimum informative experiment

1. **Stage 0, no training:** audit the actual training audio for internal
   pauses, trailing silence, articulation rate and source cuts; stratify G1 and
   foundation renders by IPA prefix length; compare raw/EMA and fixed guidance,
   temperature and EOS settings; perform slow/fast prompt swaps. Use calibrated
   STIT contracts where available and label energy boundaries exploratory.
2. **Stage 1, two fresh anchors:** from the exact original Pocket foundation,
   use the same admitted rows, seed, batch, steps, optimiser, dropout, EOS
   weight, trim policy and prompt roster in both arms. Arm A is the plain
   boundary-free control. Arm B adds a receipt-backed, typed boundary contract
   (at minimum minor, major, question/exclamation, plus an unannotated state).
   Do not bundle this with trimming or a new loss.
3. Use the same held-out sentences and speakers for both arms. Compare pause
   recall at annotated boundaries, non-boundary false pauses, rate ratio,
   long-sentence completion, phonetic error and speaker similarity. A listening
   pack is required for exploration; it is not itself a promotion gate.

The current G1 continuation is deferred. If it is later tested, it needs a
G1-parent matched no-boundary control with identical rows, prompts, schedule and
trim policy; otherwise “continuation helped” cannot be attributed to prosody.

## Suggested decision rules

The boundary arm is promising only if it improves boundary-pause recall by at
least 15 percentage points or closes at least 40% of the human gap, while
non-boundary false pauses stay within human rate +3 points, stalls over 1.2 s
stay below 1%, phonetic error does not worsen by more than 0.5 points, speaker
similarity does not fall by more than 0.02, and long-sentence completion reaches
95% or halves its error. These are proposed rules, not results and not yet a
public claim.

Neon does not recommend duration metadata, time-progress inputs, auxiliary
duration/F0 losses, punctuation splitting at inference, per-language heads, or a
radical backbone change before Stage 0 and the matched recipe test. If the two
fresh arms fail, the next low-cost alternatives are IPA prefix compression,
prompt-duration randomisation, history-noise exposure, and a matched flow
schedule comparison.

## Not verified by this review

Neon did not inspect worker WAV contents, Pocket attention masks, MIMI internals,
or free-running logit traces. The pause distribution, recogniser calibration
and causal contribution of each hypothesis therefore remain pending.
