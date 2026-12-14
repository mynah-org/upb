# A1 boundary-event counterfactual probe

Status: preregistered for the owner-authorised Track B generation-only block; no
training or checkpoint mutation.

## Question

Does the typed boundary signal causally alter generation duration and stopping
when IPA, target recording, voice prompt, seed, decoder configuration and
checkpoint are held fixed?

## Design

- Parent: the immutable A1 full checkpoint, step 8,000.
- Panel: the exact 127-row A1 full readout panel, selected from the same dev
  population and with the same prompt assignment.
- Decoder: cfg 2.0, seed 11, temperature 0.3, raw weights, max 240 frames;
  evaluator revision and STIT readout remain the matched A0/A1 revisions.
- Treatment: original typed `boundary_events` and `boundary_known`.
- Counterfactual: replace only `boundary_events` with all-null lists, retaining
  IPA, audio, prompt, split, language, speaker, order and `boundary_known`.
- Contract sentinel: one unchanged event-bearing row is retained solely because
  the fail-closed typed-panel contract requires a non-null event. That row is
  excluded from all paired estimates; the remaining rows are the counterfactual
  sample.

## Decision and interpretation

Report paired differences in duration ratio, generated duration, frames, cap,
empty output and EOS/complete traces. A causal prosody signal is supported only
if the treatment/counterfactual difference is reproducible on the common sample
and is not explained by a change in prompt, IPA, seed or evaluator contract.
This probe is exploratory: it does not by itself establish human-like pauses,
naturalness, phonetic fidelity or a release claim. A null result weakens the
claim that the learned typed boundary channel is active at this decoder setting;
it does not reject the training hypothesis globally.

## Integrity

The original A1 manifest and all source checkpoints remain immutable. The
derived counterfactual manifest is worker-local, hashed in the queue result and
must not be treated as a new training pool.
