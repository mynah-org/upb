# Neon High review — prompt variants FLAC fix (2026-12-15)

## Scope and evidence

Neon High reviewed the actual `experiments/prosody/build_prompt_variants.py` and
`tests/test_build_prompt_variants.py` after the FLAC retry failure. The local
targeted suite passed: 30 tests. The review was read-only and used model
`gemini-4-neon-high`, effort `high`.

The previous review had held the change for two reasons: trimmed integer PCM was
round-tripped through `float64`, and the FLAC test did not prove that trimming or
sample preservation occurred.

## Findings and reconciliation

- **Blocking finding: fixed.** Trimmed `PCM_16` is now read/written as `int16`;
  `PCM_24` and `PCM_32` use `int32`; floating subtypes use `float64`. The FLAC
  tests compare decoded integer samples exactly against the source slice.
- **Blocking finding: fixed.** The FLAC tests assert actual trimming, reduced
  sample count, container/subtype, and byte identity for the untrimmed case.
- **Fail-closed format contract: verified statically.** Format/subtype pairs are
  explicitly allowlisted and post-write format, subtype, sample rate, channels,
  and frame count are checked.
- **Runtime scope condition.** The actual A0/A1 panels contain only 16-bit FLAC
  and 16-bit RIFF/WAVE prompts; WAVEX, RF64 and other WAV subtypes remain
  unverified and are not needed for this panel.
- **Worker consumer condition.** A one-entry FLAC generation smoke must pass on
  a worker before the derived-panel generation is treated as usable evidence.
  The full queued generation will still report failures fail-closed.
- **Exploratory status retained.** Energy bounds remain `vad_ground_truth: false`
  and cannot establish EOS or prosodic control by themselves.

## Verdict

**APPROVE WITH CONDITIONS.** Conditions are limited to the worker FLAC smoke,
paired common-sample readout, and explicit coverage reporting for the swap
subset. No new scientific claim is promoted by this code change.
