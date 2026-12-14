# Muse Ember implementation review — prosody smoke gate

- Reviewer: OpenCode `opencode/muse-ember-1.1-free#max` (free; reported cost 0).
- Invocation: read-only `tools/review/opencode_review.sh` on an exported copy,
  without `--auto`; the wrapper reported only `read`, `grep` and `glob`, and an
  unchanged workspace.
- Bundle answer SHA-256: `12150fee4c3880ed52073171f34039440162365064dab054efe9c3b398fe6028`.
- Scope: schema, encoder, trainer, manifest/sidecar, evaluator, serving,
  inference and budget wiring at the pre-launch implementation revision.

## Verdict

`GO_WITH_CHANGES`. Muse found the core typed path and matched initialization
correct by inspection, but required worker evidence before the 8,000-step pair:

1. A1 readout through the exact pinned evaluator/bridge path.
2. Multi-segment placement and a fail-closed check for known boundaries on
   punctuation-only IPA words.
3. Pinning the pool/sidecar/manifest hashes in the preflight record.

The known-boundary drop was subsequently fixed in `upbn/encoder.py` and
`experiments/prosody/build_manifest.py`, with regression coverage. The bounded
worker smoke and readout remain the required runtime evidence; this review did
not execute tests or jobs.
