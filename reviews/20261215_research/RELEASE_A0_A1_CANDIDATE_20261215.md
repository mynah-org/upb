# A0/A1 incremental release candidate — owner review only

Status: `PREPARED_FOR_STAGING`, not uploaded. G1-original and the published
`v0.2.0-preview.1` release are immutable.

Worker-local staging is complete at
`dgx:~/upb-runtime/releases/v0.2.0-preview.2-rc1-staging-20261215/candidate/`.
The candidate manifest SHA-256 is
`bcd3129896c064857254ab91e9aaefaf7a3a150f458ace8dd4da762c2fa35276` and the
staged `SHA256SUMS` SHA-256 is
`150aed98560d41da033a2112aad2a371fc3cadf58fe6582b565f0b9e2cb8e912`.

## Release scope

This candidate is an incremental research preview of the shared UPB recipe. It
does not claim semantic punctuation or boundary control. The A1 causal boundary
failure is therefore reported as a negative result for that tested capability,
not used as an automatic release blocker.

## Current evidence

Matched EMA evaluation: 127 common rows, `cfg=2.0`, temperature `0.3`, seed 11,
maximum 240 frames, same evaluator contract and foundation lineage.

| model | cap rate | long rate | median duration ratio |
|---|---:|---:|---:|
| G1-original | 2.36% | 8.66% | 0.978 |
| A0 | 0.79% | 11.02% | 0.976 |
| A1 | 0.00% | 11.81% | 0.989 |

The cap reduction is encouraging, but the long-tail rate is not an overall
regression-free improvement. A0/A1 remain candidates for a research preview,
not promoted replacements. The owner reports excellent voice cloning,
understandable Italian and a slight A0/A1 preference for rhythm and implicit
prosody on three listened items. This is exploratory, unblinded human evidence;
ASR/forced-alignment completeness and calibrated speech-boundary metrics are
not yet available.

## Staging decision

- **A0**: recommended default variant for a preview because it has the simpler
  `boundary_mode=none` serving contract and does not expose the unvalidated
  typed-boundary hypothesis.
- **A1**: optional named research variant, only if its typed event and
  `boundary_known` inputs are documented exactly. It must not be described as
  providing controllable pauses or punctuation prosody.
- **G1**: retain as the reference/default comparator and preserve its existing
  public tag.

The staged model card must include the table above, human-listening status,
EOS/cap and long-tail limitations, phonetic/evaluator limitations, exact
checkpoint and source hashes, training recipe, frontend routes, licence matrix,
Reproducibility Pack pointer and the offline listening-pack SHA.

## Required prepublish checks

1. Export A0 and A1 EMA weights without changing checkpoint contents; verify
   export-to-checkpoint tensor equality and record both hashes.
2. Load each variant in a clean release environment and run the existing
   inference parity fixture. A0 must run with the ordinary no-boundary API;
   A1 must reject missing typed inputs and pass with its complete sidecar.
3. Verify model card, `model.yaml`, `cpe_config.json`, code, checksums,
   dependencies, licences and relative paths. No private references, raw
   datasets or unapproved audio may enter the staging tree.
4. Verify the Reproducibility Pack linkage and write a prepublish manifest with
   all exact files and hashes. Stop before Hub upload and request approval of
   that manifest.

The current staging checks pass: A0 loads and completes a two-frame CPU smoke;
A1 loads, rejects missing typed inputs, and completes a valid typed-input
smoke. The staging checksum and path/secret scans pass. The staging had one
packaging defect during preparation—the old G1 `upbn` modules did not accept
the A0/A1 `keep_punctuation` field—so they were replaced by the current
receipt-pinned modules (`encoder.py` `0c97d8cf…`, `schema_v3.py`
`da6406bb…`, `phonetics_v2.py` `de73c8d7…`). No checkpoint was changed.

## Explicit non-claims

The candidate does not claim that A0/A1 improve semantic pause placement,
boundary relocation, EOS robustness, universal phonetic composition or
zero-shot acquisition. Those are independent RESEARCH milestones.
