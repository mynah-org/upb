# Prompt-tail and prompt-identity readout — A0/A1 (2026-12-15)

## Evidence level and provenance

This is an `EXPLORATORY` generation-only readout, not a confirmation or release
claim. A0 and A1 used the same 127-row panel, EMA step 8,000 checkpoints,
seed 11 and CFG 2.0. Baseline, trimmed-prompt and language-matched-swap arms
were paired by filename with 127/127 common rows and zero invalid rows.

The worker readout used `stage0_audio.energy_20ms_peak5pct`,
`vad_ground_truth=false`. The paired summary SHA-256 is
`962c0a9d50242ba3d8cca9c2737a672de2d3a02e5e44d80b3c0d03d3dc4b92ba` and is
stored on the worker under the dated next-checkpoint queue-results directory.
The prompt builder receipt uses builder SHA
`27a6540ccb7e8b3855e4d617e727ca6147566c5b1114dbfc91b4796f5e706e46` and
STAGE0 SHA `6cbdb41268c0af3872b7e934f5002d26dc096966580a1babe7e595f39064d1e3`.

Neon High reviewed the actual paired result and returned `HOLD` for C0/P1 and
`NONE` for release promotion. The independent review was performed with
`gemini-4-neon-high`, effort `high`; it is reconciled below rather than treated
as evidence by agreement.

## Measured exploratory observations

- Prompt trimming reduced estimated trailing output by `-0.290 s` (A0) and
  `-0.215 s` (A1), with almost no change in estimated active envelope
  (`-0.024 s`, `-0.062 s`). This is compatible with a prompt-tail contribution,
  but does not isolate it.
- The trim dose is mainly leading-side: across 127 prompts, 42 had estimated
  leading removal above 0.5 s, while only one had trailing removal above 0.5 s.
  The dose summary is STAGE0-only (`prompt-dose-summary-r9b.json`, SHA
  `2fe56c60cec9200356a3478746cfda99b7fce1527380ccc7cc9d86d44a1e596f`).
- Swap changed estimated trailing output by `-0.857 s` (A0) and `-0.824 s`
  (A1), and active envelope by `+0.455 s` and `+0.418 s`. The swap is not a
  clean identity intervention: 120/127 rows are speaker-confounded and only
  26 unique donors were used. Its asymmetric donor distribution makes these
  changes uninterpretable as semantic prosody control.
- The swap effect is language- and outlier-sensitive: Yoruba trailing fell by
  about `-3.00/-2.45 s`, Xhosa active envelope rose by `+2.18/+1.95 s`, and
  Italian internal-pause estimates fell by about `-0.40/-0.42 s`. The relative
  peak threshold can convert noise or a late burst into both active envelope and
  internal-pause changes.
- A0 had one cap in baseline and trim (`yo__9944875709553732502`); A0 swap and
  all A1 arms had zero caps. A1 nevertheless contains a large non-capped
  Swahili tail outlier, so cap count alone is insufficient.
- The human-listening cases remain consistent with an exploratory A0/A1 rhythm
  improvement, but this readout cannot attribute it to boundary conditioning.
  In particular, Italian `it__1725_1298_000067` and `it__1725_1298_000029` are
  `unannotated` in the input sidecar.

## Target-pool tail census

The exact historical 11,412-row G1 pool was measured through the worker CPU
wrapper with the same exploratory STAGE0 instrument. Overall estimated target
trailing silence is median `0.624 s`, p90 `1.597 s`, p95 `2.156 s`, mean
`0.775 s`; 7,227/11,412 exceed 0.5 s and 1,279 exceed 1.5 s. Yoruba is the
largest tail distribution (median `1.10 s`, p90 `2.80 s`, p95 `3.16 s`, 668/1,739
above 1.5 s). This supports the target-tail mechanism as a serious hypothesis,
not as a calibrated causal result.

## Decision

1. **C0/P1 training: HOLD.** The preregistered calibration, multi-seed,
   G1-matched and EOS/attention gates are not satisfied. No training was
   launched.
2. **Release candidate: G1-original remains the only confirmed candidate.** A0
   and A1 remain diagnostic checkpoints; neither is promoted over G1-original.
3. **Next minimum work:** calibrated VAD/alignment and ASR/completeness on a
   stratified mini-set; target-tail census with calibrated measurements; prompt
   dose audit; a matched G1/A0/A1 second-seed panel; and small CFG/EOS-attention
   tomography. These should precede any target-tail training intervention.
4. The current swap result must not be used to claim voice-independent or
   semantic pause control. The current STAGE0 `active_s_est` is an outer span
   and includes internal gaps; report net active duration only with a validated
   VAD/alignment instrument.

## Listening artifact

The comparative offline pack was built from the existing milestone pack and the
final A0/A1 trim and swap outputs. It contains one relative-path `index.html`,
the matched G1/A0/A1 baseline examples, prompt-trim and prompt-swap variants,
and the manifest with the diagnostic status and provenance. The archive passed
`unzip -t`, contains no absolute local paths, and was copied to the owner's
Downloads folder without uploading it:

`UPB_PROSODY_PROMPT_DIAGNOSTIC_PACK_20261215_v1.zip`

SHA-256:
`deb9c16b93513a97aa10f7595f8c832e914909e434eeee784a7f96da48e89481`

## Operational reconciliation

The r4 build/smoke/generation/readout chain passed on both lanes after several
fail-closed retries. Preserved failures were caused by (a) an incorrect CPU
wrapper path, (b) a regex selecting a FLAC source rather than a FLAC output,
(c) an unannotated smoke row rejected by the evaluator contract, (d) a shell
quoting error, (e) multi-line JSON emitted where JSONL was required, and (f) a
queue-worker brace interpolation error in the first readout. None of these
results is used as scientific evidence. The final A0/A1 generation and readout
entries are the r4/r7/r9 entries recorded in the worker queues; G1-original,
checkpoints and source manifests were not modified.

Not verified by this readout: calibrated speech boundaries, ASR completeness,
semantic pause placement, EOS logits/attention, multi-seed stability, or a
matched A0/A1/G1 acoustic superiority claim.
