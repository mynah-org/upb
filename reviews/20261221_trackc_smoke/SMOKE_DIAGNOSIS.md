# Track C prefill smoke — first-run diagnosis (2026-12-21 night)

First smoke (CAPTURE-SMOKE-1 + A0/A1 dependents) terminal INCONCLUSIVE on
dgx2. Artifact diagnosis (queue labels not trusted, S61-02 pattern):

- Capture DID run: npz written (63 legacy keys), instrument.json records
  layers_resolved incl. transformer.layers.23, script sha = deployed rev.
- Prefill extension REFUSED fail-closed per condition:
  `prefill_capture_refused — prefill forwards/seq/meta inconsistent`.
- Root cause: meta compared `len(ipa.split())` (26 whitespace words)
  against live CPE `n_seg`. CPE segmentation is per-symbol
  (`upbn.encoder._segment_tokens`); the real PT pair has 132 symbols,
  exactly 1 differing (index 94, 'ˌɐ' -> 'ˌɐ̃'), SUBSTITUTION_SPAN with
  A1 suffix span (95,) in symbol coordinates (verified locally).
- A0/A1 patch entries never ran (dependency INCONCLUSIVE, no out dirs).

Fix (commit f7a120ed): `cpe_symbols(cpe, ipa)` helper in capture
(delegated by patching) segments under the live encoder config; meta
stores symbols; refusal records carry the precise reason. Smoke re-queued
as PREFILL-*-R1-1 on dgx2 with the fixed deploy (hashes verified).
α=0 bit-identity falsifier still owed on the R1 capture.

## R1/R2 follow-up (2026-12-21T20:47Z)

- R1 capture refused with reason `CPE symbols unavailable from live
  encoder config`: the deployed dgx2 encoder revision has no
  `upbn.encoder._segment_tokens`. Commit `4fd0e668` therefore prefers
  `phonetics_v2.segment_utterance`, the segmentation entry point used by
  the pinned evaluator's deployed `featurize_texts`; a direct dgx2 probe
  with PTACQ-S11's real config then returned symbols successfully.
- R2 capture artifact is valid despite the queue's INCONCLUSIVE label:
  run results.json is COMPLETE/rc=0, no layers were skipped, and the NPZ
  contains L23 prefill matrices for both conditions. Geometry verified
  on dgx2: offset 64 + 132 symbols + 1 = 197 rows for host and mod;
  offsets are int64 and segment extras have length 132.
- R2 A0/A1 patch entries failed in donor preflight (rc=2, no patch out
  dirs): their specs requested `transformer.layers.12`, while the default
  capture stores prefill matrices only for `transformer.layers.23`.
  This is a smoke-spec layer mismatch, not a capture failure.
- Patch-only R3 entries were queued against the existing R2 capture at
  `transformer.layers.23` (`build_patch_r3_l23.py`): A0 remains the α=0
  bit-identity falsifier and A1 the α=1 anchored intervention.

## R3 L23 result (2026-12-21T20:49Z)

Both patch entries artifact-COMPLETE (rc=0; queue INCONCLUSIVE labels are
expect-glob artifacts). Records: applied_steps [0], target_positions [95],
donor_positions [95], donor_offset 64, applied_prefill_positions [159] --
the live geometry matches the capture-side assertion exactly.

- A0 wav sha256 == capture-run host wav sha256
  (`7d490b87...d35594`): the alpha=0 bit-identity falsifier PASSES on the
  worker path end to end.
- A1 wav is byte-identical to A0 despite the recorded application. At the
  final block, a prefill-row edit at a non-final position has no
  downstream block and its K/V were computed before the hook, so L23 is a
  structural null site for this geometry (the Neon #19 final-layer/KV
  confound, now measured). R4 repeats the smoke at L12, where prefill
  edits propagate through later blocks.

## R4 L12 result (2026-12-21T20:55Z)

All three entries artifact-COMPLETE (rc=0). Capture R4 (explicit layers
12+23) stores prefill matrices at both sites, 197x1024 each side.
Records at L12 identical in shape to R3: target [95], donor [95],
offset 64, applied [159], applied_steps [0].

- A0_L12 sha256 == capture host (`7d490b87...d35594`): alpha=0 identity
  also passes at the upstream site.
- A1_L12 sha256 `17f9675f...bed9c` differs from BOTH capture host and
  capture mod (`6bfcb28e...cb647`), same frame count (132): the anchored
  prefill intervention at L12 propagates to the audio. Reach is proven;
  phonetic effect size is NOT measured by this smoke (no readout run).
- Contrast with R3: L23 alpha=1 byte-identical (structural null), L12
  alpha=1 differs -- layer position, not the patch machinery, decides
  reach, exactly the KV-bypass/final-layer distinction of Neon #19.
