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
