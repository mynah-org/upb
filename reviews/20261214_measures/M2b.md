# M2b — stop forensics after the evaluator-contract repair

Date: 2026-12-14. This is a read-only CPU analysis of the already generated
artifacts. It is not a training result and it does not change any checkpoint.

## Contract and inputs

The registered parent panel is seven languages (`cs`, `en`, `hi`, `it`, `sw`,
`xh`, `yo`), 24 items per language, five systems, plus a separate 100-item
Kabyle stratum per system. The raw manifest contained 1,440 rows because it
also contained an unregistered `rw` parent-language block. The analysis
refused that block and used the registered 1,340-row manifest: 840 parent
rows and 500 Kabyle rows. The raw manifest was preserved.

The primary observation is STIT's `trail_s_est = duration_s -
speech_end_s_est`, an energy estimate and explicitly not VAD. A capped row is
`SILENT TAIL` only when the estimated speech ends at least 2 s before the
file cap; `BABBLE` requires at least 1 s of estimated speech after the final
reference phone; `STALL` requires both fewer than 80% recognised phones and
speech continuing to within 1 s of the cap. Invalid recogniser cells are
reported as unknown, not as successes or failures. Missing bounds are reported
for the attempted population.

All 1,340 filtered rows joined to energy observations and recognition was
available wherever the validity map declared it valid. The final self-check
is PASS. Recogniser validity was declared for `cs`, `en`, `it`, `sw`, `xh`;
`hi`, `yo` and `kab` remain unsupported for recogniser-dependent classes.

## Parent panel

| system | items | capped | cap rate | capped classes | Wilson silent-tail bound | Wilson stall/babble bound | frozen candidate |
|---|---:|---:|---:|---|---|---|---|
| G1-EMA | 168 | 10 | 5.95% | 9 silent, 1 stall | 0.596–0.982 | 0.018–0.404 | STOP HEAD / INFERENCE RATE BOUND |
| G1-RAW | 168 | 32 | 19.05% | 30 silent, 2 stall | 0.799–0.983 | 0.017–0.202 | STOP HEAD / INFERENCE RATE BOUND |
| K0L | 168 | 9 | 5.36% | 9 silent | 0.701–1.000 | 0.000–0.299 | STOP HEAD / INFERENCE RATE BOUND |
| K0Lb | 168 | 6 | 3.57% | 6 silent | 0.610–1.000 | 0.000–0.390 | STOP HEAD / INFERENCE RATE BOUND |
| K0Xb4k-EMA | 168 | 9 | 5.36% | 9 silent | 0.701–1.000 | 0.000–0.299 | STOP HEAD / INFERENCE RATE BOUND |

Across the 66 capped parent observations, 63 are silent tails and 3 are
stalls; none is classified as babble. The 36 distinct capped parent items are
not a single shared failure set: 20 occur in one system, 8 in two, 4 in
three, 2 in four and only 2 in all five systems.

The separate Kabyle stratum has 7 capped rows for G1-RAW and 5 for K0Lb,
all silent tails; the other three systems have no capped Kabyle row, so their
Kabyle decision is INCONCLUSIVE BOUNDS rather than a pass or a negative.

## Interpretation and limits

M2b reverses the *old M2 branch interpretation*: the old report's
"alignment failure / babble" branch is INVALID and SUPERSEDED. The repaired
instrument says that, conditional on hitting the frame cap, the observed
failure is overwhelmingly a long energy tail after speech, consistent with a
stop-head or inference-rate problem. It does **not** establish that the model
has a broad stopping failure: cap rates are conditional, vary from 3.57% to
19.05%, and the capped items are only partly shared. The result also does not
prove that the STIT energy estimate is a speech detector. A follow-up should
therefore compare cap rate and tail length, and should not call the event
alignment failure without a validated instrument.

This is MEASURED for the stated panel and contract. Any model-level stopping
claim remains conditional until the stop head / inference-rate hypothesis is
tested with an independent completion instrument and a matched generation
comparison. No M2 result was recalculated or deleted; the old raw report is
kept as INVALID/SUPERSEDED.

## Provenance

- Filtered manifest: `~/upb-runtime/audit/measures_20261213/M2b/manifest_m2b_registered.jsonl`, SHA-256
  `419815195b897e4ae053b2651c5d5d1e9d377a01acf4d998ecb47bfb1547d815`.
- Final result: `~/upb-runtime/audit/measures_20261213/M2b/m2b_result_final.json`, SHA-256
  `8fdc525c181b704b5ebf078470f35149ca9cfaeb127c45c9d738f2ee07226605`.
- Final detail: `~/upb-runtime/audit/measures_20261213/M2b/m2b_detail_final.json`, SHA-256
  `37d3ff1bfbb61532bc9173e4191316053a05fa2e74a95e387f19d2fc3fb34e6c`.
- STIT: `8b9631f3df872982909d914f60b2b949442844ff`.
- Evaluator source commit: UPB branch commit `cb96f0e` (`tools/measures/m2b_forensics.py`), with 18 pure tests passing in the measures worktree, `py_compile` PASS and `git diff --check` PASS.
- Neon High final independent implementation review: `reviews/20261213_neon_m2b/NEON_FINAL.md`, verdict READY after three FIX-FIRST rounds.

