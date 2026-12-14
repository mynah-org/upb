# Neon High review — exact G1 recovery sidecar

Date: 2026-12-14. Scope: read-only implementation and methodology review. Neon did not modify files,
access credentials, launch training or upload artifacts.

## Verdict

**CPU-only sidecar build: CONDITIONAL PASS, then satisfied by the worker rebuild. Training: NO-GO.**

Neon read the actual `experiments/prosody/build_g1_sidecar.py`, its tests, the exact-source report and the
boundary schema/trainer code. The final reviewed builder revision is `b295beb`; the pure regression file ends
with 19 passing tests.

The required CPU-side conditions were:

- exact path join to `data_N`, with no basename/text fallback;
- identical repeated source records accepted, conflicting records rejected;
- streaming/filtering of the large source manifest to the pool's needed keys;
- strict IPA, source-word, suffix, duration and audio checks, including no-split rows;
- explicit `boundary_known` plus `annotated`/`unannotated` state;
- deterministic, path-independent sidecar and receipt, with overwrite refusal;
- no mutation of the historical pool.

The worker evidence satisfies them. Two clean `dgx2` CPU builds of train and dev are byte-identical. The train
sidecar has 11,412 rows (`annotated=7,536`, `unannotated=3,876`); the dev sidecar has 464 rows
(`annotated=247`, `unannotated=217`).

## Remaining NO-GO boundary

The current `schema_v3.py`, encoder, trainer and evaluator still do not consume `boundary_known` or an external
sidecar. Therefore this review authorises neither A0/A1 training nor a scientific prosody claim. Those changes
require a separate code review, mutation/regression tests, worker torch validation and a new receipt-backed gate.

The upstream download revisions and commercial/redistribution licences are also not established by this sidecar
review. The recovered sidecar references the source by hash; it does not grant permission to publish the source
audio or raw orthographic text.
