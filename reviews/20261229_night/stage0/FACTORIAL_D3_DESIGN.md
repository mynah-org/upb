# Factorial cond/null/guided decomposition entry — design (2026-12-28 night)

Purpose: the 0-GPU prerequisite (Neon XHigh Q4) for separating
D3 null-cancellation vs M1 off-manifold drift vs D1 silence delay.
Offline recombination from `tf_freecap` captures is excluded
(`D3_IDENT.md`: guided path verified, branch recombination fails).

## Instrument

Fork of `experiments/r9/eos/eos_factorial_gen.py` recording loop
(`reviews/20261229_night/stage0/factorial_branch_gen.py`, to write +
parity-smoke before queueing): per frame record
- `z_guided` (existing), `logit_guided` via out_eos (existing trace),
- `z_cond`, `z_null` = per-branch pre-EOS hidden states (post out_norm)
  captured at the same combining point where the loop forms the guided
  state; branch logits computed offline with the verified head path
  (`W·z+b`, maxdiff 0.0026 on guided captures).
Validity: identity condition (no-op plan) must reproduce the plain
evaluator stream frame-for-frame (tool's built-in check) AND guided
logits from branch recomputation must match recorded guided trace
within float16 tolerance — else entry fails closed, no readout.

## Panel + arms (matched)

Parent D3BAR-EMA (current candidate) and D3A3K-EMA (canonical parent).
Items: battery manifest subset stratified by measured battery outcome:
capped yo items (≥6), long-trail non-capped (≥6), on-time it/cs controls
(≥6); seeds 11+29. Same checkpoint/prompt/text/cfg=2/lang-mode as battery.

## Readouts / falsification

Per frame: `logit_cond`, `logit_null`, `logit_guided` curves aligned to
acoustic events (speech end from STIT on generated wav).
- D3 null-cancellation supported iff in capped/long-trail items
  `logit_null` rises into silence faster than `2·logit_cond`, so
  `logit_guided` stalls/falls while `logit_cond` alone would cross.
- M1 drift supported iff `logit_cond` on generated latents collapses
  vs teacher-forced `logit_cond` on GT latents for the same items
  (TF arm: same tool, GT-fed stream).
- D1 delay iff all three cross cleanly but shifted by the trail offset.
Pre-registered decision before results; diesel details in entry spec.

## Gates before queue

Fork diff reviewed (measurement-code change, AGENTS Rule 7 → Neon bundle
with the parity smoke receipt); identity smoke (3 items) PASS with
branch-recompute tolerance met; clone_guard-style identity checks on
checkpoint/bundle (factorial entries historically run under
`run_factorial.sh` with pinned evaluator — reuse that wrapper shape).
GPU estimate: ~0.3–0.6 h for 2 parents × ~20 items × 2 seeds.
Status: DESIGN-ONLY tonight (queue full with Stage-0 drain); first
candidate after S0 gates close.
