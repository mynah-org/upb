# D3 decomposition identification on E0 captures (2026-12-28 night, CPU)

Question (Neon XHigh Q1/Q4 prerequisite): can per-branch EOS logits
(cond/null) be recomputed offline from existing free-run captures
(`tf_freecap --probe --free-capture` npz: per-layer activations
`L{L} [steps,2,1024]`, `z_pre_eos [steps,1024]`, `Z [steps,2,32]`)?

## Verified (executed)

- Guided path exact: `logit_guided[t] = flow_lm.out_eos.weight · z_pre_eos[t]
  + bias` reproduces the serving EOS trace for item_00000
  (163 steps, pt seed11) with max abs diff **0.0026** (float16 capture
  rounding). `z_pre_eos` is the post-norm guided hidden feeding the head.
- Checkpoint head: `flow_lm.out_eos.weight [1,1024]`, bias `[1]`,
  `flow_lm.out_norm.weight [1024]` in `checkpoint_003000.pt` model dict.

## Rejected (executed, all candidates)

Per-branch recombination from captured last-layer rows `L23[:,0/1]`
(162 steps; ±1 step alignment searched):
- `2·cond − null` at logit level: corr 0.997 (off+1) but maxdiff 6.73;
  values disagree systematically (guided ≈ −13 early vs recombined ≈ −6).
- Hidden-combo-then-norm `rmsnorm(2·L23c − L23n)`: corr 0.987, maxdiff 8.24.
- Normed-branch combo: identical failure to logit-level (affine head).
Conclusion: captured branch hiddens do NOT linearly recompose the guided
pre-EOS hidden under any tested alignment — the serving combination
(probably at velocity level inside the flow step, with EOS reading a
separately combined hidden) is not recoverable from these tensors.
Offline cond/null decomposition from existing captures: **NOT available**.

## Consequence

The 0-GPU cond/null/guided decomposition prerequisite (Neon Q4) needs
factorial-style separate-branch forwards during generation
(`experiments/r9/eos/eos_factorial_gen.py`, historically PASS entries),
not post-hoc recompute. Queue candidate for tomorrow: factorial capture
on battery items stratified capped (yo) vs on-time, D3BAR-EMA, matched
seed11. Until then the null-cancellation hypothesis (implied
`logit_null ≈ −13.19` from Dec-15 factorial numbers) stays
[UNVERIFIED] for free-run serving; branch logits computed above from
L23 rows are diagnostics of capture content, NOT serving logits, and
must not be cited as decomposition evidence.
