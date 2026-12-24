# M0 nulls + PRE-0 — D4 384-head scan reliability (2026-12-24, dgx1 CPU)

Artifacts: `m0_cache.npz` + `m0_out.json` (worker `~/upb-runtime/m0/`,
copied to `reviews/20261224_mac2/m0_out.json`); PRE-0 `pre0_out.json`
(same locations). Script `reviews/20261224_mac2/d4_null.py` (synthetic
tests green locally 2/2) + `pre0.py`. TFATTN-S71B dump D3A3000 cells
ptbase/ptslow/pttrunc, PT panel n=100 items.

## M0 verdict: signal reliable, distributed (MEASURED)

- split-half Spearman (all 384 heads): 0.970 (falsifier was <0.5) —
  per-head rankings are NOT noise.
- top-K overlap split-half vs chance (K16 chance 0.042): K16 0.875,
  K32 0.906, K64 0.844.
- label-permutation null (200 perms, seed 0): observed top16 mean
  score 0.432 vs null mean 0.185 / p95 0.206; perm p = 0.0;
  sign-flip collapse p = 0.0.
- layer-band shares of total score: L0-5 0.238, L6-11 0.229,
  L12-17 0.249, L18-23 0.283; cumulative top16 share 0.165.

Reading: the D4 distributed signal replicates under split-half and
permutation nulls. Reliability is not causality: no claim that these
heads control EOS. Band shares are near-uniform → M2 must use
layer-band interventions, not single-head ablation (already the plan).

## PRE-0 verdict: INCONCLUSIVE with stated limits (MEASURED, weak)

Ridge decoding of stop-relative bin (0.6/0.8/0.9/0.99) from 384-head
term10 summaries, item split-half, trained on BASE:
- BASE held-out: pred means 0.732/0.793/0.851/0.919, MAE 0.079.
- RATE_SLOW zero-shot: 0.766/0.827/0.816/0.871, MAE 0.106 — closer to
  content-tracking (0.6/0.8/0.9/0.99 shrunk) than clock (0.48/0.64/
  0.72/0.79), but ridge shrinkage toward the training mean (~0.82)
  compresses discrimination; bins span only the late window.
- TRUNC_ONLY zero-shot: flat 0.767/0.780/0.798/0.853, bin-0.6 MAE
  0.167 — summaries do NOT drop toward low progress when content is
  truncated (false-complete-flavoured signature for attention
  summaries; consistent with plan-side leakage, not acoustic evidence).

Limits (preregistered): dump has no PAUSE_INSERT/SUFFIX_SWAP cells and
no residual states; passing cannot clear the VAD shortcut, failing
does not rule out residual-stream representations. Discriminating
test remains M1 (BD_PREREG, deconfounded split mandatory).

Budget: 0 GPU-h (worker CPU via cpu.sh). DGX2 untouched.
