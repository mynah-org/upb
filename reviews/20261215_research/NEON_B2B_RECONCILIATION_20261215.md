# Neon B2-B preregistration reconciliation — 2026-12-15

Reviewer: Neon High (`gemini-4-neon-high`, effort high, read-only plan mode;
source-verified against local trainer code). Bundle (4 files, 46,491 bytes):
`PROMPT_NEON_B2B_20261215.md`. Answer: `NEON_B2B_REVIEW_20261215.md`.

**Verdict: PASS-WITH-FIXES for launching B2B-SCHED-11 after its 6-step smoke.**
All four required fixes were applied to `docs/SUPERVISED_TRACK.md` §24.1
before the training entry was queued:

1. **Smoke decay verification** — the queued B2B smoke (warmup 2 appended by
   `run.sh smoke`) PASSed with outputs read; decay additionally verified on a
   direct 6-step `run_train.sh` probe (moved aside, not deleted):
   `optimizer.param_groups` at step 6 = backbone lr 1e-6, encoder lr 2e-5
   (the 0.1× floor). The 4,000-step entry keeps warmup 100.
2. **Eval list** — FR RAW 500 swapped in for FR EMA 1k (1k conditional on
   bracketing need only), so the RAW 500→4k stability gate is decidable;
   exact CTRL-11 RAW@4k baseline recorded from Stage-1 residuals
   (corpus 0.182, caps 2/100, scored manually after its queue score entry
   failed on the known template defect — no regeneration).
3. **D2 three-way rule** — implicated requires FR stability on both bases
   *and* direct paired B2B−CTRL @4k improvement (CI-upper <0) *and* PV4000
   macro point ≤+0.008 without FAIL, with the paired PV4000 contrast
   (point ≤−0.010, CI-upper <0) as the INCONCLUSIVE-band resolver; falsified
   and partial cells pre-registered incl. conditional CTRL-11@2k
   (LR-integral 1,951 vs B2B@4k 2,196 peak-step units) to separate integral
   shrinkage from terminal annealing. D2 gates on @4k caps; PV500 caps are
   trajectory logging only (B2B LR at 500 is 99.2% of CTRL by construction).
   Seed-23, if triggered, confirms within-arm/vs-W2 gates — no CTRL-23
   paired claim (stated in §24.1).
4. **Ceiling** — B2-B hard ceiling raised 6→8 GPU-h (seed-11 sub-cap 4.0);
   seed-11 realistic spend ~3.1 GPU-h (train actuals were 1.02–1.03 h).

Neon code-verified facts adopted into the record: cosine geometry table
(∫LR @4k: CTRL 3,951 vs B2B 2,196 peak-step units; @500 factor 0.977);
EMA decay never reaches 0.999 in 4,000 steps (0.9824 @500 → 0.9978 @4k) and
~50% of EMA mass sits where lr_factor ∈ [0.100, 0.113] — so B2B EMA≈RAW at
4k is a testable prediction; `acquire3` does not log LR in telemetry
(optimizer groups in checkpoints are the record); `eval_terms` RNG isolation
confirmed. Zero-cost parallel diagnostics (progress/telemetry curves of
CTRL/BAL, exact PV4000 cap baselines: CTRL calibrated caps 2/120 = Δ0 vs W2,
BAL 8/120 = Δ+6) recorded from Stage-1 receipts at takeover.

Launch state at this reconciliation: `SA-B2B-SCHED11-TRAIN` + its 12 eval
entries queued on dgx (backup `.bak-20261215T173722Z`); B2B smoke PASS read.
No other B2 branch runs (B2-A blocked by D1 reading, donor-share titration
is the named fallback only). Separation from the CFG track (§23) unchanged.
