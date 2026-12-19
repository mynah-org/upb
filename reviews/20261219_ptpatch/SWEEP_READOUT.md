# §57 patching sweep readout — 2026-12-19 (CPU, frozen legs)

Sweeps: dgx TRIM25P-S11 36/36 PASS; dgx2 PTACQ-S11 24/24 generations
COMPLETE but queue-INCONCLUSIVE (expect-path defect in my dgx2 builder:
command out-dir corrected to PTPATCH-SWEEP-PTACQ, expect stage left at
PTPATCH-SWEEP — artifacts verified manually, taxonomy recorded).
Readout: one `pt_hidden_export` per worker over clean host/mod +
patched wavs; atilde legs refit on R1 pools in gen_apply form (frozen
win/L10/rel1.0 thr −4.857 reproduced exactly; posterior f5 thr −2.093).
Code `sweep_readout.py` (this dir). Raw: `sweep_readout_dgx.json`,
`sweep_readout_dgx2.json`.

**Status: PROVISIONAL** (new readout code; n=3+2 pairs).

## Headline caveat (read first)

Binary flip endpoints are mostly **undefined**: clean host (oral-twin)
target tokens already call nasal on the frozen probe in 4/5 pair-tokens
on dgx (scores +22.5/+14.1/+11.2 vs thr −4.86; neighbours −15) and
3/4 on dgx2 — the generator realises the ɐ twin nasal-like at these
positions, or the win-pooled hidden state at the twin position is
dominated by nasal context. All readings below are therefore
**continuous score deltas vs the cell's own clean condition**
(creation − clean host; abolition − clean mod). Selection bias stands:
only equal-length pairs entered (3/15 dgx, 2/15 dgx2).

## dgx TRIM25P-S11 (interpretable)

- **Creation Δprobe-frozen**: pair …000005 +7.7…+10.1 at every
  layer/α (saturates at α0.5); pair …000020 +2.4…+6.3; pair …000031
  mixed (j29 negative at α0.5, j45 ≈ inert — clean host≈mod there).
- **Abolition Δ**: α1.0 consistently negative on …000020 (−4.7…−5.0
  all layers) and …000005 at L18 (−18.8; primary −37.7, posterior
  −5.06); α0.5 smaller. Posterior abolition α1.0 reaches/below the
  clean mod→host gap on …000020 (−2.7/−2.1/−2.6 vs gap 2.15).
- **Layer profile**: no sharp localisation — effects at L6, L12, L18
  alike (L18 abolition largest on …000005; creation flat). Dose:
  creation saturates by α0.5; abolition grows α0.5→1.0.
- Integrity: all cells applied, frames = clean (124), exporter ok.

## dgx2 PTACQ-S11 (instrumentally inconclusive)

- Pair …5888 creation Δ **negative** at L6/L12 (−13.9/−13.0 α0.5),
  ≈0 at L18; abolition probe Δ strongly negative (−23…−26) but
  posterior feature is the −1e9 sentinel (unreadable, not a flip).
- Pair …4367: every patched cell frames=240 (cap) — integrity breach;
  cells excluded from interpretation.
- Verdict: replication does not confirm the dgx pattern at token
  level; alignment/posterior readability fails first. Recorded as
  INCONCLUSIVE (instrument), not as falsification of the dgx read.

## §57 answer (bounded)

On TRIM25P-S11, nasal activations are **causally efficacious in
continuous terms**: transplanting them moves probe + posterior scores
bidirectionally and dose-responsively at L6/L12/L18, while the linear
probe's clean-host false-nasal calls show decodability ≠ realised
contrast in generation. No single-site localisation at this n.
Cross-checkpoint generalisation unproven (PTACQ read inconclusive).
Larger aligned sets need an alignment method that does not select on
free-running length equality (Neon #13 to consult; fail-closed
discipline retained either way).
