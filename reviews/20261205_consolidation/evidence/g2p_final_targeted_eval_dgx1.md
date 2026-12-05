# Final G2P targeted CPU evaluation — DGX1

This is a bounded independent text-only panel against the final source identity. It does not replace the unchanged 99-row evaluation panel and makes no acoustic claim.

- source: `mynah-s2s` `8ad6138136a0fd9009a15b85072e7cf22600b9dc`
- baseline: `8ad6138^`
- runtime: `/home/gabriele/mynah-s2s/.venv-v2/bin/python`
- source archive: `/home/gabriele/fable-upb-staging/source-baselines/mynah-s2s-8ad6138`
- artifact: `/home/gabriele/fable-upb-staging/regression/g2p_final_8ad6138/targeted_cpu_eval_dgx1.json`
- artifact SHA-256: `462cfebb01ea8e0bb5cd992431f12638551e2b8e4c1e3860b789e521d7594403`

Results:

- Swahili v2 table: 38 rows, 0 plain-label changes; 5 rows gain stress only when serving requests `keep_stress=True`.
- Amharic v2 table: 269 rows, 0 plain-label changes in the table-only panel.
- Independent Amharic affected-case panel: 11 cases, one changed case: `በቤተሰብ`, baseline `bəβetəsəβ`, final `bəβetəsəb`.

Interpretation: the final patch preserves stress-free Swahili training labels and therefore cannot by itself resolve a hypothesized training-time stress defect. The Amharic postprocess change is narrow and must not be generalized to all ambiguous sixth-order cases without an independent calibrated evaluator.
