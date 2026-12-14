# Boundary counterfactual CPU diagnostic

Status: **exploratory / not a localisation result**.

The diagnostic ran read-only on `dgx2` over the saved A1 raw treatment and
counterfactual results. It compares
`A1-full-readout-506c7da/results.json` with
`A1-boundary-counterfactual-20261214/results.json`, using the original A1
manifest for event strata and the counterfactual manifest to identify the
single unchanged event-bearing sentinel.

Machine-readable receipt:
`dgx2:~/upb-runtime/exp/prosody/A1-boundary-counterfactual-20261214/causal_cpu_diagnostic.json`
SHA-256:
`8697deff6bb0e85caa31e91dcb589572c208dcc870372ada785a9dcca94d0a8b`.

## Result

- The excluded sentinel is `cs__10360961202165515166`.
- The remaining event-bearing sample is 78 rows: 11 lengthened, 11
  shortened, and 56 unchanged in result duration; quantiles of
  `counterfactual - treatment` duration are min `-0.80 s`, Q1 `0`, median `0`,
  Q3 `0`, max `+4.40 s`.
- By language, event-row counts are cs 10, en 19, hi 15, sw 2, xh 12 and yo
  20. The zero-difference counts are respectively 5, 15, 12, 2, 6 and 16.
- The `major` stratum is present in all 78 rows because the terminal major
  boundary is retained in the typed sequence; it is therefore not a mutually
  exclusive class. The `minor` stratum has 17 rows: 4 lengthened, 6 shortened
  and 7 unchanged, with quantiles min `-0.72 s`, Q1 `-0.24 s`, median `0`, Q3
  `0`, max `+4.40 s`.

No pre/post-boundary waveform localisation was claimed. The receipts expose
typed event slots but no verified frame/time alignment for a boundary
timestamp, so a temporal-onset test would otherwise invent a mapping. STIT's
three abstained flag rows remain missing-sample bounds; they were not imputed.
This confirms heterogeneous, sparse timing changes but does not distinguish
boundary semantics from EOS or generic conditioning effects.
