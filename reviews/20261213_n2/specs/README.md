# Block N2 (version 2): queue specifications (13 December 2026)

Rules and predictions: `docs/SUPERVISED_TRACK.md` section 16, version 2, committed and pushed BEFORE the entries
are queued (the commit that adds this file). The training entries carry the gate of stage `R6P`; the generation
entries depend on their training entry, use EMA weights and pin the evaluator revision.
| file | worker | entries | estimate |
|---|---|---|---|
| `spec_w1_n2.json` | 1 | `K0Xb` (4,000 steps, seed 20261210) + 8 generations | 2.2 GPU-hours |
| `spec_w2_n2.json` | 2 | `K0X` (4,000 steps, seed 20261209), `A0` (2,000 steps) + 13 generations | 3.5 GPU-hours |

Not in these files, added by hand after a CPU step (section 16): the step-2,000 panels of the curve arms (only if
the weights differ from `K0L` / `K0Lb`), the parent-language panel at step 3,000 is in (`-PV`), `A0B0` (only if
rule 4 admits it). The entries sit behind the raw-against-EMA diagnostic in the same queues: its generations are
finished before these start, and its first EMA results are checked by hand before the first generation here.

Worker 1's generation entries run as `gen` (not `read`) since 13 December 07:30 UTC: see the note in
`reviews/20261213_ema/specs/README.md`.
