# Block C1: queue specifications (13 December 2026)

Rules, gates, outcomes and predictions: `docs/NEXT_CYCLE.md`, "Block C1", committed and pushed BEFORE the entries
are queued (the commit that adds this file), after a verification pass (`../MUSE_VERIFY.md`: GO WITH FIXES; its
pre-queue audit was run on both workers and is recorded in the section; its rule amendments are in the section).
| file | worker | entries | estimate |
|---|---|---|---|
| `spec_w1_c1.json` | 1 | `PXZS1` (seed 20261209): training, 3 panels + parent languages at 2,000 steps, 2 panels at 1,000, strength sweep (5 derived files, each removed after its generation), zˤ panel on EMA | 2.6 GPU-hours |
| `spec_w2_c1.json` | 2 | `PXZS2` (seed 20261210): the same | 2.6 GPU-hours |
Every generation is step `gen`; scoring and tables are made on worker 1 by `experiments/nc1/readout_arms.sh`.
