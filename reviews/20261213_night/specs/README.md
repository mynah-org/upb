# Queue specifications for the night of 13 December

| file | worker | block | entries | estimate |
|---|---|---|---|---|
| `spec_w1_f2.json` | 1 | Track S, block F2 (`docs/SUPERVISED_TRACK.md` section 17): French curve, `FX3`, `FX3b` | 20 | 5.3 GPU-hours |
| `spec_w2_c1b.json` | 2 | Track C, block C1 amendment (`docs/NEXT_CYCLE.md`): `PXZS3`, `PXZS4` | 48 | 5.2 GPU-hours |
Queued only after the pre-registrations are pushed and their review is reconciled (`../RECONCILIATION.md`).
Queue with `python3 experiments/nc1/entries.py SPEC | python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json`
on the worker named, after `experiments/nc1/audit_pending_outputs.py` shows that no output directory exists.
