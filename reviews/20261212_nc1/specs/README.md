# Queue specifications written on the workers during the recovery of 12 December 2026

The specifications of three chains were written directly on a worker and queued from there; the independent review
of the recovery pointed out that `docs/STANDALONE.md` asks for them in the repository. They are copied here as they
were queued (home directories replaced by `$HOME`), with the queue entries generated from them and their times.
| file | worker | chain | rules |
|---|---|---|---|
| `spec_w2_r6s2.json` | 2 | revision-6 pilot stage 2: `AB6n`, `AB6` | `docs/OBJECTIVE_R6.md` section 5; readout 30.2, 30.4 |
| `spec_w1_k0lb.json` | 1 | `K0Lb`, second seed of plain supervision at 2,000 steps | `docs/SUPERVISED_TRACK.md` section 13.1 |
| `spec_w2_k0l_qx.json` | 2 | full q panel of `K0L` | section 13.1 |
`queued_entries_worker1.json`, `queued_entries_worker2.json`: the entries as they stood in the live queues when
this copy was made (command, dependencies, status, start and finish times, run id).
Times, from the records and not from memory: the stage-2 decision was committed locally at 21:09:35 UTC (commit
`365f8d3`) and the chain's first entry started at the time in `queued_entries_worker2.json`; that commit reached
the public repository at 21:22 UTC, AFTER the chain had started. The `K0Lb` rules were committed locally at
21:42:22 UTC and pushed later still. A local commit made before a run is a record but not a tamper-evident one:
from now on a pre-registration is pushed before its chain is queued, and the commit id is written in the
specification's `hypothesis` field.
