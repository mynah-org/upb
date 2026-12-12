# Campaign (R9 / R10) intermediate checkpoints removed, 2026-12-12 09:41-09:48 UTC (both lanes empty)

| machine | files | GiB removed | free before | free after |
|---|---|---|---|---|
| 2 | 41 | 117.1 | 731.8 | **848.9** |
| 1 | 53 | 150.5 | 626.3 | **776.7** |

What was removed: checkpoints of steps BEFORE the last one (0 / 250 / 500, smoke steps 2-3) of finished acquisition
arms and smokes of 9-11 December, each verified individually: single name, unchanged since the dependency manifest,
its run's last checkpoint present, whole, newest and with its index file, named by NO record outside its run (no
evaluation, result file, queue entry, script or listening pack) and by no pending, running or held queue entry.

What was kept, by rule: every final checkpoint in full; every parent and long run whole (`W1-*`, `W2*`, `W3*`,
`FROM-PEER`, the gap-cycle parents, the relocated tree): their trajectories are not reproducible without a rerun;
every intermediate that an evaluation or a queue record names (31 files / 97 GiB on machine 2, more on machine 1):
those are the checkpoints findings were read from; 13 + 5 files named by held December entries; everything under
`_moved_aside`.

Note on the dependency manifest: it left most of these runs whole as "unknown" because their step-0 checkpoint is
smaller than the others (it is written before the optimizer state exists) and the manifest treats a short checkpoint
as a possible crash. The allowlist builder verifies that case run by run (`--step0-runs`: only step 0 is short, the
highest step is whole and newest and has its index) instead of trusting sizes in general.

Evidence: `manual_machine1_campaign/`, `manual_machine2_campaign/` (allowlist, skipped files with reasons, sha256 of
every removed file written before its removal).
