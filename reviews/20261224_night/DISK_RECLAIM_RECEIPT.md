# Storage recovery on dgx1 (2026-12-24)

Problem: keeper (standalone cron) refused worker starts at 21:40Z —
free space 300 GiB under the 350 GiB line (`standalone/keeper.py`
fail-closed storage guard; guard NOT weakened or edited).

Action (registry retention practice, MODEL_REGISTRY.md: "final only;
intermediates named by a record are kept"): removed intermediate-step
`.pt` files only (all `.json` indexes, configs, logs and FINAL
checkpoints kept) from concluded control arms whose dose intermediates
are not named by any record:

- `exp/nc1/B3DONOR25-11/train/`: checkpoint_000100…002000.pt removed (5 × ~4.7G); checkpoint_004000.pt kept.
- `exp/nc1/B2B-SCHED-11/train/`: checkpoint_000100…002000.pt removed; 004000 kept.
- `exp/nc1/B1CTRL-11/train/`: checkpoint_000100/000250/000500.pt removed; 001000/002000/004000 kept (dose-named steps preserved).
- `exp/nc1/TFATTN-SMOKE/` removed (1.5G smoke dump, superseded).

Untouched (named/kept): SEQSTEP5D3AAR-S23/S11, SEQSTEP5E4AR-S23,
SEQSTEP5R1AR-S11, A0b, all SEQ62* generation dirs, TFATTN-S71B dump.

Result: free space 301G → 363G; keeper line (350) satisfied again with
margin for tonight's bounded jobs (gallery gen + M1 captures are
small-output; TFATTN-S71B-class dumps are NOT planned).

RAM safety going forward: M1 capture writes float16 per item (bounded,
one item in memory); extraction-style jobs stay disk-streamed via
cpu.sh preflight. The two historical kernel OOMs came from in-RAM
extraction (VA ~172GB) — not repeated: d4_null/pre0 stream per item.
