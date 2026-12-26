# Georgian (ka) dose-screen queue recovery — 2026-12-26 night

Three independent defects blocked the KAEG generation chain. Training
products themselves were complete in all cases; no retraining was
needed or performed for recovery.

## Defect 1 — verdict expect snapshot (TRAIN2, FS02)

- `SA-E1-DGX-KAEJ1-TRAIN2` first run completed rc0 on disk
  (`KAEJ1-S23/train/results.json` COMPLETE, checkpoints 100/250/500/1000),
  but the queue verdict was INCONCLUSIVE: the run-dir `expect.json`
  snapshot copied from the D3a entry pointed at D3a outputs.
- The deterministic retry then failed instantly: `run.sh` refuses to
  reuse a finished run dir ("holds a finished or stopped run").
  Retry history was also exhausted (2 prior retries).
- `SA-E1-DGX-KAEJ1FS02-TRAIN` had the same expect-snapshot defect
  (INCONCLUSIVE verdict, artifacts COMPLETE on disk).

Recovery: verify-only entries `SA-E1-DGX-KAEJ1-VERIFY1` and
`SA-E1-DGX-KAEJ1FS0-VERIFY1` (no-op producer; expect stages check the
existing training `results.json` COMPLETE + 4 checkpoints), KAEG*
redepended from TRAIN2 to VERIFY1 and KAEGFS0* from FS02-TRAIN to
VERIFY-FS0 via the sanctioned `qretry --override-verdict` +
`qredepend` tools (dependencies and reasons recorded in entry
histories; queue backed up to `standalone.json.bak-20261226T004821Z`
before the panel surgery).

First VERIFY attempt failed WORKER_EXCEPTION with empty run dirs:
the embedded python snippet used single braces, but the worker
applies `str.format` to commands (all KAEG commands double their
literal braces). Fixed by `ka_verify_fix.py` (braces doubled,
command_history appended) and retried.

## Defect 2 — generation panel prompt == target recording

`ka_dev.jsonl` sets `prompt_audio == audio` on all 389 rows. The
evaluator exposure contract skips such rows, so every KAEGFS0 entry
failed in seconds with `CONTRACT_VIOLATION: no admissible rows
(prompt_is_target_recording: 100)`. KAEG entries were BLOCKED behind
the TRAIN2 verdict and would have failed identically once unblocked.

Recovery: `ka_panel_build.py` rotates each prompt to a different
utterance of the same pseudo-speaker (offset 37, deterministic);
`ka_panel.jsonl` + receipt in `staging-ka1/` (single pseudo-speaker
`female_dev` — panel voice diversity = 1, recorded as a limitation).
`ka_queue_surgery.py` rewrote the panel path in the 9 KAEG/KAEGFS0
entry commands under the queue flock.

## Defect 3 — dependency acceptance

KAEGFS0 entries ran (and failed on defect 2) because INCONCLUSIVE
was treated as a satisfied dependency by the worker; KAEG entries
instead went BLOCKED on the FAILED TRAIN2. After redepend, both
chains hang off the VERIFY entries whose expect stages certify the
on-disk training artifacts.

## State after recovery (to be updated with verdicts)

- TRAIN2 / FS02 entries: terminal (FAILED / INCONCLUSIVE) with
  complete artifacts; superseded for dependency purposes by the
  VERIFY entries. No checkpoint was regenerated or overwritten.
- KAEG-PARENT/D100/D250/D500/D1000 and KAEGFS0-D100..D1000:
  PENDING behind their VERIFY entries, commands on `ka_panel.jsonl`.
- Readout (ka_readout.py vs frozen domain probes, lab+vel primary)
  follows generations per dose.
