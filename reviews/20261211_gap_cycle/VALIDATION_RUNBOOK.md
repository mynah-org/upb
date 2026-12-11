# Validation of the gap-cycle code on the workers (prepared 2026-12-11, to run at reconnection)

Nothing below has run. The code is isolated: it is staged in its OWN directory on worker 1
(`~/fable-upb-staging/gap_cycle_20261211/`, mirror of the repository paths), never in the campaign's tree; the
pinned evaluator, checkpoints, panels and queues' existing entries are only read. PATCHED / implemented is not
VERIFIED: a finding moves only on the evidence files named here.

## Order

| # | step | where | cost | passes when | evidence file |
|---|---|---|---|---|---|
| 0 | reload the ledger; read both queues and today's results first | Mac + workers | — | — | — |
| 1 | `bash experiments/r9/next/validation/stage.sh dgx` (refuses uncommitted changes and an existing directory) | Mac → worker 1 | seconds | `SOURCES.sha256`, `REVISION` written | `gap_cycle_20261211/REVISION` |
| 2 | `bash …/validation/run_validation_cpu.sh` in tmux on worker 1 (first check what `cpu.sh` does with a script argument: the runner assumes "run this Python file with the lab's CPU environment") | worker 1 CPU | est. 20–40 min (five checkpoint loads; the memory guard applies while the GPU queue runs) | every step rc 0 | `runs/CPU/SUMMARY.json`, one log per step |
| 3 | read `shuffle_audit_eval.json`, `shuffle_audit_train.json` and the two extension reports; fill the TONIGHT cells of `NDR01_SHUFFLED_CONTROL.md` | Mac | minutes | — | the note, FINDINGS |
| 4 | add the four GPU entries (HELD): `make_validation_entries.py OUT.json`, then `qadd.py QUEUE < OUT.json` on worker 1; release in order after step 2 passed and when the campaign queue has no pending GPU work | worker 1 queue | 4 × about 0.1 GPU-h, through the budget guard | each `results.json` COMPLETE | `runs/V-BASE`, `V-PARITY`, `V-CAUSAL`, `V-EOSDUMP` |

## What each CPU step proves

- `tests`: all unit tests, including `test_intervene_torch.py` on random-weight encoders (null intervention bit-identical in three arms; only selected tokens change at `front`; component scales equal the decomposition of `front`; refusals).
- `shuf_*`: the map of the shuffled parent equals the acquisition arm's; inventories of the Kabyle training and evaluation manifests; the full audit; both corrected maps with their collision reports.
- `compat_*`: on REAL checkpoints (hybrid, flat, shuffled): the `upbn` next to the evaluator is the one the training run recorded; null and non-selecting interventions are bit-identical; each of the 12 declared specifications installs, selects tokens, stays finite and local; where the EOS head lives (raw / EMA) and its shapes.
- `derive_eos_selftest`: a head equal to the checkpoint's own gives a COMPLETE equality proof (the tool handles the real key names and dtypes). `derive_shuffle_selftest`: the derived shuffled parent with the CONSISTENT map (kept for the corrected-control proposal; never a campaign parent without a GO).
- `identity_extract`: the recogniser-side features are produced for an existing readout's generated tokens (format and coverage only; the calibration on real and copy-synthesised recordings is the next piece of work, not part of tonight's gate).

## What each GPU step proves

- `V-BASE`: reference: the pinned evaluator alone, 8 rows, contract checks all PASS.
- `V-PARITY`: the launcher with a null intervention is bit-identical to the reference (audio sha256, EOS traces, frames) → the launcher adds nothing by itself. This is the gate for every later intervened run.
- `V-CAUSAL`: three real interventions reach the generation (recordings with a selected token change) and are local (recordings without one are bit-identical); the selection counts are those of the texts.
- `V-EOSDUMP`: the dump aligns with the evaluator's traces frame by frame, and replaying the served rule on it gives the served stops → offline replay predicts free running.

## After validation (not tonight's gate; each needs its own decision)

1. Ledger: NDR-02 / 04 / 06 / 07 move to PATCHED or VERIFIED only with the evidence above; the launchers get a ledger stage of their own before any intervened readout is queued (workers hold the 260-finding ledger; the repository ledger has more: reinstall with new test evidence first).
2. Causal table (seed 1, then the two decisive interventions on seed 2): full held-out panel + plain-twin panel, about 0.15 GPU-h per intervention.
3. Plain-twin panel built on worker 1 (`build_twin_panel.py`), read for every existing arm (false alarms on enough tokens).
4. Identity calibration on real + copy-synthesised recordings; then the four-cell table on existing readouts.
5. EOS: dump (Kabyle + 7 parent languages, served guidance, raw weights), labels, bias-only versus refit on the replay split, derived checkpoint, free-running confirmation.
6. Corrected shuffled controls (CONSISTENT / SCRAMBLED), about 3 GPU-h: owner's decision with the audit table.
