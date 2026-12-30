# Running UPB from this checkout (standalone execution; validated 2026-12-12 on both workers)

> **Pins and installed revisions: `docs/PINS.md` is the canonical record (13 December 2026). Where a revision, pin or "installed" statement below differs from it, this file is historical.**

From 2026-12-12 new UPB work is launched from the checkout `~/upb` on a worker. The campaign tree of R9 / R10
(`$R9`, hash-pinned) stays as the record of what ran; it is not edited and not needed to launch new work.

## What is where
| thing | where | note |
|---|---|---|
| code (trainer, encoder, launchers, queue tools, worker) | this checkout | `upbn/`, `standalone/`, `tools/r9/q*.py`, `runtime/cpe/` (encoder package the trainer imports), `runtime/probe/` (Kabyle probe scorer) |
| machine configuration | `config/local.env` (git-ignored; template `config/standalone.env.example`) | every path outside the checkout is named there; a missing variable is an error |
| Python environment | `~/upb-env` | made by `standalone/make_env.sh` from an existing environment by HARD LINKS: no second copy of torch / CUDA; `~/upb-env/requirements.lock` lists the 211 packages (torch 2.10.0+cu130, Python 3.12.3) |
| foundation | `~/upb-runtime/foundation/english24l/` | hard links to the hub files of `kyutai/pocket-tts` @ `db04f0e`; `SHA256SUMS` beside them |
| runtime (queues, worker state, runs, validation) | `~/upb-runtime/` | queue `queues/standalone.json`, worker runs under `worker/standalone/runs/` |
| Pocket TTS training tree, phoneme serving tree | paths in `local.env` (pinned copies kept in place) | imported by path; third-party / lab code, not vendored here |
| data, manifests, probes | `UPB_STAGE` (kept in place) | nothing is copied |
| STIT | historical: `~/stit-integration/src` (commit `ff68d3d`; every R9 / R10 readout); canonical for new work: `~/upb-runtime/stit/current` = the commit installed by `standalone/install_stit.sh COMMIT` (the current pin is named in `STATE.md`; each run that uses STIT records the commit) | the historical tree is untouched; the probe scorer still reads it (its paths are part of the pinned bytes) |

## Launching work
```
cd ~/upb && git pull --ff-only
bash standalone/start_worker.sh                      # one tmux worker on ~/upb-runtime/queues/standalone.json
python3 tools/r9/qadd.py ~/upb-runtime/queues/standalone.json < entries.json
python3 tools/r9/qstat.py ~/upb-runtime/queues/standalone.json
```
- Training: `standalone/run_train.sh RUN_DIR PARENT [acquire3 options]` (same contract as the campaign's launcher:
  admitted replay pool, donor receipt, source hashes; records the commit).
- Generation with the pinned evaluator: `standalone/run_generate.sh OUT CHECKPOINT PANEL CFG`. It materialises an
  atomic, hash-checked evaluator bundle from git history (evaluator commit `0e369e6`, sha256 `e1108354…`, beside the
  `upbn` package of `UPB_EVAL_UPBN_REV`, default `e58f996` = the encoder source recorded by the historical R9/R10
  checkpoints). For a checkpoint trained from another revision set `UPB_EVAL_UPBN_REV` to that training commit. A
  non-default evaluator additionally requires `UPB_EVAL_NATIVE_SHA256`; the evaluator's contract check remains the
  final authority. Set `UPB_GENERATE_LANGUAGES` explicitly for a panel's language; the default is the historical
  `kab` compatibility value. Bundle completion and every deployed executable hash are recorded before generation.
- An entry is a JSON object with `id`, `command`, `result_file`, `pass_statuses`, `timeout_s`, `depends`; the command
  must write a result file with a `status`. Pattern: `standalone/validation/make_entries.py` and `run.sh`.
- Bounded retention: a smoke or validation directory is cleaned with `standalone/validation/cleanup.py DIR OUT.json`
  (weights removed after their names, sizes and recorded hashes are written; logs and results stay). A training
  launcher refuses to start under `UPB_MIN_FREE_GB` (350) plus its own need.
- One GPU job per machine: do not run the standalone worker and a campaign lane with pending GPU entries at the
  same time (the campaign lanes are empty since 2026-12-12).

## Validation of 2026-12-12 (queue entries `SA-m1a-*`, `SA-m2a-*`; evidence `reviews/20261212_standalone/`)
Every step ran as a queue entry of the standalone worker, from the checkout, on BOTH machines.

| step | machine 1 | machine 2 |
|---|---|---|
| CPU unit and integration tests (`pytest tests`) | 664 passed, 2 skipped | 664 passed, 2 skipped |
| trainer initialisation + 6-step GPU acquisition from a real parent, two saves | PASS (hybrid parent) | PASS (flat parent) |
| stop at step 3, resume to 6 (checkpoint save and restore) | PASS | PASS |
| straight versus resumed, final weights (reported, not judged) | largest difference 1.2e-7 (model), 6.4e-7 (encoder) | 6.1e-7, 1.2e-6 |
| pinned evaluator on an existing campaign checkpoint, 12 panel rows | PASS | PASS |
| **parity with the previous execution path** (same checkpoint, rows, seed, guidance) | **12 of 12 audio files byte-identical** | **12 of 12 byte-identical** |
| snapshot of the smoke's final checkpoint: identity proof | every model, EMA and encoder tensor equal; names its source | same |
| **generation from the snapshot versus from the full checkpoint** | **4 of 4 byte-identical** | **4 of 4 byte-identical** |
| queue submission, dependency chain, result collection | PASS | PASS |
| smoke weights removed after validation | 5 files, 8.2 GiB | 5 files, 8.2 GiB |

Failed attempts on the way, kept in the queue records (`queue_outcomes.json`): the training launcher refused to
resume a stopped run (launcher defect, fixed); the evaluator refused the checkout's encoder for a campaign
checkpoint and the campaign's encoder for the checkout-trained smoke (correct refusals: the launcher now selects the
revision explicitly); a failed attempt's output directory blocked the repeat (now moved aside).

What this first set did not show was covered later the same day (probe scoring, budget guard and ledger gate inside
the launchers: "Execution contract" below); what is still open is listed at the end of that section.

## Agents on the workers
- Codex CLI 0.177.1 on the login PATH of both workers (`~/.local/bin/codex` → `~/agent-cli/codex/`, official release
  archives, sha256 recorded in `docs/coordinator.md`). Worker 2: logged in. Worker 1: NOT logged in — the owner runs
  `codex login --device-auth` there once. Sandbox limit on both: unprivileged user namespaces are restricted, so the
  sandboxed tool runner fails (`docs/coordinator.md`).
- Antigravity (Neon): the official installer supports ARM64 Linux (`curl -fsSL https://antigravity.google/cli/install.sh`,
  installs `~/.local/bin/agy`, verifies a sha512). Downloaded and read on worker 2 (`~/agent-cli/antigravity/install.sh`,
  sha256 `62966c07…5042`), NOT run: the owner runs `bash ~/agent-cli/antigravity/install.sh` and signs in. Until then
  the supported route is the development machine: `agy -p "$(cat PROMPT.md)" --effort high` from a checkout there
  (`docs/agent-workflow.md`), with the review bundle sanitised.

## Execution contract (enforced in the launchers; validated 2026-12-12, queue entries `SA-m1b-*`, `SA-m2b-*`)
- **Budget**: `standalone/run_train.sh` and `run_generate.sh` run `standalone/budget.py` themselves and stop without
  `UPB_STAGE_ESTIMATE_H`. The guard is the campaign's (unchanged), fed with the campaign lane and the standalone queue
  of THIS machine, the peer's lane snapshot and the peer's standalone queue fetched at that moment, and the owner's
  authorisation file; its command-line ceiling is 0, so without that file nothing runs. The ceiling and the last
  reading are in `STATE.md` ("Trainer, gates, budget"); read the live figure on a worker with
  `cd ~/upb && . standalone/env.sh && python3 standalone/budget.py 0 -` (the environment file must be sourced first:
  without it the tool stops on a missing variable). `-` is a read-only diagnostic output; launcher records still use
  an atomic JSON file under the run's guard directory.
- **Ledger gate**: a training of more than 10 steps (a fixed cap, not read from the environment) needs `UPB_GATE_STAGE`
  (the stage it is for) and `UPB_GATE_RESULT`, the output of
  `tools/r9/v3/audit_ledger.py gate` — status COMPLETE, evidence checked, made from the ledger file configured
  as `UPB_LEDGER` (same sha256), at most 24 hours old — AND for a stage whose trainer revision is the checkout's:
  the launcher compares the checkout's `upbn` files with the pinned source list of the stage's revision and refuses
  another one (ledger D12-11). **Which revision the checkout's trainer is, and which stage a gated training must
  ask for, is stated in `STATE.md`** (since 2026-12-12: revision 6, stage `R6P`, on both workers; revision 5's stage
  `NC1` is refused from this checkout by design). The cycle runner makes the gate itself (`tools/nc1/run.sh
  train`, with `UPB_GATE_STAGE` in the queue entry's `env`); by hand:
  `python3 tools/r9/v3/audit_ledger.py gate $UPB_LEDGER STAGE OUT.json --evidence-root $R9` (on machine 2 add
  `--worker w2`). The installed ledger (count and hash: `STATE.md`) is BUILT ON A NAMED COMMIT with the repository
  test evidence of that commit: later commits that do not change the tested paths do not invalidate it, so the
  ledger's commit is normally older than the checkout's HEAD. A NEW stage or finding needs: its entry in
  `build_ledger.py`, a rebuild on a commit with fresh repository test evidence
  (`tools/r9/v3/make_repo_test_evidence.py`), and the installation on both workers
  (`~/upb-runtime/ledger_install/install.sh`, `--worker w2` on machine 2). History: revision 5 reached machine 2 on
  2026-12-12 (ledger D12-13), revision 6 was deployed on both the same day.
- **Checkpoints**: without `--save-every` the training launcher keeps ONE full checkpoint, the final one. After the
  arm's evaluations: `standalone/retain.py RUN/train QUEUE... --remove-full` writes a snapshot, verifies it against
  the original, records both identities in `retention.json` (the original's hash is never replaced by the
  snapshot's) and only then removes the full checkpoint. It refuses anything outside the standalone runtime root:
  anchors, parents and campaign trees are never reduced. Smokes and validations end with `validation/cleanup.py`.
- **Scoring**: `standalone/run_score.sh GEN_DIR LABEL CFG` (conversion + the pinned probe scorer, CPU).
- **Generated audio is retained as FLAC**: after scoring (and after a listening pack, if one is built from the
  directory) `standalone/audio_to_flac.py GEN_DIR --remove-wav` — lossless, per-file verification of every integer
  sample, WAV and FLAC hashes in `flac_manifest.json`, WAV removed only after its verification; floating-point files
  are never converted. The pinned evaluator and scorer are unchanged (they write and read WAV). Checked on machine 1
  on a copy of a 12-file generation: 12 of 12 sample-identical to the untouched originals, the WAV restored from the
  FLAC is byte-identical, 2.28 → 0.72 MB; a second call and a directory outside the runtime root are refused.
- **Integrity of the hard-linked environment**: `standalone/verify_env.sh check` (48,894 files and the foundation
  hashed against the record made on 2026-12-12). A package upgrade in the environment the links came from replaces
  files and does not reach UPB's; an in-place write through the other name would, and this check shows it. Run it
  before a campaign.

| contract step | machine 1 | machine 2 |
|---|---|---|
| launchers refuse: no stage estimate (training and generation), an estimate over the ceiling, more than 10 steps without a gate, a gate result from another ledger | 5 of 5 refused, nothing created | 5 of 5 refused |
| default retention: 6-step run without a schedule | one checkpoint, the final one | same |
| `retain.py`: snapshot, proof, record, removal of the full checkpoint | equal; index hash = file hash; 1.72 → 1.36 GiB | same |
| generation from the RETAINED snapshot (the full checkpoint no longer exists) | PASS | PASS |
| existing checkpoint: audio against the previous path | 12 of 12 byte-identical | 12 of 12 byte-identical |
| **probe scoring from the checkout against the previous path's token export** | **52 of 52 tokens identical (score difference 0)** | scoring ran; comparison NOT APPLICABLE: this machine's previous export holds no per-token records and was made by another scorer revision (sha256 `51e2df00…`; ledger OWN-41). Panel readouts stay on machine 1 |
| cleanup | no weight left | no weight left |
| **training beyond the smoke bound with a REAL gate** (entries `SA-m1c-*`, evidence `reviews/20261212_standalone/gated_machine1/`): a passing gate of a revision-3 stage is refused; the gate of `NC1` is accepted (13 trainer files equal to the pinned revision-5 list); 12 steps, one checkpoint; cleanup | PASS | NOT RUN: the gate for revision 5 fails there (no deployed revision 5) |

Still not covered: a full-length (1,000-step) acquisition from the checkout — the first arm of the next cycle is that
test and is read against an existing arm of the same recipe before anything else is launched; power-cut recovery of
the standalone lane; gated training on machine 2 (see above); rolling checkpoints INSIDE the acquisition trainer (it
saves at listed steps; a long run lists them and `retain.py` prunes afterwards).

## Coordinator and provider fallback (read-only check, development machine, 2026-12-12)
`tools/coordinator/run_agent.sh --mode read-only` with a self-contained handover task (registry, the "what is
validated" section, this file): with the default providers Codex answered; with the first provider unavailable the
wrapper fell through to Antigravity (Neon), which answered. Both named the anchor candidate, its alternative and
control, the validated and unvalidated capabilities, the launch commands and an uncovered point correctly. Records:
`reviews/20261212_standalone/coordinator/`. Not shown: write mode, an unattended loop, a turn on a worker (Codex's
sandbox cannot start there; Antigravity is not installed there).

## Listening pack of the day
`tools/listening_lab/packs/day_20261212.py` → on worker 1 `$R9/listening_lab_packs/day_20261212/pack/` (same local
server as the earlier packs): 29 cases × 13 columns, 175 cells of existing audio, selected by probe class with the
failures included (rows marked by both arms, by one, by neither) on the zˤ, sˤ and q panels.

## What the launchers are not
The guards catch an honest caller's mistakes (a wrong stage, a changed trainer, a manifest without a receipt, a
finished run, an overridden option). They are **not an access control**: a caller who chooses the environment
chooses the stage name, the stage estimate and the configured paths, and a shell can call the trainer directly.
The stage and the estimate are fixed where they are reviewed — in the queue specification kept in the repository.

## Notes from the cold-start sessions (things a fresh agent tripped on)
- The workers have `grep` and `find`, not `rg`; no patch tool: write a specification locally and copy it.
- `tools/nc1/entries.py` generates PENDING entries with dependencies (they run as soon as a worker admits
  them); the older campaign generators produced HELD entries. Queue only what was specified and reviewed.
- Paths of anchors differ between the workers (`docs/MODEL_REGISTRY.md`); hash a parent before queueing.
- Queue records of cycle-runner entries say `artifact_state: UNVERIFIED`: they carry no `expect` specification.
  Read the result files; a PASS in the queue is not the evidence.

## Reading a block: the runbook (from "the marker exists" to "the verdict is recorded"; added 13 December after the cold-start tests)
For a block queued with tag `T` (the queue ids are `SA-T-…`; the tag is the `tag` field of its specification):
1. **Marker**: worker 1, `~/upb-runtime/exp/nc1/logs/T.DONE` or `T.FAILED` (written by the block's readout chain,
   tmux session `upb-T-readout`; its log: `logs/readout_T_<time>.log`; its notes: `logs/T_notes_<time>.txt`).
   `DONE` = every entry passed and every expected file exists — a statement about files, not a result. `FAILED`:
   read the reasons in the file, repair (score the missing panel with `standalone/run_score.sh GEN_DIR ARM 2`, or
   fetch it), start the chain again with the same command line (`ps` shows it while it runs; the commands used on
   13 December are in `STATE.md`'s checklist and the chains' logs).
2. **Audit first** (on the worker that ran the entries; from an export of `main` if the worker's checkout is older):
   `python3 tools/nc1/audit_entries.py ~/upb-runtime/audit/audit_T_<time>.json <SINCE_UTC> SA-T-` — pass the
   block's prefix: the default prefixes cover only the queues of the morning of 13 December. `<SINCE_UTC>`: the day
   the block was queued, e.g. `2026-12-13T06:50:00+00:00`. Use a generation or a training only if its entry is
   VERIFIED. Entries of derived weights that were removed after generation (the strength sweeps) are UNVERIFIED by
   design: say so wherever their numbers are used. For raw / EMA pairs also `tools/nc1/audit_pairs.py`.
3. **Tables**: worker 1, `~/upb-runtime/exp/nc1/tables/T_<panel>_<time>.json` (`zx`, `sx`, `hx`, `qx`: per system the
   counts `target_read`, `target_scored`, `marked`, `decoded_identity`, `marked_and_identity`, the twin counts);
   the newest `<time>` is the run to read (an earlier one may predate a restart); parent-language recognition:
   `~/upb-runtime/exp/nc1/<ARM>/preserve/recognition.json`; French: `<ARM>/<ARM>_frNNNN_preserve/recognition.json`.
   A tag may have been used by an EARLIER cycle (tables of `c1_*` dated 12 December belong to another block): go by
   the date in the file name.
4. **Gated verdicts** (joint capabilities): `python3 tools/nc1/verdicts.py PLAN.json OUT.json zx=TABLE.json`,
   with the control row the block names merged into the table when the block says so (`docs/SUPERVISED_TRACK.md`
   16.1 shows the merge). Paired tests: `paired_weights.py` (Kabyle tokens), `paired_recognition.py` (recognition,
   sentences as units; it needs STIT on the path: `PYTHONPATH=~/upb-runtime/stit/current/src`).
5. **Rules**: ONLY the block's own section in `docs/SUPERVISED_TRACK.md` or `docs/NEXT_CYCLE.md` (gates first, then
   outcomes in their written order). A gate that fails is reported as failing; a re-based gate is a second verdict
   with its label, never a replacement.
6. **Record**, in this order: the reading under the block's section (a dated subsection with the table, the verdict
   by the rules, what it does not show); the hypothesis row it touches in `PLAN.md` section 2 and the branch of
   section 3 that follows; `FINDINGS.md` when something becomes established or is corrected; the checklist line in
   `STATE.md`. Copy the tables the reading quotes into the block's review directory. Then have the reading
   reviewed (`docs/agent-workflow.md`) before the next block is pre-registered from it.
A worked example of all six steps: block C1, `docs/NEXT_CYCLE.md` ("two-seed reading", "FOUR-SEED READING") with
`reviews/20261213_c1_gate/` and `reviews/20261213_c1_four_seed/`.

## Keeper (restart of the queue worker without the development machine)

`tools/r9/qadd.py` wakes the lane keeper immediately after a successful append
when the queue has the standalone layout (`queues/<name>.json` + `worker/<name>/`):
the keeper itself still decides under all its guards, so the wake only removes
the up-to-10-minute cron-round latency when no worker is alive (measured
2026-12-30: worker expired 13:20Z on an empty queue, entries queued 13:52Z;
with the wake, start latency is seconds). Disable with `UPB_QADD_NO_WAKE=1`.
Wake failure never fails the committed append. Regression-tested in
`tests/test_qadd_wake.py`; controlled end-to-end recovery (dead-worker wake +
expiring-worker SIGTERM-renew, single worker, no lost entries) receipted in the
2026-12-30 next-phase research notes.
**Status since 13 December 2026: LIVE on both workers** (cron line `*/10 * * * * /bin/bash $HOME/upb/standalone/keeper_cron.sh # upb-keeper-standalone`, the path written out in each crontab). Switching between dry run and live = adding or removing `--dry-run` after the script name in that line (keep a copy of the crontab first). What to check after a restart, and the sign of each failure: `reviews/20261213_keeper/ROUND5_LIVE_SWITCH.md` section 3; what was observed at the first restarts and after a reboot: `reviews/20261213_keeper/RECONCILIATION.md`, last section; recovery after a reboot, step by step, as done on 13 December: `STATE.md`, incident section (run `tools/r9/qrecover.py QUEUE REASON`, move a partial training directory aside, move the stale `heartbeat.json` aside; the keeper's next round starts the worker).
`standalone/keeper.py` (rules in its header; reviews `reviews/20261213_keeper/`) starts the queue worker again when
it ended and admissible work is pending, and does nothing on any doubt. It never edits the queue, never kills and
never runs an entry. Installed per worker as ONE cron line through `standalone/keeper_cron.sh` (which sets its own
PATH, so the crontab's other jobs are untouched):
```
*/10 * * * * /bin/bash /ABSOLUTE/PATH/TO/CHECKOUT/standalone/keeper_cron.sh # upb-keeper-standalone
```
With `--dry-run` after the script name it only records what it would do. Status of the installation: `STATE.md`.
- Every command below assumes `. standalone/env.sh` was sourced in that shell (it sets `UPB_RUNTIME`).
- **If the wrapper itself cannot run** (a bad argument, `env.sh` failing, no runtime directory) it writes the reason
  to `${TMPDIR:-/tmp}/upb-keeper-cron.<user>.<name>.log` and exits 1: that file exists only after such an error.
  The output of the last start command is `$UPB_RUNTIME/worker/standalone/keeper_start.out`.
- `KEEPER_ATTENTION` stays through `start`, `wait` and `idle` rounds: only a round that finds a healthy worker
  removes it. If the queue is simply empty afterwards, remove it by hand once the cause is understood.
- **Read it**: `$UPB_RUNTIME/worker/standalone/keeper_cron.log` (one dated line per round), `keeper_decisions.jsonl`
  (every decision other than healthy / idle), `KEEPER_ATTENTION` (exists = a person must look; only a healthy
  round removes it).
- **Pause** (maintenance, a manual stop): `touch $UPB_RUNTIME/worker/standalone/KEEPER_STOP` (one queue) or
  `touch $UPB_RUNTIME/KEEPER_STOP` (the machine). It stops future STARTS only; a running worker is not touched.
  Resume: remove the file.
- **After a worker died with a job**: the keeper reports attention and starts nothing. Confirm the job is dead
  (`python3 tools/r9/qlive.py $UPB_RUNTIME/worker/standalone`), resolve the RUNNING entry
  (`tools/r9/qrecover.py` or `qstale.py`), THEN `mv $UPB_RUNTIME/worker/standalone/heartbeat.json{,.aside_$(date -u +%Y%m%dT%H%M%SZ)}`: the keeper does not clear a
  heartbeat that says RUNNING.
- **After three starts with no new completed run** it stops starting: look at `keeper.log` and the last run
  directory, fix the cause, then `mv $UPB_RUNTIME/worker/standalone/keeper_state.json{,.aside_$(date -u +%Y%m%dT%H%M%SZ)}`.
- **Uninstall**: `touch $UPB_RUNTIME/worker/standalone/KEEPER_STOP`; then
  `(crontab -l 2>/dev/null | grep -v '# upb-keeper-standalone' || true) | crontab -`; check `crontab -l`; keep
  `keeper_decisions.jsonl` and `keeper_cron.log` (they are records); remove the stop file last.
- Requirements checked on both workers: the runtime is on a local ext file system (the kernel lock table names it
  by device and inode); tmux's `remain-on-exit` is off.

## Private R&D deployment (local-only code)

Experimental implementations not in public Git (M-R2/C3/H3 and successors) deploy
by the manifest-first rsync procedure in `docs/LOCAL_ONLY_RESEARCH.md`: SHA-256
manifest before transfer, destination hash verification, receipt records source
revision + bundle digest + trainer pin + environment fingerprint, fail closed on
mismatch, no rsync `--delete` by default, never overwrite an active environment.
