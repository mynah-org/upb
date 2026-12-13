# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-13 12:20 UTC (clock of the workers). **Both workers run queued work; read "UPDATE 12:20" then "RESUME HERE".**

## INCIDENT of 14:34 UTC — RESOLVED at 15:00 UTC; both keepers LIVE and both first restarts OBSERVED (written 15:12 UTC)
- With the owner's authorisation (14:54 UTC) the legacy evaluation and the legacy retry daemon on worker 1 were
  stopped by verified process id; the legacy entry `R9-RECOVER-C-ORIG-6K` is HELD with the reason in its queue; the
  keeper's pause was lifted at 14:55 UTC.
- **Worker 1, restart after the incident**: keeper round 15:00:01 `start: next SA-n2c-K0Xc-TRAIN`; new queue worker
  pid in `keeper.log`; entry RUNNING with a live heartbeat; session `upb-standalone` alive; round 15:10 `healthy`,
  attention file gone; at 15:11 the training was at step 750 with the GPU at 95 %. `K0Xc` restarted from step 0
  (fresh, as the rule requires: nothing is resumed).
- **Worker 2, normal handoff at the time limit**: the old worker left after `SA-n2-A0B0-TRAIN` finished (2,000
  steps); keeper round 15:10:01 `start: next SA-n2-A0B0-EMA-ZX`; new pid; entry RUNNING, heartbeat live, session
  alive, GPU busy at 15:11. Its following `healthy` round (15:20) is still to be read.
- GPU idle time caused: worker 1 about 14:34-15:00 UTC (the legacy job ran 14:36-14:55 on it); worker 2 about five
  minutes around 15:05-15:10.
- **Legacy entry points disabled on BOTH workers (owner's instruction, 15:12 UTC)**; crontab backups:
  `~/upb-runtime/audit/crontab.backup.20261213T15125*Z` on each worker. Commented out: `@reboot … power_recover.sh`
  (both), `@reboot … serial_gate.py` (worker 2). **`night_keeper.sh` is KEPT, without its lane argument**: it is
  shared with the current campaign — it writes the queue snapshot and its time that the PEER's budget guard reads,
  and keeps the page-cache guard and the peer sync alive; with a lane argument it also restarted a legacy lane
  worker. Verified at the 15:20 round on both workers: `ok lanes=`, snapshot 102 s old, cache guard and peer sync
  alive, budget guard `COMPLETE` with no stale charge. NOT done: the legacy lane workers started by the reboot on
  worker 1 are idle tmux sessions (`upb-dgx1r9*`) and end by themselves; worker 2's 28 PENDING legacy entries (lanes `dgx2r9t`, `dgx2r9y`) were put on HOLD at 15:59 UTC on the
  owner's instruction — only the status changed, the previous status and the reason are recorded in each entry,
  the queue files were backed up first (`~/upb-runtime/audit/legacy_queues_backup.20261213T155942Z/`); worker 2's legacy `auto_retry.sh` is still
  running and has nothing it may retry.
- **Compute lost**: the training `K0Xc` from 14:24 to 14:34 UTC (10 min, redone from step 0); worker 1's GPU idle
  for the campaign 14:34-15:00 UTC (26 min, of which the legacy evaluation used 19 min outside the budget's
  count). The scientific plan is unchanged: every queued entry is still queued; worker 1's queue ends about 45
  minutes later than planned.
- **Cause of the reboot: unknown** (no memory, temperature or panic line before it; a power dip is the likeliest).
  Since 15:13 UTC a sampler writes one synced line per minute on each worker — `~/upb-runtime/audit/mem_util.csv`:
  time, total / used / available memory (MB), swap used, load, GPU temperature and power — so that the minute
  before a future crash is on disk. At 15:21 UTC worker 1 used 31 GB of 125 with 93 GB available while training.
- **Recovery checkpoints**: analysis and proposal in `docs/RECOVERY_CHECKPOINTS.md` (measured: a checkpoint is
  5.02 GB, 2.6 s to write with fsync; proposed: a recovery point every 5 minutes, two kept, about 1.4-2.2 %
  overhead, 15 GB per training). **Not implemented; the active trainer is unchanged.** Two independent reviews of
  the proposal are running (implementation and scientific); implementation only after them, as one trainer
  revision with the resume invariants (checklist D, items 03 / 04).

### The incident as first recorded (14:52 UTC)
- **What happened.** Worker 1 rebooted at 14:34 UTC (`who -b`; the previous boot's kernel log ends at 14:33:04 with
  nothing about memory, temperature or a panic: an abrupt stop — a power cut or a hard reset; **cause NOT
  DETERMINED**). Lost: the training `SA-n2c-K0Xc-TRAIN` at step 500 of 4,000 (no checkpoint had been saved), the
  standalone queue worker, every tmux session (eleven readout chains, the GPU sampler). Worker 2 was not affected.
- **The standalone keeper behaved as designed**: at 14:40 UTC it logged `attention` (a heartbeat said RUNNING and
  the worker was gone) and started nothing.
- **A LEGACY job took the GPU.** The reboot script of the old campaign (`@reboot … power_recover.sh` in worker 1's
  crontab) restarted the five legacy campaign lanes and the legacy retry daemon (`auto_retry.sh`), which released
  the old entry `R9-RECOVER-C-ORIG-6K` of lane `dgx1r9` (an evaluation of a checkpoint of 5 December, time limit
  4 hours, failed by time limit on 10 December). It has been running on worker 1's GPU since 14:36 UTC. It is not
  part of the current plan and its id is not counted by the budget guard (prefixes `R10`, `SA`).
  **Stopping it was attempted and REFUSED by the session's permission system (ending processes): it is the
  owner's decision.** Until decided, worker 1's standalone keeper is PAUSED (`~/upb-runtime/worker/standalone/KEEPER_STOP`)
  so that a second GPU job is not started beside it.
- **Done (non-destructive)**: `qrecover.py` put `SA-n2c-K0Xc-TRAIN` back to PENDING with the interruption recorded;
  the partial training directory was moved aside (`K0Xc.interrupted_20261213T145053Z`); the stale heartbeat was
  moved aside; the GPU sampler and the eleven readout chains were started again; three token files that were
  being written at the crash were moved aside (`*.partial_at_crash_20261213T1434Z`) so that they are scored again.
- **To resume Track S on worker 1** (after the owner's decision on the legacy job, or when it ends by itself):
  `rm ~/upb-runtime/worker/standalone/KEEPER_STOP` is NOT needed — remove the pause with
  `mv ~/upb-runtime/worker/standalone/KEEPER_STOP{,.lifted_$(date -u +%Y%m%dT%H%M%SZ)}`; the keeper's next round
  (every 10 minutes) starts the worker; observe it with the checklist of `reviews/20261213_keeper/ROUND5_LIVE_SWITCH.md`
  section 3. If the legacy job is to be stopped: its processes are `run_eval.sh` and `eval_upb_native.py` of the run
  directory `…/worker-runtime/dgx1r9/runs/R9-RECOVER-C-ORIG-6K-20261213T153609Z`; then set the entry to HELD in
  `…/queues/campaign_20261209_dgx1r9.json` (under its `.lock`) and stop `auto_retry.sh`, or it is retried.
- **To prevent a repeat**: the `@reboot` line of the old campaign and its `night_keeper.sh` cron line on worker 1
  (and their twins on worker 2) restart legacy lanes on every reboot. Removing them is the owner's decision too.
- **Anything scored on worker 1 between about 14:30 and 14:34 UTC is suspect** (partial files). Before reading
  `n2k`: check that its token files are newer than 14:50 UTC.

## LIVE STATE — the one table to trust (written 13 December 13:40 UTC from commands run on the workers; everything below it in this file is HISTORY unless the checklist points to it)
Verify before acting — on each worker: `date -u`; `python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json`;
`tail -3 ~/upb-runtime/worker/standalone/keeper_cron.log`; `nvidia-smi`; `crontab -l | grep upb-keeper`;
budget (worker 1): `cd ~/upb && . standalone/env.sh && python3 standalone/budget.py 0 /tmp/b.json; cat /tmp/b.json`.
| item | worker 1 (`dgx`, Track S) | worker 2 (`dgx2`, Track C; tonight also two Track S arms) |
|---|---|---|
| checkout (`~/upb`) | `3068d54` | `ef1cb71` (six commits later; no difference in executed code) |
| `main` of the repository | ahead of both: nothing committed after those revisions is installed (budget fixes, `$HOME` expansion, plan with `A0b-EMA`, paired tool for partial readouts, stop-trace accounting). Tools from `main` are run from an EXPORT (`git archive HEAD | ssh WORKER tar -x -C DIR` + the worker's `config/local.env`), never by pulling into `~/upb` while jobs run | same |
| STIT | `fac6630` at `~/upb-runtime/stit/current` (two newer local commits on the development machine are NOT installed) | `fac6630` |
| trainer | revision 6, stage gate `R6P`, ledger installed on 12 December (the 419-finding rebuild is not installed); revision 7 held on branch `trainer-rev7`, undeployed | same |
| evaluator / generation pin | pinned evaluator of commit `0e369e6` (sha `e1108354…`), encoder package pin `c89b99e` in every generation entry | same |
| queue worker | started by the keeper at 15:00 UTC (ends after the entry running at 23:00 UTC; the keeper restarts it) | started by the keeper at 15:10 UTC |
| keeper | LIVE since 13:52 UTC; restart observed 15:00 UTC | LIVE since 14:38 UTC; restart observed 15:10 UTC |
| running / pending at 13:40 UTC | French curve seed 1 (`SA-f2r1-FX3-*`: training done, panels running), then `K0Xb2k` panels, `K0Xc` (third curve seed) | `SA-f2w2-FX3b-TRAIN` (French seed 2), then its panels, `A0B0` (chain stage 2), `PFZS1/2` (flat-encoder holdout) |
| budget (owner, 13 December afternoon; at 15:21 UTC the guard read 100.7 h consumed) | **HARD cap 180 GPU-hours, SOFT cap 140** (authorisation file updated on both workers at 14:27 UTC, previous file kept beside it). At 14:27 UTC: **consumed 99.2 h** (the guard's figure, its 0.5 h peer margin included); **committed 24.9 h** by the queued entries' own estimates (worker 1: 44 entries, 11.3 h; worker 2: 74 entries, 13.6 h) — about 19 h by today's measured durations; **consumed + committed 124.1 h** (about 118 measured): under the soft cap. See "Budget rule" below | — |
| free disk | 833 GB | 968 GB |
| scoring chains (tmux on worker 1) | `upb-c1b-readout`, `upb-n2b-readout`, `upb-n2k-readout`, `upb-n2c-readout`, `upb-a0b0-readout`, `upb-c1f-readout`, `upb-f2-readout`; markers under `~/upb-runtime/exp/nc1/logs/<tag>.DONE|FAILED`; finished: `ema`, `n2`, `c1` | — |
| release candidate | `v0.2.0-preview.1` staged at `~/upb-runtime/releases/v0.2.0-preview.1-staging.20261213T092442Z/` (39 files, `SHA256SUMS` `4d844c2b…569e`); licence decided (weights CC BY 4.0, code MIT); clean-environment and matched-environment checks done; listening pack delivered to the owner; **only the owner's listening and approval remain; nothing is uploaded** | — |
Checkpoint identities: anchor G1 = W2-HYBRID step 8,000 `0eedf70c…29e5` (worker 1 `runs/W2-HYBRID/train/`, worker 2
`runs/FROM-PEER/W2-HYBRID/`); flat control W2-FLAT `43d28723…` (`docs/MODEL_REGISTRY.md`); release export
`0cb301cc…be06`; every arm's checkpoints under `~/upb-runtime/exp/nc1/<ARM>/train/` on the worker that trained it,
each with an index file holding its hash.
Reviewer channels (procedure: `docs/agent-workflow.md`): scientific — `agy -p "$(cat PROMPT.md)" --effort high`
(inline prompt under 150 KB, no tools); implementation, read-only enforced —
`REVIEW_MODEL='opencode/muse-ember-1.1-free#max' tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX` on a
`git archive` export. Every review of today is stored with its prompt and a reconciliation under `reviews/20261213_*/`.
Cold-start test, phase 2 (a fresh read-only agent on an export of this repository): `reviews/20261213_cold_start/PHASE2_REPORT.md`
— its first fix is this table; its other four are in checklist H.

## UPDATE 12:20 UTC, 13 December (supersedes the queue table and the release status below where they differ)
**Independent review received and reconciled, first pass**: `reviews/20261213_astra_63_upb_review/` (`REPORT.md`
unchanged; `RECONCILIATION.md`: every finding with class, evidence, affected runs, fix, tests, deployment).
- **The French curve had FAILED at dispatch** (11:58 UTC; literal `$HOME` in the donor variables of the
  specification — my error, found by the review; it failed closed in 2 s, nothing was produced; worker 1 idle for
  10 minutes). Re-rendered with absolute paths and re-queued as `SA-f2r1-*` (same design, section 17):
  `SA-f2r1-FX3-TRAIN` RUNNING since 12:08 UTC. The old `SA-f2-*` entries stay FAILED / BLOCKED as history.
- **Budget, verified live at 12:06 UTC: 94.5 of 140 GPU-hours used** (all three histories read). The budget
  wrapper's fail-open paths are fixed on `main` (`47bf5ba`) and **NOT yet on the workers** (deployed: `3068d54`).
  Rule until deployed, and always with less than 5 h of headroom: admit on one worker at a time after a live read.
- **Every new specification is rendered on its worker and its first entry watched** before the session moves on.
- Fixed on `main` today from the review: `$HOME` in environment values (tests), budget fail-closed (tests),
  stop-trace accounting (G1's replay numbers re-run: unchanged), `A0b-EMA` in the N2 plan (test), a wrong sentence
  in `FINDINGS.md`. In STIT (local commit `33b7816` on the pinned branch, not pushed, not installed): the paired
  bound on units and the attempted-population bound.
- **Owed, in order** (details in the reconciliation): expected rosters and missingness bounds for the scorer and
  the verdict tool; identity fixtures for third sounds and deletions; the French readout (the generic readout chain
  does not read French panels: use the pattern of `readout_ema.sh` lines 59-69 when `FX3` / `FX3b` generations
  exist); trainer invariants (resume, empty pool, non-finite gradients) as one reviewed revision with rev7's
  remaining items; the receipt boundary; multi-language donor admission before any G2. **Experimental arms are
  never resumed until the resume invariants exist** (no historical arm was: queue scan on both workers).
- Queues at 12:15 UTC: worker 1 — `f2r1` (20 entries; two 4,000-step French trainings of about 64 min each plus 18
  generations: about 3.5 h); worker 2 — `c1b` (`PXZS3` finishing, `PXZS4` after it: about 1.5 h). **Worker 2 has
  NO reviewed work after about 14:00 UTC**: the next Track C block depends on C1's four-seed reading.
- Readout chains on worker 1 (tmux, CPU): `upb-ema-readout`, `upb-n2-readout`, `upb-c1-readout` (scoring),
  `upb-c1b-readout` (started 12:15, waits for `PXZS3` / `PXZS4`). A0b's panels need a readout with the corrected
  plan (after deployment).
- Keeper: still dry run on both; queue workers end about 14:53 UTC — **watched activation at that boundary, and
  deployment of `main` with the test suite at the same idle moment.**
- Release candidate: unchanged since 09:27 UTC (39 files staged, `SHA256SUMS` `4d844c2b…569e`, nothing uploaded).
  Owner deliverables in the owner's download folder: the listening pack (ZIP, 83 files, verified) and the
  scientific report of 13 December (PDF; pages 1-6 checked visually, the rest not yet).

## Budget rule (owner's decision of 13 December; supersedes the 140-hour ceiling wherever it is written below)
- **Hard cap 180 GPU-hours, cumulative, everything already consumed included**: enforced by the budget guard through
  `~/fable-upb-staging/regression/upb_native_r9/audit/budget_ceiling.json` on each worker (`ceiling_h: 180`).
- **Soft cap 140**: the guard does NOT enforce it (it knows one ceiling). Rule for the coordinator: before queueing,
  compute consumed + committed (below); a block that would take the total above 140 is admitted only as a use of the
  **scientific reserve** — a follow-up motivated by a result, an independent confirmation, a discriminating
  ablation or a promising new hypothesis — and its pre-registration says so in one sentence ("reserve: …"), with
  the review and the gates unchanged. The reserve is a maximum, not a target: no experiment is added to use it.
- **Report both numbers every time**: CONSUMED = `standalone/budget.py 0 OUT.json` on a worker (`used_h`);
  COMMITTED = the sum of `UPB_STAGE_ESTIMATE_H` over the PENDING and RUNNING entries of both standalone queues
  (an upper bound: generations have taken a third to a half of their estimates, trainings about their estimate):
  ```
  python3 - <<'PY'
  import json, os, re
  q = json.load(open(os.path.expanduser("~/upb-runtime/queues/standalone.json")))
  print(round(sum(float(m.group(1)) for e in q if e.get("status") in ("PENDING", "RUNNING")
                  for m in [re.search(r"UPB_STAGE_ESTIMATE_H=([0-9.]+)", e["command"])] if m), 2))
  PY
  ```
- Under 5 hours of headroom to the HARD cap: admit on one worker at a time after a live read (the guard's peer
  margin does not cover two simultaneous admissions).

## CUMULATIVE CHECKLIST (owner's rule, 13 December: nothing assigned is dropped; update the mark and the date in place; `[x]` done and verified, `[~]` partly, `[ ]` open)
Last edited 13:00 UTC, 13 December (times in this list are commit times). Each line names where its evidence is or what the next executable action is.

**A. G1 release (`v0.2.0-preview.1`) — no upload before the owner's approval**
- [x] candidate selected by measurement, staged (39 files, `SHA256SUMS` `4d844c2b…569e`), licence CC BY 4.0 / MIT, EOS default unchanged — `releases/v0.2.0-preview.1/DECISION.md`
- [x] two release reviews reconciled — `reviews/20261213_release/RECONCILIATION.md`
- [x] reproducibility: staging self-test byte-identical in the worker's environment; clean environment from `requirements.txt` (PyPI CPU torch) installs and runs with different bytes; **matched environment (`torch 2.10.0+cu130`, numpy 2.5.4, clean venv, CPU): 3 of 3 samples byte-identical** (12:36 UTC; `DECISION.md` section 6). Open detail: whether the PyPI-build audio differs audibly (not measured); the staged card says "same package versions" without naming the build — name it at the next staging if any file changes
- [x] listening pack delivered to the owner (ZIP, 83 files, lossless, verified) — built by `/tmp/make_pack.py` on worker 1, pack kept at `~/upb-runtime/releases/UPB_G1_v0.2.0-preview.1_LISTENING_PACK/`
- [ ] the owner listens (22 samples + 5 suspected incomplete + failures) — a condition of the upload
- [x] scientific PDF of 13 December delivered and validated: all 8 pages viewed once, then rebuilt twice (the third review's row; an addendum with the afternoon's readings) with the first two pages viewed again after the last build. Known cosmetic defect: the axis labels of figure 5. Source `reviews/20261213_report/build_report.py`; rebuild it when the four-seed C1 verdict and the French curve are read
- [ ] the owner's approval of exactly the staged files → upload to the tag's directory → verify hub hashes → `docs/RELEASE_REGISTRY.md`

**B. Stopping (EOS) and completion — CPU first, no training**
- [x] offline threshold replay on G1 with per-item trace accounting (numbers unchanged) — `reviews/20261213_astra_63_upb_review/eos_replay_g1_pv.json`
- [~] formal reading of block 14.1 DONE for the Kabyle panels and the parent languages (12:25 UTC, `docs/SUPERVISED_TRACK.md` "14.1 FORMAL READING": EMA changes the reading of `K0L` — zˤ joint 108 → 86 — and the raw / EMA direction differs between seeds); raw-against-EMA phone error table for the release: done (no difference). **Open**: gated verdicts per side (`verdicts.py`), the French pairs (EMA French recognition not scored), then 14.2 (mixes) and 14.2b
- [ ] re-run the five-arm Kabyle replay (`reviews/20261213_ema/tables`) with the accounting tool
- [~] stop calibration: version 1 pre-registered (`docs/SUPERVISED_TRACK.md` 14.2e) and REFUSED AS WRITTEN by its scientific review (`reviews/20261213_st1/RECONCILIATION.md`: circular calibration, same-seed confirmation). **Open, CPU**: version 2 with an independent end-of-speech reference, the noise tail gated, a direct audit of 20-30 existing generations, an exploratory offline screen and confirmation on NEW seeds; then its review
- [ ] calibrated completion check per language in STIT (intact / clipped / silent-tail / repeated controls); the five suspected incomplete generations inspected against it

**C. Scientific readouts (a table is quoted only after `audit_entries.py` + `audit_pairs.py` say VERIFIED)**
- [~] N2: first reading done (12:30 UTC, `docs/SUPERVISED_TRACK.md` 16.1): on EMA both seeds are ACQUIRED with intact twins at 3,000 and 4,000 steps (116 / 110 and 121 / 117 of 150; real 121). second reading 12:43 UTC: q still rising at 4,000 (120 / 121 of 434; real 261), sˤ at the level of real speech, stopping not worse, **Swahili error +0.07-0.08 over the anchor at 4,000 steps in both seeds (a retention cost with steps)**. **Open**: the block's paired rules 1-3 (chain `upb-n2k-readout` for the 2,000-step panels), the paired parent-language table against the anchor
- [~] plain chain: both first stages gated ACQUIRED (`A0` 113, `A0b` 110, twins OK) → **`A0B0` queued on worker 2 (12:29 UTC) and `A0bB0` on worker 1 (13:48 UTC; readout chain `upb-a0bb0-readout`)**; earlier note for the first chain: `A0B0` admitted and queued on worker 2 at 12:29 UTC (`SA-n2-A0B0-*`; watch its first entry when it starts, after `FX3b`). `A0b` being scored (`upb-n2b-readout`); **open**: its verdict (run `verdicts.py` from an export of `main` — the worker's plan lacks `A0b-EMA` — with the control row merged as in 16.1), then its second stage on worker 1 by the same rule; `A0B0`'s readout (arms `A0B0-EMA`, `A0B01k-EMA`) and rule 5
- [~] C1: two-seed and FOUR-seed readings recorded (`docs/NEXT_CYCLE.md`): registered verdict NOT READABLE (one twin gate in `PXZS2`); under the amended parent-referenced gate OUTCOME A (zˤ joint 70 / 81 / 71 / 86 of 150; sˤ 19-24 of 57); the prospective pair `PXZS3` / `PXZS4` passes every registered gate and outcome A's thresholds. The scientific review is reconciled (`reviews/20261213_c1_four_seed/`): the amended verdict is PROVISIONAL and the pair of seeds 3-4 is a replication check, not a confirmatory verdict. **Open** (mechanical, for the implementing agent): the parent's plain-k-judged-q count on the sub-panel; parent-language recognition of `PXZS1-4`; the sˤ marked / decoded split and its strength-0 value; an auditable strength-0 generation (hash the derived weights before deleting them); **then, to pre-register** (scientific): the plain-z injection on the existing checkpoints; write out the paired token table of each seed's plain twins against the parent (`paired_weights.py`, parent = `G1-EMA`); the calibrated identity re-scoring of `PXZS1-4` (CPU; identity fixtures first) BEFORE any follow-up is chosen; then `PLAN.md` 3.5 with blocks C1-F and C1-P2. NOTE for every audit: pass the block's id prefix (`audit_entries.py OUT SINCE SA-c1b-`): the default prefixes do not cover the queues added on 13 December
- [~] F2 French curve: `FX3` (worker 1, running) and `FX3b` (worker 2, queued); readout chain written and started (`upb-f2-readout`; a read-only review of the script is running). **Open**: when `logs/f2.DONE` exists — audit, then the five-row table of section 17 from `tables/f2_paired_fr_*`, `f2_paired_pv_*` and the levels in `logs/f2_fr_*.log`; the degradation rule's minimum must be recomputed inside each bootstrap draw (independent review: owed, not in the tool)
- [ ] probes of 14.2b (`K0L-A025/050/075`, `K0X2k/3k/4k`, `K0X-AVG`) with `stit_stop_summary.py`

**D. Independent review of 13 December (Astra) — `reviews/20261213_astra_63_upb_review/RECONCILIATION.md`**
- [x] 02 literal paths (fixed, re-run watched) · [x] 01 budget fail-open (fixed on `main`) · [x] 09 trace accounting · [x] 10 findings text · [x] 08 STIT paired bound (local commit) · [x] `A0b-EMA` in the plan
- [ ] deploy `main` on both workers with the test suite (budget fix, plan) — at the keeper boundary
- [ ] 01: scan the guard records for a past admission with an empty peer history; concurrent admission near the ceiling (rule only)
- [ ] 06 expected rosters and missingness bounds (STIT `universe` → `joint_table.py`, `verdicts.py`)
- [ ] 07 identity fixtures (third sounds, deletions) at the real thresholds; STIT identity v3 for new verdicts
- [~] 03 / 04 / 05: a patch SPECIFICATION exists (`reviews/20261213_astra_63_upb_review/TRAINER_PATCH_SPEC.md`, read-only implementation review: each finding confirmed against the code with a counterexample, the minimal patch, the regression tests by name, an ordered list of eight items). **Open**: implement items 1-5 as ONE trainer revision with fail-before / pass-after tests, review, stage gate; resumes of experimental arms forbidden meanwhile; no historical run is affected on current evidence
- [ ] 05 receipt bound to the parsed bytes (`build_dose.py` assertion: item 5 of the patch specification; the STIT side — receipt built from the buffer — is a separate change)
- [ ] 12 access gate bounds · [ ] 13 ledger rebuilt and installed (419 findings) · [ ] multi-language donor admission (before G2)
- [x] Muse review of today's fixes reconciled (`RECONCILIATION.md`, last section): six findings accepted, each tied to the event it must precede (deploy, STIT push, calibration, French readout)

**E. Operations**
- [~] rolling recovery checkpoints — **owner's decision of 13 December: a compromise** (`docs/RECOVERY_CHECKPOINTS.md` section 8): first the resume invariants, save-timing instrumentation and regression tests; then an adaptive policy by expected duration (none up to 30 min; every 15 / 10 / 5 min for 30-60 / 60-120 / over 120 min, converted once into a fixed step interval), scientific checkpoints reused as recovery points, two recovery points at most, atomic writes, disk guard, cleanup after validation, no resume from an incomplete state, no selection by a person or a metric. **Started**: branch `trainer-rev8a` (pushed; commit `a3f1b55`; NOT merged, NOT deployed, `upbn/acquire3.py` untouched) holds `upbn/resume_checks.py` — the pure checks of the patch specification (resume inputs by role, tokenizer and ordered-pool digest; checkpoint index and later-checkpoint refusal; empty pools; non-finite gradient norm and state) and the cadence functions of section 8.1-8.2 — with `tests/test_resume_checks.py` (10 tests, pure Python) and `tests/test_resume_checks_torch.py` (run on a worker). **Open, in order** (section 8.5): finish trainer revision A on that branch — WIRE the checks into `upbn/acquire3.py` at the places the patch specification names (record `manifests_sha256_by_role`, `tokenizer_sha256`, `effective_pools_sha256` in the configuration; call the checks before the first write; `save()` raising on an existing file; `last_checkpoint_sha256` in the results; EMA and RNG presence refusals), add the in-process save timers, the receipt assertion in `build_dose.py`, run the two objective test suites unchanged → review → end-to-end overhead measurement → revision B (writer and policy) → resume-parity tests (CPU tensor-equal after three kill points; GPU six seeds) → queue-side recovery → deployment at an idle boundary. Nothing is deployed and no running training is touched until then
- [x] keeper: LIVE on both workers (worker 1 since 13:52 UTC, worker 2 since 14:38 UTC); **both first restarts observed** through the round-5 review's success sequence — worker 2 at its normal time limit (15:10 UTC), worker 1 after an unexplained reboot (15:00 UTC) — see the incident section. Next workers end about 23:00 UTC (worker 1) and 23:10 UTC (worker 2): the keeper restarts them unattended. Open: worker 2's `healthy` round after its restart to be read once; installed revisions unchanged (`3068d54`, `ef1cb71`)
- [ ] runner's reuse path closed (idle boundary) · [ ] GPU sampler and readout chains checked alive after the restart
- [~] overnight work — every block pre-registered, reviewed before queueing (`reviews/20261213_night/RECONCILIATION.md`, four parts), rendered on its worker, checked for literal variables / missing inputs / existing output directories, budget read live (97.8 of 140 h at 13:46 UTC):
  - **worker 1 (Track S), in queue order**: French seed 1 panels (`f2r1`), `K0Xb2k` panels, `K0Xc` (third curve seed, `n2c`), French step 3,000 (`f2c`), **block R1** (`r1`: `RM1`, `RM2`, the whole replay pool; section 18), raw curve panels (`n2r`) → about 21:00 UTC. NOT yet watched starting: `K0Xc-TRAIN`, `RM1-TRAIN` (the first training with the whole replay pool: watch memory and the first progress line)
  - **worker 2 (Track C, plus two Track S arms placed there to end sooner), in queue order**: `FX3b` (`f2w2`), `A0B0` (`n2`), flat holdout `PFZS1/2` (`c1f`; smoke passed), French step 3,000, raw curve panels, **extensions `c1x`**: flat seeds `PFZS3/4`, then the smoke and the two seeds of the second hybrid parent `PYZS1/2` (checkpoint copied from worker 1, hash `d6dd111c…` equal to its index and the registry) → about 01:30 UTC
  - mistake made and corrected at 13:46 UTC: two raw zˤ generations of `n2r` on worker 2 duplicated generations the morning's probes had already made (the directory check printed them and the queueing went on); both entries are SKIPPED with the reason in the queue, before running. The check is now a GATE in the queueing command (it aborts): use the command of `reviews/20261213_night/specs/README.md`
  - **worker 1 has no reviewed work after about 21:00 UTC**; candidates that need only a readout: the second stage of `A0b` (when `logs/n2b.DONE` exists: verdict from an export of `main` with the control row merged, then a specification like `spec_w2_n2_a0b0.json` for worker 1)
  - added 13:48-14:14 UTC: `A0bB0` (second chain's stage 2, worker 1, admitted by rule 4) and `par` (worker 2: the flat parent's and the second hybrid parent's own panels, evaluation only — the parent-referenced gate needs them BEFORE `PFZS*` / `PYZS*` tables are opened)
  - scoring chains on worker 1 (tmux `upb-<tag>-readout`, markers `logs/<tag>.DONE|FAILED`): `c1b`, `n2k`, `n2c`, `a0b0`, `a0bb0`, `c1f`, `f2` (French), `r1`, `n2r`, `c1x`, `par`; finished: `ema`, `n2`, `c1`, `n2b`. **The tables of `c1b` (seeds 3-4 of block C1) exist on worker 1 and have NOT been opened**: read them by `docs/NEXT_CYCLE.md` (registered verdict, then the amended gate; the new pair also alone) when `logs/c1b.DONE` exists and the audit says VERIFIED. NOT covered: the French step-3,000 generations (`f2c`: run `preserve_score.sh` on `FX3_fr3000@…`, `FX3b_fr3000@…`, `FX33k`, `FX3b3k`, then `paired_recognition.py`, as `readout_f2.sh` does)

**F. Trainer revision 7 — NOT deployed**
- [x] reproducible CPU command and its output: `experiments/r9/next/rev7_exclusion_evidence.py`, `reviews/20261213_rev7/evidence/` — on the Kabyle manifest in use revision 6 and revision 7 remove the SAME rows for the three exclusions used (1,218; 6,350; 5,081), no spelling is matched only by feature equality. Limits in its README (one manifest; the rule's own open cases)
- [ ] remaining review findings (mixed quantity marks, tied geminates, contradictory items)

**G. STIT**
- [~] paired bound: two local commits on the pinned branch `feature/dataset-receipt` of the STIT checkout (`33b7816`, then the redefinition asked by the implementation review: one population — units — and a worst-case value per missing side, a value range required for numeric values; 553 STIT tests pass). **Open**: `regress` does not yet pass `missing="attempted"`; push after the owner's review; install on both workers and record the new pin; UPB callers use it when a margin is first declared
- [ ] rosters / attempted-population accounting; receipts; completion calibration (items B, D)
- [ ] capability matrix updated for the day's additions

**H. Handover to Codex**
- [~] this file (resume sections), `docs/RELEASE_PROCESS.md`, the reconciliations — kept current at every milestone
- [~] cold-start phase 2 RUN (`reviews/20261213_cold_start/PHASE2_REPORT.md`). Done from it: the LIVE STATE table; one canonical pin record `docs/PINS.md` with pointers from the documents that carried older pins; the upload / tag / verify COMMANDS in `docs/RELEASE_PROCESS.md` step 9 (written, not run). **Open**: owner-blocked items split from agent items in this checklist (owner's: A listening, A approval; everything else is the coordinator's); the reviewer runbook's install and authentication steps are the user's own setup and are not in the repository by rule
- [x] cross-repository agent documentation: UPB `docs/PINS.md` + `docs/agent-workflow.md` (both reviewer channels with their exact commands); STIT `AGENTS.md` section "Coordination with UPB" (local commit on `feature/dataset-receipt`: what is pinned, what is local, what is owed); the runtime project's private notes point here

## RESUME HERE — state persisted at 09:25 UTC on 13 December, before a session limit (verified on the workers, not from memory)
**Owner's priorities for the rest of Sunday and the night (restated 13 December):** (1) finish the raw / EMA
stopping investigation, inference-time stop calibration with STIT completion and truncation checks BEFORE any new
training; (2) the best validated checkpoint as a versioned hub release candidate — proposal for approval, no
upload; (3) worker 1 = supervised evolution (languages, dose, replay, retention, generations); (4) worker 2 =
phonetic transfer and composition; (5) Muse for implementation reviews, Neon for scientific decisions and release
gates; (6) persist the trainer-rev7 feature-equivalence evidence with a reproducible CPU command, do NOT deploy
it; (7) reviewed work in the queues before they drain, scheduled on MEASURED durations; (8) complete this
handover. **No new infrastructure, orchestration or audit tooling.**

### Live queues (checked 09:22 UTC: no pending entry depends on a failed or blocked one)
| worker | running at 09:22 | pending, in order | measured-duration forecast |
|---|---|---|---|
| 1 (`dgx`) | `SA-n2-K0Xb-TRAIN` (since 08:49, ends about 09:31) | `n2` 19 (K0Xb panels, then `A0b` training + panels), `c1` 24 (`PXZS1`), `f2` 20 (`FX3`, `FX3b`: block F2, section 17 of `docs/SUPERVISED_TRACK.md`) | about 6.5 h of work → to about 16:00 UTC |
| 2 (`dgx2`) | `SA-n2-A0-EMA-QX` | `n2` 10, `mix` 3, `c1` 24 (`PXZS2`), `probe` 7, `c1b` 48 (`PXZS3`, `PXZS4`: amendment of Block C1, `docs/NEXT_CYCLE.md`) | about 7 h → to about 16:30 UTC |
Measured today: a 4,000-step Kabyle training 42 min; a 2,000-step one about 21 min; 1,000 French steps 16 min
(so 4,000 about 64 min); a panel generation 2-6 min (a third to a half of its estimate); a plain holdout chain
(`PXZS*`, 24 entries) about 1.2 h. GPU samples every 30 s: `~/upb-runtime/audit/gpu_util.csv` on each worker.
Budget: 85.1 of 140 GPU-hours at 07:21 UTC; what is queued adds about 13 measured hours over both workers.

### THE ONE MANUAL DEPENDENCY (after 13:00 CET, not before)
The queue workers were started at 06:53 UTC with an 8-hour limit: **they end about 14:53 UTC with work still
pending on both workers.** The keeper runs from cron in DRY-RUN on both (it restarts nothing). Until then nothing
needs a coordinator: entries run in order, readout chains wait in their own tmux sessions. At or before 14:53 UTC
someone must EITHER restart each queue worker by hand (`bash ~/upb/standalone/start_worker.sh` on each worker,
as done at 06:53) OR switch the keeper to live and WATCH its first restart (round-4 review: go live with
conditions, `reviews/20261213_keeper/`; it must not be left unattended before that watched handoff). A started
entry finishes; pending ones wait — nothing is lost, the GPUs idle.

### Scoring and readouts (worker 1, tmux, independent of any session)
`upb-ema-readout` (block 14.1: writes `logs/ema.DONE` or `ema.FAILED`; still scoring at 09:22), `upb-n2-readout`,
`upb-c1-readout` (wait for their arms, then score and build tables). **NOT covered by a chain yet: the 2,000-step
and probe arms of N2 / 14.2b, `A0b`, block F2 (`FX3*`), and `PXZS3` / `PXZS4`** — run
`experiments/nc1/readout_arms.sh` for them once their generations exist (usage in its header; French arms as in
the French round). Before quoting ANY table: re-run `experiments/nc1/audit_entries.py` and `audit_pairs.py` on
the worker; a result is used only if its entry is VERIFIED (`reviews/20261213_audit/AUDIT.md` section 9).

### Release candidate `v0.2.0-preview.1` — FINAL CANDIDATE STAGED, waits for the owner's listening and approval; NOT UPLOADED (09:27 UTC)
G1 = W2-HYBRID step 8,000, EMA weights (`model.safetensors` sha256 `0cb301cc…be06`). **G1 is an immutable release
and evolution anchor** (never reduced or overwritten). It is released without waiting for G2 or for composition.
**Owner's decisions of 13 December: weights CC BY 4.0, code MIT, original stop configuration stays the default
(threshold −1), no upload before the approval of the exact files.** Licence compatibility checked: foundation
CC BY 4.0 with a prohibited-use statement (carried in card and `LICENSE`), corpora CC BY 4.0 or CC0.
**Final candidate built and READ (09:26 UTC, commit `eb5df98`; log `~/upb-runtime/releases/final_rc_eb5df98.log`
on worker 1):** staging READY — 39 files, `SHA256SUMS` sha256 `4d844c2b…569e`, directory
`~/upb-runtime/releases/v0.2.0-preview.1-staging.20261213T092442Z/v0.2.0-preview.1/`; staging self-test PASS
(byte-identical sample from the staged directory). Clean-environment smoke: install from the staged
`requirements.txt` succeeded and the command line ran (63 frames, own stop) — the audio is NOT byte-identical to
the shipped sample (PyPI CPU build of torch against the worker's build): stated in the report, audible difference
not measured. Listening pack built: `~/upb-runtime/releases/v0.2.0-preview.1-listening/` (22 samples + 5
suspected incomplete + `INDEX.tsv`). Full list and hashes: section 6 of `releases/v0.2.0-preview.1/DECISION.md`.
**To finish the release:** 1. make the listening pack reachable for the owner (the existing listening lab of the
runtime project, served on the LAN — reuse it, write nothing new); 2. the owner listens and approves exactly the
39 files; 3. only then upload to the tag's own directory of `pocket-tts-upb`, verify the hub hashes against
`SHA256SUMS`, update `docs/RELEASE_REGISTRY.md` and the pointers of `docs/RELEASE_PROCESS.md`.
Claimed: automatic phone error at the recogniser's real-speech floor on cs, en, it, sw. Not claimed: hi, xh, yo
(not judged), French, Kabyle, reliable stopping, naturalness. The card states what automatic evaluation cannot
tell and which data rows were checked by metadata (7,621 FLEURS) or by file name only (3,791).

### Stopping investigation — where it stands, and the next steps (CPU first, no training)
Established today (`reviews/20261213_release/STOP_FRAMES.md`, `docs/SUPERVISED_TRACK.md` 14.1-14.2c): G1-EMA
stops better than G1-raw; the plain acquisition arms show the OPPOSITE (their EMA stops later); after a normal
stop G1 leaves 1.6 s of non-speech (real: 0.65 s); the stop frame partly follows the seed (32 % at a seed-shared
frame; earlier models 5-13 %); offline threshold replay on the parent panel: −2 → 4 of 188 at the cap and 3
predicted early stops, −4 → 0 at the cap and 13 early. Next, in order:
1. Formal reading of 14.1 when `ema.DONE` appears (rules in section 14.1), then 14.2 (mixes) and 14.2b
   (interpolation, averaged checkpoints) with `experiments/nc1/stit_stop_summary.py`.
2. **Stop calibration at inference (pre-registration OWED, then a Neon review)**: per arm and per language set,
   `experiments/nc1/eos_trace_summary.py` on existing traces (thresholds −1…−8), reporting the three stop
   numbers of 14.2c PLUS STIT completion (premature end, active speech against real) — a threshold is acceptable
   only if truncation does not rise. Thresholds can only be lowered offline; a countdown / patience rule (stop
   after N frames above a lower threshold) is the untested candidate and needs a generation run, not training.
3. Only if 2 fails: a training-side fix of the stop head (block E1 was REFUSED as written: section 14.3).

### Trainer revision 7 — NOT deployed, pinned to no stage
Branch `trainer-rev7` (local, unpushed; last reviewed commit `475543f`: exclusion by equality of the encoder's
feature vector). The last review found remaining leaks (mixed quantity marks, a tied geminate with the modifier
on one half, contradictory items): NOT fixed. **Evidence still to persist (owed, CPU only):** a committed command
that, for the manifests in use, lists every segment string whose feature vector equals an excluded segment's and
shows the rows removed by revision 6 and by revision 7 (expected for the joint holdout: the same 1,218 rows) —
the functions are in `upbn/argcheck.py` on the branch (`identity`, `same_segment`, `exclusion_sets`,
`row_exclusion`). Until it exists the feature-equality contract is asserted, not evidenced.

### Next actions, in order (owner, 13 December: keeper activation VERIFIED first, then release completion, then productive overnight work; no infrastructure)
1. Before 14:53 UTC: the manual dependency above — switch the keeper to live and watch its first restart on both workers, or restart the queue workers by hand.
2. Owner's three release decisions → final staging → upload ONLY after the approval.
3. `ema.DONE` → 14.1 formal reading; stop-calibration pre-registration + Neon review.
4. Readouts as arms finish: C1 two-seed outcome then four seeds (amended rules), N2 curve, F2 (five-row table).
5. Worker 1 next reviewed blocks (Track S): by F2's row — a consolidated G2 design at the admissible step count,
   or a French schedule block; a second language at the best dose (plan step S5). Worker 2 (Track C): the
   follow-up that C1's outcome names. Each: pre-registration pushed, Neon review, then queue.
6. rev7 evidence command; runner reuse path closed at an idle boundary; nothing else of tooling.
Reviews of the day and their reconciliations: `reviews/20261213_*/` (audit, release, night, ema, n2, trackc, e1,
keeper, rev7, readout_tools).

## START HERE (any agent: Codex, Neon, another model — the repository is the memory, not a conversation)
1. `AGENTS.md` (rules, the two tracks), this file, `FINDINGS.md` (what is established, corrected, rejected).
2. What to do next: `PLAN.md`, section "Execution plan" (ordered steps with GPU-hours, gates, branches).
3. One canonical document per subject:
   | subject | document |
   |---|---|
   | Track S — supervised model evolution (the line that produces usable models) | `docs/SUPERVISED_TRACK.md`, outcomes per dataset `docs/DATA_OUTCOMES.md` |
   | Track C — compositionality, mechanisms, corrected objectives (called "Track R" in texts before 13 December) | `docs/NEXT_CYCLE.md` (cycle NC1), `docs/OBJECTIVE_R6.md`; readout `reviews/20261211_evening/NIGHT_READOUT.md` sections 22-28 |
   | the model as a TTS, releases | **procedure and current pointers: `docs/RELEASE_PROCESS.md`** (latest public model, candidate, internal anchor, what is eligible, what the next release needs); `docs/MODEL_CAPABILITY.md`, `docs/RELEASE_REGISTRY.md`, `docs/RELEASE_POLICY.md`; candidate `releases/v0.2.0-preview.1/` with its decision report `DECISION.md` |
   | anchors, genealogy | `docs/MODEL_REGISTRY.md`, `docs/GENEALOGY_AND_RELEASE_ROADMAP.md` |
   | how to run anything | `docs/STANDALONE.md` (launchers, guards), cycle runner `experiments/nc1/run.sh` + `entries.py` |
   | findings ledger and gates | `reviews/20261210_neon_r3_audit/` (`AUDIT_LEDGER.md`, builder `build_ledger.py`) |
   | UPB / STIT / mynah-s2s | `docs/ECOSYSTEM.md` |
   | storage, budget | `docs/storage.md`; "Budget" below; `standalone/budget.py` |
   | independent reviews and dispositions | policy `docs/REVIEW_POLICY.md`, status `docs/REVIEW_STATUS.md`; `reviews/20261212_nc1/review/`, `reviews/20261212_r6_objective/`, `reviews/20261212_track_s/`, `reviews/20261213_code_review/` |
   | cold-start handover test (a fresh agent's report and the gaps it found) | `reviews/20261213_cold_start/` |
4. Workflow: an agent on the development machine, SSH to both workers (`dgx` = worker 1, `dgx2` = worker 2), the
   independent reviewers locally (`docs/agent-workflow.md`: Codex, Neon, an OpenCode model — interchangeable). No
   agent runs on the workers.

## Release line (13 December)
Latest public: `v0.1.0` (G0). **Candidate `v0.2.0-preview.1` (G1, EMA weights; evaluated preview languages cs,
en, it, sw; no French, no Kabyle) is staged on worker 1, NOT uploaded. Two independent reviews were reconciled
(`reviews/20261213_release/`). It waits for the owner: listening to the 22 samples (no human has listened),
the weights' licence, then the approval of the exact files** (`releases/v0.2.0-preview.1/DECISION.md`; staging and self-test `tools/release/stage_release.sh`).
Its main measured weakness: trailing non-speech and a stop frame that partly follows the seed
(`reviews/20261213_release/STOP_FRAMES.md`) — also a new stop measurement for Track S's gates (section 14.2c).
No Kabyle or French arm is eligible for release; the next generation (G2) is a consolidated run whose
prerequisites are listed in `docs/RELEASE_PROCESS.md`.

## Running (verify before acting: `python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json` on each worker)
**13 December, 08:37 UTC: both workers run queued work.** Queue workers were started by hand at 06:53 UTC (they
end at their 8-hour limit about 14:53 UTC). Budget at 07:21 UTC: 85.1 of 140 GPU-hours used. **Forecast,
corrected by the execution audit: generations take a third to a half of their estimate and trainings about
their estimate, so what is queued ends between about 11:00 and 12:00 UTC, not in the afternoon.** The next
reviewed chain must be in the queues before that (see "Next").
**Execution audit of the day** (`reviews/20261213_audit/AUDIT.md`; tools `experiments/nc1/audit_entries.py`,
`audit_pairs.py`, `audit_pending_outputs.py`; reviewed adversarially): at 08:34 UTC 45 completed entries and 37
raw / EMA pairs VERIFIED within a stated scope, nothing reused or failed, no training completed yet. It is re-run
when each training ends and before any table is quoted: a result is used only if its entry is VERIFIED there.
A GPU sampler writes `~/upb-runtime/audit/gpu_util.csv` on each worker since 08:21 UTC.
Added since 08:00: the step-2,000 panels of `K0X` (its weights are not bitwise those of `K0L`), the eval-only
probes of section 14.2b (worker 2), the second seed of the plain chain's first stage `A0b` (worker 1). **Block E1
(cool-down) was refused by its review and is NOT queued** (section 14.3).
| worker | chains, in queue order | specification, rules |
|---|---|---|
| 1 | `SA-ema-*` (anchor raw and EMA, `K0Lb`, `K0`, French on EMA) → `SA-n2-*`: `K0Xb` (plain, 4,000 steps, seed 2) + EMA panels → `SA-c1-*`: `PXZS1` (plain joint holdout {zˤ, sˤ}, seed 1) + panels + strength sweep | `reviews/20261213_ema/specs/`, `docs/SUPERVISED_TRACK.md` 14.1 · `reviews/20261213_n2/specs/`, section 16 · `reviews/20261213_trackc/specs/`, `docs/NEXT_CYCLE.md` "Block C1" |
| 2 | `SA-ema-*` (`K0L`, `K0b`, `AB6n`, `K0s`, `B6d` on EMA) → `SA-n2-*`: `K0X` (4,000 steps, seed 1), `A0` (stage 1 of a plain chain) + EMA panels → `SA-mix-*` (three raw / EMA mixes of `K0L`: section 14.2) → `SA-c1-*`: `PXZS2` (seed 2) | the same |

Worker-side readouts, no development machine needed (tmux sessions on worker 1; each ends with a marker under
`~/upb-runtime/exp/nc1/logs/`, `<tag>.DONE` or `<tag>.FAILED` with the reasons inside; tables under
`~/upb-runtime/exp/nc1/tables/`): `upb-ema-readout` (`experiments/nc1/readout_ema.sh`: scoring and the paired
raw / EMA tables), `upb-n2-readout` and `upb-c1-readout` (`experiments/nc1/readout_arms.sh`: joint tables and
parent-language recognition of the block's arms). They decide and queue nothing: the verdicts are read from their
tables by the rules of each block. **Not automated, to be done by whoever reads them:** the CPU weight comparison
of `K0X` / `K0Xb` at step 2,000 with `K0L` / `K0Lb` and the step-2,000 panels if they differ; the admission of
`A0B0` (section 16, rule 4); raw panels for block N2 where 14.1 flags a partner; the STIT stop readout of the
mixes (section 14.2: `experiments/nc1/stit_manifest.py`, then `stit regress`).
**What happened in the night of 12-13 December, stated plainly:** after the readouts were committed (23:46 UTC)
NOTHING was queued; both workers reached their 8-hour limit about 05:07 UTC with empty queues and both GPUs were
idle until 06:53 UTC. No blocker existed: the deployment and the raw-against-EMA step were authorised and were
deferred by the coordinator's own choice. Rule since then (`AGENTS.md`, session procedure): before a session
ends, the next reviewed and pre-registered chain is in the queues, and the readout that follows it runs on a worker.
**Deployed on both workers, 13 December 06:40-07:20 UTC** (checkout `c6aee34`): everything reviewed since the
outage — verdict tool, transfer helper, launcher guards with the default receipt, EMA generation step, the paired
readout tools — with the full test suite (809 passed on each) and a 6-step smoke on each (`SA-dep13-SMOKE`: PASS);
STIT `fac6630` is the canonical pin on both (`~/upb-runtime/stit/current`). NOT installed: the 419-finding ledger
(the installed one, 397 findings, still gates stage `R6P`: COMPLETE on both, checked by a gate dry run today).
**Keeper**: cron on both workers, from the LIVE checkout, still `--dry-run`. Fourth review: GO LIVE WITH
CONDITIONS (`reviews/20261213_keeper/RECONCILIATION.md`, round 4): fixes applied and tested on both workers (37
tests each); the switch to live is made before the natural expiry of the workers (about 14:53 UTC) and the first
start is WATCHED. Until that handoff has been seen on a worker, the keeper is not left unattended there.
**First signal of the raw-against-EMA diagnostic (PARTIAL, descriptive, not the pre-registered reading):** on the
two arms generated so far (`K0L`, `K0b`) the EMA weights give longer audio (duration ratio 1.2-1.4 against
0.9-1.06 on raw) and more generations at the frame cap on every panel (e.g. `K0L`: zˤ 11 against 0 of 146, full q
18 against 0 of 407, parent languages 20 against 9 of 188). Prediction (iii) of section 14.1 is failing. Every
stopping statement of readouts 29-35 is on raw weights; the weights a fork starts from and an export ships are EMA.
**French, paired (CPU; table `c9_french_paired_*` on worker 1, to be re-made with the corrected tool and copied
to the repository with the EMA readout):** the four one-hour arms are worse at 1,000 than at 500 steps with
intervals excluding zero (+0.020 to +0.059 per sentence); three hours are flat (−0.003) but stop worse (8 against
0 of 200 at the cap); selection against random: no advantage at 500 steps in either seed, an advantage at 1,000
in the first seed (−0.019) that the second does not repeat (+0.003).
**Track C, 13 December (CPU):** the reading of the front-normalisation probe is corrected (readout 33.1) and
variant V1 is not pursued as written. Probe P2 (readout 36, 36.1): on ten checkpoints the base of every
pharyngealised segment is linearly recoverable at the encoder's output once the shared modifier direction is
removed, held-out or seen, and the three joint-holdout encoders are equal on every mean and linear measure — yet
the swaps of readout 28.4 show that seed 2's ENCODER carries the base loss: the operative difference is not
captured by those measures. Block C1 (plain joint holdout, two seeds) is queued.
**Reviews of 13 December** (each with its reconciliation in its directory): EMA step and rules
`reviews/20261213_ema/`; block N2 `reviews/20261213_n2/` (version 1 refused by both reviewers and never run);
readout tools `reviews/20261213_readout_tools/` (two rounds); keeper round 4 `reviews/20261213_keeper/`; Track C
`reviews/20261213_trackc/` (extra high; its ranking of the backbone is rejected with the evidence of 28.4);
trainer branch `reviews/20261213_rev7/` (third pass and a verification). Three reviewer channels are in use and
interchangeable (`docs/agent-workflow.md`); the OpenCode one runs in an enforced read-only workspace.
**Branch `trainer-rev7`** (commit `bc35d41`, pinned to NO stage, nothing runs it): exclusion on the segmenter's
canonical form, unreadable rows removed instead of repaired, stop loss logged by class, pair parser and the
data-preparation module pinned; 54 pure tests, 115 torch tests on a worker's CPU; on the real Kabyle manifest no
token is unreadable and the exclusions in use remove exactly the rows of revision 6. Owed: a final independent
pass (running), a 6-step smoke at an idle boundary, the definition of a stage.
**Open on the runner** (not changed while both queues run on it): the reuse of a complete generation directory
checks the recorded weights but not the checkpoint (`reviews/20261213_readout_tools/RECONCILIATION.md`).
**Next, in order**: (1) read the EMA diagnostic by its rules when `ema.DONE` / `ema.FAILED` appears, after
re-running the audit; before the paired table is quoted, re-score one raw panel of 12 December through the
collection path and compare item by item (`reviews/20261213_e1/RECONCILIATION.md`, part B); (2) read the three
mixes (14.2) and the probes (14.2b) with the STIT stop table, and the stop-logit traces (`eos_traces.jsonl`,
CPU, not written yet); (3) from those, redesign the cool-down block (integral preserved, groups separated,
complete decision table), have it reviewed, queue it — this is what the GPUs run next and it must be ready by
about 11:30 UTC; if it is not, the idle GPU's blocker is exactly that review; (4) `K0Xb` at step 2,000: weight
comparison with `K0Lb`, then `spec_w1_n2_2k.json`; the mean of `K0X`'s three raw checkpoints (`K0X-AVG`) when its
training has ended; `A0B0` by rule 4; (5) the keeper's watched handoff at about 14:53 UTC — the queues must hold
work past it; (6) block C1 by its ordered outcomes.
**Still owed (CPU)**: stage-1 telemetry of revision 6 (30.4 item 8); alignment coverage and common-sample
comparisons (31.4 item 5); the 419-finding ledger installation; the EOS and architecture reviews reconciled point
by point (`reviews/20261213_eos/`, `reviews/20261213_architecture/`).

## What is established today (details and numbers: `FINDINGS.md`, readout sections 28-29, the documents above)
- **G1 as a TTS** (matched panel, same items, prompts, seeds and recogniser): at the real-speech floor on it, cs,
  en, sw and not worse than Mixed23 or generation 0 on any of them; hi, xh, yo, rw are UNCALIBRATED on the
  recogniser; G1 stops worst (yo 7 of 24 at the frame cap). Inference export and a standalone loader are verified
  (12 of 12 items identical to the reference evaluator). Nothing is published from G1.
- **Cycle NC1, first seed**: a first capability is acquired alone (110 of 150); after a second stage it is PARTIALLY
  retained (89; the loss is in the marking, not the base), a replay-only continuation keeps it (107), the reverse
  order keeps it (116). The second capability has NO valid evaluator (its control failed): everything about it is
  UNSUPPORTED.
- **Second seed**: the order effect is REPLICATED (reverse order ahead by 27 and 26 tokens); retention after a second
  stage is PARTIAL in both seeds; rehearsal of the first capability's rows keeps it (121).
- **The twin term damages the plain twin** (plain h: 0, 0, 1, 0 of 31 against 20-22) when its pair is trained from
  a model where the margin is not yet met AND the encoder is trained; not otherwise (correction in section 29.2).
  Trainer revision 6 (options off by default; bit-identical to revision 5 when off) holds the corrected objective;
  its pilot stage 1 is read (readout 30.1, 30.4): plain h survives, plain k does not without the anchor, and
  neither arm separates q from k better than revision 5.
- **Plain supervised Kabyle**: at 1,000 steps (`K0`, `K0b`, two seeds) the emphatics are PARTIAL (joint 85, 72
  against 100-118 with the twin term), the plain twins preserved, parent languages not degraded (`K0`); at 2,000
  steps (`K0L`, one seed) the joint rule is met (108). Stopping differs strongly between seeds and is read on raw
  weights only: not characterised (readout 31.4).
- **Weight merge of two arms** (diagnostic): not a consolidation; the full sum destroys both plain twins and degrades
  the parent languages.
- **Stopping regresses in every continuation**, with or without the twin term (6-22 of 188 at the cap against 0).
- q grows with exposure (30-46 of 110 at 1,000 steps, 44-64 at 2,000).
- In the weak holdout seed the ENCODER carries the loss of the base; a lower modifier strength restores it.
- **No plain supervised acquisition had ever been run on G1** (independent review of the strategy): `K0` and the
  French round are the first.
- Data selection (CPU): one selected hour of French covers the context TYPES of three random hours, but not their
  exposure (contexts with five or more examples: 659 against 629 and 849).

## Trainer, gates, budget
- The checkout's acquisition trainer is **revision 6** (`upbn/acquire3.py`, `objective3.py`; pinned as `v6/` on
  both workers, digest `922655d9…4055`). A gated training asks for stage **`R6P`** (`UPB_GATE_STAGE=R6P` in the
  queue entry; default `NC1` is bound to revision 5 and is refused from this checkout — by design).
- A donor set other than the Kabyle default needs a licence receipt (`UPB_DONOR_RECEIPT`), or the launcher refuses.
- Ledger: the checkout's ledger has 419 findings (D13-01 to D13-22: code reviews of 13 December, the outage, the
  STIT trees on the workers); the one INSTALLED on both workers is the earlier 397-finding file (sha256
  `9b5a4a29…97b4`) and stays so while chains run: installing the new one changes the hash every gate checks. PATCHED is
  not VERIFIED; review status per component: `docs/REVIEW_STATUS.md` (launchers: patched twice, re-review pending —
  results launched through them are valid as runs, PROVISIONAL as far as the guards' guarantees go).
- STIT: the code of this checkout needs STIT `main` @ `fac6630` (selector 5, identity 3, `stit.receipt` 1 —
  `experiments/s1/build_dose.py` imports the receipt; checked from fresh clones of both repositories on
  2026-12-12). INSTALLED on the workers and used by every result so far: worker 2 `~/upb-runtime/stit/current` =
  `66eb14b` (selector 4; all selections ran there), worker 1 = `986d853` (no consumer); historical readouts
  `ff68d3d`. The workers' pin is NOT moved while chains run; `fac6630` is installed with the next deployment.
- **Budget: ceiling 140 GPU-hours** (owner, 2026-12-12 evening; indicative 30 Track S / 24 Track R / 6 reserve).
  Guard at 21:06 UTC: 81.1 used, 58.9 remain. Read it on a worker with
  `cd ~/upb && . standalone/env.sh && python3 standalone/budget.py 0 /tmp/b.json`.
- No public model upload without the owner's approval of the exact files.

## Research anchors (never overwritten; `docs/MODEL_REGISTRY.md`)
**W2-HYBRID** (G1, primary), **W2-HYBRID-P2** (independent alternative), **W2-FLAT** (scientific control). Research
continues from DERIVED checkpoints. Finished arms are reduced to snapshots; generated audio is kept as verified FLAC.

## Open blockers (in order of weight)
1. Evaluators: no valid measure for ħ; hi, xh, yo uncalibrated on the phone recogniser (the legacy word-error
   recogniser is not wired into the standalone path); no calibrated rule for the new French sounds; no speaker
   similarity or listening evidence for G1. Reusable replacements go to STIT (`stit.identity`, `stit.select` exist).
2. Stopping: yo in G1; every continuation so far regressed stopping; the EMA restarts at a fork (ledger D12-20).
3. One seed for most of today's arms: replications are queued or planned (`PLAN.md`).
4. Release candidate `v0.2.0-preview.1`: open items in its `RELEASE.json` (listening, speaker similarity, yo
   stopping, the xh data source, the weights' licence, the owner's approval).
5. Storage: worker 1 has 920 GiB free, worker 2 1,042 GiB (owner's working target 1 TiB; the guard's thresholds are
   lower: `docs/storage.md`); retain finished arms before starting new families.
6. Old lanes on worker 2 (`dgx2r9t`, `dgx2r9y`) hold entries of abandoned plans: never start a worker on them.

## Decisions that need the owner
Any upload or release; a change of the budget ceiling; deleting anything that is not a listed scratch file; the
weights' licence; promotion of a generation (the gates of `docs/SUPERVISED_TRACK.md` section 6 are necessary, the
decision is the owner's).
