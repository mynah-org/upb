You are an independent reviewer (role: Neon, high effort). Subject: the RECOVERY after an unplanned reboot of the coordinating development machine during a two-machine GPU research campaign, and the integrity of what was done in the hours after it. You did not take part. Assume the recovery is wrong somewhere until the evidence shows otherwise.

What happened (from the machines' own files): the coordinator rebooted at about 18:39 UTC. The two GPU workers kept running their queues. Recovery started at 21:06 UTC by a new agent session that had only the repository. Since then that session: restarted worker 1's queue worker on its existing queue; read a finished collection and wrote readout section 30; queued a pre-registered conditional stage (stage 2 of a pilot) on worker 2; started worker-side readout chains (shell scripts in tmux, included below); re-ran an interrupted review; committed and pushed; wrote a keeper (under separate review); rewrote a transfer helper; ran a retrospective checksum comparison (script below; result: 56 directories compared, 56 identical, 39 exist on one machine only); found that the two workers hold different STIT trees and judged it harmless (ledger entry D13-10 below); read a second collection, wrote section 31, pre-registered and queued a replication arm; corrected section 30 after a scientific review (30.4).

Local commits of the recovery session, oldest last (clock is UTC+1):
aae54f0 22:42 Add readout section 31 and pre-register the second seed of the long plain arm
129a8e0 22:41 Bring the findings in line with the corrected reading of the revision-6 pilot
57fc546 22:41 Correct readout sections 30.1-30.3 after an independent scientific review
52ed102 22:40 Rewrite the keeper after its independent review and add the review ledger entries
e145331 22:28 Check the receipt's language on its own and the donor guard before the gate
9aec756 22:27 Verify peer transfers by per-file checksums and add a queue worker keeper
759c203 22:19 Record the third independent review of the launchers and its dispositions
ef0892a 22:13 Add the prompt of the cold-start handover test, phase 2
84a7c38 22:13 Add the findings of readout sections 28-30
e70fb04 22:13 Correct the timestamp of the state update
9bb0611 22:13 Record the coordinator outage and update the state after recovery
21fc674 22:09 Correct the sub-panel column of readout section 30.1
365f8d3 22:09 Add readout section 30: revision-6 pilot stage 1 and the second seed of K0

Questions. Be concrete: name the file, the sentence or the line, and the scenario.
1. Recovery correctness: is there any action above that could have duplicated a job, overwritten an artifact, skewed the GPU-hour accounting, or changed a pre-registered comparison? Look especially at (a) restarting a queue worker with entries PENDING after the previous worker ended at its runtime limit, (b) queueing stage 2 and the replication arm from specifications written on the workers and not stored in the repository, (c) the worker-side scripts: races between wait_c7.sh and wait_c8.sh, what happens if a queue entry they wait for never reaches a final status, if the peer is unreachable for an hour, if a collection step fails (do they still write a DONE marker? is a failed step distinguishable from a finished one?), re-scoring an arm twice, name collisions of output files.
2. Evidence chain: for each number written in sections 30, 30.4 and 31, is the source table committed, and is anything stated that the committed tables cannot support? Is a decision recorded BEFORE its run in every case (compare the commit list with the queue times given in the state file and the resilience record)? The pre-registration commits were pushed to the public repository only after stage 2 had started: does that weaken them, and what would make a pre-registration tamper-evident here at low cost?
3. The STIT discrepancy (D13-10): is "harmless" demonstrated or only argued? What exactly would have to be hashed and recorded per scoring run to make the question unaskable next time? Is a third explanation missed (e.g. an editable install elsewhere on the import path, a different interpreter environment between machines, PYTHONPATH order)?
4. The retrospective transfer check: what does "56 identical" prove and not prove (directories that exist on one machine only; the scorer's own outputs; files changed on BOTH sides after the transfer; retention converting audio to FLAC on one side later)? Read the script for errors that could produce a false "identical" (e.g. a failing find or ssh yielding equal empty digests on both sides, the exclusion of one file name).
5. What was NOT checked after the crash and should have been: list concrete integrity risks still open (partially written files in the checkout at the moment of the reboot, the git object store, files synced to the workers shortly before, review outputs, the ledger file versus the installed one, clock differences between machines and their effect on run ids and on 'at most 24 hours old' gates, cron jobs on the workers the session did not know about).
6. STATE.md as it stands: what in it is stale or contradicts the other documents below?
7. Rank the five most important remaining risks with a minimal action for each (CPU-only, no new framework).

Give a table (item, status OK / DEFECT / RISK / NOT VERIFIABLE FROM THE BUNDLE, severity, evidence, minimal action).

===== FILE reviews/20261213_coordinator_outage/RESILIENCE.md =====
# Coordinator outage of 12 December 2026: what happened, what survived, what to remove

The development machine (the coordinator: agent session, SSH connections, reviewer calls, notification waiters)
rebooted without warning at about 18:39 UTC. Recovery started at 21:06 UTC from the repository alone
(`AGENTS.md` → `STATE.md` → `PLAN.md`), then the two workers were inspected directly. No command of the lost
session was replayed.

## Timeline (UTC; from the workers' queue files and logs)
| time | event |
|---|---|
| 18:15 | last `STATE.md` update, committed and pushed |
| 18:33 | third independent review started locally (prompt stored, answer empty) |
| ~18:39 | coordinator reboot |
| 18:40 | worker 2 finishes its whole queue (`K0L` with panels): idle from here |
| 18:45-18:47 | collection `c5` finishes on worker 1 (tmux on the worker), verdict file written |
| 19:15 | worker 1's queue worker ends at its 8-hour runtime limit after `FR1b-GEN-FR1000`; 6 entries stay PENDING |
| 21:07 | recovery: worker 1's queue worker restarted on the same queue (nothing re-run) |
| 21:10 | worker 2: revision-6 stage 2 queued (14 entries) after the stage-1 readout was written and committed |

## What survived without any help
- **Every GPU job and both queues.** No entry was lost, duplicated or left RUNNING-stale; 6 entries completed on
  the two workers after the reboot. Queue state, run directories, gates, budget records are on the workers.
- **Worker-side CPU chains in tmux** (`collect.sh` for `c5`): finished and wrote their tables.
- **The budget guard**: read on a worker at 21:06, 81.1 of 140 GPU-hours used; no orphan start records.
- **Everything committed and pushed**: plan of the night and of Sunday, review policy, handover reading order,
  cold-start report and disposition. The repository was sufficient to resume: no fact had to be asked.
- **Files on disk but not committed**: the third review's prompt, a release pre-publication check with its tests.
- Pins: ledger hash identical on both workers and in the checkout; trainer revision and evaluator bundles in place.

## What needed manual recovery
| item | cause | cost |
|---|---|---|
| worker 1 idle from 19:15 to 21:07 with 6 PENDING entries | the standalone queue worker has an 8-hour runtime limit and NO keeper (the old campaign lane has one, as a cron job on the worker); independent of the outage, but nobody was there to restart it | 1.9 GPU-hours of idle time |
| worker 2 idle from 18:40 to 21:10 | its next chain is conditional on a readout that only the coordinator session performs (read tables → apply the written rule → write the section → queue) | 2.5 GPU-hours of idle time |
| readouts of `K0s`, `K0L`, the French arms not started | each collection was launched by hand from the coordinator after its GPU chain | delay only |
| third independent review | a local process of the coordinator; died with it | re-run from the stored prompt |
| decision context of the last 25 minutes | lived in the conversation only (what was about to be done with the uncommitted files) | reconstructed from the files; anything said only in conversation after 18:15 is NOT recoverable |

## Remaining dependencies on the development machine, in order of what they cost
1. **Conditional continuation is a human-in-the-loop step.** A pre-registered rule ("stage 2 only if rules 1 and 3
   are met in one arm") is evaluated by the coordinator. Proposal: a worker-side decision step — a small script
   that reads the collection's tables, applies the rule as written in the plan file (machine-readable thresholds
   beside the prose), writes the verdict and releases the HELD chain or leaves it held. High-risk component: it
   needs tests and an independent review before it may release anything (`docs/REVIEW_POLICY.md`).
2. **No keeper for the standalone queue worker.** Proposal: a keeper on each worker (cron, every 10 minutes,
   `standalone/start_worker.sh` is already idempotent), after checking how a restarted worker treats an entry left
   RUNNING by a dead one.
3. **Collections and scoring are started by hand.** Done tonight as a worker-side chain
   (`$UPB_RUNTIME/exp/nc1/logs/wait_c7.sh`: waits on the queues, scores, writes DONE files). Proposal: make the
   readout a queue entry of the chain itself (CPU step with dependencies) instead of a side script.
4. **Independent reviews run only locally** (the reviewer's client is on the development machine). Acceptable:
   reviews are not time-critical; the stored-prompt convention made the re-run a single command. Keep writing the
   prompt to disk BEFORE the call.
5. **Notifications to the owner** originate from the coordinator session. With it down nothing reports. Proposal:
   a worker-side heartbeat that says "queue idle with PENDING entries" or "worker not running" through a channel
   that does not pass through the development machine.
6. **Result tables reach the repository through the coordinator** (copied and committed there). Until then they
   exist on one worker only. Proposal: collections also write to the peer.
7. **`STATE.md` is updated by the coordinator session at milestones**, so it was 25 minutes stale; the workers'
   queues were the truth, as the file itself says ("verify before acting"). No change proposed.

## What worked as designed and should stay
The repository as the only memory (`STATE.md` "START HERE"); rules written before runs, so a new session could
judge a finished arm without the session that launched it; queue entries with dependencies; fail-closed gates;
tmux on the workers for anything long; prompts and answers of reviews stored as files.

===== FILE STATE.md =====
# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 21:15 UTC. **Both workers are running queued work** (standalone queues, entries `SA-nc1-*`).

## START HERE (any agent: Codex, Neon, another model — the repository is the memory, not a conversation)
1. `AGENTS.md` (rules, the two tracks), this file, `FINDINGS.md` (what is established, corrected, rejected).
2. What to do next: `PLAN.md`, section "Execution plan" (ordered steps with GPU-hours, gates, branches).
3. One canonical document per subject:
   | subject | document |
   |---|---|
   | Track S — supervised model evolution (the line that produces usable models) | `docs/SUPERVISED_TRACK.md`, outcomes per dataset `docs/DATA_OUTCOMES.md` |
   | Track R — compositionality, mechanisms, corrected objectives | `docs/NEXT_CYCLE.md` (cycle NC1), `docs/OBJECTIVE_R6.md`; readout `reviews/20261211_evening/NIGHT_READOUT.md` sections 22-28 |
   | the model as a TTS, releases | `docs/MODEL_CAPABILITY.md`, `docs/RELEASE_REGISTRY.md`, `docs/RELEASE_POLICY.md`, candidate `releases/v0.2.0-preview.1/` |
   | anchors, genealogy | `docs/MODEL_REGISTRY.md`, `docs/GENEALOGY_AND_RELEASE_ROADMAP.md` |
   | how to run anything | `docs/STANDALONE.md` (launchers, guards), cycle runner `experiments/nc1/run.sh` + `entries.py` |
   | findings ledger and gates | `reviews/20261210_neon_r3_audit/` (`AUDIT_LEDGER.md`, builder `build_ledger.py`) |
   | UPB / STIT / mynah-s2s | `docs/ECOSYSTEM.md` |
   | storage, budget | `docs/storage.md`; "Budget" below; `standalone/budget.py` |
   | independent reviews and dispositions | policy `docs/REVIEW_POLICY.md`, status `docs/REVIEW_STATUS.md`; `reviews/20261212_nc1/review/`, `reviews/20261212_r6_objective/`, `reviews/20261212_track_s/`, `reviews/20261213_code_review/` |
   | cold-start handover test (a fresh agent's report and the gaps it found) | `reviews/20261213_cold_start/` |
4. Workflow: an agent on the development machine, SSH to both workers (`dgx` = worker 1, `dgx2` = worker 2), the
   independent reviewer through `agy -p "$(cat PROMPT.md)" --effort high` locally. No agent runs on the workers.

## Running (verify before acting: `python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json` on each worker)
The development machine rebooted at about 18:39 UTC; recovery at 21:06 UTC found both queues intact (record and
remaining dependencies: `reviews/20261213_coordinator_outage/RESILIENCE.md`).
| worker | chain (in order) | rules |
|---|---|---|
| 1 | Track S: French second seed — `FR1b` (French panel at 500 steps, preservation), then `FP1b` (training, both panels, preservation). The queue worker had stopped at its 8-hour limit at 19:15 UTC and was restarted at 21:07 | `docs/SUPERVISED_TRACK.md` section 11 |
| 2 | Track R: revision-6 pilot stage 2 — `AB6n`, `AB6` (smokes, two gated trainings, zˤ / sˤ / ħ / full q panels, preservation); queued 21:10 UTC | `docs/OBJECTIVE_R6.md` section 5, readout section 30.2 |
CPU readouts run on worker 1 without the development machine: tmux `upb-nc1-c6` (collection `c6`: `K0s`, `K0L`),
then tmux `upb-nc1-c7` (`$UPB_RUNTIME/exp/nc1/logs/wait_c7.sh`): French panels → `logs/fr_r1.log`, preservation →
`logs/preserve_pv3.log`, marker `c7a.DONE`; after `FP1b`: `fr_r2.log`, `preserve_pv4.log`, `c7b.DONE`; after the
peer's `AB6` chain: collection `c7` (A, B, AB, `B6d`, `AB6n`, `AB6`), `preserve_pv5.log`, `c7c.DONE`.
**READ and written**: everything up to readout section 29, and section 30 (revision-6 stage 1: plain h preserved
in both arms, q acquired in `B6d` only, plain k judged q in both arms above the bar; `K0b`: PARTIAL replicated,
twins preserved, the heavy stopping regression of `K0` not replicated).
**Not yet read** (in order): (1) `c6` → `K0s`, `K0L` by `docs/SUPERVISED_TRACK.md` sections 12-13; (2) the French
round by section 11 (floor 0.178: French is CALIBRATED; `FS0` at 1,000 steps 0.367), then `docs/DATA_OUTCOMES.md`
and the decision on S3 / S4 of `PLAN.md`; (3) stage 2 by the rules of section 5; (4) `FINDINGS.md` for sections
29-30; (5) ledger entries for the code-review findings of 13 December, rebuild and install; (6) the third
independent review of the launchers (`reviews/20261213_code_review/NEON_THIRD.md`, re-run after the outage) and
its reconciliation; (7) retention of finished arms; (8) cold-start phase 2 on a worker whose queue is idle.
Not committed in the checkout: `tools/release/prepublish_check.py` with its tests (41 pass; not reviewed, not used).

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
  its pilot stage 1 has run, its readout is NOT yet read.
- **Plain supervised Kabyle (`K0`, one seed)**: base of the new sounds acquired, plain twins PRESERVED, marking lower
  than with the twin term (joint 85 against 112: PARTIAL), parent languages not degraded, stopping much worse.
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
- Ledger: 397 findings, installed on both workers (sha256 `9b5a4a29…97b4`), built on commit `ce731b2` (older than
  HEAD by design: `docs/STANDALONE.md`). It does NOT yet hold the code-review findings of 13 December. PATCHED is
  not VERIFIED; review status per component: `docs/REVIEW_STATUS.md` (launchers: patched twice, re-review pending —
  results launched through them are valid as runs, PROVISIONAL as far as the guards' guarantees go).
- STIT used by UPB today: `main` @ `66eb14b` (selector 4, identity 3), installed on worker 2 as
  `~/upb-runtime/stit/current`; historical readouts `ff68d3d`.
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

===== readout sections 30-31 =====
## 30. Revision-6 pilot, stage 1 (`B6d`, `B6`), and the second seed of `K0` (`K0b`) (collection c5, 18:45 UTC; read 21:20 UTC after a coordinator outage)
Tables: `reviews/20261212_nc1/tables/c5_*`. Rules: `docs/OBJECTIVE_R6.md` section 5 (stage 1),
`docs/SUPERVISED_TRACK.md` section 9 (`K0`). One seed per pilot arm. The collection ran on worker 1 without the
development machine; the numbers below are read from its tables, unchanged.

### 30.1 Stage 1 of the pilot (full q panel: 434 q tokens, 73 plain k; ħ sub-panel: 31 plain h)
| | plain h decoded h (of 31) | plain k decoded k / ɡ (of 73) | q judged q, full panel | q judged q, sub-panel (110) | plain k judged q (of 73) | at the cap zˤ / ħ / q panels |
|---|---|---|---|---|---|---|
| real speech | 22 | 47 / 2 | 0.965 | 0.982 | 4 | — |
| parent | 17 | 60 / 0 | 0.030 | 0.018 | 3 | — |
| B-only, revision 5 | 0 | 17 / 25 | 0.415 | 0.418 | 2 | 0 / 0 / 0 |
| `B6d` (twin detached, local frames) | **20** | **39** / 0 | **0.724** | 0.700 | **29** | 0 / 0 / 0 |
| `B6` (`B6d` + twin anchor) | **23** | **58** / 0 | **0.316** | 0.309 | 7 | 0 / 0 / 2 |
By the rules written before the run:
1. Plain h preserved (≥ 12): **`B6d` PRESERVED (20), `B6` PRESERVED (23)**; revision 5 had 0.
2. Plain k preserved (k ≥ 45, ɡ ≤ 8): `B6d` **NOT met** (k 39; ɡ 0 — the loss is not the old k→ɡ shift: 5 of the
   73 decode as q, 5 as t, 12 deleted); `B6` **PRESERVED** (58 / 0).
3. Acquisition not lost (q judged q ≥ 0.32): `B6d` **MET, 0.724** — above B-only (0.415); `B6` **NOT met, 0.316**
   (137 of 434; the bar is 139) and above the 0.15 floor: lower acquisition, not none.
4. Twin false alarm (plain k judged q ≤ 4): **FAILED in both arms** — `B6d` 29 of 73, `B6` 7 of 73 (real speech
   itself reads 4, the parent 3: the bar sits at the real-speech level and is kept as written).
5. `B6` against `B6d`: the anchor restores plain k (58 against 39) and removes most of the false alarm (7 against
   29), and costs more than half of the acquisition (0.316 against 0.724).
Predictions: (i) `B6d` already preserves plain h and k — HELD for h, FAILED for k; (ii) q lower than B-only in both
arms but above 0.15 — FAILED for `B6d` (higher), HELD for `B6`; (iii) `B6` preserves at least as much and acquires
no better — HELD.
Reading (one seed; MEASURED for the counts, HYPOTHESIS for the mechanism): removing the repulsive gradient ends the
collapse of the plain twin (h 0 → 20) and does not cost acquisition; without any repulsion the new segment
generalises onto its plain twin instead (k judged q 29 of 73), the mirror image of the revision-5 defect. The local
anchor trades that leak against acquisition. Neither arm meets all four rules.
The pre-registered fallback (teacher-capped contrast) has its trigger written for "twin preserved but q lost":
that is `B6`'s case by 2 tokens, and not `B6d`'s. It is NOT started tonight: it needs a trainer change, tests and a
focused independent review first (`PLAN.md`, R3).

### 30.2 Stage 2 is released, on the `B6d` recipe (decision recorded before the run)
Condition written in section 5: stage 1 meets rules 1 and 3 in at least one arm — met by `B6d` only. "The better
stage-1 recipe" is therefore `B6d`'s (`--twin-detach --twin-frame-frac 0.25`, no anchor): it is the only arm in
which the second stage demonstrably happens (the stage-2 verdict needs q ≥ 0.32 and plain h ≥ 12 in the same arm,
and `B6`'s recipe sits under that bar alone). Stated cost of the choice: `B6d` fails rules 2 and 4, so stage 2
measures retention of A under a recipe whose own acquisition leaks onto plain k; the leak is read again in both
stage-2 arms (full q panel) and decides nothing about retention.
Arms (from A-only seed 1, B's rows, 1,000 steps, seed 20261209, stage `R6P`): `AB6n` (no retention term), `AB6`
(`--retain-pairs z:zˤ,s:sˤ --retain-weight 1`). Rules unchanged: `docs/OBJECTIVE_R6.md` section 5, stage 2.

### 30.3 `K0b`: second seed of plain supervised Kabyle (seed 20261210)
| | joint zˤ | calibrated | marked | decoded z | q judged q (sub-panel) | plain h decoded h | plain z | at the cap zˤ / sˤ / ħ / q panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | 85 | 103 | 105 | 120 | 25 (0.227) | 21 | 21 | 33 / 4 / 15 / — |
| `K0b` | 72 | 87 | 89 | 129 | 29 (0.264) | 20 | 24 | 3 / 0 / 0 / 6 |
By section 9: (1) emphatics without the twin term — **PARTIAL in both seeds** (85, 72; the seen arm 112 / 100 /
118): REPLICATED as partial, the base is good (decoded z 120, 129) and the marking is what is short; (2) plain
twins — **PRESERVED in both seeds**; (3) q — 0.227 and 0.264 (one seed each side of the 0.26 bar; on the full panel
`K0b` reads 0.297): above the parent by an order of magnitude, about at the twin-term arm's level in one seed;
(4) stopping — the first seed's heavy regression on the Kabyle panels (33 of 146) is NOT replicated (3 of 146): it
is seed-dependent, not a property of plain supervision. sˤ is short in both seeds (joint 14 and 16 of 57; the seen
arm 29, real speech 39). Parent-language preservation of `K0b`: generated, not yet scored.

### 30.4 CORRECTIONS to sections 30.1-30.3 after an independent scientific review (12 December, 22:00 UTC)
Review: `reviews/20261213_r6_tradeoff/` (prompt with the objective document, the objective's code and sections
28-30; answer `NEON.md`). The counts of 30.1-30.3 stand; the following READINGS were stronger than the evidence or
wrong, and are withdrawn or restated. The reviewer's figures below were recomputed from the tables.
1. **"B6d acquires q more than revision 5" is WITHDRAWN.** Recall alone is not capability (`AGENTS.md`, rule 2).
   Read jointly with the false alarm on plain k (d' = z(q judged q) − z(k judged q); difference J):
   | | q judged q | plain k judged q | J | d' |
   |---|---|---|---|---|
   | real speech | 0.965 | 0.055 | 0.911 | 3.42 |
   | B-only, revision 5 | 0.415 | 0.027 | 0.387 | 1.71 |
   | `B6d` | 0.724 | 0.397 | 0.326 | 0.85 |
   | `B6` | 0.316 | 0.096 | 0.220 | 0.83 |
   `B6d` separates q from k LESS than revision 5 did (which separated them partly by turning k into ɡ), and `B6d`
   and `B6` have the same discriminability at two operating points: the anchor moved the criterion, not the
   separation. "The local anchor trades leak against acquisition" is one seed and two points: a HYPOTHESIS.
2. **"Removing the repulsive gradient ends the collapse of the plain twin"**: (a) `B6d` differs from B-only in the
   detached twin AND the local frames together (stated in the pre-registration, dropped in 30.1); (b) it holds for
   plain h only — plain k is damaged in `B6d` (decoded k 60 → 39 of 73).
3. **Predictions are conjunctions**: (i) "`B6d` preserves plain h and k" — FAILED; (ii) "q lower than B-only in both
   arms but above 0.15" — FAILED; (iii) HELD.
4. **The leak is not "the absence of repulsion"**: plain supervision has none and keeps its twins. What `B6d` adds is
   a positive-only contrast on a quarter of the frames with nothing holding k. Plain k of `K0` / `K0b` on the full
   panel: `K0b` decoded k 43 of 72, judged q 4 of 72 (parent 60 and 3 of 73); `K0` was not generated on that panel.
5. **`K0b`, rule 3 — an error of 30.3**: "about at the twin-term arm's level" is WRONG. The twin-term arm reads
   0.364 on the sub-panel (40 of 110); `K0b` 0.264, `K0` 0.227. The 0.26 bar was set 0.10 UNDER that arm. By the
   rule: `K0b` meets "q did not need the twin term" (≥ 0.26), `K0` is between the bars; both are about 0.10-0.14
   under the twin-term arm.
6. **`K0b`, stopping — overstated**: one seed of two at 33 of 146 is not "seed-dependent, not a property of plain
   supervision"; it is "not replicated in the second seed", and `K0b`'s preservation panel was not scored when 30.3
   was written. Prediction (iv) of section 9 (stopping regresses) FAILED on `K0b`'s Kabyle panels; (i) FAILED
   again (PARTIAL), (ii) HELD, (iii) HELD.
7. **Stage 2 and the written gate**: the release condition ("rules 1 and 3 in at least one arm") was written before
   rules 2 and 4 were added and was not updated; taken literally it released stage 2 on an arm that fails both
   plain-k rules. The choice of `B6d` therefore stands as a test of the retention term under strong interference
   (`AB6` against `AB6n`: one factor, no anchor confound) and NOT as a candidate recipe: whatever stage 2 shows,
   no checkpoint trained with the `B6d` recipe is a consolidation result, and its acquisition gate (q ≥ 0.32)
   can be met by unselective k → q drift — the stage-2 readout must report plain k judged q beside it.
8. **Stage-1 readouts required by the pre-registration and NOT yet read**: the trainer's replay-dev losses per
   parent language, the per-step twin telemetry, the norm of the new language's FiLM row. (zˤ panel, joint of 150:
   `B6d` 9, `B6` 8, B-only 5 — the first capability is absent in all three, as it must be.) These are CPU
   readouts of existing files and come before any new objective arm.
Next objective arm, by the review's ranking of information per GPU-hour (none is queued; `K0L` is read first):
plain supervision with targeted oversampling of the new segments and their twins (no contrast term); then a
two-sided detached local margin; then the pre-registered teacher-capped contrast.

## 31. `K0s` and `K0L`: the stabilised bundle and plain supervision at 2,000 steps (collection c6, 21:23 UTC; one seed each)
Tables: `reviews/20261212_nc1/tables/c6_*`. Rules: `docs/SUPERVISED_TRACK.md` sections 12 and 13. Preservation
panels of both arms: generated, scoring in progress (the rules that need them are marked PENDING).
| | joint zˤ (150) | calibrated | marked | decoded z | plain z (24) | plain h decoded h (31) | q judged q (110) | plain k judged q (16) | joint sˤ (57) | at the cap zˤ / sˤ / ħ panels |
|---|---|---|---|---|---|---|---|---|---|---|
| real speech | 121 | 132 | 139 | 130 | 24 | 22 | 108 (0.982) | 0 | 39 | — |
| parent | 31 | 30 | 38 | 116 | 18 | 17 | 2 (0.018) | 0 | 8 | — |
| twin-term arm, seed 1 | 112 | 125 | 142 | 117 | 23 | 0 | 40 (0.364) | 1 | 29 | 0-2 |
| `K0` (1,000 steps) | 85 | 103 | 105 | 120 | 21 | 21 | 25 (0.227) | 0 | 14 | 33 / 4 / 15 |
| `K0b` (1,000 steps, seed 2) | 72 | 87 | 89 | 129 | 24 | 20 | 29 (0.264) | 2 | 16 | 3 / 0 / 0 |
| `K0s` (stabilised bundle) | **40** | 45 | 47 | 130 | 24 | 22 | 6 (0.055) | 2 | 12 | 10 / 3 / 2 |
| **`K0L` (2,000 steps)** | **108** | 117 | 121 | 134 | 23 | 21 | **58 (0.527)** | 0 | 23 | **0 / 0 / 0** |

### 31.1 `K0L` by the rules of section 13
1. Joint zˤ ≥ 100 at 2,000 steps: **MET (108)** — in this seed plain supervision ACQUIRES the emphatics given the
   exposure; the gap of `K0` to the twin-term arm was exposure. sˤ follows (joint 23 of 57 against 14; the
   twin-term arm 29, real speech 39): still under the twin-term arm.
2. Plain twins: **PRESERVED** (h 21 of 31, z 23 of 24).
3. q judged q: **0.527** of 110 (`K0` 0.227; the twin-term arm 0.364) with plain k judged q 0 of 16 — q is
   exposure-limited too. The 16-token twin count is too small to decide a false alarm: the full q panel (73 plain
   k) was not generated for `K0L` and is queued.
4. Stopping on the Kabyle panels: **0 of 304** (`K0` 52) — the opposite of the prediction. Preservation panel: PENDING.
Predictions: (i) joint zˤ reaches 100 — HELD; (ii) twins preserved — HELD; (iii) q above 0.30 — HELD;
(iv) stopping worse than `K0`'s — FAILED on the Kabyle panels (better), PENDING on the preservation panel.
One seed. By section 13 the default recipe of Track S is then plain supervision; that statement waits for the
second seed (`K0Lb`, pre-registered in section 13.1) and for the preservation panel.

### 31.2 `K0s` by the rules of section 12
1. Stopping (preservation panel): PENDING. On the Kabyle panels 15 of 304 at the cap (`K0` 52, `K0b` 3, `K0L` 0).
2. Acquisition kept (joint zˤ ≥ 100): **NOT met (40; the parent reads 31)** — but the rule's premise ("as `K0` must
   show first") did not hold either (`K0` 85). The bundle loses even the partial acquisition of `K0` and q
   entirely (0.055): at 1,000 steps it is too conservative. Which of its three parts does it (the lower encoder
   rate is the first suspect) is NOT separated.
3. Parent languages: PENDING.
Predictions: (i) stopping improves against `K0` — on the Kabyle panels yes against `K0`, no against `K0b` / `K0L`,
which stop better without the bundle; (ii) emphatics acquired with a lower joint count — FAILED (not acquired);
(iii) PENDING.
Reading: the stopping regression that motivated the bundle is not reproduced by the two later plain arms, and the
bundle's cost is the acquisition itself. No ablation of the bundle is funded until a plain arm shows a stopping
problem again.

===== ledger entries added in the recovery (build_ledger.py excerpt) =====
# --- independent code reviews of 2026-12-13 (three rounds) and the coordinator outage ----------------------------------
CR = "Neon code review of 2026-12-13, three rounds (reviews/20261213_code_review/: NEON_UPB.md, NEON_STIT.md, NEON_FOLLOWUP.md, NEON_THIRD.md; dispositions RECONCILIATION.md, RECONCILIATION_THIRD.md)"
CRT = "tests/"
add("D13-01", CR, "round 1, UPB findings 1-5; round 3, item 1j", "HIGH", "evaluation", "Cycle verdict tool (experiments/nc1/verdicts.py): a count BELOW the absent level was called PARTIAL (two-sided rule), a joint measure never checked that its control arm reads absent, an unknown capability kind took contradictory branches, rows with nothing read counted as zero, counts were not validated. Third round: plan thresholds still accept infinities, booleans and out-of-range margins.",
    "PATCHED", [], "Rounds 1-2 patched with tests that fail on the code before the fix (reproduction/). Operationally unaffected: the NC1 verdicts were recomputed and are unchanged; plan_nc1.json holds finite in-range thresholds. The third-round threshold validation is OPEN (not patched).", "4750aa1 and earlier commits of 13 December", [CRT + "test_nc1_verdicts.py::test_case_a_count_below_the_never_trained_arm_is_absent_not_partial"])
add("D13-02", CR, "round 1, UPB findings 6-9; round 2 (critical: step count beyond 64 bits skipped the gate); round 3, items 1a-1e", "CRITICAL", "launcher", "Standalone launcher and guards: a trailing option could override what the guards had checked; step counts were read differently by the shell and the trainer and a count beyond 64 bits wrapped negative and skipped the gate; a gate of another stage was accepted; trainer files unknown to the pinned list were not noticed; partial donor settings were accepted; the receipt's language was checked only together with a development manifest; the donor guard ran after gate, disk and budget.",
    "PATCHED", [], "Three rounds. The reviewer's third reading: no high or critical bypass left in guards.sh / run_train.sh (GO WITH CHANGES). The third-round medium items (language check, guard order, receipt variable, dated records) are patched in e145331 with tests that fail on the previous code (reproduction/guards_third_review_fail_before.txt). NOT VERIFIED: the corrected launcher has not run on a worker; one assertion needs GNU df and has not executed. No run used any bypass found. STATED LIMITS, not closed: stage, estimate and UPB_* paths come from the caller's environment (the launchers are not an access control).", "4750aa1, e145331", [CRT + "test_standalone_guards.py::test_case_the_language_of_the_receipt_is_checked_without_a_development_manifest", CRT + "test_standalone_guards.py::test_case_the_launcher_calls_the_donor_guard_before_gate_and_budget_and_reads_steps_with_an_equals_sign", CRT + "test_standalone_guards.py::test_case_step_counts_that_bash_and_the_trainer_read_differently_are_refused"], mitigation="Until the corrected launcher has run on a worker its guarantees are PROVISIONAL; results launched through the deployed one are valid as runs.")
add("D13-03", CR, "round 3, item 1b and mutation list (guards)", "LOW", "launcher", "The comparison of trainer files with the pinned list ignores sourceless .pyc files and symlinked directories under upbn/; run_train.sh hashes upbn/*.py non-recursively; removing .so / .pyd from the compared suffixes or the dated gate history is not caught by a test.",
    "CONFIRMED", [], "Read in the code; not patched.", mitigation="The deployed trees are checked-out copies without bytecode outside __pycache__ or symlinks (to be shown by a listing on each worker before this is closed).")
add("D13-04", CR, "round 1, UPB finding 14; round 3, items 1g, 1h, 1i", "HIGH", "harness", "Transfer of generations from the peer (experiments/nc1/fetch.sh): an interrupted transfer was later taken as complete (round 1); the corrected byte comparison went through awk's default number format (six significant digits on mawk above 2^31 bytes and on POSIX awk above 10^6) and ignored find failures; under errexit a failed pipe ended the caller before the quarantine; no keep-alive.",
    "PATCHED", [], "Rewritten in 9aec756: per-file SHA-256 list compared with the peer's, verified list kept, no step can end an errexit caller, keep-alive; 17 tests (truncated, altered at equal size, dropped, corrupt, checksum failure, with and without errexit). Only the equal-size alteration is a platform-independent failure of the old helper (reproduction/fetch_third_review_fail_before.txt). RETROSPECTIVE, EXECUTED on worker 1 (2026-12-12 21:29 UTC): all 56 generation directories that exist on both workers are identical file by file (SHA-256) to the peer's, the scorer's own probe_input.json excluded ($UPB_RUNTIME/exp/nc1/logs/fetch_integrity_20261212T212942Z.txt). NOT VERIFIED: the rewritten helper is not deployed and has not run on a worker.", "9aec756", [CRT + "test_nc1_fetch.py::test_a_bad_transfer_publishes_nothing_and_is_set_aside", CRT + "test_nc1_fetch.py::test_a_complete_transfer_is_published_with_its_manifest"])
add("D13-05", CR, "round 1, UPB findings 13, 15-24", "MEDIUM", "readout", "Analysis, preservation scoring, retention and merge tools: several conditions of one readout overwrote each other; unchecked preparation failures and a DONE marker written after a failed step; a failed generation set aside would have been converted; an EMA tensor present in one arm stayed unmerged; group norms left out unchanged tensors.",
    "PATCHED", [], "Patched on 13 December. Operationally unaffected, shown: published tables come from single-condition readouts and a re-run of an analysed arm gives the same numbers; the NC1 merge's cosines are per group. Affected and stated: relative norms of groups with unchanged tensors were overstated.", "4750aa1 and earlier commits of 13 December")
add("D13-06", CR, "round 1, UPB findings 25-28", "MEDIUM", "data", "Dose builder and selection curves (experiments/s1/): prompts drawn from all of a reader's recordings, path filter on the raw line, held-out TEXTS not excluded in the curves, COMPLETE with an empty development set.",
    "PATCHED", [], "Patched. French subsets shown unaffected in substance (no held-out text in training by the builder's own leakage check; 223 of 235 rows of P1 shared with the corrected selector). The first curves are SUPERSEDED by selection_curves_fr_v2.json. OPEN OBSERVATION of 2026-12-12 (recovery): a rebuild with the recorded source, seed and hours does NOT reproduce the trained subsets (different evaluation readers): the exact invocation of the original build is not recorded in REPORT.json.", "commits of 13 December", mitigation="The trained subsets themselves are kept with their hashes (identical on both workers); record the full command line in the builder's report from the next build.")
add("D13-07", CR, "round 1, UPB findings 10-12, 29-34", "MEDIUM", "release", "Matched panel, inference parity check, standalone loader and queue entries: models of the previous system stayed on the GPU; modules imported by a baseline are reused by the next system; crash when the first precision failed; sampling steps not forwarded; negative stop countdown; an estimate of 0 dropped.",
    "PATCHED", [], "Patched except the shared-process limit of the matched panel (STATED LIMIT). Parity 12 of 12 VALID; the published error rates VALID; the per-system memory figure of that run INVALID and not used.", "commits of 13 December")
add("D13-08", CR, "NEON_STIT.md findings 1-19; follow-up; round 3, items 1k-1q", "HIGH", "evaluation", "STIT stit.select and stit.identity as consumed by UPB: repeated units in a row over-counted (P1 of the French round was selected with that version); held-out texts compared without normalisation; a cell validated without negative controls; a sentinel for missing evidence inverted rates; tie-breaking and termination defects introduced by the fixes; version 4 rounded gains to nine decimals (gains under 5e-10 became zero); the finite-threshold test did not exercise its loop.",
    "PATCHED", [], "Selector versions 2-4 and identity versions 2-3 on STIT main (66eb14b). Third round: selector version 5 (relative precision) and a known-answer threshold test on a LOCAL STIT branch (868c3cd, not pushed, not installed as the pin); the two new selector tests fail on version 4 and the threshold test fails on the reverted loop. RETROSPECTIVE, EXECUTED on worker 2 CPU: the same French build under versions 4 and 5 selects the same 237 rows for P1. P1's measured coverage is unaffected (separate function); P1 is not the optimum of the documented objective (stated). stit.identity is not used for any UPB verdict yet.", "STIT 66eb14b; STIT branch fix/third-review-select-identity 868c3cd", mitigation="docs/DATA_OUTCOMES.md records the selector version per run.")
add("D13-09", "own discovery (coordinator outage of 2026-12-12; reviews/20261213_coordinator_outage/RESILIENCE.md)", "recovery", "MEDIUM", "operations", "The standalone queue worker ends at its runtime limit and nothing restarts it; conditional continuation and every collection are started from the development machine. During an outage both GPUs sat idle about two hours each with valid work known.",
    "CONFIRMED", [], "Measured from the queue files. A keeper (standalone/keeper.py, 15 tests) is written and NOT installed: its independent review is pending.", mitigation="Queues restarted by hand on 2026-12-12 21:07-21:10 UTC; a worker-side readout chain collects and scores without the development machine.")
add("D13-10", "own discovery (recovery of 2026-12-12)", "STIT trees on the workers", "LOW", "provenance", "The two workers do not hold the same STIT trees: (a) $UPB_RUNTIME/stit/current is 986d853 on worker 1 (the bootstrap install) and 66eb14b on worker 2; (b) the historical scoring tree differs in three files dated 3 December (capabilities.py, rescore.py, segmentation.py).",
    "CONFIRMED", [], "Operationally unaffected, shown: (a) the only consumer of stit/current is the dose builder and the selection curves, all run on worker 2, and the subset files are byte-identical on both workers; worker 1 has no consumer. (b) the probe scorer imports stit.ctc_tail only, whose file and whose imports (observation, phonetics) are identical on both workers; the recognition stage imports no STIT; every probe scoring of cycle NC1 and Track S ran on worker 1.", mitigation="Align the installed pin and record one digest of the historical tree per worker in the score provenance at the next safe boundary; no active environment is changed while chains run.")

===== FILE worker 1: wait_c7.sh =====
#!/usr/bin/env bash
# Recovery readouts after the coordinator outage of 2026-12-12 (CPU, worker 1, no development machine needed):
# waits for c6 (K0s, K0L), scores the French panels and the preservation panels, then waits for the two running
# chains (French second seed here, revision-6 stage 2 on the peer) and reads them.
. ~/upb/standalone/env.sh
X=$UPB_RUNTIME/exp/nc1; R=$HOME/fable-upb-staging/regression/upb_native_r9/runs; L=$X/logs
Q() { python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json; }
P() { ssh -o BatchMode=yes "$UPB_PEER_SSH" "python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json" 2>/dev/null; }
F() { local o=(); for a in "$@"; do arm=${a%%:*}; st=${a#*:}; o+=("${arm}_fr${st}@$X/$arm/gen_fr$st"); done; echo "${o[@]}"; }
until ls $L | grep -q "^c6.DONE"; do sleep 300; done
bash ~/upb/experiments/nc1/preserve_score.sh $(F FS0:0500 FS0:1000 FR1:0500 FR1:1000 FP1:0500 FP1:1000 FR3:0500 FR3:1000 FR1b:1000) > $L/fr_r1.log 2>&1
bash ~/upb/experiments/nc1/preserve_score.sh parent=$R/R10-W2T-PE/eval/preserve K0 K0b K0s K0L FS0 FR1 FP1 FR3 > $L/preserve_pv3.log 2>&1
date -u > $L/c7a.DONE
until Q | grep -qE "^(PASS|FAILED|BLOCKED) SA-nc1-FP1b-PRESERVE "; do sleep 300; done
bash ~/upb/experiments/nc1/preserve_score.sh $(F FR1:1000 FP1:1000 FR1b:0500 FR1b:1000 FP1b:0500 FP1b:1000) > $L/fr_r2.log 2>&1
bash ~/upb/experiments/nc1/preserve_score.sh parent=$R/R10-W2T-PE/eval/preserve FS0 FR1 FP1 FR3 FR1b FP1b > $L/preserve_pv4.log 2>&1
date -u > $L/c7b.DONE
until P | grep -qE "^(PASS|FAILED|BLOCKED) SA-nc1-AB6-PRESERVE "; do sleep 300; done
bash ~/upb/experiments/nc1/collect.sh c7 A B AB B6d AB6n AB6 > $L/collect_c7.log 2>&1
bash ~/upb/experiments/nc1/preserve_score.sh parent=$R/R10-W2T-PE/eval/preserve A AB AB6n AB6 > $L/preserve_pv5.log 2>&1
date -u > $L/c7c.DONE

===== FILE worker 1: wait_c8.sh =====
#!/usr/bin/env bash
# Readout of the second seed of the long plain arm (docs/SUPERVISED_TRACK.md section 13.1), CPU, worker 1, no
# development machine needed. Runs after the c7 chain (one CPU readout at a time) and after both GPU chains.
. ~/upb/standalone/env.sh
X=$UPB_RUNTIME/exp/nc1; R=$HOME/fable-upb-staging/regression/upb_native_r9/runs; L=$X/logs
Q() { python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json; }
P() { ssh -n -o BatchMode=yes "$UPB_PEER_SSH" "python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json" 2>/dev/null; }
until ls $L | grep -q "^c7c.DONE"; do sleep 300; done
until Q | grep -qE "^(PASS|FAILED|BLOCKED) SA-nc1-K0Lb-PRESERVE "; do sleep 300; done
until P | grep -qE "^(PASS|FAILED|BLOCKED) SA-nc1-K0L-GEN-QX "; do sleep 300; done
bash ~/upb/experiments/nc1/collect.sh c8 K0 K0b K0L K0Lb > $L/collect_c8.log 2>&1
bash ~/upb/experiments/nc1/preserve_score.sh parent=$R/R10-W2T-PE/eval/preserve K0 K0b K0s K0L K0Lb > $L/preserve_pv6.log 2>&1
date -u > $L/c8.DONE

===== FILE worker 1: fetch_integrity.sh =====
#!/usr/bin/env bash
# Retrospective check after the third review of fetch.sh: every generation directory here that also exists on the
# peer is compared file by file (SHA-256 of each file). Read-only on both sides.
. ~/upb/standalone/env.sh; X=$UPB_RUNTIME/exp/nc1; OUT=$X/logs/fetch_integrity_$(date -u +%Y%m%dT%H%M%SZ).txt
sums='bash -o pipefail -c "find . -type f ! -name probe_input.json -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum" | sha256sum | cut -c1-64; find . -type f ! -name probe_input.json | wc -l'
n=0; same=0; diff=0; nopeer=0
for d in "$X"/*/gen_*; do
  [[ -d "$d" && "$d" != *.failed_* && "$d" != *.partial_* ]] || continue
  arm=$(basename "$(dirname "$d")"); name=$(basename "$d")
  r=$(ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name 2>/dev/null && { $sums; }" 2>/dev/null | tr '\n' ' ')
  [[ -z "$r" ]] && { nopeer=$((nopeer+1)); continue; }
  l=$(cd "$d" && nice -n 15 bash -c "$sums" | tr '\n' ' ')
  n=$((n+1)); if [[ "$r" == "$l" ]]; then same=$((same+1)); echo "SAME $arm/$name $l" >> "$OUT"; else diff=$((diff+1)); echo "DIFF $arm/$name here: $l peer: $r" >> "$OUT"; fi
done
echo "compared $n same $same different $diff (here only, not on the peer: $nopeer)" | tee -a "$OUT"; grep DIFF "$OUT" | cut -c1-220; echo "$OUT"

===== FILE experiments/nc1/collect.sh =====
#!/usr/bin/env bash
# Machine 1: fetch the finished generations of the arms made on machine 2 (ARM/gen_* with results.json), then run the
# CPU analysis of every listed arm. usage: collect.sh OUT_TAG ARM [ARM...]   (run inside tmux)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; . "$(dirname "$0")/fetch.sh"
ERR=0
for ARM in "$@"; do
  for PN in zx sx hx qx; do
    upb_fetch "$ARM" "gen_$PN"; (( $? == 2 )) && ERR=1
  done
done
(( ERR )) && echo "WARNING: at least one transfer failed: the tables below are made without it (see the messages above)"
bash "$(dirname "$0")/analyze.sh" "$TAG" "$@"; RC=$?
(( ERR )) && exit 3
exit $RC

===== FILE experiments/nc1/preserve_score.sh =====
#!/usr/bin/env bash
# Machine 1, CPU: parent-language preservation of cycle arms. For each ARM: fetch ARM/gen_pv from the peer if it was
# generated there, then the campaign's recognition stage unchanged (prepare_recognition_input.py + score_recognition.py,
# read from the campaign tree, hashes recorded; device cpu), then one table: phone error rate per language beside the
# real-speech floor and the generations at the frame cap. References: any "NAME=DIR" argument (a directory holding
# recognition.json and recognition_input.json, e.g. the parent's campaign readout).
# usage: preserve_score.sh ARM|NAME=DIR|NAME@GEN_DIR ...        (run inside tmux)
set -uo pipefail
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; . "$(dirname "$0")/fetch.sh"; COND=${UPB_PRESERVE_CONDITION:-upb_true_cfg2}; PREP="$UPB_STAGE/regression/upb_native/prepare_recognition_input.py"; SCORE="$UPB_STAGE/fable-experiments/bin/score_recognition.py"
CTC=$(ls -d "$HOME"/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1); test -d "$CTC" || exit 2
DIRS=()
for ARG in "$@"; do
  if [[ "$ARG" == *=* ]]; then DIRS+=("$ARG"); continue; fi
  if [[ "$ARG" == *@* ]]; then ARM=${ARG%%@*}; G=${ARG#*@}; O="$(dirname "$G")/${ARM}_preserve"      # NAME@GEN_DIR: any generation in the evaluator's layout
  else ARM=$ARG; G="$X/$ARM/gen_pv"; O="$X/$ARM/preserve"; fi
  if [[ "$ARG" != *@* && ! -s "$G/results.json" ]]; then upb_fetch "$ARM" gen_pv; fi
  [[ -s "$G/results.json" ]] || { echo "no preservation generation for $ARM"; continue; }
  if [[ ! -s "$O/recognition.json" ]]; then
    mkdir -p "$O"; sha256sum "$PREP" "$SCORE" "$G/results.json" > "$O/source_hashes.sha256"
    "$HOME/fable-upb-staging/cpu.sh" "$PREP" "$G/results.json" "$O/recognition_input.json" > "$O/prepare.log" 2>&1 || { echo "preparation failed: $ARM (see $O/prepare.log)"; continue; }
    "$HOME/fable-upb-staging/cpu.sh" "$SCORE" --results "$O/recognition_input.json" --ctc-model-dir "$CTC" --out "$O/recognition.json" --device cpu --max-real-per 0.40 --reference-condition upb_true_cfg2 > "$O/recognition.log" 2>&1 || echo "recognition failed: $ARM"
  fi
  [[ -s "$O/recognition.json" ]] && DIRS+=("$ARM=$O")
done
if (( ${#DIRS[@]} == 0 )); then echo "nothing to report: no scored generation"; exit 4; fi
python3 - "$COND" "${DIRS[@]}" <<'PY'
import json, sys
cond = sys.argv.pop(1)      # ONE condition is tabled: a readout with several (guidance values, text baselines) would otherwise mix them
rows = {}
for a in sys.argv[1:]:
    name, d = a.split("=", 1)
    r = json.load(open(f"{d}/recognition.json")); inp = json.load(open(f"{d}/recognition_input.json"))["records"]
    cap = {}
    for x in inp:
        if x.get("condition", cond) != cond:
            continue
        c = cap.setdefault(x["language"], [0, 0]); c[1] += 1; c[0] += bool(x.get("hit_max_frames"))
    per = {}
    for key, v in r["by_condition_language"].items():
        if "|" in key and key.rsplit("|", 1)[0] != cond:
            continue
        per[key.split("|")[-1]] = v.get("per")
    if not per:
        print(f"{name}: no row of condition {cond} (conditions present: {sorted({k.rsplit('|', 1)[0] for k in r['by_condition_language']})})"); continue
    rows[name] = (per, cap, {k: v.get("per") for k, v in r["real_speech_floor"].items()})
langs = sorted({l for per, _, _ in rows.values() for l in per})
print(f"{'':18}" + "".join(f"{l:>16}" for l in langs) + "   (phone error rate, generations at the cap / items)")
if not rows:
    raise SystemExit("nothing to report")
num = lambda v: float("nan") if v is None else v  # noqa: E731
floor = {}
for name, (_, _, fl) in rows.items():      # the floor is each readout's own; one line is printed, differences are named
    for l, v in fl.items():
        if v is None:
            continue
        if l in floor and abs(floor[l] - v) > 0.01:
            print(f"NOTE: real-speech floor of {l} differs between readouts ({floor[l]:.3f} / {v:.3f} in {name}): rows are not on one panel")
        floor.setdefault(l, v)
print(f"{'real floor':18}" + "".join(f"{num(floor.get(l)):>16.3f}" for l in langs))
for name, (per, cap, _) in rows.items():
    print(f"{name:18}" + "".join(f"{(per.get(l) if per.get(l) is not None else float('nan')):>9.3f} {cap.get(l, [0, 0])[0]:>2}/{cap.get(l, [0, 0])[1]:<3}" for l in langs)
          + f"   cap total {sum(c[0] for c in cap.values())}/{sum(c[1] for c in cap.values())}")
PY

===== FILE experiments/nc1/analyze.sh =====
#!/usr/bin/env bash
# CPU analysis of cycle NC1 arms on machine 1 (scoring exists already for arms read there; arms generated on machine 2
# are scored here first). For each ARM and panel: probe scoring if missing, recogniser decode at the probed tokens,
# then the joint tables (greedy decode and calibrated rules) against the existing references.
# usage: analyze.sh OUT_TAG ARM [ARM...]        (run inside tmux; CPU only)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; N="$UPB_REPO/experiments/r9/next"; I="$HOME/fable-upb-staging/gap_cycle_20261211/runs/IDENTITY"; O="$X/tables"; mkdir -p "$O"
# scoring and decoding of one generation; up to UPB_ANALYZE_JOBS (default 3) run side by side (each uses 6 threads:
# one at a time left most of the machine idle and made a 12-generation analysis take over an hour)
FAILS=$(mktemp)      # one line per failed step: the analysis is COMPLETE only when it stays empty
one() { local ARM=$1 PN=$2 G="$X/$1/gen_$2" first W
  [[ -s "$G/results.json" ]] || return 0
  [[ -s "${G}_tokens.jsonl" ]] || bash "$S/run_score.sh" "$G" "$ARM" 2 || { echo "scoring failed: $ARM $PN" | tee -a "$FAILS"; return 0; }
  first=$(find "$G" \( -name '*.wav' -o -name '*.flac' \) -print -quit)
  [[ -n "$first" ]] || { echo "no audio under $G: $ARM $PN not decoded" | tee -a "$FAILS"; return 0; }
  W=$(dirname "$first")
  [[ -s "$X/$ARM/id_$PN.jsonl" ]] || "$HOME/fable-upb-staging/cpu.sh" "$N/identity_extract.py" "${G}_tokens.jsonl" "$W" "$X/$ARM/id_$PN.jsonl" --condition generated --model "$ARM" > "$X/$ARM/id_$PN.log" 2>&1 || echo "decode failed: $ARM $PN" | tee -a "$FAILS"
}
table() { "$@" || echo "table failed: ${*:1:3}" | tee -a "$FAILS"; }
for ARM in "$@"; do for PN in zx sx hx qx; do
  while (( $(jobs -rp | wc -l) >= ${UPB_ANALYZE_JOBS:-3} )); do wait -n; done
  one "$ARM" "$PN" &
done; done
wait
T=$(date -u +%Y%m%dT%H%M%SZ)
sys() { local pn=$1 out=""; shift; for ARM in "$@"; do [[ -s "$X/$ARM/id_$pn.jsonl" ]] && out="$out $ARM=$X/$ARM/id_$pn.jsonl"; done; echo "$out"; }
echo "== zˤ panel: greedy joint"; table python3 "$N/joint_table.py" "$O/${TAG}_zx_$T.json" 'zˤ|z,ħ|h|ħ,ðˤ|ð,tˤ|t' real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@")
echo "== zˤ panel: calibrated z, one against the rest"; table python3 "$N/identity_calib.py" apply "$O/${TAG}_zx_cal_$T.json" "$X/calib2/z_rest.json" zˤ,z real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@") --one-vs-rest
echo "== sˤ panel: greedy joint"; table python3 "$N/joint_table.py" "$O/${TAG}_sx_$T.json" 'sˤ|s,ħ|h|ħ' real=$I/sx_real.jsonl parent=$I/sx_HYBRID-PE.jsonl seen-s1=$I/sx_HYBRID-A4K.jsonl $(sys sx "$@")
if [[ ! -s "$X/panels/hx_files.txt" ]]; then      # written to a temporary file first: a failed run must not leave an empty list behind
  python3 -c "
import json,sys
for x in open(sys.argv[1], encoding='utf-8'):
    if x.strip(): print(json.loads(x)['filename'])" "$X/panels/kab_hx.jsonl" > "$X/panels/.hx_files.$$" && [[ -s "$X/panels/.hx_files.$$" ]] && mv "$X/panels/.hx_files.$$" "$X/panels/hx_files.txt" \
    || echo "the ħ sub-panel's file list could not be made" | tee -a "$FAILS"
fi
echo "== ħ sub-panel: greedy joint (references restricted to the sub-panel's files)"; table python3 "$N/joint_table.py" "$O/${TAG}_hx_$T.json" 'ħ|h|ħ,q|k|q,zˤ|z,ðˤ|ð' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --only-files "$X/panels/hx_files.txt"
echo "== ħ sub-panel: calibrated q, one against the rest"; table python3 "$N/identity_calib.py" apply "$O/${TAG}_hx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --one-vs-rest --only-files "$X/panels/hx_files.txt"
if [[ -n "$(sys qx "$@")" ]]; then      # the FULL q panel, for the arms that have it (plain k: 73 tokens; plain h: 31)
  echo "== q panel (full): greedy joint"; table python3 "$N/joint_table.py" "$O/${TAG}_qx_$T.json" 'q|k|q,ħ|h|ħ' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys qx "$@")
  echo "== q panel (full): calibrated q, one against the rest"; table python3 "$N/identity_calib.py" apply "$O/${TAG}_qx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys qx "$@") --one-vs-rest
fi
echo "== frames at the cap / items, per generation"
for ARM in "$@"; do for PN in zx sx hx qx; do R="$X/$ARM/gen_$PN/results.json"; [[ -s "$R" ]] && python3 - "$R" "$ARM" "$PN" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); rec = d.get("records") or []
mf = (d.get("effective_config") or {}).get("max_frames", d.get("max_frames", 240))
cap = [r for r in rec if (r["hit_max_frames"] if r.get("hit_max_frames") is not None else (r.get("capped") or r.get("frames") == mf))]
print(f"{sys.argv[2]:16} {sys.argv[3]}: items {len(rec)} at the cap {len(cap)}  keys {sorted(rec[0].keys())[:14] if rec else None}")
PY
done; done
if [[ -s "$FAILS" ]]; then cp "$FAILS" "$O/${TAG}_INCOMPLETE_$T"; echo "ANALYSIS INCOMPLETE:"; cat "$FAILS"; rm -f "$FAILS"; exit 4; fi
rm -f "$FAILS"; date -u > "$O/${TAG}_DONE_$T"

===== FILE standalone/start_worker.sh =====
#!/usr/bin/env bash
# One queue worker for standalone entries, in tmux, started from this checkout (standalone/queue_worker.py: the
# worker the campaign lanes run, byte for byte). usage: start_worker.sh [QUEUE_NAME=standalone]
set -euo pipefail
. "$(dirname "$0")/env.sh"
NAME=${1:-standalone}; Q="$UPB_RUNTIME/queues/$NAME.json"; RT="$UPB_RUNTIME/worker/$NAME"
mkdir -p "$UPB_RUNTIME/queues" "$RT/runs"; [[ -s "$Q" ]] || echo "[]" > "$Q"
if tmux has-session -t "=upb-$NAME" 2>/dev/null; then echo "session upb-$NAME exists"; exit 0; fi
tmux new-session -d -s "upb-$NAME" "cd $UPB_REPO && $UPB_PY standalone/queue_worker.py --queue $Q --runtime $RT --root $UPB_REPO --coord $UPB_REPO --worker $NAME --commit $(upb_commit) --python $UPB_PY --max-runtime-s 28800 2>&1 | tee -a $RT/keeper.log"
sleep 2; tmux has-session -t "=upb-$NAME" && echo "worker upb-$NAME started on $Q"

===== FILE docs/SUPERVISED_TRACK.md =====
# Track S: supervised continual learning and generational consolidation (owner's direction, 2026-12-12)

Status: **STRATEGY, written before any run of this track.** Independent review: `reviews/20261212_track_s/`.
This document is the canonical description of the track; `PLAN.md` and `STATE.md` point here.

## 1. Two primary tracks, judged apart
| | Track S — supervised model evolution (this document) | Track C — compositionality and mechanisms |
|---|---|---|
| question | does a small amount of real, well-chosen speech teach the shared backbone a new language or sound, cheaply, without losing what it had? | can a sound never heard be produced from its features; what in the model carries that |
| method | ordinary flow-matching training on real new speech + balanced replay; no twin term, no new loss or module unless a matched comparison shows it is needed | held-out segments, sequential acquisition, causal interventions (`docs/NEXT_CYCLE.md`, `docs/OBJECTIVE_R6.md`) |
| output | promoted GENERATIONS of one shared checkpoint, each releasable | findings; objectives and encoders that Track S may adopt after a matched test |
| success does not depend on | Track C | Track S |
Zero-shot composition is NOT a prerequisite for promoting or releasing a supervised improvement. Track C is kept
and is re-tested on each promoted generation (does broader supervised coverage improve unseen combinations?).
One consolidated backbone: no per-language models, no mandatory inference adapters.

## 2. What the history says (recovered from the records, not from memory)
Source: the training record of the phoneme line (`docs/phoneme-tts-training.md` of the runtime repository, sections
1.1-1.6, 3.2-3.10: VERIFIED / MEASURED entries) and this repository's registry. Steps alone say nothing: the legacy
trainer used batch 32, the UPB-native one batch 8.
| model | start | languages | unique audio | optimizer steps × batch = rows drawn | passes over the data | text input | result (its own evaluation) |
|---|---|---|---|---|---|---|---|
| EU14 (`s9@15000`) | Kyutai English 24-layer | 14, added in 9 stages of 1-3 languages | about 170 h (it 21, es 17.5, fr 20, de 20, en 5.4, nl 13, pt 3.9, pl 9, cs 11, ru 15, tr 12, et 11, hi 5, ko 5.6) | 15,000 × 32 = 480 k | about 8 on average (it 155 k draws on 5.8 k rows: 27; pt 6.4 k on 0.9 k: 7) | Unigram tokenizer on IPA, table reset at the first stage | WER native macro .145 against real .09: usable in all 14; ko, hi weakest |
| AFR7 (`a6@11000`) | `s3@5000` (it es fr de) | 7 African, in 6 stages | about 100 h (sw 28, lg 20, rw 20, ha 9, zu 8, yo 7.5, am 7) | 6,000 × 32 = 192 k after the fork | sw 73 k draws / 15 k rows: 5; am 35 k / 2 k: 17 | same | WER clone macro .395 against real .29; yo weakest |
| Mixed21 best (`R2@13000`) | EU14-type parent, AFR at 70 % of samples, then deficit-aware sampling | 21 in one model | 269 h union | 13,000 × 32 = 416 k (+ ancestry) | — | frontend 2 | EU native .144 (= EU14), AFR .371 (better than AFR7): a single model matched both specialists |
| Mixed23 (`N@14250`) | `R2@13000` + xh, sn at 15 % each | 23 | + about 1 h each of xh, sn in the clean pool | 1,250 × 32 = 40 k | — | frontend 2, table 4,006 | published (`v3-mixed23-n-14250`); G0's backbone |
| UPB G1 (W2-HYBRID) | Kyutai English 24-layer | 7 (cs en hi it sw xh yo) | **22.3 h**, 11,412 rows | 8,000 × 8 = **64 k** | 5.6 | UPB feature encoder (0.86 M parameters), no tokenizer | at the recogniser's real-speech floor on cs en it sw; hi xh yo weakly evaluated; yo stopping fails |
| Kabyle arms on G1 | W2-HYBRID | + 1 | 3,000 rows (about 3 h, not measured here) of 9,793 | 1,000 × 8, half donor = 4 k donor rows | 1.3 | same, + twin term | emphatics marked and identified at the real-speech level (zˤ 110-129 of 150, real 132) in 16 GPU-minutes; q partial; plain twins damaged by the twin term; stopping regressed |
Readings (E = from the records, H = hypothesis):
- (E) The practical multilingual models of this project were all built by SUPERVISED, staged expansion with replay
  of earlier languages by mixing; it worked for 23 languages, with known costs (stopping, weakest languages).
- (E) G1 reached the evaluator's floor on four languages with 22 h and 64 k rows drawn — 7.5 times fewer draws than
  EU14 used for 14 languages (34 k per language against 9 k per language): the same order per language, not a
  proof of better data efficiency (different evaluators, different language sets).
- (E) A new language's marked consonants were acquired on G1 from about 3 h in 1,000 steps. That arm used the twin
  term; **no arm without it exists**: whether plain supervised training acquires them as well is the first
  question of this track, and it is cheap.
- (H) The English foundation already holds most acoustic primitives; a few hours of diverse speech per new
  language may suffice. Testable by the dose curve of section 4.
- (E) What the history does NOT give: unique-hours dose curves (every stage used all the data it had), retention
  measured with power, speaker preservation, a matched comparison across generations.

## 3. Baseline recipe of Track S (deliberately plain)
From the immutable anchor W2-HYBRID (EMA weights), with the existing trainer and NO new code:
`acquire3` joint scope, flow-matching objective + stop loss, `--twin-weight 0` (no contrast pass at all), new
speech at half of each batch and parent-language replay stratified over the seven languages at the other half,
learning rates and warm-up of the acquisition recipe, checkpoints at 250 / 500 / 1,000 (and 2,000 where the curve
has not flattened). The new language gets a language row in the encoder; nothing else changes.
A corrected experimental objective (revision 6) enters Track S only through a matched comparison against this
baseline (same data, steps, seed): section 4, arm X.

## 4. First pilot: data dose and selection on one new language (prepared; runs after cycle NC1, within the budget)
**Language**: French — not one of the seven, with sounds G1 never trained (nasal vowels, front rounded vowels,
uvular fricative), Multilingual LibriSpeech (CC BY 4.0, 141 readers, about 20 h with IPA on the workers), the
recogniser's real-speech floor measurable. Held out first: a calibration / evaluation split by READER (no reader
of the evaluation panel is in any training subset).
| arm | new speech (unique) | selection | what it answers |
|---|---|---|---|
| S0 | none (replay only) | — | drift of the anchor by continuation alone; the zero of every curve |
| R1 | 1 h | random rows, reader-balanced | the plain baseline at the smallest dose |
| P1 | 1 h | phonetic-coverage selection (section 5) | does selection help at equal hours? (the only selection contrast of the first round) |
| R3 | 3 h | random | dose |
| R10 | 10 h | random | dose (run only if R3 is clearly better than R1 at 1,000 steps: sequential rule) |
| X | as the best of the above | + revision-6 terms or the old twin term | is the extra objective needed? (only after its own pilot passed) |
Matched: seed, steps, learning-rate schedule, evaluation panels. **CORRECTED after the review (section 10)**: the
replay rows drawn are NOT identical across arms with the trainer as it is (donor and replay draws share one random
stream), and the exposure figures first written here were wrong by a factor of three — the French recordings
average 14.9 s (242 rows per hour), so 4,000 new-speech draws are about 16.5 passes over 1 h, 5.5 over 3 h and
1.65 over 10 h.
Readouts at 250 / 500 / 1,000 steps: French phone error rate against the real-speech floor of the same recogniser
(60 held-out sentences, two seeds); the seven parent languages on the preservation panel (188 generations) with
generations at the cap; plain-twin and Kabyle panels are not relevant here. After the best arm is known: speaker
similarity and a short listening pack.
Rules (fixed before any run):
1. **Acquired**: French error rate within 0.05 of the real-speech floor (as cs en it sw are in G1).
2. **Retained**: no calibrated parent language worse than the anchor by more than 0.05, and S0 says how much of
   any loss is continuation drift.
3. **Stopping**: generations at the cap not above the anchor's by more than 5 of 188.
4. **Selection helps** only if P1 beats R1 by more than the difference between two seeds of R1 (a second R1 seed is
   run before the claim); otherwise "no advantage shown".
5. **Sequential stopping**: if R1 already meets rule 1 at 500 steps, R10 is not run and the next question is a
   second language or a smaller dose (20 min), not more of the same.
Cost: S0, R1, P1, R3 = four trainings of about 0.25 GPU-hours with three short readouts each: about 1.6 GPU-hours.

## 5. Replay bank and coverage engine (responsibilities)
- **STIT** (model-agnostic toolkit; reusable for any corpus and model) owns the ANALYSIS: phone and feature
  coverage of a manifest, rare contrasts, context (neighbour) diversity, speaker and duration spread, alignment
  confidence and recording quality where measured, redundancy, and **objective-driven selection under an audio-hour
  budget** (`stit select`: greedy coverage per second with speaker caps; the same corpus gives different subsets
  for different objectives). Calibration and held-out evaluation rows are excluded from selection by construction.
  Existing pieces to extend, not replace: `stit phonemes`, `stit.inventory`, `stit.coverage_loss`, `stit.atlas`,
  `stit.partitions`. Built incrementally, driven by the pilot's needs; no new framework.
- **UPB** owns the BANKS as versioned manifests with hashes: the *acquisition bank* (candidate new speech per
  language with its licence record) and the *Phonetic Replay Bank* (a compact, fixed set per promoted generation
  that covers every supported language's inventory, its validated contrasts, plain twins, long and short
  utterances, and the items of past regressions). First version: the current stratified parent pool; the
  phonetic-aware version is compared with it under matched compute before it replaces it.
- **mynah-s2s** consumes promoted generations only as published releases (`docs/ECOSYSTEM.md`).

## 6. Generational promotion gates (a generation is promoted only if all are met or the gap is stated on its card)
| gate | measured by |
|---|---|
| acquisition of the new capabilities | error rate against the real-speech floor per new language; calibrated identity rules for new sounds where a rule exists (else UNSUPPORTED, stated) |
| retention of earlier capabilities | the same panels as the previous generation, paired; acquired contrasts by the joint identity reading |
| existing languages and plain twins | preservation panel per language; plain-twin identity where calibrated |
| naturalness and speaker preservation | listening pack with human references; speaker similarity (STIT direct runner) |
| stopping and long utterances | generations at the cap per language; a long-utterance set |
| inference and deployment | inference export equal to the anchor's EMA; standalone loader parity; speed and memory not worse than the previous generation |
Each promoted generation has: an immutable full resumable anchor, an inference export, its training manifests and
hashes, an updated capability matrix (`docs/MODEL_CAPABILITY.md`) and a registry row (`docs/MODEL_REGISTRY.md`,
`docs/RELEASE_REGISTRY.md`). It becomes the parent of the next cycle. A public release still needs the owner's
approval of the exact files.

## 7. Data candidates beyond the seven languages (licence checked at dataset AND subset level before use)
On the workers today, with IPA: Multilingual LibriSpeech fr, es, de (about 20 h each, CC BY 4.0), the 23-language
clean pool (0.2-1.2 h per language; FLEURS CC BY 4.0, Common Voice 17 CC0). Candidates to verify, not yet used:
other FLEURS languages (CC BY 4.0), other Common Voice languages (CC0), MLS nl pt pl. Not usable without a
licence review: anything non-commercial or share-alike. A candidate enters the acquisition bank only with its
licence record (as `releases/v0.2.0-preview.1/DATA_LICENCES.md`).

## 8. Open questions this track must answer first
1. Does plain supervised training acquire a new language's sounds on G1 as the twin-term arms did (French pilot;
   and a Kabyle arm without the twin term, read on the existing panels)?
2. How many unique hours are needed, and does repeated exposure of 1 h substitute for more hours?
3. Does phonetic selection beat reader-balanced random selection at equal hours?
4. What does one expansion cost in retention and stopping, and does a compact replay bank hold it?

## 9. First run of the track: `K0`, Kabyle without the twin term (pre-registered 2026-12-12, before the run)
The independent review (`reviews/20261212_track_s/NEON_REVIEW.md`) named this as the cheapest decisive experiment:
Kabyle has a twin-term arm to be matched with and calibrated evaluators; French has neither. `K0` = the seen arm's
recipe from W2-HYBRID with EVERY Kabyle row and `--twin-weight 0` (no contrast pass): joint scope, 1,000 steps,
3,000 donor rows, 3,000 replay rows, flow-batch multiplier 4, seed 20261209, the acquisition learning rates as
they are (constant: the review's recipe changes are NOT applied here, so that the only difference from the seen
arm is the twin term). Trainer revision 5, stage `NC1` gate. Controls that exist: the parent, the seen arm
(three seeds on the zˤ panel), A-only / B-only of cycle NC1. About 0.4 GPU-hours with its readouts.
Readouts: zˤ and sˤ panels, the ħ sub-panel (q by the calibrated rule, plain h and k), the parent-language
preservation panel with generations at the cap per language.
Rules:
1. **Emphatics without the twin term**: joint zˤ (marked AND decoded z, of 150) ≥ 100 → ACQUIRED, the twin term is
   not needed for them; ≤ 49 (parent 31 + 18) → NOT acquired; PARTIAL between. Seen arm: 112 / 100 / 118.
2. **Plain twins**: plain h decoded h ≥ 12 of 31 (parent 17; seen arm 0) and plain z decoded z ≥ 20 of 24.
3. **q**: share judged q by the one-against-the-rest rule on the sub-panel's 110 tokens, against the seen arm's
   0.36 and the parent's 0.02; ≥ 0.26 → q did not need the twin term either; ≤ 0.12 → q needs more than plain
   supervision at this dose (reported, with what the recogniser decodes instead).
4. **Stopping and parent languages**: generations at the cap per panel and per parent language against the anchor
   and the twin-term arms; phone error rate per calibrated parent language against the anchor (worse by more than
   0.05 = DEGRADED; 24 utterances per language: a coarse bar, stated).
Predictions (recorded before the run): (i) the emphatics are ACQUIRED without the twin term — the encoder gives
them their own modifier and the audio is real; (ii) plain h and plain z are preserved; (iii) q is lower than in
the seen arm; (iv) stopping regresses as in every continuation — it is not the twin term's doing.
Whatever the outcome it is the baseline every objective of Track C must beat in a matched run before it enters
Track S.

## 10. Independent review (Neon, high effort, 2026-12-12) and what changes
Full text and prompt: `reviews/20261212_track_s/`; every finding with its disposition: `RECONCILIATION.md` there.
The reviewer read the trainer and the records; it ran nothing. Agreement is not validation.
**Its verdict on the diagnosis**: yes — no plain supervised acquisition run existed on the UPB-native anchor while
weeks went into held-out composition; and the anchor itself was never validated as an ordinary TTS beyond a weak
recogniser. **Its limit on the hypothesis**: the legacy record supports "1-3 h may suffice for languages close to
those already in the model", not for distant ones — every legacy language with 4-8 h except English kept a large
gap to its real-speech floor (pt +0.08, ko +0.20, am +0.17, zu +0.15 in word error rate), and cloned voices were
much worse than native ones even at 10-20 h.
Accepted changes to this document:
1. **Order of experiments** (replaces the order of section 4): `K0` (section 9, running) → `S0` replay-only
   (does the recipe itself drift or break stopping?) → French `R1` → one conditional arm (a stabilised recipe if
   stopping regressed; `R3` if `R1` fails; a smaller dose or a distant language if `R1` already passes). Coverage
   selection (`P1`) is tested only where a CPU check shows headroom (random 1 h may already cover the diphones).
2. **Recipe facts verified in the code** (they hold for every acquisition arm so far, twin term or not):
   the EMA restarts on a fork — the decay at step 1 is 2/11, so the arm's EMA forgets the parent's EMA at once and
   averages only its own last steps (decay 0.965 at step 250, 0.991 at step 1,000); the learning rate is constant
   (no cool-down) by default; the encoder's shared parameters train at 20 times the backbone's rate; donor and
   replay draws share one random stream. `K0` keeps all of this on purpose (matched to the seen arm). A
   **stabilised recipe** — cool-down (`--lr-min-ratio 0.1`), lower encoder rate, the replay anchor
   (`--anchor-z-weight`, `--anchor-eos-weight`), history noise — is a general continual-learning tool, belongs to
   Track S, and is tested as its own arm against `K0` / `S0`, not mixed into them. The EMA restart needs a trainer
   change (a new revision) and is recorded in the ledger.
3. **French pilot design**: a reader cap (20-25 readers with about 10 utterances each, so every row has a prompt
   from another utterance of its reader), rows longer than 20 s counted before launch, checkpoints at 250 / 333 /
   500 / 750 / 1,000 so that equal PASSES can be compared (R1 at 333 against R3 at 1,000) beside equal compute.
4. **Rules**: at least 100 held-out sentences and a paired bootstrap; a per-phone reading of the sounds new to the
   model (front rounded vowels, uvular fricative, nasal vowels), not only the overall error rate; stopping judged
   PER LANGUAGE; retention compared with the previous generation AND with G1 (no ratchet); a language whose
   real-speech floor on the recogniser exceeds 0.30 is UNCALIBRATED, never "at the floor" (hi, xh, yo today);
   selection is claimed only on a paired interval plus a practical margin, confirmed on a second seed of both arms.
5. **Gates added to section 6**: cross-lingual voice cloning in both directions; per-phone confusion of new
   sounds; cumulative drift against G1; trailing silence and duration ratio below the cap; a fail-closed evaluator
   calibration gate; automated leakage and licence checks per manifest; a null-language sanity check. Retention is
   tested in two tiers: teacher-forced dev losses and a small canary panel for every arm, the full paired panel
   once per promoted generation.
6. **Before a generation is built on G1**: the anchor audit the review asks for — the legacy line's word-error
   recogniser on the seven languages (the present phone recogniser is blind on three), speaker similarity, trailing
   silence, a short listening pack — and the open defect of yo stopping. The matched panel against Mixed23 and
   generation 0 is the first part of it (running).
7. **Track C's corrected objective stays in Track C** until plain supervision is shown to fail on a real contrast
   AND the corrected objective beats it on target recall and twin false alarms without costs. A composition probe
   (inference only) is run once on every promoted generation.
Not accepted as written: none rejected; two are deferred with reasons in the reconciliation (a benchmark of the
feature encoder against the legacy tokenizer under supervised expansion; a versioned G2P contract across
languages) — both are real gaps, neither fits the remaining budget of this authorisation.

## 11. French, first round: `FS0`, `FR1`, `FP1` (pre-registered 2026-12-12, before any of the three runs)
Built on CPU by `experiments/s1/build_dose.py` with STIT `04d042e` (`stit.select`): 125 training readers, 16 held-out
readers; evaluation panel 100 sentences of the held-out readers (no reader, row or text of it in any training
subset: checked by the builder). Subsets, each 24 readers × at most 150 s, rows of 2-20 s:
| subset | rows | hours | phones covered (of the pool's) | phones with fewer than 5 tokens | contexts (ordered phone pairs) |
|---|---|---|---|---|---|
| `R1` random (one seeded draw per reader) | 238 | 0.97 | 66, 7 missing | 13 | 1,145 |
| `P1` coverage-selected, same readers, cap and seconds | 235 | 0.97 | 73, none missing | 9 | **1,433** |
| `R3` random, 72 readers (contains `R1`) | 722 | 2.92 | 72, 7 missing | 10 | 1,437 |
CPU finding before any training: at equal hours, readers and duration profile the selected hour covers 25 % more
contexts than the random hour — as many as three random hours. Selection therefore HAS headroom at 1 h on this
corpus (the review expected it might not); whether that helps a model is what `FP1` against `FR1` tests.
Arms, all from W2-HYBRID (EMA), plain objective (`--twin-weight 0`), joint scope, 1,000 steps, seed 20261209,
checkpoints at 500 and 1,000, trainer revision 6 with its options off (bit-identical to revision 5), stage `R6P`,
each donor manifest with its licence receipt (Multilingual LibriSpeech French, CC BY 4.0, recorded):
`FS0` = no new speech in the batch (replay only; the French row exists and stays untrained) — the zero of the
curve and the recipe's own drift; `FR1` = half of each batch from `R1`; `FP1` = half from `P1`.
1,000 steps draw 4,000 new-speech rows: about 17 passes over one hour.
Readouts: French panel (100 sentences × seeds 11 and 29) at 500 and 1,000 steps, phone error rate against the
recogniser's real-speech floor on the same 100 recordings; the parent-language preservation panel at 1,000 steps
with generations at the cap per language. About 1.35 GPU-hours for the three arms.
Rules:
1. **Calibration first**: if the recogniser's real-speech floor on the French panel exceeds 0.30, French is
   UNCALIBRATED and rules 2 and 4 give no verdict.
2. **Acquired**: `FR1` (or `FP1`) within 0.05 of the floor at 1,000 steps, AND better than `FS0` by at least 0.05
   (otherwise the model already read French without French speech and nothing was acquired by the data).
3. **Retained / stopping**: against `FS0` and against the anchor — no calibrated parent language (cs, en, it, sw)
   worse by more than 0.05; generations at the cap per language not more than 2 above `FS0`'s. French's own cap
   rate is reported.
4. **Selection**: paired bootstrap over the 100 sentences of the error-rate difference `FP1` − `FR1`; "selection
   helps" only if the 95 % interval excludes zero AND the difference is at least 0.02, and then only after a
   second seed of BOTH arms; otherwise "no advantage shown at 1 h" (which is not "no effect").
5. **Next arm by the sequential rule**: `FR1` fails rule 2 → `R3`; passes at 500 steps already → a smaller dose
   (20 min) or a distant language, not more French.
Not measured in this round (stated): the sounds new to the model one by one (needs a calibrated rule per sound),
speaker similarity and cross-lingual cloning, listening.
Predictions: (i) `FS0` reads French far above the floor (by 0.15 or more); (ii) `FR1` meets rule 2 at 1,000 steps;
(iii) `FP1` is not worse than `FR1` and the difference stays under the margin of rule 4; (iv) stopping is worse in
`FR1` / `FP1` than in `FS0` (the French rows are long: median 14.7 s against the parent pool's 4-6 s).

### 11.1 Exposure, not only presence (computed on CPU with STIT `5883062`, before any French readout)
The owner asked that sufficient exposure be measured beside unique contexts. Contexts by number of examples in each
subset, and the share of the pool's context TOKENS whose type the subset holds:
| subset | hours | contexts ≥ 1 | ≥ 2 | ≥ 5 | ≥ 10 | token share | phones with ≥ 5 / ≥ 20 tokens |
|---|---|---|---|---|---|---|---|
| `R1` random | 0.97 | 1,145 | 865 | 629 | 473 | 0.986 | 53 / 38 |
| `P1` selected | 0.97 | 1,433 | 1,018 | 659 | 481 | 0.994 | 64 / 43 |
| `R3` random | 2.92 | 1,437 | 1,127 | 849 | 685 | 0.995 | 62 / 47 |
| `P3` selected | 2.92 | 1,904 | 1,482 | 976 | 740 | 1.000 | 73 / 58 |
Reading: the selected hour equals three random hours in context TYPES (1,433 against 1,437) but not in exposure —
at five examples or more it has 659 contexts against the random hour's 629 (+5 %) and the three hours' 849. What
selection adds at one hour is mostly contexts seen once or twice and rare phones brought above five tokens
(64 against 53); the frequent contexts, which carry 98.6 % of what is spoken, are already in the random hour.
Expectation recorded before the readouts: on the overall error rate the selected hour gains little (prediction
iii stands); a gain, if any, should show on RARE phones and contexts, which the overall rate hides. The readout
therefore reports the error rate on the tokens of rare phones (fewer than 20 tokens in `R1`) beside the overall one.
Dataset properties and outcomes are recorded together in `docs/DATA_OUTCOMES.md` (one row per trained subset).

### 11.2 Selection profiles compared on CPU (next iteration; the running round is NOT changed)
STIT `2c0efc7` adds selection PROFILES — a few settings each, not a quality score: `breadth` (context types, the
selector used for `P1`), `depth` (a target of five examples per context, twenty per phone, then almost nothing),
`balanced` (targets with distinct speakers inside each), `rare_floor` (every phone to twenty examples first),
`retention` (protect named units). On the whole French training pool (125 readers, 150 s cap per reader, rows of
2-20 s, evaluation readers excluded), random = mean of five seeds (`reviews/20261212_track_s/selection_curves_fr.json`):
| budget | method | context types | contexts ≥ 2 | ≥ 5 | ≥ 10 | phones | phones ≥ 20 | readers |
|---|---|---|---|---|---|---|---|---|
| 20 min | random | 841 | 624 | 418 | 269 | 58 | 33 | 50 |
| | breadth | 1,247 | 794 | 461 | 283 | 78 | 35 | 42 |
| | depth | 1,159 | 825 | **548** | 309 | 65 | 37 | 32 |
| | rare_floor | 1,224 | 873 | 470 | 291 | 68 | 37 | 39 |
| 60 min | random | 1,141 | 867 | 630 | 486 | 69 | 37 | 80 |
| | breadth | **1,703** | 1,134 | 693 | 504 | 80 | 49 | 78 |
| | depth | 1,525 | 1,182 | **813** | 530 | 75 | 52 | 70 |
| | rare_floor | 1,620 | **1,267** | 712 | 517 | 77 | 52 | 77 |
| 180 min | random | 1,455 | 1,157 | 859 | 695 | 74 | 47 | 109 |
| | breadth | 1,980 | 1,556 | 1,002 | 754 | 80 | 61 | 104 |
| | depth | 1,850 | 1,487 | **1,126** | 757 | 77 | 62 | 102 |
What the statistics say (and only the statistics): breadth and depth are different objectives — at one hour
breadth holds 49 % more context types than random and 10 % more contexts with five examples; depth holds 34 % more
types and **29 % more contexts with five examples, close to three random hours (813 against 859)**. At ten examples
every profile is within 9 % of random: frequent contexts cannot be bought by selection. Selected subsets use
fewer readers at 20 minutes (32-42 against 50): a diversity cost to watch. The extra phones of the breadth profile
(80 against 69) include very rare symbols that may be transcription artefacts — a quality pre-filter belongs
before a breadth selection (the review's point).
**Next selection arm, proposed, not queued**: `FD1` = one hour by the `depth` profile on the SAME 24 readers, cap
and seconds as `R1` / `P1`, trained and read exactly as they are. It tests whether exposure depth, rather than
type breadth, is the property that predicts acquisition; it is added only after `FR1` / `FP1` are read, so that
the first comparison stays as pre-registered. A retention-profile replay bank is a separate experiment (section 5).

## 12. `K0s`: the stabilised recipe as a bundle, on Kabyle (pre-registered 2026-12-12 17:45 UTC, before `K0`'s preservation panel is read)
Every continuation read so far regressed stopping, and the review named four recipe facts that favour drift
(section 10.2). `K0s` = `K0` (all Kabyle rows, no twin term, seed 20261209, 1,000 steps) with three general
continual-learning changes at once: learning-rate cool-down to a tenth (`--lr-min-ratio 0.1`), the encoder at
5e-5 instead of 2e-4 (`--lr-encoder 5e-5`), and the function-space anchor of the replay rows to the parent
(`--anchor-z-weight 0.5 --anchor-eos-weight 0.2`). It is a BUNDLE on purpose: if it changes nothing there is nothing
to ablate; if it helps, the three parts are separated afterwards. Trainer revision 6, options of revision 6 off.
Rules against `K0` (same panels):
1. **Stopping**: generations at the cap on the preservation panel, per language, not above the anchor's by more
   than 2 in any calibrated language and lower than `K0`'s in total → the bundle helps stopping.
2. **Acquisition kept**: joint zˤ ≥ 100 (as `K0` must show first); if `K0s` loses the acquisition (< 100 while `K0`
   ≥ 100) the bundle is too conservative at 1,000 steps (the lower encoder rate is the first suspect).
3. **Parent languages**: no calibrated language worse than the anchor by more than 0.05.
Predictions: (i) stopping improves against `K0`; (ii) the emphatics are still acquired but with a lower joint count
than `K0` (slower encoder); (iii) parent error rates equal to the anchor's within 0.02.

### 11.3 After the code review of 2026-12-13 (retrospective impact on this round; the running arms are unchanged)
The selector that chose `P1` scored repeated units inside a row as first examples (fixed in STIT `65d8864`,
selector version 2). Measured on CPU: the corrected selector, with the same readers, cap, seconds and exclusions,
shares **223 of `P1`'s 235 rows** and gives the same coverage (1,438 context types against 1,433; 654 against 659
with five examples). `P1` therefore stands as "one hour selected for coverage (selector version 1)": VALID for the
comparison, with its measured properties as tabled. No training row of `R1`, `P1`, `R3` has the text of an
evaluation or development sentence (checked). The curves of section 11.2 are SUPERSEDED by
`reviews/20261212_track_s/selection_curves_fr_v2.json` (corrected selector, held-out texts excluded as well as
readers): same conclusions — at one hour, context types random 1,143 / breadth 1,703 / depth 1,531; contexts with
five examples 637 / 696 / 828; three random hours 865.

## 13. `K0L`: plain supervision with twice the steps (pre-registered 2026-12-12 18:10 UTC, after `K0`, before `K0b` / `K0s` are read)
`K0` acquired the emphatics PARTIALLY in 1,000 steps (joint zˤ 85: the base as good as with the twin term, the
marking lower), and cycle NC1 showed that q and the emphatics both grow with exposure (C_A: 110 → 130 with 1,000
more steps). `K0L` = `K0` with `--steps 2000` (same rows, seed, rates; no twin term): is the gap to the twin-term
arm a matter of exposure? About 0.5 GPU-hours with its readouts.
Rules: (1) joint zˤ ≥ 100 at 2,000 steps → plain supervision ACQUIRES the emphatics given the exposure, and the twin
term is not needed for them (the default recipe of Track S is then plain); 86-99 → still PARTIAL; ≤ 85 → more
steps do not help. (2) plain h decoded h ≥ 12 of 31 and plain z ≥ 20 of 24 (twins stay preserved). (3) q judged q
against `K0`'s 0.23 (reported; ≥ 0.36, the twin-term arm's level, would say q is exposure-limited too).
(4) generations at the cap on the Kabyle panels and the preservation panel against `K0`'s (33 of 146; 22 of 188):
reported — more steps are expected to make stopping WORSE, which is the cost to weigh.
Predictions: (i) joint zˤ reaches 100; (ii) twins preserved; (iii) q rises above 0.30; (iv) stopping is worse than
`K0`'s.

### 13.1 `K0Lb`: second seed of `K0L`, and the full q panel of `K0L` (pre-registered 2026-12-12 21:50 UTC, after `K0L`'s Kabyle panels were read, before its preservation panel)
`K0L` met rule 1 in one seed (joint zˤ 108; readout section 31). One seed is not a finding. `K0Lb` = `K0L` with
seed 20261210 and nothing else changed (plain objective, 2,000 steps, the same rows; trainer revision 6 with its
options off, stage `R6P`). Readouts: zˤ, sˤ, ħ panels, the FULL q panel (73 plain k), the preservation panel; and
the full q panel of `K0L` itself (generation only, no training). About 0.9 GPU-hours together.
Rules (the thresholds of section 13, unchanged):
1. **Replication**: joint zˤ ≥ 100 in `K0Lb` → plain supervision at 2,000 steps ACQUIRES the emphatics in two
   seeds and is the default recipe of Track S; 86-99 → PARTIAL in one seed of two, the statement of section 31
   stays "one seed"; ≤ 85 → NOT replicated.
2. **Twins**: plain h ≥ 12 of 31, plain z ≥ 20 of 24; on the full q panel plain k decoded k ≥ 45 of 73 and plain k
   judged q ≤ 4 of 73 (the bars of `docs/OBJECTIVE_R6.md` section 5, so that plain supervision is read by the
   same rule as the contrast arms), in both `K0L` and `K0Lb`.
3. **q**: judged q on the full panel (434) with the false alarm beside it, d' reported; ≥ 0.32 with rule 2 met →
   plain supervision meets the acquisition bar that neither revision-6 arm met together with its twin rules.
4. **Stopping and parent languages**: at the cap per panel and per parent language; a calibrated parent language
   worse than the anchor by more than 0.05 = DEGRADED; more than 2 at the cap above the anchor in a calibrated
   language = stopping regressed.
Predictions: (i) joint zˤ ≥ 100 again; (ii) twins preserved on every panel; (iii) q ≥ 0.32 on the full panel with
plain k judged q ≤ 4; (iv) no parent language degraded; stopping on the preservation panel worse than the
anchor's (as in every continuation so far) but under `K0`'s 22 of 188.
If rules 1-3 hold in both seeds, the next step of Track S is the G2 design (`PLAN.md`, S6) with plain supervision,
reviewed before it runs; no contrast term enters Track S without the matched comparison of section 9.


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).