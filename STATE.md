# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 23:55 UTC (clock of the workers). **Both workers are running queued work** (standalone queues, entries `SA-nc1-*`).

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
The development machine rebooted at about 18:39 UTC on 12 December; both queues were intact (record:
`reviews/20261213_coordinator_outage/RESILIENCE.md`; independent review of the recovery and what it found:
`NEON_RECOVERY_REVIEW.md` there, ledger D13-11 / D13-12). Queue workers restarted 21:07 / 21:10 UTC: they end at
their 8-hour limit about 05:07 / 05:10 UTC on 13 December. **The keeper is installed in cron on both workers in
DRY-RUN only** (it records what it would do and starts nothing): if work is still pending at that hour, a person
restarts the worker (`bash standalone/start_worker.sh standalone`). Status and the conditions for the switch to
live: `reviews/20261213_keeper/RECONCILIATION.md`.
| worker | chain (in order) | rules |
|---|---|---|
| 1 | IDLE: the queue is complete (`K0Lb` with its panels and preservation) | — |
| 2 | IDLE: stage 2 of revision 6, the full q panel of `K0L` and the cold-start chain `SA-CS2-*` are complete | — |
Specifications of the last chains: `reviews/20261212_nc1/specs/`. Every worker-side readout finished
(`c7a` / `c7b` / `c7c` / `c8`: DONE markers, logs read for errors); their tables are in
`reviews/20261212_nc1/tables/`. Budget at 22:36 UTC: 83.8 of 140 GPU-hours used.
**READ and written — everything that has run**: readout sections 30-35 (`FINDINGS.md`, block "night, RAW
weights"). In short: plain supervision at 2,000 steps, two seeds — joint zˤ 108 and 92 (bar 100 met in one), q
separated from plain k better than every contrast arm, twins kept; French one hour acquired at 500 steps and worse
at 1,000, three hours best and stopping worst, no advantage of coverage selection at one hour; stage 2 of revision
6 (one seed) retains A in both arms without the stage-1 leak — a diagnostic; the modifier is about 1.75 times the
core in every trained checkpoint. ALL on raw weights.
**Still owed on these readouts (CPU)**: the paired bootstrap of the French selection rule; the stage-1 telemetry
of revision 6 (30.4 item 8); alignment coverage and common-sample comparisons (31.4 item 5).
**Direction (owner, 2026-12-12 night)**: plain supervised training with replay is the PROVISIONAL default of Track
S; contrastive-loss work is suspended there; CPU and existing-artifact diagnostics come before any new training
(`docs/SUPERVISED_TRACK.md` section 14: raw against EMA, EMA semantics, stopping measured before it is treated,
promotion gates rewritten); the three-arm encoder comparison (section 15) and the residual-modifier variant
(`docs/NEXT_CYCLE.md`, "Variant V1") are designed, not launched. `PLAN.md` holds the allocation proposal and the
backlog. **No new GPU chain is queued.**
**Next, in order (nothing is queued; every GPU step needs its specification pushed first)**: (1) DEPLOY at this
idle boundary the code judged GO — verdict tool, transfer helper, launcher guards, the 419-finding ledger, STIT
`fac6630` — on both workers, with the test suite and one 6-step smoke on each; NOT done yet. (2) Raw against EMA on
existing checkpoints through one generation path (anchor, `K0`, `K0b`, `K0L`, `K0Lb`, one French arm): needs a
small reviewed step in the cycle runner (the pinned evaluator already takes `--weights ema`); checkpoints are NOT
retained before it. (3) Plain sequential retention (A then B, no twin term) before any further revision-6 work
(readout 35). (4) The matched comparisons of the exposure hypothesis (31.4). Cold-start phase 2 is DONE:
`reviews/20261213_cold_start/DISPOSITION_PHASE2.md` (verified for execution of one bounded chain).
**Adversarial reviews of 12 December** (Muse, audited by Neon): `reviews/20261213_adversarial/RECONCILIATION.md`
(finding by finding), ledger D13-13 to D13-22. FIXED on `main`: gated joint verdicts, transfer of a directory
already present, the default donor receipt, abbreviated launcher options, the STIT dependency. On the branch
`trainer-rev7` (pinned to NO stage, nothing runs it): finite arguments, exact segment exclusion with length,
resume manifest integrity. OPEN: the source pin of the data-preparation code, the promotion gates, the stop-loss
imbalance, the identity threshold's left-end bias. Two verification rounds by the reviewer: the verdict tool, the transfer helper, the launcher and the runtime-repository changes (published, mynah-s2s `f50d10b`) are GO with their changes applied; the trainer branch is NO-GO (its exclusion must be proven against the real segmenter: `reviews/20261213_adversarial/RECONCILIATION.md`).
**Code NOT deployed in the workers' live checkouts** (status per component: `docs/REVIEW_STATUS.md`): everything
written since the outage — keeper (dry-run only, from an isolated copy), `fetch.sh`, launcher guards, verdict
tool, dose builder with receipt. Reviews and dispositions: `reviews/20261213_*`; received and not reconciled point
by point: `reviews/20261213_eos/`, `reviews/20261213_architecture/` (summarised in `PLAN.md`),
`reviews/20261213_prepublish/` (the checker stays uncommitted and advisory).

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
