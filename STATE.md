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
