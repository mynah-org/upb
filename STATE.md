# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 22:10 UTC (clock of the workers). **Both workers are running queued work** (standalone queues, entries `SA-nc1-*`).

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
| 1 | Track S: `K0Lb` — second seed of plain Kabyle at 2,000 steps (training, zˤ / sˤ / ħ / full q panels scored here, preservation) | `docs/SUPERVISED_TRACK.md` section 13.1 with its amendment |
| 2 | Track R: last entries of revision-6 stage 2 (`AB6n`, `AB6` preservation), then the full q panel of `K0L`; then idle → cold-start phase 2 | `docs/OBJECTIVE_R6.md` section 5; readout 30.2, 30.4 |
Specifications of these chains: `reviews/20261212_nc1/specs/`.
CPU readouts on worker 1, without the development machine (tmux, scripts under `$UPB_RUNTIME/exp/nc1/logs/`):
`upb-nc1-c7` (`wait_c7.sh`, first version: it writes its DONE markers whatever its steps returned and can wait for
ever on an entry that ends INCONCLUSIVE — READ ITS LOGS FOR ERRORS before using a table): French panels →
`fr_r1.log`, preservation → `preserve_pv3.log`, `c7a.DONE`; then `fr_r2.log`, `preserve_pv4.log`, `c7b.DONE`; then
collection `c7` (stage 2), `preserve_pv5.log`, `c7c.DONE`. `upb-nc1-c8b` (`wait_c8b.sh`: bounded waits, FAILED
marker): collection `c8` (`K0`, `K0b`, `K0L`, `K0Lb`), `preserve_pv6_*.log`, `c8.DONE` or `c8.FAILED`.
**READ and written**: readout sections 30, 30.4, 31, 31.3, 31.4. In one line each: neither revision-6 arm
separates q from plain k better than revision 5 (stage 2 is a retention diagnostic, not a recipe); plain
supervision at 2,000 steps (`K0L`, ONE seed, raw weights) meets the joint zˤ rule with the twins preserved — that
exposure explains the gap to the twin term is a HYPOTHESIS (31.4), not a finding; the stabilised bundle lost the
acquisition, which says it was too conservative.
**Not yet read** (in order; all CPU): (1) the French round by `docs/SUPERVISED_TRACK.md` section 11 (`fr_r1.log`,
`fr_r2.log`), then `docs/DATA_OUTCOMES.md`; (2) preservation panels of `K0b`, `K0s`, `K0L` (`preserve_pv3.log`);
(3) stage 2 by section 5, with plain k judged q and d' beside q; (4) `K0Lb` and `K0L`'s full q panel by section
13.1 and its amendment (verdicts as written AND beside real speech); (5) the stage-1 telemetry of revision 6
(30.4 item 8); (6) alignment coverage and common-sample comparisons owed for sections 30-31 (31.4 item 5);
(7) retention of finished arms — AFTER the EMA readouts the proposal asks for, which need the checkpoints.
**Next GPU work is NOT decided**: `PLAN.md`, "PROPOSAL after `K0L`" (owner's decision). Nothing new is queued.
**Code written after the outage, NOT deployed in the workers' live checkouts** (status per component:
`docs/REVIEW_STATUS.md`): keeper (three reviews; dry-run only), `experiments/nc1/fetch.sh` (rewritten, two
reviews), launcher guard corrections (reviewed: GO), dose builder with reproducibility receipt (one review,
corrections applied, second review owed). STIT, local branches not pushed: selector version 5
(`fix/third-review-select-identity`; NOT the pin, one finding open), `stit.receipt` (`feature/dataset-receipt`).
Reviews of 12-13 December and their dispositions: `reviews/20261213_keeper/`, `reviews/20261213_code_review/`
(third and fourth round), `reviews/20261213_coordinator_outage/`, `reviews/20261213_r6_tradeoff/`,
`reviews/20261213_track_allocation/`, `reviews/20261213_dataset_receipt/`; received and NOT yet reconciled:
`reviews/20261213_eos/` (stopping and promotion gates), `reviews/20261213_architecture/` (handover, worker-side
decision rules), `reviews/20261213_prepublish/` (the checker: advisory use only).
Not committed: `tools/release/prepublish_check.py` with its tests (reviewed, corrections not applied).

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
- Ledger: the checkout's ledger has 409 findings (D13-01 to D13-12: code reviews of 13 December, the outage, the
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
