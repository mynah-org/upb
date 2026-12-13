# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-13 07:25 UTC (clock of the workers). **Both workers are running queued work** (standalone queues, entries `SA-ema-*`, then `SA-n2-*`).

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
   independent reviewers locally (`docs/agent-workflow.md`: Codex, Neon, an OpenCode model — interchangeable). No
   agent runs on the workers.

## Running (verify before acting: `python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json` on each worker)
**13 December, 07:25 UTC: both workers run queued work.** Queue workers were started by hand at 06:53 UTC (they
end at their 8-hour limit about 14:53 UTC). Budget at 07:21 UTC: 85.1 of 140 GPU-hours used.
| worker | chain, in queue order | specification, rules |
|---|---|---|
| 1 | `SA-ema-*` (25 generations: anchor raw and EMA, `K0Lb`, `K0`, French `FR3` / `FS0` on EMA), then `SA-n2-*`: `K0Xb` (plain, 4,000 steps, seed 2) with its EMA panels | `reviews/20261213_ema/specs/`, `docs/SUPERVISED_TRACK.md` 14.1; `reviews/20261213_n2/specs/`, section 16 (version 2) |
| 2 | `SA-ema-*` (22 generations: `K0L`, `K0b`, `AB6n`, `K0s`, `B6d` on EMA), then `SA-n2-*`: `K0X` (plain, 4,000 steps, seed 1), `A0` (stage 1 of a fully plain chain) with their EMA panels | the same |

Worker-side readout, no development machine needed: tmux session `upb-ema-readout` on worker 1
(`experiments/nc1/readout_ema.sh`) waits for both `SA-ema` chains, scores, and writes the paired tables under
`~/upb-runtime/exp/nc1/tables/ema_*`; it ends with `logs/ema.DONE` or `logs/ema.FAILED` (reasons inside).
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
**Reviews of 13 December** (each with its reconciliation): EMA step and rules `reviews/20261213_ema/`; block N2
`reviews/20261213_n2/` (version 1 refused by both reviewers and never run; version 2 verified); readout tools
`reviews/20261213_readout_tools/`; keeper round 4. In progress: the trainer branch (third pass), Track C and the
front-normalisation hypothesis. A third reviewer channel (an OpenCode model in an enforced read-only workspace) is
documented in `docs/agent-workflow.md`.
**Branch `trainer-rev7`** (commit `5aa780c`, pinned to NO stage, nothing runs it): exclusion rewritten on the
segmenter's canonical form (decomposition, quantity in any position, doubled segments), stop loss logged by class;
torch tests on a worker and a third review are running. Still owed there: the pin of the data-preparation code,
the pair-parser tests, a worker smoke.
**Next, in order**: (1) read the EMA diagnostic by its rules (worker-side tables), add raw panels to block N2 where
it flags a partner, and get the EMA semantics (fork, continuation, evaluation, export: section 14 item 2) reviewed
with the result; (2) CPU weight comparison of `K0X` / `K0Xb` at step 2,000 with `K0L` / `K0Lb`, then the
step-2,000 panels if they differ; (3) `A0` by rule 4 of section 16, then `A0B0` if admitted; (4) the keeper's
watched handoff; (5) the Track C experiment chosen with the review now running, pre-registered before it is queued.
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
