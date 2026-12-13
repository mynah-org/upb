# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-13 08:37 UTC (clock of the workers). **Both workers are running queued work** (standalone queues, entries `SA-ema-*`, `SA-n2-*`, `SA-mix-*`, `SA-c1-*`).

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
