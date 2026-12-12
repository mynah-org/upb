You are an independent reviewer (role: Neon, high effort). Subject: the ARCHITECTURE and maintainability of a three-repository research ecosystem (UPB: experiments and trainers; STIT: a model-agnostic speech measurement toolkit; a runtime repository) and its ability to be handed over to another agent or provider with no conversation history. An unplanned loss of the coordinating machine just tested this for real (record below), and a fresh agent did a read-only cold start earlier (report and disposition below).

Read the agents guide, the state file, the plan, the ecosystem and standalone documents, the review policy and status, the cold-start report and the outage record. Then answer:
1. Single points of failure that remain, in order of cost, with the smallest change that removes each (no new framework; shell and small Python on the two workers are acceptable).
2. The proposal to move deterministic collection, scoring and PRE-REGISTERED conditional continuation onto the workers with machine-readable decision rules: design the minimal form. What is the file format of a rule (thresholds, the table and field each threshold reads, the branch it releases, the bound on GPU-hours, what counts as ambiguous)? Which rules of this campaign are mechanical enough (give two concrete ones from the documents) and which must stay a human or coordinator decision (give two)? How is such a decision step reviewed and tested so that it cannot release a branch on a failed evaluator control or on missing data? Where does it fail closed?
3. Documentation as memory: where do the documents contradict each other or state volatile facts in more than one place? Which file would a fresh agent misread? Is STATE.md too long to be the single authoritative volatile record, and what belongs elsewhere?
4. Repository boundaries: is anything in UPB that belongs in STIT (or the reverse)? Is the pinning of STIT by UPB (a symlink `current` per worker plus a historical tree) adequate, given that the two workers were just found with different trees? Propose the minimal provenance record per scoring or selection run.
5. Review process: three review rounds on the launchers each found new defects, some introduced by fixes. What does that say about the code (shell guards around Python trainers), and what structural change would end the cycle? Be specific about which shell logic should become one tested Python entry point.
6. Provider independence: which steps of the workflow still assume a particular agent, CLI or machine? What must a second provider be given, and what is the acceptance test (the planned phase 2 of the cold start is one bounded end-to-end run: is it enough)?
7. The five changes with the best value for the next three months, each with its cost in days and its risk.
Give concrete file-level recommendations, not principles.

===== FILE AGENTS.md =====
# UPB — instructions for coding and research agents

Read this file, then `STATE.md`. Open other documents only when the task needs them (`docs/INDEX.md`).

## Objective (do not reduce it)
One compact shared phonetic backbone that can ACQUIRE phonetic capabilities from real speech, RETAIN them, COMPOSE
phonetic identities and modifiers (including combinations never trained), and REUSE them across languages and
speakers, with no additional inference-time modules and no per-language models. Pocket TTS is the present
experimental foundation, not the boundary of UPB. Details: `docs/objectives.md`.

## Two primary tracks (owner's direction, 2026-12-12; judged apart, one does not wait for the other)
- **Track S — supervised model evolution** (`docs/SUPERVISED_TRACK.md`): new languages and sounds from real speech
  with balanced replay and the ordinary flow-matching objective, measured data budgets, promotion gates, one shared
  checkpoint promoted generation by generation (each with a resumable anchor, an inference export, a capability
  matrix). This is the line that produces usable models. Do not add a loss, a module or an adapter to it unless a
  matched comparison against the plain baseline shows it is needed.
- **Track C — compositionality and mechanisms** (`docs/NEXT_CYCLE.md`, `docs/OBJECTIVE_R6.md`): held-out
  composition, sequential acquisition, causal interventions. Zero-shot success is NOT a prerequisite for promoting
  a supervised improvement; Track C is re-tested on each promoted generation.
Both use both workers (flexible allocation, one GPU job per machine), one ledger, one budget, and the same
registries. Measurement tooling that is not specific to one experiment goes to STIT (a general, model-agnostic
speech analysis toolkit: `docs/ECOSYSTEM.md`), and UPB pins the STIT commit it uses.

## Independent verification (binding: `docs/REVIEW_POLICY.md`)
A new or materially changed component that can affect conclusions, model quality, data selection, validity or
execution safety is independently reviewed before its results are authoritative — whoever wrote it. Until then
results are PROVISIONAL (`docs/REVIEW_STATUS.md` lists each component). Tests passing is not correctness: show
regression tests failing on the defective code, state the retrospective impact of every defect found, and mark
affected results VALID / SUPERSEDED / INVALID / REQUIRES RE-EVALUATION.

## Where things are
- **New work is launched from this checkout on a worker**: `docs/STANDALONE.md` (configuration, environment,
  launchers, queue, what was validated). Models and their status: `docs/MODEL_REGISTRY.md`; strategy and release
  gates: `docs/GENEALOGY_AND_RELEASE_ROADMAP.md`.
- `STATE.md` live state, blockers, next · `PLAN.md` priorities · `FINDINGS.md` established claims · `docs/INDEX.md` guide.
- `upbn/` encoder, schema, trainers (`acquire3.py` = current acquisition trainer).
- `experiments/r9/` queue tools (`q*.py`), `acq/` readouts, `v3/` gate tools, `night/` entry generators, `next/` code
  awaiting validation on a worker (`next/validation/`).
- `tests/` pure and torch tests · `reviews/` dated reviews with their prompts · `reviews/20261210_neon_r3_audit/` the
  audit ledger (`build_ledger.py` = source, `AUDIT_LEDGER.json|md` = generated).
- `docs/history/` and the top-level `queues/`, `overnight/`, `working/`, `artifacts/`, `EXPERIMENTS.*`, `EVIDENCE.json`:
  historical records (never rewrite; NOT the live queues or the active ledger).

## Rules that decide whether work counts
1. Evidence classes: MEASURED, NEGATIVE (for the tested form only), INCONCLUSIVE, HYPOTHESIS. An implementation
   failure does not reject a hypothesis; inconclusive is not negative; an interval containing zero is not equivalence.
2. Every transferred or acquired contrast is reported with target recall AND twin false alarm, alignment coverage,
   paired common-sample results and missing-sample bounds. High recall alone is not capability; claim only what the
   probe is calibrated to measure (modifier detection is not segment identity).
3. A smaller donor-host gap caused by worse donor performance is not voice independence.
4. Comparisons need matched controls (same parent, recipe, seed, panel). Decision rules are written BEFORE results.
5. Gates fail closed. Never weaken a gate or an acceptance criterion to make something pass; keep the failed verdict
   and append the corrected one. A measurement without a validated cell for that language / contrast is INCONCLUSIVE.
6. Ledger statuses: PATCHED is not VERIFIED. VERIFIED needs evidence on the final revision; GPU-dependent findings
   need GPU evidence. CPU tests do not establish GPU correctness. Every regression from a patch is a new finding.
7. Substantive changes to trainer, objective, evaluation contract or recovery code get an independent review by
   another model, which must read the actual source and tests (not a summary). Agreement is not verification; if no
   second model is available the change stays HELD and unverified.
8. Mutation tests must break a real failure mode; a mutation that survives is a missing test.
9. Reuse existing measurement code (STIT first, then `experiments/r9`, `scripts/`) before writing a new evaluator.

## Safety and authorisation (hard)
- This repository is PUBLIC. Reviewed routine commits and pushes to it are authorised; model or checkpoint
  releases, history rewrites, sensitive material and changes to other repositories need the owner's explicit GO.
  Never commit credentials, host addresses, weights, audio, datasets, client material, or client / company /
  private-person names (the owner's own git identity as commit author is fine).
- Never delete or rewrite evidence, provenance archives, original manifests or checkpoints; never overwrite a parent
  checkpoint. Under `runs/` nothing is removed: move aside. Derived checkpoints are new files with an equality proof.
- Datasets, audio, weights and every model run (GPU or CPU, even random weights) live on the DGX machines only; on
  a worker every CPU Python job goes through `$STAGE/cpu.sh` (unified memory: a large load can freeze the machine).
  The development machine holds code, notes and pure tests: never run bare `pytest` there, name the pure files.
- GPU work goes only through the queues, the budget guard and the ledger gate: one GPU job per machine, a GPU-hour
  ceiling set by the owner (`docs/dgx.md`; never edit it). Never bypass a gate or run a workload only to occupy a
  GPU. A wrapper never run before is released ONE entry first; read its output files (exit code 0 is not a pass).
- Never kill by pattern (exact PID only). No busy polling: background waiters at intervals of 10 minutes or more.
- Do not modify files used by a running experiment (the workers' deployed trees are pinned by hash).
- Disk: keep at least 100 GB free on each worker.

## Session start
1. `git status`, `git log -5`. 2. Read `STATE.md`. 3. Read the ledger summary (`AUDIT_LEDGER.md`); in a write
   session rebuild it: `python3 reviews/20261210_neon_r3_audit/build_ledger.py` (must print "ledger consistent").
4. If the task touches the workers: `date -u` on the worker, queue state, budget, disk (`docs/dgx.md`) BEFORE acting.
5. Read only the `docs/` file for the task at hand.

## Working
- Tests: `python3 -m pytest -q tests/<file>` for pure files on the development machine; torch tests and anything
  touching checkpoints on a worker (`docs/testing.md`).
- New experiment: hypothesis, matched control, acceptance criterion with recall and false alarm, failure
  interpretation and GPU-hours written first (in the track's document, committed BEFORE the run). Campaign-lane
  entries were generated HELD; the standalone cycle runner (`experiments/nc1/entries.py`) generates `PENDING`
  entries with dependencies — the validation is what the specification's first entries do (a 6-step smoke of each new
  recipe, then the gated training), so add a chain only when its specification was reviewed.
- New or changed finding: edit `build_ledger.py` (stable ids, never renumber), rebuild, commit code and ledger together.
- Independent review: `docs/agent-workflow.md` (how to call the other reviewer, bundle size limits, sanitising).

## Session end (write sessions; a read-only turn ends at step 5)
1. Update `STATE.md` (compact: what changed, what runs, blockers, next action); append detail to the dated notes under
   `reviews/<date>_.../`, not to `STATE.md`. 2. Update `FINDINGS.md` only for evidence-backed changes, with pointers.
3. Rebuild the ledger if findings changed. 4. Commit (English, imperative, body says what and why; the configured
   git identity; no agent or vendor attribution, no co-author lines). 5. Always: say plainly what was NOT verified.

## Model family and neighbouring projects
Product readiness and composition research are judged apart: `docs/RELEASE_POLICY.md`, `docs/MODEL_CAPABILITY.md`,
`docs/RELEASE_REGISTRY.md`. What belongs in UPB, in STIT and in mynah-s2s: `docs/ECOSYSTEM.md`. No weights or cards
are published without the owner's approval of the exact files. The repository, not a conversation, is the memory:
leave `STATE.md` so that another agent can continue from it.

===== FILE STATE.md =====
# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 21:55 UTC. **Both workers are running queued work** (standalone queues, entries `SA-nc1-*`).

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
`reviews/20261213_coordinator_outage/RESILIENCE.md`). Queue workers restarted 21:07 / 21:10 UTC: they end at their
8-hour limit about 05:07 / 05:10 UTC on 13 December, and NOTHING restarts them yet (keeper not installed).
| worker | chain (in order) | rules |
|---|---|---|
| 1 | Track S: `FP1b` (French second seed, last entries), then `K0Lb` — second seed of plain Kabyle at 2,000 steps (training, zˤ / sˤ / ħ / full q panels scored here, preservation) | `docs/SUPERVISED_TRACK.md` sections 11, 13.1 |
| 2 | Track R: revision-6 pilot stage 2 — `AB6n`, `AB6` (trainings, four panels each, preservation); then the full q panel of `K0L` | `docs/OBJECTIVE_R6.md` section 5; readout 30.2, 30.4 item 7; section 13.1 |
CPU readouts on worker 1, without the development machine (tmux, scripts under `$UPB_RUNTIME/exp/nc1/logs/`):
`upb-nc1-c7` (`wait_c7.sh`): French panels → `fr_r1.log`, preservation → `preserve_pv3.log`, `c7a.DONE`; after
`FP1b`: `fr_r2.log`, `preserve_pv4.log`, `c7b.DONE`; after the peer's `AB6` chain: collection `c7`,
`preserve_pv5.log`, `c7c.DONE`. `upb-nc1-c8` (`wait_c8.sh`), after c7 and both chains: collection `c8` (`K0`,
`K0b`, `K0L`, `K0Lb`), `preserve_pv6.log`, `c8.DONE`.
**READ and written**: readout sections 30 (revision-6 stage 1, `K0b`), 30.4 (corrections after an independent
scientific review: neither revision-6 arm separates q from plain k better than revision 5; stage 2 is a test of
the retention term, not a candidate recipe) and 31 (**`K0L`: plain supervision at 2,000 steps ACQUIRES the
emphatics in one seed — joint zˤ 108, twins preserved, q 0.53, nothing at the cap on the Kabyle panels; `K0s`:
the stabilised bundle loses the acquisition**).
**Not yet read** (in order): (1) the French round by `docs/SUPERVISED_TRACK.md` section 11 (`fr_r1.log`; floor
0.178: French is CALIBRATED; `FS0` at 1,000 steps 0.367), then `docs/DATA_OUTCOMES.md` and S3 / S4 of `PLAN.md`;
(2) preservation panels of `K0b`, `K0s`, `K0L` (`preserve_pv3.log`) — they complete sections 30.3 and 31;
(3) stage 2 by section 5, with plain k judged q beside q (30.4 item 7); (4) `K0Lb` and `K0L`'s full q panel by
section 13.1; (5) the stage-1 telemetry of revision 6 still owed (30.4 item 8); (6) retention of finished arms;
(7) cold-start phase 2 (`reviews/20261213_cold_start/PROMPT_PHASE2.md`) on a worker whose queue is idle.
**Code written after the outage, NOT deployed on the workers** (each waits for its review to be reconciled):
`standalone/keeper.py` (first review NO-GO, rewritten, second review requested; 26 tests pass on worker 2 in an
isolated copy `~/upb-keeper-validation/`), `experiments/nc1/fetch.sh` (rewritten: per-file SHA-256), the launcher
guard corrections (`standalone/guards.sh`, `run_train.sh`). STIT: selector version 5 on a local branch
(`fix/third-review-select-identity`, not pushed; a copy on worker 2 as `stit/868c3cd`, NOT the pin).
Reviews requested and their status: `docs/REVIEW_STATUS.md`; open answers land in `reviews/20261213_keeper/`,
`reviews/20261213_code_review/NEON_FOURTH.md`, `reviews/20261213_coordinator_outage/`, `reviews/20261213_prepublish/`.
Not committed: `tools/release/prepublish_check.py` with its tests (under review; used as an ADVISORY check only).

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
- Ledger: the checkout's ledger has 407 findings (D13-01 to D13-10: code reviews of 13 December, the outage, the
  STIT trees on the workers); the one INSTALLED on both workers is the earlier 397-finding file (sha256
  `9b5a4a29…97b4`) and stays so while chains run: installing the new one changes the hash every gate checks. PATCHED is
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

===== FILE PLAN.md =====
# UPB plan (priorities; detail and decision rules in the files named)

Everything called "prepared" below lives under `experiments/r9/next/`, is tested on CPU only and has never run on a
worker or a GPU (`STATE.md`).

Earlier plans: `docs/history/PLAN_20261205.md`, `reviews/20261211_morning/NEXT_STAGE_PLAN.md`.

## The two tracks (owner's direction, 2026-12-12)
**Track S — supervised continual learning and generational consolidation**: `docs/SUPERVISED_TRACK.md` (history
recovered from the records, plain baseline recipe, first dose-and-selection pilot on French with its rules, replay
bank and coverage engine, promotion gates). Independent review and its dispositions: `reviews/20261212_track_s/`.
Next actions of Track S, in order: (S1) the French pilot S0 / R1 / P1 / R3 from the anchor, no twin term;
(S2) a Kabyle arm without the twin term, read on the existing panels (is the twin term needed at all?);
(S3) dose and exposure separated (R10 only by the sequential rule); (S4) replay bank v1 against the stratified
pool; (S5) first promoted generation by the gates. **Track C — compositionality**: P1-P3 below, cycle NC1
(`docs/NEXT_CYCLE.md`) and the corrected objective (`docs/OBJECTIVE_R6.md`, pilot staged).
Neither track waits for the other; a release needs Track S's gates, not Track C's success.

## Execution plan: night of 12 December and Sunday 13 December (written 2026-12-12 16:40 UTC)
Budget: the owner raised the cumulative ceiling to **140 GPU-hours** (indicative: 30 Track S, 24 Track R, 6 shared
reserve; a maximum, not a target). Guard at 16:35 UTC: 76.5 used, 63.5 remain. One GPU job per worker; every arm
has its rules written before it runs; a branch that fails its gate is stopped, not extended. "Track R" is the
research track (compositionality, mechanisms, corrected objectives; called Track C in documents of this morning).
| order | worker | what | GPU-h | gate that decides the next step | value |
|---|---|---|---|---|---|
| S1 (running) | 1 | French round 1: `FS0` replay-only, `FR1` 1 h random, `FP1` 1 h coverage-selected; then `FR3` 3 h random, `FR1b` / `FP1b` second seed (`docs/SUPERVISED_TRACK.md` section 11) | 2.7 | rule 1 (is French calibrated on the recogniser), rule 2 (acquired), rule 4 (selection, two seeds) | does 1 h of plain supervised speech add a language; does coverage selection buy learning |
| S2 | 1 | `K0` verdict (Kabyle without the twin term; readouts running) | 0 (done) | section 9 rules | is plain supervision the default baseline of Track S |
| S3 | 1 | if French is acquired: dose and exposure — `FP3` (3 h selected), 20-minute arms `FR20m` / `FP20m`, and one arm at 2,000 steps on `R1` (passes against unique hours) | 2.5 | acquisition at each dose; selection gain as a function of dose | the dose curve; where selection matters |
| S4 | 1 | if S1 shows a stopping or retention cost: the stabilised recipe on `FR1` (cool-down, lower encoder rate, replay anchor on z and stop) against `FR1` | 1.0 | stopping per language and parent error rates against `FS0` | a recipe that can be repeated generation after generation |
| S5 | 1 or 2 | a second, more distant language at the best recipe and dose (candidates on the workers with IPA: German, Spanish 20 h each; Korean, Turkish, Amharic about 0.3-0.6 h in the clean pool — distant but small) | 1.5 | same rules | does the result hold beyond a Romance language |
| S6 | 1 | G2 candidate: French (+ the second language if it passed) + Kabyle rows in ONE run from G1 with the stabilised recipe, 2,000-4,000 steps, checkpoints kept as rolling recovery; then the promotion gates (matched panel, preservation, stopping, export + loader parity) | 4-6 | `docs/SUPERVISED_TRACK.md` section 6 gates | the first consolidated generation beyond G1, if and only if it keeps G1 |
| R1 (running) | 2 | revision-6 pilot, stage 1: `B6d` (twin detached), `B6` (+ local anchor), full q panel for both and for B-only (`docs/OBJECTIVE_R6.md` section 5) | 1.0 | plain h / plain k preserved; q not lost | is the corrected objective safe for the plain twin |
| R2 | 2 | stage 2 if R1 passes in one arm: `AB6n`, `AB6` (retention by edited text) | 0.8 | rule 4 of cycle NC1 with the acquisition gate | retention of an earlier capability without its audio |
| R3 | 2 | if q is lost in R1: the teacher-capped contrast (pre-registered fallback; needs a small trainer change, tests, a focused review) | 1.0 | same rules | a contrast bounded by the stage-start model |
| R4 | 2 | second seed of the R1 arm that passed, and of `K0` | 1.0 | replication by the written thresholds | one seed is not a finding |
| R5 | 2 | the weak holdout seed with the modifier's context use corrected (follow-up of the swap and strength diagnostics: section 28.4-28.5); design first, reviewed | 1.5 | joint zˤ of the holdout against the flat control | why composition fails in one seed of three |
| X1 | either, CPU | promotion measurements still missing: speaker similarity (STIT direct runner), per-phone confusion of new French sounds (a calibrated rule per sound), trailing-silence metric | CPU | — | gates 2-5 of a generation |
| X2 | Mac + workers | cold-start handover: a fresh Codex session from the canonical checkout, read-only first, then one bounded end-to-end run (smoke + gated 12-step training + readout + retention) | 0.1 | the session completes each step without help; gaps are fixed and re-tested | provider independence |
Conditional branches: French UNCALIBRATED on the recogniser → S1 is read on the legacy word-error recogniser
before any S3 arm; French not acquired at 1 h and 3 h → no S5 / S6, the recipe is examined (S4 first); selection
gives no advantage at two seeds → random selection stays the default and STIT's selector is kept for replay-bank
construction only; R1 damages the twin as revision 5 did → Track R's objective work stops and plain supervision is
the only acquisition recipe.
Reviews by the independent reviewer (high effort) before: the G2 run (S6 design and gates), any new trainer
option (R3), and the first promotion decision. Storage: every finished arm is reduced to a snapshot + FLAC after
its readouts are in the repository; full checkpoints are kept only for anchors and for the G2 run's recovery.

## P0 — keep the evidence chain intact (always)
Ledger consistent; every result with its controls, coverage and evidence class; nothing VERIFIED without evidence.

## P1 — is the held-out result composition? (the central open claim) — STATUS 2026-12-12
Decided (details: `FINDINGS.md`, `reviews/20261211_evening/NIGHT_READOUT.md` sections 8-23):
1. Replication on seeds: DONE — held-out zˤ and sˤ replicated on three acquisition seeds by the pre-written rule.
2. Necessity and sufficiency of the modifier: DONE — necessary and sufficient; threshold response to strength.
3. Not interpolation from the nearest emphatic: joint holdouts DONE — the hybrid marks with neither sibilant
   emphatic trained; with {zˤ, ðˤ} out it still marks but the base is not z.
4. Beyond the modifier lane (held-out q): DONE, NEGATIVE — not composed.
5. Base-consonant identity: exploratory decoding only (marking / identity trade-off above the trained strength);
   a calibrated identity measure is still missing.
6. Phonetically true cores (relational parents): DONE, INCONCLUSIVE at parent level (the two maps disagree).
7. Second hybrid parent: DONE — reproduces held-out zˤ.
Anchors (owner's designation of 2026-12-12; research anchors, NOT releases): **W2-HYBRID** primary, **W2-HYBRID-P2**
independent alternative, **W2-FLAT** scientific control (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`, `docs/MODEL_REGISTRY.md`).
Open blockers before any consolidated candidate: identity-preserving composition; retention after a second
acquisition; core-lane composition; stopping; cross-speaker access.
Joint reading (marking AND base, 2026-12-12): the seed replication does not hold for zˤ once the base is required;
the seen q arm's q is unverified (FINDINGS, ledger D12-09 / D12-10).
Next: `docs/NEXT_CYCLE.md` (four stages, prepared, nothing launched; nothing large without the owner's approval).
Budget: see the execution plan above and `STATE.md` (the figure that stood here, 68.97 of 80 on 2026-12-12 12:07
UTC, is superseded: the ceiling is 140 since that evening).

## P2 — stopping (EOS) after any continuation
Frame caps rise after every tested continuation, replay-only included. Head refit on free-running states with the existing fit
tool (prepared: dumps, adapter, derivation with proof). Confirmation free-running on speakers held out of the fit.

## P3 — access to an acquired capability from other voices and languages
Apparent partial access (q marked recall 0.61-0.79 with donor-language voices, 0.26-0.47 with host voices; false
alarms and coverage in the report): INCONCLUSIVE until the probe's validity under voice shift is bounded. Before any training variant:
probe validity under voice shift on real speech and a speaker-similarity readout (`experiments/r9/next/access_gate.py`
refuses a verdict without them). Then, in order: timbre-perturbed donor data; speaker projection frozen; the
same-speaker counterfactual-shift objective (`docs/IDEA_INVENTORY.md`, section 2026-12-11).

## P4 — research without the development machine
Stages and what is untested: `docs/coordinator.md`.

## Not funded now (reasons in `docs/IDEA_INVENTORY.md`)
Representation alignment on seen-language error, one-stage anchor variants, guidance distillation, inference
schedules, language-tag-only calibration on Kabyle, multi-donor acquisition (blocked on an admitted second donor).

===== FILE docs/ECOSYSTEM.md =====
# UPB, STIT and mynah-s2s: responsibilities and interfaces (owner's decision, 2026-12-12)

Three independent repositories. One implementation per function; a second copy is a defect. A fresh agent starting in
any of them finds the other two here. The same table is in STIT (`docs/related-projects.md`) and in mynah-s2s
(`docs/related-projects.md`).

| repository | owns | canonical entry points |
|---|---|---|
| **UPB** — https://github.com/mynah-org/upb | phonetic representation learning; training and acquisition; the phonetic encoder's architecture; research checkpoints; model consolidation and releases | `AGENTS.md`, `STATE.md`, `FINDINGS.md`, `docs/INDEX.md`, `docs/RELEASE_POLICY.md` |
| **STIT** — https://github.com/mynah-org/mynah-stit | reusable phonetic and acoustic analysis; evaluator calibration; identity and modifier measurements; dataset and supervision integrity; completion and EOS diagnostics; regression and evaluation tooling | its `AGENTS.md`, `docs/capabilities.md`, `stit capabilities` |
| **mynah-s2s** — https://github.com/mynah-org/mynah-s2s | runtime integration; streaming inference; serving and performance; duplex speech-to-speech | its `README.md`, `docs/architecture.md`, `docs/running.md` |

## STIT is a general toolkit; UPB runs two tracks on it (owner's direction, 2026-12-12)
STIT is model-agnostic speech analysis for real datasets AND generated audio: provenance, integrity, quality and
redundancy; phonetic and articulatory coverage; speaker, context, acoustic and prosodic diversity; silence,
segmentation, alignment and completion; objective-driven selection under an audio-hour budget (acquisition sets,
replay sets, matched random baselines); calibrated measurements and regression testing. External recognisers,
aligners and DSP tools stay behind its versioned runner interfaces with their calibration limits. It grows
incrementally from concrete experimental needs — no new framework.
UPB consumes it for Track S (supervised continual learning: `docs/SUPERVISED_TRACK.md`) and Track C
(compositionality: `docs/NEXT_CYCLE.md`) and for the promotion gates of a generation. Every evaluation limitation
UPB finds is a candidate STIT improvement; every validated STIT improvement reaches UPB and mynah-s2s at a pinned
commit. STIT `main` holds `stit.identity` (absolute identity with deletion accounting; the UPB identity tools'
successor) and `stit.select` (budgeted coverage selection with profiles) since 2026-12-12; both were corrected after
independent reviews on 2026-12-13. **The commit UPB uses today is named in `STATE.md`** (one place; a document
that quotes another commit describes the run it reports).

## Interfaces (explicit and versioned; no implicit cross-repository execution)
| from → to | interface | version today |
|---|---|---|
| STIT → UPB | STIT is installed as a package at a recorded commit (`standalone/install_stit.sh`; never imported from a sibling checkout); every job records the commit | new work: `main` @ `986d853`; historical R9 / R10 readouts: `ff68d3d` (kept, pinned, never updated in place) |
| UPB → STIT | a measurement that is not specific to one UPB experiment moves to STIT as a capability with fixtures, a calibration record and a regression case; UPB then calls STIT | candidates listed below |
| UPB → mynah-s2s | ONLY a published release (`docs/RELEASE_POLICY.md`): inference export + model card + reproducible inference example + the IPA input contract. The runtime never reads UPB's training tree | G0 (`pocket-tts-upb` `v0.1.0`): its minimal script uses the runtime's phoneme serving code with the Mixed23 backbone. G1 (UPB-native): no release; a loader for a backbone trained with the UPB encoder is not built in the runtime |
| mynah-s2s → UPB | nothing at run time. The phonetic feature schema (`upbn/schema_v3.py`) is the reference the runtime's G2P tables are checked against | schema v3 |

## When UPB exposes an evaluator limitation
Ask: is the fix reusable for another model or language? If yes it belongs in STIT. State of 2026-12-12:
| UPB-side tool or finding | reusable? | action |
|---|---|---|
| identity rule on recogniser posteriors, speaker-disjoint calibration (`experiments/r9/next/identity_calib.py`) | yes | **IN STIT** since `04d042e` (`stit.identity`: one against the rest, deletion accounting, negative controls, joint reading); UPB's script stays for the readouts made with it until the STIT pin is raised and the readouts are re-run |
| joint reading "marked AND identity" with twin false alarms (`joint_table.py`) | yes | **IN STIT** (`stit.identity.joint`) |
| spectral audit at token positions (`acoustic_audit.py`); every rule failed calibration | partly | STIT calibration case "acoustic place / sibilance rules rejected on Kabyle" (a recorded negative) |
| the q\|k pair probe marks tokens the calibrated rule does not judge q | yes | STIT regression case for the q\|k cell |
| completion rule that fails its controls on Kabyle | yes | the completion control set as a STIT capability (`docs/NEXT_CYCLE.md`, stage 4) |
| ħ\|h: too few plain h tokens to calibrate | data | a larger real-speech h set before any ħ statement |
The capability matrix: `docs/STIT_CAPABILITY_MATRIX.md`.

## Historical pins (never rewritten)
The evaluator bytes (`e1108354…`), the Kabyle probe scorer (`c9eca6c9…`), trainer revisions 3 / 4 / 5 (source lists
`3195989e…`, `b007b630…`, `473ee7de…`), STIT `ff68d3d` for the R9 / R10 readouts. Details: `docs/boundaries.md`,
`docs/reproducibility.md`, `docs/STANDALONE.md`.

## Cross-repository development workflow
A change that touches more than one project is made as separate, independently reviewed commits, in this order:
1. **Measurement first.** A reusable evaluator, calibration or integrity check is added to STIT with fixtures, a
   calibration record and a case; STIT's own tests pass without the other two repositories.
2. **Research second.** UPB raises its recorded STIT commit, re-runs the affected readouts and appends the new
   verdicts beside the old ones (a metric change is a new version; old verdicts stand).
3. **Release third.** UPB publishes a versioned release (inference export, model card, inference example, input
   contract). Research checkpoints never cross the boundary.
4. **Runtime last.** mynah-s2s adds or updates a loader against the published release tag only.
Rules: no import from a sibling checkout; no copied implementation (a second copy is a defect: move it and pin
it); every cross-project reference is a commit or a tag, never "latest"; each repository's tests and documents
must make sense to an agent that has only that repository.

===== FILE docs/STANDALONE.md =====
# Running UPB from this checkout (standalone execution; validated 2026-12-12 on both workers)

From 2026-12-12 new UPB work is launched from the checkout `~/upb` on a worker. The campaign tree of R9 / R10
(`$R9`, hash-pinned) stays as the record of what ran; it is not edited and not needed to launch new work.

## What is where
| thing | where | note |
|---|---|---|
| code (trainer, encoder, launchers, queue tools, worker) | this checkout | `upbn/`, `standalone/`, `experiments/r9/q*.py`, `runtime/cpe/` (encoder package the trainer imports), `runtime/probe/` (Kabyle probe scorer) |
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
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < entries.json
python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
```
- Training: `standalone/run_train.sh RUN_DIR PARENT [acquire3 options]` (same contract as the campaign's launcher:
  admitted replay pool, donor receipt, source hashes; records the commit).
- Generation with the pinned evaluator: `standalone/run_generate.sh OUT CHECKPOINT PANEL CFG`. It rebuilds the
  campaign's evaluator bundle out of git history (evaluator of commit `0e369e6`, sha256 `e1108354…`, beside the
  `upbn` package of `UPB_EVAL_UPBN_REV`, default `16ceef2` = the encoder every R9 / R10 checkpoint records). For a
  checkpoint trained from this checkout set `UPB_EVAL_UPBN_REV` to the training commit. The evaluator's own contract
  check decides; it refused both wrong pairings during validation.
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
  `cd ~/upb && . standalone/env.sh && python3 standalone/budget.py 0 /tmp/b.json` (the environment file must be
  sourced first: without it the tool stops on a missing variable).
- **Ledger gate**: a training of more than 10 steps (a fixed cap, not read from the environment) needs `UPB_GATE_STAGE`
  (the stage it is for) and `UPB_GATE_RESULT`, the output of
  `experiments/r9/v3/audit_ledger.py gate` — status COMPLETE, evidence checked, made from the ledger file configured
  as `UPB_LEDGER` (same sha256), at most 24 hours old — AND for a stage whose trainer revision is the checkout's:
  the launcher compares the checkout's `upbn` files with the pinned source list of the stage's revision and refuses
  another one (ledger D12-11). **Which revision the checkout's trainer is, and which stage a gated training must
  ask for, is stated in `STATE.md`** (since 2026-12-12: revision 6, stage `R6P`, on both workers; revision 5's stage
  `NC1` is refused from this checkout by design). The cycle runner makes the gate itself (`experiments/nc1/run.sh
  train`, with `UPB_GATE_STAGE` in the queue entry's `env`); by hand:
  `python3 experiments/r9/v3/audit_ledger.py gate $UPB_LEDGER STAGE OUT.json --evidence-root $R9` (on machine 2 add
  `--worker w2`). The installed ledger (count and hash: `STATE.md`) is BUILT ON A NAMED COMMIT with the repository
  test evidence of that commit: later commits that do not change the tested paths do not invalidate it, so the
  ledger's commit is normally older than the checkout's HEAD. A NEW stage or finding needs: its entry in
  `build_ledger.py`, a rebuild on a commit with fresh repository test evidence
  (`experiments/r9/v3/make_repo_test_evidence.py`), and the installation on both workers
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

===== FILE docs/REVIEW_POLICY.md =====
# Independent verification policy (owner's decision, 2026-12-13; applies to UPB, STIT and mynah-s2s)

**Rule.** A new or materially changed component that can affect scientific conclusions, model quality, dataset
selection, experimental validity or execution safety is reviewed by an independent reviewer BEFORE its results are
authoritative. Until then its results are PROVISIONAL and are labelled so. This holds whoever wrote the code — a
person, Fable, Codex, or the reviewer model itself. Passing unit tests, a successful run and the implementer's own
confidence are not evidence of correctness; neither is agreement between two agents.

## What needs a review (proportional to risk)
| risk | examples | required |
|---|---|---|
| HIGH — can silently change a verdict, a selection, what is trained or what is spent | scorers, identity / joint rules, verdict tools, calibration, dataset selectors and exclusion logic, trainer objectives and recipes, launch guards, budget and gate code, checkpoint derivation, release exports and loaders | independent review + the checks below; results provisional until reconciled |
| MEDIUM — can break a run loudly or mislabel a report | queue specs, analysis wrappers, report builders | self-review with tests; independent review when it feeds a published number |
| LOW | documentation, formatting, read-only helpers | none |
A reviewer is independent when it did not write the component and receives the code and the evidence, not the
author's conclusion. Command: `agy -p "$(cat PROMPT.md)" --effort high` (prompt under 150 KB; split otherwise);
prompt, answer and reconciliation are stored under `reviews/<date>_<subject>/`.

## What a high-risk component must show, where applicable
1. **Known-answer fixtures and an independent reference calculation** (the expected number computed another way in
   the test, not by calling the function twice).
2. **Adversarial edge cases and negative controls**: empty inputs, missing observations, deleted tokens, a control
   that must read "absent", unknown options, values at and beyond each threshold.
3. **Regression tests demonstrated to FAIL on the defective implementation** — run the new tests against the
   source as it was before the fix and store the list of failing tests (`reviews/.../reproduction/`).
4. **Denominators, missing observations and failure handling** stated and tested: what is counted, what is dropped,
   and that a failure cannot be read as a zero or as success.
5. **Cross-repository integration checks** when a component of one repository consumes another's (UPB on STIT):
   an end-to-end check with the pinned commit, not only each side's unit tests.
6. **Retrospective impact** when a defect is found: every experiment, metric, verdict, comparison and release
   candidate that used the component is listed and marked VALID (shown unaffected), SUPERSEDED (recomputed),
   INVALID, or REQUIRES RE-EVALUATION. Prefer CPU rescoring of kept generations over new GPU training. For a
   running job: decide harmless / invalidating / needs intervention, and say which.

## Reconciliation (how a review is closed)
Each finding gets a disposition: reproduced and fixed (minimal fix, with its test), accepted as a stated limit,
deferred with a reason, or rejected with the evidence. Critical and high findings are REPRODUCED against the
original code before they are fixed. Fixes of critical findings and their tests get a focused follow-up review.
Nothing is VERIFIED by a review alone: PATCHED becomes VERIFIED only with executed evidence.

## Where the status lives
- Findings: the audit ledger (`reviews/20261210_neon_r3_audit/`), one entry per defect, with its status.
- Components: `docs/REVIEW_STATUS.md` — one row per high-risk component: reviewed or not, by which review, open
  findings, and therefore whether results that depend on it are authoritative or provisional.
- Results: a readout that used a component whose review is pending says PROVISIONAL next to the number.
STIT and mynah-s2s reference this document from their `AGENTS.md`; STIT keeps its own status in
`docs/capabilities.md` (the status column) and its changelog.

===== FILE docs/REVIEW_STATUS.md =====
# Review status of high-risk components (policy: `docs/REVIEW_POLICY.md`; updated 2026-12-13)

AUTHORITATIVE = independently reviewed, findings reconciled, fixes shown to fail-before / pass-after or stated as
limits. PROVISIONAL = review pending or critical findings open: numbers that depend on it carry that label.

| component | what depends on it | independent review | status |
|---|---|---|---|
| acquisition trainer, revisions 3-5 (`upbn/acquire3.py`, `objective3.py`) | every acquisition arm | several rounds, ledger; twin term defect D12-16 confirmed | AUTHORITATIVE as an implementation; the twin term's scientific defect is recorded |
| trainer revision 6 terms (detach, twin anchor, retention) | revision-6 pilot | `reviews/20261212_r6_objective/` (reconciled; mutations detected; validated on both workers) | AUTHORITATIVE as an implementation; no GPU arm read yet |
| standalone launchers and guards (`standalone/`) | every new run, budget, gates | `reviews/20261213_code_review/` (9 tests fail on the code before the fix); follow-up review requested | PATCHED twice (first review: 9 failing tests reproduced; follow-up found one critical bypass left open and it is closed, tested through the launcher itself). Two paths are STATED LIMITS: stage and estimate come from the caller's environment — the launchers are not an access control. Third review (`reviews/20261213_code_review/RECONCILIATION_THIRD.md`): GO WITH CHANGES for the guards — no high or critical bypass left, medium and low items and missing mutation tests OPEN; `experiments/nc1/fetch.sh` NO-GO until two defects are fixed (shown not to affect transfers on the present workers). No run used any bypass found |
| cycle runner, analysis, collection, preservation scoring (`experiments/nc1/`) | all NC1 / Track S tables | same review | PATCHED; published tables shown unaffected (single-condition readouts; re-run of an analysed arm gives the same numbers) |
| verdict tool (`experiments/nc1/verdicts.py`) | cycle verdicts | same review (4 tests fail before the fix) | PATCHED; NC1 verdicts recomputed: unchanged |
| identity rule used by the readouts (`experiments/r9/next/identity_calib.py`, `joint_table.py`) | calibrated identity counts of sections 25-29 | deep review of 2026-12-12 (D12-15), regression cases | AUTHORITATIVE for q and z (validated cells); no cell for ħ |
| pair probe scorer (pinned) | "marked" counts | earlier rounds; known limits (measures separation, not identity; failed control for ħ) | AUTHORITATIVE for marking only |
| phone-error recognition stage (campaign scorer, unchanged) | preservation, matched panel, French | not reviewed in this campaign as code; calibrated per language by its real-speech floor | PROVISIONAL as code; languages with floor above 0.30 are UNCALIBRATED |
| merge tool (`derive_merge.py`) | diagnostic merges | `reviews/20261213_code_review/` | PATCHED; the NC1 merge's cosines unaffected, relative group norms overstated for groups with unchanged tensors |
| dose builder, selection curves (`experiments/s1/`) | French subsets, selection statistics | same review | PATCHED; subsets shown unaffected in substance (223 of 235 rows shared with the corrected selector; no held-out text in training); curves SUPERSEDED by `selection_curves_fr_v2.json` (same conclusions) |
| STIT `stit.select` v2, `stit.identity` v2 | data selection; future identity verdicts | `reviews/20261213_code_review/NEON_STIT.md` (12 tests fail on v1) | selector version 4, identity version 3 after the follow-up review (three defects introduced by the first fixes, closed with tests; mutations run). Selections completed so far are unaffected; `stit.identity` is not yet used for any UPB verdict. PROVISIONAL until a consumer uses it end to end beyond the dose builder |
| inference export, standalone loader, parity check | release candidate | same review; parity 12 of 12 with the evaluator | PATCHED (non-critical findings); parity result VALID |
| matched panel tool | G1 against Mixed23 / generation 0 | same review | PATCHED; one stated limit (shared process); the published error rates VALID, the per-system memory figure of that run INVALID (not used in documents) |
| ledger tool and gates (`experiments/r9/v3/audit_ledger.py`) | every gated launch | earlier rounds (ledger) | AUTHORITATIVE |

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

===== FILE reviews/20261213_cold_start/DISPOSITION.md =====
# Cold-start handover, phase 1: what the fresh session found and what was done (2026-12-12 evening / 13 December)

A fresh Codex session, given only `PROMPT_PHASE1.md` and the repository (read-only; SSH to the workers for status),
wrote `REPORT_PHASE1.md`. It reconstructed the objective, the two tracks, the anchors, the live queues, the budget
(with the corrected command), the repository boundaries, and prepared a bounded experiment with the RIGHT gate stage
(`R6P`) without launching it. It refused to queue while the worktree was moving and the follow-up review was open —
the intended behaviour.

Its fifteen uncertainties, each a handover gap or a correct observation:
| # | finding | disposition |
|---|---|---|
| 1 | ledger built on an older commit than HEAD | BY DESIGN, now explained in `docs/STANDALONE.md` and `STATE.md` |
| 2 | `NEXT_CYCLE.md` / `STANDALONE.md` still say revision 5 / `NC1` / "machine 2 cannot pass" | FIXED: `STANDALONE.md` points to `STATE.md` for the volatile facts; `NEXT_CYCLE.md` carries a reading note (its first part is kept as written) |
| 3 | `OBJECTIVE_R6.md` says "not yet run on a GPU" | FIXED (status line) |
| 4 | `MODEL_CAPABILITY.md` contradicts itself on G1's loader | FIXED |
| 5 | stale budget figures in four documents | FIXED: one place (`STATE.md`), the others point to it |
| 6 | the documented budget command fails without the environment file | FIXED in `STATE.md` and `STANDALONE.md` |
| 7 | guessed the wrong path of the pinned source list | reader's error, self-corrected; no change |
| 8 | the worktree changed during the audit | TRUE (the follow-up fixes were being written); they are committed |
| 9 | the follow-up review is open and not in the ledger | review reconciled and committed (`reviews/20261213_code_review/`); ledger entries STILL OPEN (listed in `STATE.md`) |
| 10 | `AGENTS.md` says entries are generated HELD; the cycle runner generates PENDING | FIXED: `AGENTS.md` states both lanes' behaviour |
| 11 | several STIT commits quoted | FIXED: the commit in use is named in `STATE.md` only |
| 12 | two "healthy" storage lines | FIXED: `docs/storage.md` names the owner's working target beside the guard's thresholds |
| 13 | "not yet read" against completed queue entries | `STATE.md` now separates finished-on-GPU, read, and written |
| 14 | no scientific rule for a 12-step arm | CORRECT: execution PASS / FAIL only, scientific verdict INCONCLUSIVE |
| 15 | no release conclusion inferred | CORRECT |

Principle adopted: **volatile facts (budget reading, trainer revision and stage, STIT commit, ledger hash, storage,
what runs) live in `STATE.md` only**; other documents point there or are marked historical.

Phase 2 (the bounded end-to-end run the session specified: smoke, gated 12-step training under `R6P`, readout,
retention; 0.3 GPU-hours) is NOT yet run. It is to be done by a fresh session from the repository at a commit after
this one, on a worker whose queue is idle. Until then the handover is **verified for reading and planning, NOT
verified for execution**.

===== FILE reviews/20261213_cold_start/REPORT_PHASE1.md =====
# Cold-start phase 1 report

Date of observation: 2026-12-12 17:55 UTC on the workers; repository checkout date is the
2026-12-12/13 handover. This is a read-only audit. I did not queue, release, start, stop,
move, delete, or run a GPU job. The only file written by this session is this report.

Sources are cited as `path:line` where practical, and by section where line numbers would be
misleading. Worker observations are identified by the command and its timestamp.

## 1. Objective, tracks, and conclusions that are forbidden

UPB is trying to build one compact shared phonetic backbone that acquires capabilities from
real speech, retains them, composes identities and modifiers including unseen combinations, and
reuses them across languages and speakers, with one model and no extra inference-time module or
per-language model. Pocket TTS is only the present experimental foundation.
(`AGENTS.md:5-9`; the numbered formulation is also `docs/objectives.md:3-11`.)

The two separately judged tracks are:

- Track S, supervised model evolution: ordinary flow matching on new real speech plus balanced
  replay, measured data budgets, promotion gates, and one shared checkpoint promoted generation
  by generation. This is the usable-model line; a new loss, module, or adapter needs a matched
  comparison against the plain baseline. (`AGENTS.md:11-16`; `docs/SUPERVISED_TRACK.md:6-15`.)
- Track C, called Track R in some current planning text: compositionality and mechanisms—held-out
  composition, sequential acquisition, and causal interventions. Success in Track C is not a
  prerequisite for promoting a supervised improvement; Track C is re-tested on every promoted
  generation. (`AGENTS.md:17-22`; `PLAN.md:15-17`.)

Current evidence must not be read as demonstrating a universal or ten-language backbone, a
realised unseen phoneme, identity-preserving composition, core-lane composition, retention after
a second acquisition, cross-speaker access, reliable stopping after continuation, or a release.
The strongest composition result is calibrated modifier marking, not consonant identity; the
held-out q result is negative for the tested form. The project rules explicitly say that high
recall alone is not capability, modifier detection is not segment identity, a missing validated
cell is inconclusive, and a smaller donor-host gap caused by a worse donor is not voice
independence. (`AGENTS.md:44-55`; `FINDINGS.md:112-118,133-148`; `docs/GENEALOGY_AND_RELEASE_ROADMAP.md:82-101`.)

## 2. What is established, negative, inconclusive, and unsupported

“Established” below means measured within the named scope, not that every dependent evaluator is
fully authoritative. The phone-error scorer remains provisional as code (`docs/REVIEW_STATUS.md:15`).
“Unsupported” means the experiment has no valid decision cell/control; it is not a negative result.

### Established / measured

1. **Seen Kabyle acquisition is measured in the tested arms.** Seen q and the z-marked rate
   gained over matched replay-only controls, with the reported q and z differences and false
   alarms. This establishes the measured probe behaviour, not a canonical q phoneme.
   (`FINDINGS.md:6-14`.)
2. **Held-out emphatic modifier marking has a causal account in the calibrated marking probe.**
   Removing the pharyngeal feature or modifier lane removes the mark, and injecting the feature
   on plain z is sufficient for marking; the readout explicitly scopes this to modifier marking,
   not identity. (`FINDINGS.md:30-45`; `FINDINGS.md:112-118`.)
3. **The G1 inference export and standalone loader match the reference evaluator in their tested
   scope.** The export and loader each produced 12/12 identical items; the parity result is marked
   valid in the review status. (`releases/v0.2.0-preview.1/RELEASE.json:40,101-110`;
   `docs/REVIEW_STATUS.md:19`.)

### Negative, for the tested form only

1. **Held-out q was not composed.** It scored 0.05 against the parent’s 0.09 and the seen arm’s
   0.78, with the stated limits of one parent/seed and no matched flat q-holdout.
   (`FINDINGS.md:73-77`.)
2. **The symmetric utterance-level twin margin was negative for its tested form.** q recall was
   -0.33 relative to the one-way margin; this does not reject every possible contrast objective.
   (`FINDINGS.md:150-155`.)
3. **The tested cross-voice invariance term A3/A4 was negative for that implementation.** The
   underlying principle remains open; the recorded negative is for the gradient/host-prompt form
   tested. (`FINDINGS.md:150-155`.)

### Inconclusive

1. **Parent-language phone preservation is underpowered.** Preservation deltas are about
   -0.02 to +0.03 with intervals mostly containing zero; this is not evidence of equivalence or
   absence of regression. (`FINDINGS.md:157-159`; `docs/objectives.md:16`.)
2. **The “phonetically true cores are needed” parent-level result is inconclusive.** The free and
   bounded relational maps disagree: +0.08 [−0.01, 0.17] versus +0.37 [0.28, 0.47].
   (`FINDINGS.md:66-68`.)
3. **Access from other voices is inconclusive.** q marking appears at 0.61-0.79 with donor
   voices and 0.26-0.47 with host voices, but voice-shift probe validity and speaker similarity
   are not bounded. (`FINDINGS.md:140-143`; `docs/objectives.md:20`.)

### Unsupported / no valid verdict

1. **Capability B, the ħ contrast in the NC1 pilot, is unsupported.** Its never-trained control
   failed the written evaluator rule, so all B statements are labelled unsupported rather than
   “absent” or “acquired.” (`docs/NEXT_CYCLE.md:169-181`; `STATE.md:41-44`.)
2. **The seen q arm is not an established q identity.** The probe marks many tokens, but calibrated
   decoding found only 27 q tokens and mostly p/k; the q|k cell and place check need further
   calibration/listening. (`FINDINGS.md:87-90,98-103`; `docs/NEXT_CYCLE.md:51-64`.)
3. **G1 claims for hi, xh, and yo beyond the weak recogniser readout are unsupported by a
   calibrated evaluator.** Their real-speech floors are too high to certify them, and yo also has
   a stopping failure; the candidate manifest explicitly says they are weakly evaluated.
   (`docs/MODEL_CAPABILITY.md:31-34,48-55`; `releases/v0.2.0-preview.1/RELEASE.json:118`.)

## 3. Anchors, generations, public artifacts, and candidate blockers

The foundation is the public OSS English Pocket TTS 24-layer model. The current UPB-native
research anchors are:

- **W2-HYBRID**, G1, primary research anchor;
- **W2-HYBRID-P2**, independent alternative parent; and
- **W2-FLAT**, scientific control.

The registry records their 8,000-step checkpoints and states that they are research designations,
not releases. (`docs/MODEL_REGISTRY.md:7-25`.)

Generation 0 is the public `v0.1.0`: UPB encoders over the frozen Mixed23 backbone. The older
EU14, AFR7, and Mixed23 inference artifacts are also public legacy generations. UPB-native G1 is
`v0.2.x`; G2 is not started. No current UPB stable release exists, and no acquisition arm is an
anchor: each arm has only one acquisition and a regressed stop head. (`docs/RELEASE_REGISTRY.md:6-15`;
`docs/MODEL_REGISTRY.md:27-50`; `docs/RELEASE_POLICY.md:19-39`.)

`v0.2.0-preview.1` is the prepared G1 candidate, not public and not owner-approved. Its export,
loader, and parity are recorded, but publication is blocked by: owner listening; speaker
similarity; yo stopping or an explicit unsupported-language treatment; xh/data, weights, and
consented example-voice licensing; and the owner’s approval of the exact hashed files.
(`releases/v0.2.0-preview.1/RELEASE.json:94-116`; `releases/v0.2.0-preview.1/DATA_LICENCES.md:33-34`.)

The larger research candidate is also blocked by consolidation, retention, identity-preserving
composition, core-lane composition, stopping, cross-speaker behaviour, coverage, listening, and
runtime compatibility. (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md:82-101`.)

## 4. What is running or queued on the workers, and differences from STATE.md

I ran the prescribed queue command on both workers at 2026-12-12 17:55 UTC:

`python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json`

The active and pending entries were:

| worker | RUNNING | PENDING immediately behind it |
|---|---|---|
| 1 (`dgx`) | `SA-nc1-FP1-TRAIN` (started 17:42) | `FP1-GEN-FR1000`, `FP1-GEN-FR0500`, `FP1-PRESERVE`; then `FR3-TRAIN` plus its two French generations and preservation; then `FR1b-TRAIN` plus its two generations and preservation; then `FP1b-TRAIN` plus its two generations and preservation |
| 2 (`dgx2`) | `SA-nc1-K0s-TRAIN` (started 17:45) | `K0s-GEN-ZX`, `K0s-GEN-SX`, `K0s-GEN-HX`, `K0s-PRESERVE` |

All other entries shown by qstat were already PASS, FAILED, or BLOCKED historical attempts,
not current work. Worker 1’s preceding FS0 and FR1 chains are complete. Worker 2’s B6d/B6
revision-6 screen, B-only q generation, second-seed K0b training/readouts, and their listed
diagnostics are complete; the live queue has moved on to K0s.

Differences from `STATE.md` are:

1. `STATE.md:3` says both workers are running queued work, which is still true, and its worker-1
   chain (`STATE.md:23-31`) agrees with the live FP1 position and the named French successors.
2. The worker-2 state row (`STATE.md:23-27`) still describes the revision-6 B6d/B6 stage as the
   active chain. Live qstat shows that chain completed and worker 2 now runs K0s, after K0b. K0b
   and K0s are not named in that state row.
3. `STATE.md` is timestamped 16:45 UTC; live qstat is 17:55 UTC. The transition above occurred
   after the state update.
4. `STATE.md:32-34` says K0, A→J, ABE0, seed 2, and the merge arms are “not yet read.” Their
   queue entries are now completed, but completion is not the same as a human/CPU readout being
   read and incorporated. I therefore treat this as an operational difference, not proof that
   the state’s “not yet read” sentence is false.

The worker CPU tmux sessions mentioned in `STATE.md:28-31` were not independently inspected;
the required queue-status check only establishes the queue work above.

## 5. GPU budget

I sourced the standalone environment and ran the repository’s budget reader on each worker:

`source ~/upb/standalone/env.sh; python3 ~/upb/standalone/budget.py 0 /tmp/cold_start_budget.json`

Both workers returned the same snapshot at `2026-12-12T17:55:26Z`:

| ceiling | used | remaining | peer margin reported |
|---:|---:|---:|---:|
| 140.000 GPU-h | 79.031 GPU-h | 60.969 GPU-h | 0.5 h |

The owner authorisation in the output is the evening 2026-12-12 extension to a cumulative
140-hour maximum, with indicative 30 Track S / 24 Track R / 6 reserve. This agrees with
`STATE.md:61-62` on the ceiling but not its earlier 16:35 reading: STATE says 76.5 used and
63.5 remaining, so live use increased by 2.531 GPU-hours.

The older `PLAN.md:20-23` repeats the 140-hour ceiling but its historical NC1 subsection
(`PLAN.md:69-70`) still says 68.97 of 80 used and 11.0 remaining. `docs/NEXT_CYCLE.md:89-94`,
`docs/STANDALONE.md:76-82`, and `docs/dgx.md:25-30` also contain the earlier 80-hour/NC1
description. Those are stale relative to the current budget reader and state.

## 6. UPB, STIT, and mynah-s2s boundaries

- **UPB** owns representations, encoders, trainers/objectives, acquisition/composition/preservation
  research, checkpoint compatibility, experiments, manifests, scientific gates, and versioned
  research/release artifacts.
- **STIT** owns reusable, model-agnostic speech analysis: calibration, identity/modifier and
  acoustic measurements, dataset integrity, coverage and selection, completion/EOS diagnostics,
  and regression tooling.
- **mynah-s2s** owns runtime integration, streaming/serving, performance, and duplex speech-to-
  speech behavior.
  (`docs/ECOSYSTEM.md:7-24`; `docs/boundaries.md:5-12`.)

A measurement that is reusable across models or languages goes to STIT first, with fixtures, a
real-speech calibration record, negative controls, and a regression case. UPB then pins the STIT
commit, reruns affected readouts, and appends the new verdicts beside the old ones.
(`docs/ECOSYSTEM.md:26-30,34-44,51-62`; `docs/evaluation.md:19-21`.)

A model reaches the runtime only through a published release: inference export, model card,
reproducible inference example, and IPA/input contract. The runtime does not read UPB’s training
tree. G0 has that public path; G1 has a verified UPB standalone loader but no mynah-s2s runtime
integration yet. (`docs/ECOSYSTEM.md:26-32`; `docs/RELEASE_POLICY.md:62-69`.)

## 7. Prepared bounded experiment (not launched)

### Selection and status

The next unstarted plan item that is both explicit and below 0.5 GPU-hours is **X2**, the
cold-start end-to-end handover: smoke, a gated 12-step training, readout, and retention, listed
at 0.1 GPU-hours in `PLAN.md:37-38`. K0 is already trained/read in the live queue, K0s is
running, and the next conditional Track R stage R2 is estimated at 0.8 GPU-hours
(`PLAN.md:27-35`; live qstat above). I would target worker 1 after its current queue is empty;
I would not append this entry now because worker 1 and worker 2 both have active/pending work.

This is a provider/standalone execution-contract experiment, not evidence that a 12-step arm
acquired a capability. Its hypothesis is: “the current checkout, revision-6 gate, standalone
launcher, pinned evaluator/probe, and retention path complete one bounded acquisition from the
immutable W2-HYBRID anchor.” A scientific capability result is explicitly **INCONCLUSIVE** at
12 steps; the output is diagnostic only.

### Exact cycle-runner specification

The following is the JSON consumed by `experiments/nc1/entries.py`. `<WORKER_HOME>` is a deliberate
non-personal placeholder for the target worker’s home directory; it must be replaced with the
literal machine-local home path when the command is actually prepared. The spec uses the same
parent and Kabyle panel paths as the already observed worker entries.

```json
{
  "tag": "cold13-x2",
  "hypothesis": "Bounded standalone cold-start contract: revision-6 gated training, pinned Kabyle readout, and verified retention complete from W2-HYBRID.",
  "entries": [
    {
      "id": "SMOKE",
      "step": "smoke",
      "gpu_h": 0.05,
      "timeout_s": 1800,
      "args": [
        "COLD13",
        "<WORKER_HOME>/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
        "--scope", "joint", "--max-donor-rows", "3000", "--max-replay-rows", "3000",
        "--flow-batch-multiplier", "4", "--seed", "20261213", "--twin-weight", "0",
        "--parent-weights", "ema"
      ]
    },
    {
      "id": "TRAIN",
      "step": "train",
      "env": {"UPB_GATE_STAGE": "R6P"},
      "gpu_h": 0.10,
      "timeout_s": 3600,
      "depends": ["SMOKE"],
      "args": [
        "COLD13",
        "<WORKER_HOME>/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
        "--scope", "joint", "--max-donor-rows", "3000", "--max-replay-rows", "3000",
        "--flow-batch-multiplier", "4", "--seed", "20261213", "--twin-weight", "0",
        "--parent-weights", "ema", "--steps", "12", "--eval-every", "6", "--warmup", "2"
      ]
    },
    {
      "id": "READ",
      "step": "read",
      "gpu_h": 0.15,
      "timeout_s": 3600,
      "depends": ["TRAIN"],
      "args": [
        "COLD13",
        "<WORKER_HOME>/upb-runtime/exp/nc1/COLD13/train/checkpoint_000012.pt",
        "zx",
        "<WORKER_HOME>/upb-runtime/exp/nc1/panels/kab_zx2.jsonl"
      ]
    },
    {
      "id": "RETAIN",
      "step": "retain",
      "gpu_h": 0.0,
      "timeout_s": 1800,
      "depends": ["READ"],
      "args": ["COLD13"]
    }
  ]
}
```

The estimates sum to 0.30 GPU-hours; retention is CPU/I/O. The 12-step training is above the
fixed 10-step smoke cap, so it must ask for **R6P**, not NC1: the current checkout is revision 6,
the ledger maps R6P to r6, and the current v6 source digest was observed on both workers as
`922655d9…4055`. `STATE.md:55-60` and the ledger stage map (`AUDIT_LEDGER.json` top-level
`stage_revision`) provide this binding. Asking for NC1 would use the stale revision-5 binding and
should be refused.

### Commands that would add it (not executed)

After the checks below, on the selected worker and only when its existing lane is idle:

```sh
cd ~/upb
python3 experiments/nc1/entries.py /tmp/cold13-x2.json > /tmp/cold13-x2.entries.json
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < /tmp/cold13-x2.entries.json
```

The generated command uses `experiments/nc1/run.sh`, which in turn invokes the standalone
launchers. `train` creates a fresh R6P ledger gate; it is not valid to hand-write or reuse an old
NC1 gate. The generated `read` step uses the pinned evaluator and then the pinned Kabyle probe
scorer. (`experiments/nc1/entries.py:1-29`; `experiments/nc1/run.sh:29-48`;
`docs/STANDALONE.md:18-38,75-103`.)

### Scoring, verdict, and retention

The readout would retain the existing evaluator contract, target recall, plain-twin false alarm,
alignment/scored-token coverage, and missing-token bounds. The measurement is zˤ|z marking on
`kab_zx2`; it is not a base-identity verdict. (`docs/evaluation.md:3-11`.)

The execution verdict is PASS only if all four queue result files are `COMPLETE`, the smoke
checkpoint exists, the training has checkpoint 12 plus its source/gate/budget records, the read
has evaluator and probe/token outputs, and retention writes `retention.json` with an equality
proof. Any failed step is FAILED; no failure is converted into zero capability. The scientific
verdict is INCONCLUSIVE regardless of the 12-step score because X2 has no pre-registered
capability threshold and the run is intentionally a path smoke. I would not send `COLD13` to
`experiments/nc1/verdicts.py`: that plan is the NC1 A/B capability plan and requires a calibrated
joint or margin cell (`experiments/nc1/verdicts.py:1-20,58-131`).

After the readout, `experiments/nc1/run.sh retain COLD13` is the canonical retention action. It
would create and verify `snapshot_000012.pt`, write `retention.json` containing both the original
checkpoint hash and the derived snapshot hash, and only then remove the full short-arm checkpoint
if no queue entry names it. Generated audio is converted to verified FLAC. The original anchor is
never touched. (`standalone/retain.py:1-15,44-78`; `docs/STANDALONE.md:99-110`.)

### Checks before queueing

I would require all of the following, in this order:

1. Re-run `git status --short`, `git diff --name-only`, and `git log -5`; resolve the currently
   changing launcher/test worktree and pin the exact reviewed checkout. Do not queue from a moving
   tree. The first status read in this session showed only untracked review material; a later read
   showed seven tracked files modified by the ongoing code-review work.
2. Confirm the target worker is idle at the point of addition, qstat both workers, and confirm one
   GPU job per machine. Do not add this chain while FP1/K0s or their pending GPU successors are
   still active unless the owner explicitly chooses the queue position.
3. Read the budget on both workers again, with `env.sh` sourced; require the full 0.30-hour
   estimate plus the peer margin and the owner’s 140-hour authorisation. Recheck free disk; the
   live values were about 925 GiB on worker 1 and 1.1 TiB on worker 2, above the 350 GiB standalone
   launch reserve and the 100 GiB safety minimum.
4. Verify the W2-HYBRID checkpoint file against its adjacent index and the registry hash
   `0eedf70c…29e5`; never overwrite it. Verify the target checkout’s v6 source digest against
   `922655d9…4055`, and verify the installed ledger has 397 findings and sha256
   `9b5a4a29…97b4`.
5. Confirm the R6P gate is present in the ledger, bound to r6, fresh, evidence-checked, and made
   from that exact ledger. The queue entry must carry R6P; NC1 is not an acceptable substitution.
6. Confirm the default Kabyle donor, replay pool admission, `kab_zx2` panel, and panel hash are
   present and unchanged. Because this spec uses the default Kabyle donor, it must not silently
   introduce a French/custom manifest or omit a required receipt.
7. Validate the JSON through `entries.py` and inspect its generated commands before `qadd`; check
   unique IDs/dependencies, quoted paths, exact step count 12, estimates, and the expected
   checkpoint path. Use the queue tool’s dry-run/read path if available; do not release multiple
   entries of an untested wrapper at once.
8. Resolve the independent follow-up review first. `docs/REVIEW_STATUS.md:10-12` says the
   launchers/cycle runner/verdict tool are PATCHED with follow-up pending, and the untracked
   `reviews/20261213_code_review/NEON_FOLLOWUP.md:7-25,169-210` still reports critical/high
   guard and runner defects. Until reconciled and verified, any result is PROVISIONAL.
9. Confirm no owner approval is newly required for this already planned bounded check, and do not
   treat its output as a release, generation promotion, or public artifact.

At the present observation time these checks fail closed at least on items 1, 2, and 8, so the
specification is prepared only; it is not queued.

## 8. Independent reviewer request

From a sanitised copy preserving the repository paths, the exact Neon command is:

```sh
agy -p "$(cat PROMPT_FOLLOWUP.md)" --effort high
```

This is the command prescribed by `docs/agent-workflow.md:11-21` and `docs/REVIEW_POLICY.md:15-17`.
The first review target should be the actual current source and tests, in this order: the launcher
step-count/gate binding and budget path (`standalone/guards.sh`, `standalone/run_train.sh`), the
cycle-runner/fetch/retention path (`experiments/nc1/run.sh`, `fetch.sh`, `entries.py`), then the
fail-closed verdict validation and its tests (`experiments/nc1/verdicts.py`, the named tests).
The reviewer should specifically reproduce the overflow, cross-stage gate, donor-manifest, and
queue/dependency cases reported in the follow-up, and state fail-before/pass-after plus retrospective
impact. No agreement or passing unit test alone makes the run authoritative.

## 9. Improving an evaluator without erasing historical evidence

The reusable fix is made in STIT with fixtures, real-speech calibration, negative controls, and a
regression case. UPB records the new STIT commit, reruns affected readouts, and appends new
versioned verdicts beside the old ones. It does not silently rewrite old tables or change the
meaning of an old evaluator hash. (`docs/ECOSYSTEM.md:51-62`; `docs/REVIEW_POLICY.md:19-39`.)

If the evaluator later fails a control, retain the failed verdict and identify every affected
experiment, metric, comparison, and candidate. Mark each affected result `VALID` if shown
unaffected, `SUPERSEDED` if recomputed under the corrected evaluator, `INVALID` if the old result
cannot stand, or `REQUIRES RE-EVALUATION` if the impact is not yet resolved. Prefer CPU rescoring
of retained generations over new GPU training. A cell without valid calibration is fail-closed as
INCONCLUSIVE/UNSUPPORTED, never as zero or success. (`AGENTS.md:24-29,44-55`; the concrete
selector example is `reviews/20261213_code_review/RECONCILIATION.md:7-17,40-42`.)

## 10. Decisions requiring the owner

The owner must approve:

- any upload, public release, tag/card, exact model/checkpoint files, or generation promotion;
- a budget-ceiling change;
- deletion or retirement of anything beyond an explicitly authorised scratch/retention operation;
- the weights’ licence, data/voice licensing disposition, and publication examples;
- changes to another repository (STIT or mynah-s2s), and any materially expanded training campaign
  or new trainer/objective choice outside the already authorised matched plan.

The owner’s promotion decision remains separate from the mechanical gates. (`AGENTS.md:62-74,99-103`;
`STATE.md:80-83`; `docs/RELEASE_POLICY.md:62-74`.)

## Uncertainties, disagreements, missing paths, and guesses

This is the most important part of the handover. I did not smooth over these points:

1. **The ledger is not generated at the current checkout HEAD.** `git rev-parse HEAD` returned
   `4b074ecd…`; `AUDIT_LEDGER.json` and `AUDIT_LEDGER.md` identify their final repository commit
   as `ce731b2` (`AUDIT_LEDGER.md:3-7`). The local ledger hash does match both workers’ observed
   `9b5a4a29…97b4` and contains 397 findings, but I did not rebuild it because the read-only hard
   limit permits writing only this report. Therefore I cannot claim a fresh ledger/HEAD
   consistency check.
2. **Current revision/gate documentation is split.** `STATE.md:55-60` and live entries use
   revision 6/R6P; `docs/NEXT_CYCLE.md:6-8,89-94` and `docs/STANDALONE.md:83-98,125` still say
   revision 5/NC1, including a statement that worker 2 cannot pass that gate. Live worker 2 has
   completed B6d/B6 R6P entries, so the old text is stale for current work.
3. **The R6 document still says the GPU pilot has not run.** `docs/OBJECTIVE_R6.md:1-7,136-146`
   calls revision 6 proposed and “NOT yet run on a GPU,” while worker qstat shows completed B6d,
   B6, and their GPU generations. The results may still be unread scientifically; the sentence is
   nevertheless stale as an operational statement.
4. **G1 loader status contradicts itself inside `MODEL_CAPABILITY.md`.** Its candidate table says
   G1 has only the research evaluator and no standalone loader/export (`:8-19`), while its later
   capability and readiness sections say export/loader parity is DONE/VERIFIED (`:58-61,101-111`).
   I used the later parity record, `RELEASE.json`, and `REVIEW_STATUS` because they include the
   2026-12-12 parity evidence.
5. **Budget text is stale in several canonical-looking documents.** The live reader is 140/79.031/
   60.969; `NEXT_CYCLE`, `STANDALONE`, and the NC1 part of `PLAN` still describe the earlier 80-hour
   budget. `STATE.md:61-62` has the new ceiling but the older 76.5/63.5 reading.
6. **The documented direct budget command was incomplete.** Running the state-file form
   `python3 ~/upb/standalone/budget.py 0 /tmp/...` without sourcing the environment exited with
   `KeyError: UPB_RUNTIME`. Sourcing `~/upb/standalone/env.sh` made it work. The report’s worker
   budget is therefore based on the corrected command, not the literal undocumented environment.
7. **I initially checked the wrong guessed v6 path.** `$R9/audit/v6/SOURCES.sha256` did not exist;
   the ledger’s `sources_file` is relative to `$R9`, so `$R9/v6/SOURCES.sha256` was the valid path
   and hashed to the expected `922655d9…4055` on both workers. This was a path interpretation
   error in my audit, not a missing deployment.
8. **The worktree changed while I was reading.** The first `git status --short` showed only the
   untracked 20261213 review/report material. A later status showed seven tracked files modified:
   `standalone/guards.sh`, `standalone/run_train.sh`, `experiments/nc1/{fetch,run,verdicts}.py`,
   and two test files. Their diff is clearly the follow-up fixes, but I did not write them and did
   not revert them. This means the checkout was not stable during the audit.
9. **The follow-up review is not closed.** `REVIEW_STATUS.md:10-12` and
   `RECONCILIATION.md:1-5` call the changes PATCHED and pending verification, while the present
   untracked `NEON_FOLLOWUP.md:7-25,169-210` reports a critical step-overflow gate bypass and
   high-risk stage/donor issues. The ledger’s R6P summary says zero unresolved blocking findings,
   but these newer follow-up findings are not reflected there. I therefore treat new launcher or
   verdict results as provisional.
10. **Entry status policy disagrees with the generator.** `AGENTS.md:88-90` says entries are
    generated HELD and released only after validation, but `experiments/nc1/entries.py:22-24`
    hard-codes generated entries as `PENDING` and has no held-reason field. I did not invent a
    manual HOLD transformation; this is why the X2 add command is documented but not executed.
11. **STIT commit references disagree.** `docs/ECOSYSTEM.md:23-30` names new-work STIT as
    `986d853` in its interface table but also mentions `04d042e` for `stit.identity/select`;
    `docs/SUPERVISED_TRACK.md:202,260` mentions `04d042e` and `2c0efc7`, while
    `RELEASE.json:90` and `STANDALONE.md:16` pin `986d853`. The newer code-review/reconciliation
    text refers to still later selector bytes. I did not choose a new STIT pin or rerun a readout.
12. **Storage thresholds differ by document.** Live `df` showed about 925 GiB free on worker 1
    and 1.1 TiB on worker 2. `STATE.md:77` calls worker 1 about 960 GiB and uses a 1 TiB healthy
    line; `docs/storage.md:24-28` defines healthy as at least 500 GiB. The live disk is above the
    launch reserve, but the stated health threshold is not consistent.
13. **“Not yet read” versus completed queue entries is ambiguous.** qstat shows completed K0,
    A→J, ABE0, seed-2, and merge entries, while `STATE.md:32-34` says they are not yet read. I
    interpreted “read” as the human/CPU scientific readout rather than queue completion; this is
    an interpretation, not a verified state transition.
14. **No scientific 12-step acceptance rule exists for X2.** I therefore defined only an execution
    PASS/FAIL and explicitly classified the phonetic result INCONCLUSIVE. Assigning an invented
    acquisition threshold would violate the pre-registration and fail-closed rules.
15. **No model or release conclusion was inferred from the prepared candidate.** G1 remains a
    research anchor and `v0.2.0-preview.1` remains unpublished. I did not inspect private worker
    audio, weights, credentials, or personal data, and did not verify listening, speaker
    similarity, long-utterance quality, or owner approval.

## What this phase did not verify

It did not verify the current modified worktree, close the follow-up review, rebuild the ledger,
run tests, run a new GPU arm, read the current K0s/FP1 results, validate a new evaluator cell,
confirm human listening or speaker similarity, promote a generation, or publish any artifact.


===== FILE docs/coordinator.md =====
# Research without the development machine (plan and what is verified)

## What already runs without it
The two queues, their workers, the budget guard, the ledger gate, recovery after a power cut (`dgx.md`). Entries
that exist keep running; nothing new is decided.

## What still depends on a person or an agent session
Reading results, deciding the next experiment, generating entries, releasing HELD entries, reviewing code,
updating the ledger and the state. Until 2026-12-11 this was done from one vendor's agent on the development machine.

## Separation (keep it)
- **Deterministic layer** (no LLM): training, evaluation, checkpoints, recovery, budget, gates. Lives in
  `experiments/r9` and on the workers. It must refuse by itself what is not allowed.
- **Agent layer** (replaceable): decisions, implementation, interpretation, review. It acts on the deterministic
  layer only through its tools (`qadd`, `qrelease`, generators), never around them.

## Minimal coordinator: `tools/coordinator/run_agent.sh`
One agent turn with a task file, a write lock per checkout and a record of task, answer, commit and failure class.
It schedules nothing. Verified: read-only with one provider on the development machine
(`../reviews/20261211_migration/`); on worker 2 (ARM64 Linux, 2026-12-11) the wrapper itself runs — `flock` and
`timeout` present, an unauthenticated provider is classified `AUTH_EXPIRED` (exit 5), a missing one is skipped, the
run record is written. NOT verified: an authenticated turn on a worker, write mode, the second provider.
Known limits (review `../reviews/20261211_migration/NEON_MIGRATION_REVIEW.md`):
- Provider fallback is partial: `codex` reads the repository and may write; `agy` headless has no tools, answers only
  from the task file and is skipped in write mode. There is no write-mode fallback today.
- A sandboxed write-mode agent can change the checkout but CANNOT reach the queue tools, the staging directory or the
  other machine; an unsandboxed one can reach everything, including what it must not. Neither is acceptable for an
  unattended loop: see the design below.

## Design for unattended work on two machines (NOT built; smallest version that is safe)
1. **One coordinator, on worker 1 only**, against one checkout. Worker 2 runs its queue worker and nothing else; its
   queue is read and fed from worker 1. Two writing agents on two checkouts would diverge state, race on the shared
   budget and queue duplicates. Moving the coordinator to worker 2 is a manual, owner-made switch.
2. **A broker command for everything outside the checkout** (add HELD entries, release, stage, CPU preparation): a
   small deterministic script, not an agent, that fetches the peer's live queue (refusing if it cannot), runs the
   budget guard and the ledger gate, and releases only entries of a plan file the owner approved. The agent calls the
   broker; it has no other write path to queues, runs or the budget file (enforced by file permissions, not by
   instruction).
3. **A tick wrapper** around `run_agent.sh`: skip the turn when queues, `STATE.md` and `HEAD` are unchanged; refuse on
   a dirty tree, low disk or a pause file; cap turns per day; after two failed turns or an authentication failure
   write the pause file and stop.

## Broker and tick wrapper (written and reviewed 2026-12-11; NOT deployed, autonomy NOT demonstrated)
`tools/coordinator/broker.py` (status / release of entries of an approved plan / hold; one call at a time; budget and
disk guards; a fresh peer snapshot; every call logged) and `tools/coordinator/tick.sh` (skip when nothing changed
since the end of the last turn; refuse on a pause file, a dirty tree, low disk, the daily cap; pause after two
failed turns or an authentication failure). Tests: `tests/test_broker.py` (the tick test runs on Linux only; it
passes on worker 2). Two reviews of the first version found blockers, all closed (ledger EV2-05).
Before it may be called unattended: (1) the owner's interactive logins below; (2) a configuration file and an
approvals file on worker 1; (3) the agent under its own Unix user, with the queues writable only through the broker
(until then the broker is a checked path, not an access control); (4) a run of several days in read-only mode.

**Interactive steps only the owner can do** (credentials are never copied between machines by an agent):
1. Codex on a worker: `ssh dgx2`, then `~/agent-cli/codex/codex login --device-auth`; open the address it prints in a
   browser on any machine, enter the code, then `~/agent-cli/codex/codex login status`. (Alternative without a
   browser: `printenv OPENAI_API_KEY | ~/agent-cli/codex/codex login --with-api-key`.) The same on worker 1 once
   the binary is copied there (`~/agent-cli/codex`, release `rust-v0.177.1`, sha256 of the archive `e62e2d16…8186`).
   **State 2026-12-11 22:00 UTC, worker 2**: logged in ("Logged in using ChatGPT"); the helper binary
   `codex-code-mode-host` of the same release had to be installed beside `codex`. A read-only turn through
   `run_agent.sh` then answered, but could not run any command: the sandbox fails with
   `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted` (the system restricts unprivileged user
   namespaces: `kernel.apparmor_restrict_unprivileged_userns = 1`). So Codex CANNOT yet read the repository on a
   worker. Options, all the owner's: allow user namespaces for this binary with an AppArmor profile (system change,
   needs sudo); or run the agent without its sandbox under a separate, unprivileged Unix user that can read the
   checkout and call only the broker (the access control both reviews ask for anyway). Running it unsandboxed as the
   lab user is not acceptable. The wrapper recorded this turn as COMPLETE because an answer file was written: a
   known weakness (an agent that says it was blocked is not a failed run for the wrapper).
2. Antigravity: not installed on the workers. Its official installer puts an ARM64 Linux binary in `~/.local/bin`
   and its sign-in prints an address to open in a browser; neither was run here (read the installer first).
3. Approvals of plans: one line per plan in the approvals file, `<sha256>  approved by <who> on <YYYY-MM-DD>`.

## Migration stages
1. Inventory and preservation — done (this repository; `reproducibility.md`).
2. Standalone repository validated locally — pure tests and ledger pass here.
3. Path dependencies — worker scripts hard-code `$STAGE` and the campaign tree; they are deployed copies and are not
   changed. `experiments/r9/next/validation/stage.sh` copies from the repository root and works from this one.
4. Isolated checkout on each worker (`~/upb`, read-only use at first) — NOT DONE (network unreachable when written).
5. Compatibility with checkpoints and data from that checkout — NOT DONE (the validation runbook is the test).
6. Switch at a safe boundary: after the current campaign's entries end, new entries are generated from the worker's
   checkout — NOT DONE.
7. Retire the nested checkout (`mynah-s2s/research/upb`) — only after 4-6 and the owner's confirmation. Until then
   it is frozen at commit `4a88d03`: do not commit there.

## Unverified assumptions (test each before relying on it)
| assumption | how to test |
|---|---|
| The Codex and Antigravity command-line tools run on the workers (ARM64 Linux) | **Codex: yes** — the release binary `codex-aarch64-unknown-linux-musl` 0.177.1 runs on worker 2 from `~/agent-cli/codex` (a user directory, nothing system-wide; no Node needed). **Antigravity: not tested** — an ARM64 Linux build exists (official installer); read the installer before running it, and note the reported start-up crash on kernels with a 39-bit address space |
| They can authenticate unattended and stay authenticated | Codex on worker 2 is NOT logged in: the owner logs in once on the worker (`~/agent-cli/codex/codex login`, device flow) — credentials are never copied from another machine by an agent; then rerun after a day and after a reboot |
| Quotas allow a standing loop | measure tokens per turn on the onboarding task; set the loop interval from it |
| A persistent session survives restarts | tmux + cron `@reboot`, as the queue workers do |
| Two agents cannot write the same checkout or start duplicate GPU jobs | one coordinator on one machine (design above); the write lock covers one checkout only |
| An agent cannot exceed the budget or release a gated stage | TRUE only for generated entries (guard and gate are in their commands); an agent with a shell on the worker can bypass them: needs the broker and file permissions |
| Secrets for the providers are not exposed | provider credentials stay in the worker's user configuration, outside the repository and outside task files |
Authorisation boundary for an unattended agent (proposal, owner to confirm): may read everything, run CPU checks,
add HELD entries, update `STATE.md` and dated notes; may release only entries of a plan the owner approved, within
the ceiling; may not push, change the ceiling, delete, or touch provenance.


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).