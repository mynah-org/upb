# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 16:45 UTC. **Both workers are running queued work** (standalone queues, entries `SA-nc1-*`).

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
   | independent reviews and dispositions | `reviews/20261212_nc1/review/`, `reviews/20261212_r6_objective/`, `reviews/20261212_track_s/` |
4. Workflow: an agent on the development machine, SSH to both workers (`dgx` = worker 1, `dgx2` = worker 2), the
   independent reviewer through `agy -p "$(cat PROMPT.md)" --effort high` locally. No agent runs on the workers.

## Running (verify before acting: `python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json` on each worker)
| worker | chain (in order) | rules |
|---|---|---|
| 1 | Track S: French round 1 — `FS0` → `FR1` → `FP1` → `FR3` → `FR1b` → `FP1b` (each: gated training, French panel at 500 and 1,000 steps, preservation panel) | `docs/SUPERVISED_TRACK.md` section 11 |
| 2 | Track R: revision-6 pilot stage 1 — `B6d`, `B6`, generations on the ħ sub-panel, the full q panel and the zˤ panel; q panel of B-only | `docs/OBJECTIVE_R6.md` section 5 |
CPU on worker 1 (tmux `upb-nc1-c3`, `upb-nc1-c4`): scoring and tables of A→J, the frozen-encoder arm, the second
seed, `K0`, the diagnostic merges and their preservation panels. Generations made on worker 2 are scored on worker
1: `bash experiments/nc1/collect.sh TAG ARM...` (Kabyle panels), `bash experiments/nc1/preserve_score.sh ARM...`
(parent languages, any `NAME@GEN_DIR`), verdicts by `experiments/nc1/verdicts.py` with `plan_nc1.json`.
**Not yet read** (first thing to do): `K0`, A→J, `ABE0`, seed 2 (`A2`, `B2`, `A2B2`, `B2A2`), `MERGE100`, `MERGE050`,
their preservation panels; then readout section 29, `FINDINGS.md`, retention of finished arms
(`experiments/nc1/run.sh retain ARM`), and the French and revision-6 readouts as they finish.

## What is established today (details and numbers: `FINDINGS.md`, readout section 28, the documents above)
- **G1 as a TTS** (matched panel, same items, prompts, seeds and recogniser): at the real-speech floor on it, cs,
  en, sw and not worse than Mixed23 or generation 0 on any of them; hi, xh, yo, rw are UNCALIBRATED on the
  recogniser; G1 stops worst (yo 7 of 24 at the frame cap). Inference export and a standalone loader are verified
  (12 of 12 items identical to the reference evaluator). Nothing is published from G1.
- **Cycle NC1, first seed**: a first capability is acquired alone (110 of 150); after a second stage it is PARTIALLY
  retained (89; the loss is in the marking, not the base), a replay-only continuation keeps it (107), the reverse
  order keeps it (116). The second capability has NO valid evaluator (its control failed): everything about it is
  UNSUPPORTED.
- **The twin term damages the plain twin** exactly in the arms that train its pair (plain h: 0, 0, 1 of 31 against
  20 of 31). Trainer revision 6 (options off by default; bit-identical to revision 5 when off) holds the corrected
  objective; it is reviewed and validated, NOT yet shown on a GPU arm.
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
- Ledger: 397 findings, installed on both workers (sha256 `9b5a4a29…97b4`). PATCHED is not VERIFIED.
- **Budget: ceiling 140 GPU-hours** (owner, 2026-12-12 evening; indicative 30 Track S / 24 Track R / 6 reserve).
  Guard at 16:35 UTC: 76.5 used, 63.5 remain. Read it with `standalone/budget.py 0 /tmp/b.json` on a worker.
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
5. Storage: worker 1 is about 960 GiB free (healthy line 1 TiB); retain finished arms before starting new families.
6. Old lanes on worker 2 (`dgx2r9t`, `dgx2r9y`) hold entries of abandoned plans: never start a worker on them.

## Decisions that need the owner
Any upload or release; a change of the budget ceiling; deleting anything that is not a listed scratch file; the
weights' licence; promotion of a generation (the gates of `docs/SUPERVISED_TRACK.md` section 6 are necessary, the
decision is the owner's).
