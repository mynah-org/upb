# Rolling recovery checkpoints — two independent reviews of the proposal (13 December) and their reconciliation

Proposal: `docs/RECOVERY_CHECKPOINTS.md` (analysis, measurements, design; nothing implemented). Reviews: `NEON.md`
(scientific and design; prompt `PROMPT_NEON.md`) and `MUSE.md` (design against the code, read-only enforced; prompt
`PROMPT_MUSE.md`). **The two verdicts differ; the choice between them is the owner's.**

| reviewer | verdict | core of it |
|---|---|---|
| scientific | **DEFER** | for runs of 20-80 minutes and about one unexplained reboot in several weeks, a continuous 1.4-2.2 % cost exceeds the minutes a crash loses; routine resumes add risks (selective survival of runs, a different environment after a reboot, I/O pauses that differ between arms, a 5 GB host-memory spike while the reboot of 13 December is undiagnosed). Do now: find the cause; land the resume invariants and the timing instrumentation, which are needed anyway; keep "uninterrupted or restarted from step 0"; for a long arm, one more scientific save at mid-run costs 0.14 % and no new code. Revisit when single runs exceed about 3-4 hours |
| implementation | **GO WITH CHANGES** | the core design is sound (separate directory, validity by index and hash, retention only after a durable valid point, the patch specification first). Before any code: the recovery location and one selection authority; a new branch of `qrecover.py` for this trainer; EMA and RNG presence refusals; quarantine of later files on a same-tree rollback; the writer at the existing save point with one payload builder and a finiteness check; the exact fsync ordering; handling of a write that fails for lack of space; recorded skip windows; cleanup rules; fourteen named tests |

**Where they agree (ADOPTED, no owner decision needed):**
- the resume invariants and checkpoint-chain checks of `reviews/20261213_astra_63_upb_review/TRAINER_PATCH_SPEC.md`
  come first and are needed whatever is decided here;
- the timing of the existing scientific saves is instrumented inside the trainer before any overhead is claimed
  (the proposal's in-process numbers are assumed, not measured);
- dropping optimizer state or precision in a recovery point stays rejected;
- a resumed run is recorded as such, and resuming a run that FAILED a gate is forbidden.

**If rolling recovery is implemented (now or later), the changes both reviews require are merged here:**
fixed STEP interval per block instead of wall time (the scientific review; the set of recovery steps is then the
same in every arm) and no detached hash helper; at most two resumes per run, automatic and blind to any metric;
the environment's fingerprint (driver, CUDA, PyTorch, machine) recorded and compared at resume; a GPU acceptance
test on at least six seeds plus a deterministic single-step check; every amendment of the implementation review's
list; truncated log tails kept outside the run directory.

**Coordinator's recommendation to the owner** (the owner asked for this feature; the decision is theirs):
follow the scientific review's ORDER — land the invariants and the instrumentation as the next trainer revision,
give every training longer than about 40 minutes a mid-run scientific save in its specification (the trainings
queued today already save at 2,000 / 3,000 / 4,000 or 3,000 / 4,000 steps), and implement rolling recovery with
the merged changes before the first run planned to last more than about two hours (a consolidated generation run
is the likely first). Nothing changes in the active trainer today under either choice.
