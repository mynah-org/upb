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
