# Independent review of the XZS seed-replication entries (Neon, high effort, 2026-12-12) — dispositions

Prompt and answer beside this file. Each finding was checked against the code before a decision.

| # | reviewer severity | finding | checked | disposition |
|---|---|---|---|---|
| 1 | BLOCKER | panel entries carry a 60-hour ceiling on the command | `budget_guard.py`: the ceiling on the command is a fallback; a valid `audit/budget_ceiling.json` (80 h, present on both workers and recorded in every budget file of tonight) replaces it. Panels with "60" on the command ran tonight under the 80-hour ceiling | REJECTED (not a defect of these entries; behaviour documented in the guard) |
| 2 | MAJOR | reading rule: no twin false-alarm condition, endpoint narrowed to zˤ, interval / floor / mixed outcome not fixed | correct | PATCHED before any result: raw rates, 95 % speaker bootstrap, false-alarm condition, floor on the hybrid rate, sˤ as its own statement, mixed outcome = NOT REPLICATED |
| 3 | MAJOR | worker-1 fetches could wait 4 × 7 h if worker 2's gate fails | correct | PATCHED in the release procedure: worker-1 entries are made PENDING only after worker 2's gate has passed (stated in the generator) |
| 4 | MINOR | same gate id and evidence file names on the two workers | per-machine files; the budget guard sums each queue file separately and does not key on ids across queues | REJECTED |
| 5 | MINOR | the next fetch depended on one of the two panels; fetch and parent preflights | first part correct | PATCHED (depends on both panels); preflights left as in the reviewed seed-1 pattern (the trainer wrapper verifies the parent identity, the fetch script verifies against the training index) |
| 6 | MINOR | gate estimate omits worker-1 panel hours; test blind spots; file handle | panels carry their own guard (0.15 h each); tests extended; handle closed | PATCHED (tests, handle); estimate unchanged |

To enter in the audit ledger with the next ledger build (with the intervention-table inventory defect found the same night).
