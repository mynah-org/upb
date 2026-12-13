# Block N2: two independent design reviews before queueing, and what was done (13 December 2026)

Reviewed: `docs/SUPERVISED_TRACK.md` section 16, version 1 (commit `0ec0c07`; arms `AB0`, `K0X`, `K0W`, `T6L`),
before anything was queued. Reviewers, fresh sessions, same prompt (`PROMPT.md`): Neon, effort extra high, bundle
inlined (`NEON.md`, verdict NO-GO as written); Muse through OpenCode in the enforced read-only workspace
(`MUSE.md`, GO WITH FIXES for training, NO-GO for the generation as written). Nothing of version 1 ran.

| finding (N = Neon, M = Muse) | class | what was done in version 2 |
|---|---|---|
| N4, M: `AB0` starts from the twin-trained `A` (q already 0.27, twin package in the partners): it cannot answer plain sequential retention; readout 35 asked for a fully plain chain | CONFIRMED NEW | `AB0` dropped; `A0` (plain, rows without q, ħ, ʕ) then `A0B0` (plain, from `A0`'s EMA), the second admitted by a written rule; retention judged against `A0` on paired tokens |
| N3, M: `T6L` is not equal exposure (the twin term adds 4 targeted rows per step), is not the recipe of `B6d`, and is work on revision 6 that readout 35 suspended | CONFIRMED NEW | dropped. The revision-5 twin arm at 2,000 steps (M1) is NOT substituted: without the targeted-draw plain arm (M2, needs a trainer option) it cannot separate the loss from its draws; both stay owed together (M proposed M1 alone: PARTIALLY CORRECT) |
| N1: three rules needed joint zˤ ≥ 127, above real speech (121); q and sˤ, far under real speech, had no rule | CONFIRMED NEW (checked: real speech 121 of 150 in the tables) | rules on q recall, J, sˤ, zˤ marking, each beside real speech; no rule on a count above real speech |
| N2, M6: raw readouts contradict section 14.1 (e) | CONFIRMED NEW | EMA readouts through the step of 14.1; raw only where 14.1 flags a partner |
| N, M: the 18-token margin is about 1.3 SD of a difference of two single-seed arms (pooled SD 9.75 from the replicated arms) | CONFIRMED (the reviewers' arithmetic re-done from the tables: seen arm 112 / 100 / 118, 85 / 72, 108 / 92) | paired McNemar on the same tokens instead of count margins; two seeds for the curve |
| N, M: d' + 0.5 is under two plain-k tokens of noise and undefined at zero false alarms; the bar "plain k decoded k ≥ 45" fails real speech one time in four | CONFIRMED (ALREADY KNOWN for the second: amendment of 13.1) | J replaces d' in rules; plain k decoded k beside real speech with intervals |
| M: every locked option must be pinned (`--max-donor-rows` defaults to all rows) | CONFIRMED NEW | pinned in the specifications; compared with the partners' recorded `config.json` (K0, A read on worker 1) |
| N, M: the same-seed check at step 2,000 tests determinism, not seed noise | CONFIRMED NEW | a CPU weight comparison with `K0L` / `K0Lb` decides whether step 2,000 is generated; nothing about the margin is concluded from it |
| N: `K0W` needs the manifest size and the cap's sampling | CONFIRMED, then checked | 9,793 rows; the cap takes the first 3,000 in SHA-256 order of the file name (`upbn/acquire3.py`): pseudo-random. `K0W` waits for the curve |
| N: `K0X` on the worker of `K0L`; a second seed; parent-language panels at the intermediate steps | CONFIRMED NEW | `K0X` on worker 2, `K0Xb` on worker 1, the parent-language panel at 3,000 and 4,000 (2,000 from the partners) |
| N: check that q can be excluded from stage 1 without starving it | CONFIRMED, then checked | 3,443 rows remain without q, ħ, ʕ (string count; the count without ħ, ʕ, 4,591 removed, equals the trainer's own record for `A`) |
| M: gated plan missing; gated verdict must override counts | CONFIRMED NEW | `experiments/nc1/plan_n2.json`; stated in the rules |
| M, N: predictions (ii), (iii) of version 1 could not fail | CONFIRMED NEW | rewritten with disjoint bands |
| N6: hold every generation until 14.1 is read | PARTIALLY CORRECT | both outcomes of 14.1 prescribe EMA readouts, and the entries sit behind the diagnostic's own generations in the same queues; the generation entries are queued with their training (so that no GPU waits for the coordinator), the first EMA results of 14.1 are checked before the first of them starts, and they are removed if the EMA path is found broken |
| M: targeted-draw control (M2), plain held-out composition | ALREADY KNOWN | owed; M2 with trainer revision 7 |

## Verification of version 2 (Muse, fresh session, commit `12875a8`; `PROMPT_VERIFY_V2.md`, `MUSE_VERIFY_V2.md`): GO WITH FIXES
Every blocker of the two reviews found resolved or honestly recorded; the specifications checked against the
trainer and the runner (no option differs from the partners except steps and saves; saving and the step count
touch neither the random stream nor the schedules; the exclusion parses as three segments and removes long forms).
| fix asked | what was done |
|---|---|
| F1 a formal hold of the generations on the verdict of 14.1 | NOT added, with the reason: a dependency on the diagnostic's entries would block the GPUs on any single failed panel, both outcomes of 14.1 prescribe EMA readouts, and each generation step fails by itself if the evaluator does not record EMA weights; raw additions follow the readout |
| F2 the control row `B` has no source | stated in section 16: the existing raw readout of `B` (joint 5), an evaluator control |
| F3 `retains` in the plan contradicts rule 5 | removed: only `TWIN_DAMAGED` / `INCONCLUSIVE` bind `A0B0` |
| F4 step 2,000 needs the sˤ panel; arm names only in the plan | stated in section 16 |
| F5 rule 2 undefined in one branch; the plateau clause named no tool | UNDECIDED branch written; the plateau clause removed (the block states no plateau) |
| F6 `A0B0` without seed and worker; prediction (viii) mixed a label and a count | seed, worker and parent written; prediction by rule 5 |
| F7 scored denominator; anchor rows as arms | wording aligned; anchor rows are table references |
| F8 the EMA window grows with the step | stated under "what does not follow", with the raw readout at 4,000 if the curve moves |
