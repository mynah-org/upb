# Independent review of 13 December (`REPORT.md`, kept unchanged) — reconciliation, first pass (12:14 UTC)

The review ran no code and inspected no worker. Each finding below was checked against source, stored artefacts or
the live workers. Classes: CONFIRMED / PARTLY CONFIRMED / REJECTED / PENDING VERIFICATION. "Affected runs" names
historical results that depend on the defect, found by evidence — a static defect alone invalidates nothing, and
"no affected run" is written only where a check supports it. Fixes on `main` are NOT yet on the workers unless said
(deployed revision of both workers at 12:05 UTC: `3068d54`; STIT `fac6630`).

## P0 — operational safety
| id | finding | class | evidence | affected runs | fix and tests | deployed |
|---|---|---|---|---|---|---|
| 02 | the French curve's specification passed literal `$HOME` donor paths | **CONFIRMED, it happened** | worker 1 queue: `SA-f2-FX3-TRAIN` dispatched with `UPB_DONOR_MANIFEST='$HOME/…'`, FAILED after 2 s at 11:58:48 UTC (the donor guard refused it: fail closed), 19 dependants BLOCKED; no weights, no generation | none (nothing was produced); worker 1 idle 11:58-12:08 UTC | `experiments/nc1/entries.py` expands `$HOME/` in environment values and refuses any other variable; `tests/test_nc1_entries_env.py` (3 tests, fail before / pass after, one renders the real specification); commit `47bf5ba` | not needed for the re-run: the chain was re-rendered on the worker with absolute paths (tag `f2r1`), every input checked to exist, the manifest hash equal to the receipt `FR3` trained with; `SA-f2r1-FX3-TRAIN` RUNNING since 12:08 UTC. Failed directory moved aside (`FX3.failed_20261213T115848Z`). Design unchanged |
| 01 | budget wrapper: an unreadable peer queue becomes an empty history; a missing local standalone queue is skipped; a negative estimate lowers the test | **CONFIRMED (static)**; no overrun | source: the peer command ended in `|| echo '[]'`; `os.path.exists` skip; `float()` unchecked. Live check at 12:06 UTC with the deployed code: all three histories read (local 494 entries / 50.2 h, peer campaign 142 / 31.4 h, peer standalone 294 entries / 12.4 h = the peer's real queue length), **94.5 of 140 GPU-hours used, 45.5 remaining** | none shown: every admission of the day ran with readable queues (the guard records `unreadable: []`); a past admission during a peer outage cannot be excluded from the guard files alone — PENDING: scan `~/upb-runtime/guard*` records for a peer history of 0 entries | `standalone/budget.py` refuses all three plus non-list queues; `tests/test_budget_fail_closed.py` (8 cases, fail before / pass after); commit `47bf5ba` | **NOT deployed**: deploy at the keeper boundary on both workers with the test suite; until then admissions rest on the live check above (headroom 45 h against about 13 h queued) |
| 01b | the shell estimate check accepts any non-empty string; a fixed peer margin does not cover two simultaneous admissions near the ceiling | PARTLY CONFIRMED | the wrapper now refuses non-finite and negative estimates whatever the shell passes; concurrent admission: each worker admits one entry at a time and charges a 0.5 h margin for the peer — two entries of more than 0.5 h admitted in the same minute near the ceiling could both pass | none (headroom 45 h) | none yet for the race: with less than 5 h of headroom, admit on one worker at a time (rule, written in `STATE.md`) | — |
| 13 | ledger records disagree: 409 findings in the checked-in summary, a builder extended to 419, 397 installed | CONFIRMED (records) | `STATE.md` already says the 419-finding ledger is not installed; workers hold the ledger installed on 12 December | no gate parity is claimed for the newer findings; the R6P gates that ran are those of the installed ledger | rebuild through the builder and install at an idle boundary (owed since the morning) | no |
| — | keeper continuity | PENDING | both keepers in dry run; queue workers end about 14:53 UTC | — | watched activation at the boundary | — |

## P1 — measurement integrity
| id | finding | class | evidence | affected runs | fix and tests | deployed |
|---|---|---|---|---|---|---|
| 09 | threshold replay: rounded logits, incomplete or duplicate joins; the 1.3 s estimate | CONFIRMED (static); **G1 numbers re-evaluated and unchanged** | re-run with per-item accounting (`eos_replay_g1_pv.json`): all 154 (raw) and 178 (EMA) normal stops reproduce at the last saved frame, no capped generation holds a crossing, the join is complete, no saved value equals −1, −2 or −4. 1.3 s was already superseded by 1.59 s (release reconciliation) | the replay table of `reviews/20261213_release/STOP_FRAMES.md` stands; the five-arm Kabyle replay of `reviews/20261213_ema/tables` was NOT re-run: descriptive until it is | `experiments/nc1/eos_trace_summary.py` (replay accounting, ambiguity count, duplicate refusal, completeness flag) + 3 tests; commit `2de8691` | CPU tool, run from a copy; default threshold stays −1 |
| 10 | "better separation than every contrast arm in both seeds" | **CONFIRMED: the text was wrong** | `FINDINGS.md`: d′ 1.69 (seed 2) is below one contrast arm's 1.71; seed 2 fails the registered twin minimum (44 of 73 against 45) | the sentence, not the counts | corrected in `FINDINGS.md` (`2de8691`); the registered 92 of 150 and the failed replication at 100 are kept | — |
| 08 | STIT paired non-inferiority: duplicated unchanged observations pass a margin; balanced missingness hides harm | **CONFIRMED** (both counterexamples reproduced as failing tests) | STIT `src/stit/paired.py` at the pin | none in UPB: the stop and recognition callers pass no margin (raw counts and intervals only); no promotion used a margin PASS | STIT commit `33b7816` on the pinned branch (bound on units; `attempted_population_upper`; `missing="attempted"`); 3 tests fail before / pass after; 551 STIT tests pass. Local, not pushed | **not installed** (workers at `fac6630`); UPB callers must pass `missing="attempted"` when a margin is first used — owed with the promotion gates |
| 06 | files missing before coverage is computed; no expected roster | CONFIRMED (static) for the SCORING path; generation side already closed | the execution audit fails a generation with a missing sentence or seed; the scorer and `joint_table.py` still compute coverage over what was aligned | none shown: the c8 tables report 150/150 and 24/24 read (the review agrees); every later gate must carry the roster | **OWED**: expected-position roster per panel (panel digest × item × seed × position × role) with `[k/N, (k+N−s)/N]` bounds, in STIT (`universe`), consumed by `joint_table.py` and `verdicts.py`; until then a C1 / N2 gate is read with the panel's nominal N beside the scored counts, by hand | no |
| 07 | identity calibration: a p-dominant token is judged q; paired p-values use greedy decode and marking | CONFIRMED (static; the fixture computes as the review says) | `tests/test_identity_calib.py` asserts only a sign; threshold −4.68 | calibrated q counts are rule-specific and stay as historical counts; **no paired p-value is valid for calibrated q or J** — none was used for a verdict so far; N2's q outcome must not use them | **OWED**: third-sound and deletion fixtures at the real threshold; adoption of STIT identity v3 for new verdicts (deletion = no evidence) | no |
| — | A0b-EMA absent from the N2 plan; no readout for F2, for C1 seeds 3-4, for N2 intermediate arms | CONFIRMED | `experiments/nc1/plan_n2.json` | A0b's admission rule cannot be evaluated by `verdicts.py` until the plan holds it | **OWED today**: add the arm to the plan with a plan / specification equality test; French readout through the pattern of `readout_ema.sh` | no |
| 12 | access gate can return ACCESSIBLE when the donor declines | CONFIRMED (static; hypothetical case) | `experiments/r9/next/access_gate.py` | none: cross-voice access is recorded INCONCLUSIVE everywhere | owed before any access claim: absolute host gain and donor preservation bounds | no |
| 11 | negative results to preserve | AGREED | already in `FINDINGS.md` | — | — | — |

## P2 — training and provenance (trainer code is pinned by stage gates: nothing here is deployed without a stage review)
| id | finding | class | evidence | affected runs | fix and tests |
|---|---|---|---|---|---|
| 03 | resume can combine different pools or return an old checkpoint | CONFIRMED (static, as read) | — | **none**: on both workers the only entries that resume are the validation tests `SA-m1a/m2a-03-TRAIN-RESUME` (queue scan of 12:15 UTC); every experimental arm is a fresh uninterrupted run with `--no-initial-save` | OWED: role hashes (four manifests, tokenizer), ordered effective-pool digest and latest-index check as resume invariants, with the review's mutation tests; resumes of experimental arms stay FORBIDDEN until then (rule) |
| 04 | an empty pool never advances; non-finite gradients can reach the optimizer | CONFIRMED (static) | scan of 37 training logs on both workers (12:15 UTC): no non-finite value, no torn line, 36 runs COMPLETE at their step count | none | OWED: refuse empty effective pools and non-finite pre-clip norms before the update |
| 05 | dataset receipt: bytes parsed against bytes receipted | CONFIRMED (static) | — | French sets: the manifest `FX3` trains on today hashes to the value in the receipt `FR3` trained with (checked before queueing); the original sets are preserved and non-rebuildable, as recorded | OWED in STIT + `build_dose.py`: receipt built from the parsed buffer; no new subset is accepted before it |
| — | multi-language donor admission for a joint G2 | CONFIRMED | the launcher admits one donor language | G2 not started | a prerequisite of G2, added to `docs/RELEASE_PROCESS.md` "what the next release needs" |
| 14 | stop timing: donor row length, EMA window, shared noise | HYPOTHESIS, agreed | — | — | separated before any objective change (stop block) |

## Added after the first pass
- **"Holdout exclusions are narrower than feature equivalence"** (report, data and exposure risks): CHECKED on the
  manifest in use with a reproducible CPU command (`reviews/20261213_rev7/evidence/`): revision 6's string rule
  and revision 7's feature-equality rule remove exactly the same rows for the three exclusions used by the
  holdout and chain arms (1,218; 6,350; 5,081 of 9,793); nothing is matched only by feature equality. No holdout
  arm on this manifest is affected. Other manifests, the foundation's exposure and the prompts are not covered.
- **Budget guard's own refusals** (implementation review, finding 1): done on `main` (`f6c77dc`: non-list queue,
  unfinished attempt, bad estimate; tests fail before / pass after). Not deployed.
- **Raw / EMA complete comparison** (P1): block 14.1 read formally (`docs/SUPERVISED_TRACK.md`); the paired tool
  refused partial recognition readouts — fixed with a test (`5781bc4`).

## Not accepted as written
- "Hold autonomous admission": accepted for NEW specifications (each is rendered and its first entry watched, as
  done for `f2r1`); the queued, already-rendered work continues — its commands were inspected (no literal variable
  in any pending entry of `c1b`: their environment holds only the stage name).
- The review could not see worker state; its statements about deployment (`c6aee34`) are superseded by the live
  check above (`3068d54`).

## Order of the remaining work (no orchestration rewrite)
1. Keeper boundary (about 14:53 UTC): watched activation; deploy `main` (budget fix) with the suite on both workers.
2. Readout coverage: A0b-EMA in the plan; F2 and C1 seeds 3-4 readouts.
3. Roster and missingness bounds (STIT) before the N2 / C1 verdicts are quoted; identity fixtures.
4. Trainer invariants (03, 04) as one reviewed revision, with rev7's remaining items; receipt fix (05).
Implementation reviews of 1-4: Muse; any disagreement on a scientific reading: Neon.

## Implementation review of the fixes (Muse, read-only enforced; `PROMPT_MUSE_FIXES.md`, `MUSE_FIXES_REVIEW.md`; 12:26 UTC) — one reconciliation, no second round
The reviewer ran nothing; its fail-before statements are static. Dispositions:
| # | finding | disposition | what must happen, and before what |
|---|---|---|---|
| 1 | the guard itself (`budget_guard.hours`) should refuse non-list queues and entries with a start and no finish; estimate validated in the guard too | PARTLY ACCEPTED | a non-list queue already raises inside `hours` and is counted unreadable (refused); a started-without-finish entry is reported (`started_without_finish`) and not refused: add the refusal and direct-guard tests **before the budget fix is deployed** |
| 2-3 | STIT: `attempted_population_upper` mixes a unit-based bound with an item ratio; numeric kinds need an explicit bound; `missing="attempted"` should be the default for margins; `regress` should honour it | ACCEPTED, OPEN | the STIT commit `33b7816` stays local: redefine the bound on one population, require a finite bound for numeric values, decide the default with a version note, check `regress` — **before the commit is pushed or installed**. No UPB verdict uses it meanwhile |
| 4 | stop-trace tool: traces shorter than the end-of-speech frame are clamped silently, empty traces, duplicate manifest or observation keys, ambiguous items still in the sweep | ACCEPTED, OPEN | flag and exclude; **before the calibration pre-registration uses the tool**. The G1 re-run is not affected by the cases it could check there (0 ambiguous, complete join, every stop reproduced) |
| 5 | readout chain: expected files not bound to this chain (a stale local token file would satisfy it), a failing `--expected` inside the process substitution yields an empty list, unmapped steps omitted, no French panels | ACCEPTED, OPEN | the chain started at 12:15 for the holdout's seeds 3-4 is checked BY HAND when it ends (token files newer than the peer entries, one per expected generation); code change with the French readout, **before the French curve is read** |
| 6 | simultaneous admission near the ceiling; future snapshot times; one snapshot time file for two peer histories | ACCEPTED as a rule, code OPEN | rule in force (one worker at a time under 5 h of headroom; headroom today 45 h) |
| — | `entries.py`: duplicate ids, dependency existence, EMA arm ⇔ variable, finite estimates; plan / specification equality on capabilities | ACCEPTED, OPEN | with the next specification written |
