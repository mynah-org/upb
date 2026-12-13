Cold-start read-only takeover — starting from `AGENTS.md`/`STATE.md`, mapping contradictions and missing day-one actions with file:line evidence.

`STATE.md` at 12:20 UTC supersedes its own tables below — now checking which referenced paths actually exist in this export.

Export is a curated subset (`consistent`): no `upbn/`, `tests/`, `experiments/r9/`, ledger, or most 20261213 review dirs — verifying the remaining canonical docs and release files.

Release candidate is internally split on licence/listening/clean-env — now tracing ledger counts, trainer rev6 vs rev7, and STIT pins across all docs.

First actions are mostly worker commands whose scripts/paths are absent here — checking the exact launcher headers to quote them precisely.

Checklist audit continuing — several `[ ]` items name a goal but no executable command, owner, or prerequisite.

Checking audit-tool usage lines so the first-actions list quotes real arguments, not guesses.

Found another stale line: `STATE.md:61` says the F2 readout review is “running”, but the night reconciliation records it done.

# Cold-start handover-readiness report (phase 2, read-only)

Basis: only the files in this export. Nothing was modified, no machine was contacted, and no live state below was verified. Paths are relative to the export root.

## 1. Summary (8 lines)

- UPB is a shared phonetic backbone intended to acquire capabilities from real speech, retain them, compose unseen combinations, and reuse them across languages/speakers, with no per-language models or extra inference modules (`AGENTS.md:5-9`; `README.md:3-6`).
- Track S is plain supervised evolution: real speech, balanced replay, ordinary flow-matching, measured budgets and promotion gates, one shared checkpoint promoted generation by generation (`AGENTS.md:12-16`).
- Track C is compositionality/mechanisms: held-out composition, sequential acquisition and causal interventions, judged separately and never blocking a Track S release (`AGENTS.md:17-19`; `docs/RELEASE_PROCESS.md:8-12`).
- Released publicly is only G0 `v0.1.0` (2026-12-02): UPB encoders over the frozen Mixed23 backbone (`docs/RELEASE_PROCESS.md:17`; `docs/RELEASE_REGISTRY.md:11`).
- Staged, not uploaded, is G1 `v0.2.0-preview.1`: W2-HYBRID step 8,000 EMA weights, 39 files, `SHA256SUMS 4d844c2b…569e`, awaiting owner listening and approval (`STATE.md:34`; `releases/v0.2.0-preview.1/DECISION.md:61-64`).
- Last recorded running state (13:00 checklist, not live-verified): worker 1 `f2r1` French curve plus `n2`/`n2c`; worker 2 `c1b`, `f2w2`, `n2` (`A0B0`), `c1f`; CPU readout chains on worker 1 (`STATE.md:79-81`).
- The immediate blockers are the 14:53 UTC queue-worker/keeper boundary, undeployed budget/plan fixes, owed readout/verdict work, and the owner's release listening/approval (`STATE.md:66-77`).
- The repository is not internally consistent on deployed revisions, STIT/ledger pins, queue forecasts, release status, or open review findings (details in §3), so no live claim can be taken from text alone.

## 2. First ten actions tomorrow, in order

| # | Action — exact command/source | Enough in repo? |
|---|---|---|
| 1 | Session start in your **own clone**: `git status`, `git log -5`, read `STATE.md`, read `AUDIT_LEDGER.md`; rebuild ledger only in a write session with `python3 reviews/20261210_neon_r3_audit/build_ledger.py` (must print “ledger consistent”) — `AGENTS.md:87-88`. Two agents must not share the coordinator checkout (`docs/agent-workflow.md:60-63`). | **No, in this export**: command given, but `reviews/20261210_neon_r3_audit/build_ledger.py` and `AUDIT_LEDGER.md` are absent (no `reviews/20261210_neon_r3_audit/**` in export). |
| 2 | Worker preflight **before acting**: on each worker `date -u`, queue state, budget, disk — `AGENTS.md:89`; “read `date -u` on the worker; verify the queue before saying something runs” (`docs/dgx.md:36`). Aliases: `dgx`=worker 1, `dgx2`=worker 2 (`docs/dgx.md:3`; `STATE.md:208-210`). | **Partially**: aliases named, but addresses/home are “machine-local configuration, not repository content” (`docs/dgx.md:4-5`). No SSH user/key/config in repo (by design, `AGENTS.md:72-73`). |
| 3 | Queue/process inventory per worker: `cd ~/upb && python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json` (`STATE.md:222`; `docs/STANDALONE.md:20-23`); check tmux worker `upb-standalone` (`standalone/start_worker.sh:8-11`) and readout tmux names/markers (`STATE.md:81`). | **No, in this export**: `experiments/r9/qstat.py` absent here; on the worker it may exist under `~/upb`. Standalone vs campaign queues are listed in two places (`docs/STANDALONE.md:13` vs `docs/dgx.md:17`). |
| 4 | Keeper/boundary outcome: read `$UPB_RUNTIME/worker/standalone/keeper_cron.log`, `keeper_decisions.jsonl`, `KEEPER_ATTENTION` (`docs/STANDALONE.md:175-177`); `crontab -l` (only cited at `docs/STANDALONE.md:188`). Determine whether the watched live activation at ~14:53 UTC happened (`STATE.md:76,181-182`). | **Partially**: log paths given; the actual switch command is not. Cron template still has `/ABSOLUTE/PATH/TO/CHECKOUT` placeholder (`docs/STANDALONE.md:166`; `standalone/keeper_cron.sh:4-5`). |
| 5 | Budget live read: `cd ~/upb && . standalone/env.sh && python3 standalone/budget.py 0 /tmp/b.json` (`STATE.md:353-354`; `docs/STANDALONE.md:80-82`). Until the fix is deployed, admit one worker at a time only after a live read (`STATE.md:12-14`). | **No, in this export**: `standalone/env.sh:4-8` requires git-ignored `config/local.env` (template `config/standalone.env.example` absent here); `standalone/budget.py:57` imports missing `experiments/r9/v3/budget_guard.py`. |
| 6 | Deployed-revision inventory: worker `HEAD` (function `upb_commit` = `git -C "$UPB_REPO" rev-parse HEAD`, `standalone/env.sh:12`), STIT `current`, installed ledger count/hash vs deployed `3068d54` / fixes on `main` `47bf5ba` (`STATE.md:13`; `reviews/20261213_astra_63_upb_review/RECONCILIATION.md:7`). | **No procedure**: no documented deploy/inventory command; `git pull --ff-only` (`docs/STANDALONE.md:20`) is a launch step, not a pinned-deployment procedure. |
| 7 | Audit before quoting any table: re-run `audit_entries.py` + `audit_pairs.py`, use only VERIFIED entries (`STATE.md:57,131-132`). Usage: `audit_entries.py OUT.json SINCE_UTC_ISO [ID_PREFIX...]` (`experiments/nc1/audit_entries.py:6`); `audit_pairs.py OUT.json` (`experiments/nc1/audit_pairs.py:49`). Check `*.DONE`/`*.FAILED` markers under `~/upb-runtime/exp/nc1/logs/` (`STATE.md:81`). | **Mostly**: scripts present here; default audit prefixes at `audit_entries.py:6` predate `f2r1/c1b/n2c/c1f`, so prefixes must be supplied by hand. |
| 8 | Only if workers are idle: deploy `main` (budget fix + `A0b-EMA` plan) with the test suite at the keeper boundary (`STATE.md:32-33,66`; `RECONCILIATION.md:58`); watch the first entry of every new specification (`STATE.md:15`). Do not modify trees used by running experiments (`AGENTS.md:83`). | **No exact deploy/test command**: worker CPU tests go through `cpu.sh` with `UPB_MODEL_TESTS=1` (`docs/testing.md:13-15`), but `$STAGE/cpu.sh` path/config is worker-local (`docs/dgx.md:18`). |
| 9 | Readouts/verdicts in gated order: 14.1 gated verdicts per side + French pairs, then 14.2/14.2b (`STATE.md:52`; `docs/SUPERVISED_TRACK.md:461-462`); `A0b` verdict via `verdicts.py` from an export of `main` (`STATE.md:59`; usage `experiments/nc1/verdicts.py:41`); C1 four-seed pair when `logs/c1b.DONE` exists (`STATE.md:60`); F2 five-row table when `logs/f2.DONE` exists (`STATE.md:61`). | **Partially**: tools/usage present; several prerequisites are still owed (rosters, identity fixtures, F2 degrad­ation-rule fix) — see §6. |
| 10 | Before ending: verify staged release hashes on worker 1 and owner pack access, **without uploading** (`STATE.md:46-48`; `releases/v0.2.0-preview.1/DECISION.md:61-64,101-106`); queue the next reviewed chain so GPUs are not left idle with pending authorised work (`AGENTS.md:108-116`; `STATE.md:81`). New entries: `experiments/nc1/entries.py SPEC.json` (`experiments/nc1/entries.py:3`) then `qadd.py … < entries.json` (`docs/STANDALONE.md:22`). | **No** for upload/pack: no HF upload command/credentials, no listening-lab URL; `qadd.py` absent in this export. |

## 3. Contradictions and stale statements

### Deployed revisions / pins
- **UPB checkout**: “deployed on both workers … checkout `c6aee34`” (`STATE.md:255`) vs “deployed: `3068d54`” at 12:05 UTC, fixes on `main` `47bf5ba` NOT on workers (`STATE.md:13`; `RECONCILIATION.md:7`). The later reconciliation explicitly supersedes `c6aee34` (`RECONCILIATION.md:54-55`).
- **STIT**: “`fac6630` is the canonical pin on both” (`STATE.md:258`) vs, in the same file, worker 2 installed `66eb14b`, worker 1 `986d853`, “`fac6630` is installed with the next deployment” (`STATE.md:347-351`). `docs/ECOSYSTEM.md:31` says new work `main @ 986d853`; `docs/boundaries.md:25` (recorded 2026-12-11) says worker 1 `ff68d3d`, worker 2 `440efd3`; the Astra reconciliation says workers at `fac6630` (`RECONCILIATION.md:23`).
- **Ledger**: installed 385 findings (`docs/dgx.md:35`) vs installed 397, hash `9b5a4a29…97b4` (`STATE.md:343-344`) vs checked-in 409 (`PLAN.md:74`) vs checkout 419 (`STATE.md:342`). Reconciliation confirms the three-way disagreement (`RECONCILIATION.md:15`).
- **Trainer rev7 head**: “last reviewed commit `475543f`” (`STATE.md:172`; `reviews/20261213_rev7/evidence/README.md:6`) vs “Branch `trainer-rev7` (commit `bc35d41`…)” (`STATE.md:286`). Which head was reviewed is not stated.
- **Review status vs later readings**: rev6 “AUTHORITATIVE … no GPU arm read yet” (`docs/REVIEW_STATUS.md:9`) vs N2/C1 GPU readings recorded (`STATE.md:58-60`; `docs/SUPERVISED_TRACK.md:739`).
- **Execution path**: “git repository is never executed in place by the workers” + campaign queue table (`docs/dgx.md:7-17`) vs “new UPB work is launched from the checkout `~/upb`” + standalone queue (`docs/STANDALONE.md:3-4,13,20-23`).

### Queued work
- Header says last update 12:20 UTC and “read UPDATE 12:20” (`STATE.md:3`), but checklist says “Last edited 13:00 UTC” (`STATE.md:39`), so the header is stale relative to its own checklist.
- 12:20: worker 2 `c1b` only, “NO reviewed work after about 14:00 UTC” (`STATE.md:27-28`) vs 13:00 checklist: worker 2 also `f2w2`, `n2 (A0B0)`, `c1f`, work to ~19:30 (`STATE.md:80`).
- 09:25 queue table (worker 1 to ~16:00, worker 2 to ~16:30) (`STATE.md:110-111`) and 08:37 “Running” table (`STATE.md:238-239`) are superseded in place by the 12:20 update (`STATE.md:5`), but remain unmarked in the body.
- Readout coverage: “NOT covered … `A0b`, F2, `PXZS3/PXZS4`” (`STATE.md:128-130`) vs eight chains started 12:15-12:45 including `upb-f2-readout`, `upb-n2b-readout`, `upb-c1f-readout` (`STATE.md:81`).
- French training duration: “about 64 min” (`STATE.md:112-113`) vs “about 80 min per training, slower than the 64 forecast” (`STATE.md:79`).
- F2 readout review: “a read-only review of the script is running” (`STATE.md:61`) vs completed third-part reconciliation (`reviews/20261213_night/RECONCILIATION.md:34-42`).

### Release candidate `v0.2.0-preview.1`
- Licence: decided CC BY 4.0 (`STATE.md:137-138`; `DECISION.md:102`; `MODEL_CARD.md:156`; `RELEASE.json:174`; checklist `[x]` `STATE.md:42`) vs still “OPEN (owner)” / “waits for … licence choice” (`DECISION.md:32,57-58`; `RELEASE.json:6`; `docs/RELEASE_PROCESS.md:18`; `STATE.md:367-368`).
- Clean-environment: “a fresh-environment install test [not done]” (`DECISION.md:58-59`) vs done, incl. matched `torch 2.10.0+cu130` 3/3 byte-identical (`DECISION.md:85-96`; `STATE.md:44`).
- Phone-error table: staged `RELEASE.json:123` “not tabulated” vs measured EMA−raw table (`DECISION.md:23`), which itself flags the staged manifest as stale (`DECISION.md:23`).
- Listening pack: “delivered to the owner (ZIP … verified)” kept at worker path (`STATE.md:45`; `STATE.md:35-36`) vs “Not yet served through the listening lab” (`DECISION.md:97-99`) and “make the listening pack reachable … (the existing listening lab)” still to do (`STATE.md:148-151`).
- Candidate status: “nothing is a release candidate” (`FINDINGS.md:170`); “not yet a release candidate” (`docs/MODEL_CAPABILITY.md:111`) vs “CANDIDATE COMPLETE” / “READY FOR THE OWNER’S APPROVAL” (`docs/RELEASE_REGISTRY.md:12`; `DECISION.md:61-64`; `docs/RELEASE_PROCESS.md:18`).
- Trailing silence: 1.3 s (`docs/MODEL_CAPABILITY.md:51`) vs 1.59 s (`DECISION.md:29`); reconciliation notes 1.3 s was already superseded (`RECONCILIATION.md:21`).

### Budget
- Chronological figures with no single current value: 81.1 (`STATE.md:353`), 85.1 at 07:21 (`STATE.md:115,224`), 94.5 at 12:06 (`STATE.md:12`), 95.5 at 12:36 (`STATE.md:78`). Tomorrow’s value must be re-read live.
- Indicative split 30 Track S / 24 Track R / 6 reserve sums to 60, not the 140 ceiling (`STATE.md:352`; `PLAN.md:20-21`); the 80 h era is noted superseded only for the old total (`PLAN.md:121-122`).

### Review findings open
- `docs/REVIEW_STATUS.md:10-18` (launchers/cycle runner/verdict tool “PATCHED”, STIT selector 4) vs Astra/Muse lists still open: rosters `06`, identity fixtures `07`, trainer invariants `03/04`, receipt `05`, access gate `12`, STIT `regress`/`missing="attempted"`, stop-trace and readout-chain defects (`RECONCILIATION.md:24-27,33-36,68-73`; `STATE.md:67-72`). STIT is also “selector 5, identity 3” at `fac6630` (`STATE.md:347`).
- Budget-guard refusals: “done on `main` (`f6c77dc`)” (`RECONCILIATION.md:45-46`) vs “add the refusal … before the budget fix is deployed” still PARTLY ACCEPTED (`RECONCILIATION.md:68`).
- `FINDINGS.md:137-138` “nothing is on the export / anchor not read through same path” and `FINDINGS.md:200` “GPU-dependent code … never executed on a worker” vs 14.1 formal EMA reading (`docs/SUPERVISED_TRACK.md:456-497`) and 2026-12-12 standalone validation (`docs/STANDALONE.md:40-59`).
- Codex login: worker 2 logged in 2026-12-11 22:00 (`docs/coordinator.md:58-59`; `docs/STANDALONE.md:65-67`) vs “Codex on worker 2 is NOT logged in” in the same coordinator file (`docs/coordinator.md:88`).
- Migration stages “NOT DONE” for isolated worker checkout (`docs/coordinator.md:77-80`) vs launched from `~/upb` since 2026-12-12 (`docs/STANDALONE.md:3`).
- Worker allocation: both tracks on both workers (`AGENTS.md:20`) vs worker 1 = Track S / worker 2 = Track C (`STATE.md:101-102`) vs “preference, not a rule” (`docs/RELEASE_PROCESS.md:77-80`).

## 4. Owner decisions pending (and where recorded)

Truly pending:
- **Listen** to the 22 samples + 5 suspected incomplete generations — a condition of upload (`STATE.md:46`; `DECISION.md:103-104`).
- **Approve (or not) exactly the 39 staged files**, then upload/verify/registry (`STATE.md:48`; `DECISION.md:105-106`; `docs/RELEASE_PROCESS.md:63-65`).
- **Push STIT local commits** after owner review; install/record new pin (`STATE.md:88`); other-repo changes need explicit GO (`AGENTS.md:70-71`).
- **Budget ceiling change** — only the owner (`STATE.md:374`; `docs/dgx.md:25-28`).
- **Promotion of a generation** — gates necessary, decision owner’s (`STATE.md:375-376`; `docs/SUPERVISED_TRACK.md:111-112`).
- **Deletions** beyond listed scratch files; historical checkpoints/whole directories (`STATE.md:374`; `docs/storage.md:68-71`); family manifests approved group by group (`docs/storage.md:73-74`).
- **Track allocation proposal** — recorded, NOT adopted, owner’s (`PLAN.md:48-49`).
- **Coordinator authority**: unattended-agent boundary “proposal, owner to confirm” (`docs/coordinator.md:94-96`); broker approvals file (`docs/coordinator.md:49-51,70`); Codex login on worker 1, Antigravity install/sign-in, AppArmor/user-namespace or separate-user choice (`docs/STANDALONE.md:65-73`; `docs/coordinator.md:53-69`).
- **Retire nested checkout** only after migration + owner confirmation (`docs/coordinator.md:81-82`); **move hub default branch off `v0.1.0`** only when owner decides (`docs/RELEASE_POLICY.md:35-37`).

Recorded as decided but contradictorily still shown open: weights licence CC BY 4.0 / code MIT / EOS default −1 (`DECISION.md:102`) — see §3. Tomorrow this needs explicit confirmation, not a new choice assumed by the coordinator.

## 5. What could not be determined from this export

Expected location in brackets:
- Live time, queue entries/dependencies, running jobs, tmux readout chains, GPU sampler, disk/budget — [workers via SSH, `AGENTS.md:89`; `docs/dgx.md:36`; `STATE.md:81`].
- SSH alias resolution, user, keys — [machine-local `~/.ssh/config`, deliberately not in repo: `docs/dgx.md:4-5`].
- `config/local.env` values (`UPB_PEER_SSH`, `UPB_BUDGET_CEILING` authorisation file, runtimes/stage/python) — [worker `~/upb/config/local.env`; required by `standalone/env.sh:4-8`; template absent here].
- Whether the 14:53 keeper activation and/or `main` deployment happened, and the 809-test result — [worker crontab/logs/git HEAD; intended only at `STATE.md:66,76,257`].
- Installed STIT commit per worker and installed ledger hash/count — [worker `~/upb-runtime/stit/current`, ledger gate files; conflicting text at `STATE.md:258,343-351`].
- Owner download-folder path, listening-pack URL/lab, owner contact route for approval — [outside public repo; cf. `STATE.md:35,148-151`; `DECISION.md:97-99`]. No HF/GitHub credentials or upload command — [`docs/RELEASE_PROCESS.md:63-65` gives prose only].
- STIT checkout containing unpushed `33b7816` / `feature/dataset-receipt` — [no path given, `STATE.md:88`; `standalone/install_stit.sh:8` clones only the public repo].
- Whole referenced trees absent from this export: `upbn/`, `tests/`, `experiments/r9/`, `experiments/s1/`, `runtime/`, `inference/`, `scripts/`, `config/`, ledger builder, `trainer-rev7` branch, most `reviews/20261213_*` dirs (`AGENTS.md:43-49`; `docs/STANDALONE.md:9-16`; `tools/release/stage_release.sh:12-13` copies missing `inference/upb_tts.py`/`upbn/*`). Expected in a full clone / worker `~/upb`, not derivable here.

## 6. Is the cumulative checklist usable as the single list of open work?

No. It is the best index (`STATE.md:38-95`, sections A–H), but not a single executable list:

- It duplicates older next-action lists that are not marked superseded item-by-item: UPDATE owed list (`STATE.md:20-25`), RESUME “Next actions” (`STATE.md:180-188`), “Running” next list (`STATE.md:293-302`), open blockers (`STATE.md:361-371`).
- Its own claim — “Each line names where its evidence is or what the next executable action is” (`STATE.md:39`) — fails for: owner listening/approval with no pack route or upload command (`STATE.md:46,48`); stop-calibration pre-registration and STIT completion check with no file/command (`STATE.md:54-55`); guard-record scan, rosters, identity fixtures, trainer invariants, receipt, access-gate bounds (`STATE.md:67-72`); keeper live switch and runner reuse-path closure with no switch/edit command (`STATE.md:76-77`); rev7 remaining findings (`STATE.md:85`); STIT rosters/receipts/matrix (`STATE.md:89-90`); cross-repo documentation (`STATE.md:95`).
- Several `[~]` lines bundle many sub-items under one mark (`STATE.md:52,58-61,88`), so done/open subparts cannot be ticked independently. Some `[x]` evidence points to files absent here (PDF source `STATE.md:47`; `/tmp/make_pack.py` worker pack `STATE.md:45`).

## 7. Invoking the two reviewer channels

Channel mapping is stated outside the workflow file: “Muse for implementation reviews, Neon for scientific decisions and release gates” (`STATE.md:102-103`), repeated at `RECONCILIATION.md:62`. Roles generally: design/methodology reviewer before implementation, implementation reviewer after, reading actual source/tests (`docs/agent-workflow.md:3-8`).

- **Scientific (Neon/Antigravity)**: `agy -p "$(cat PROMPT_INLINE.md)" --effort high`; headless = no tools, inline every file, keep bundle <150 KB (silent truncation ~190 KB), marker at end; builder `reviews/20261211_afternoon/build_inline.py` (`docs/agent-workflow.md:16-19`; also `docs/REVIEW_POLICY.md:16`). Sanitise bundles, save prompt+answer under `reviews/<date>_<topic>/` (`docs/agent-workflow.md:44-45`).
- **Read-only implementation (OpenCode/Muse)**: `REVIEW_MODEL='provider/model#variant' tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX` (`docs/agent-workflow.md:20-23`); script usage/env at `tools/review/opencode_review.sh:2-6`, model+prompt at `:14`, workspace hash/tool check at `:12-15,31`. Workspace must be an exported copy (`git archive COMMIT | tar -x -C WORKSPACE`), never a live checkout; deny-all except read/glob/grep/list; outputs stay outside until sanitised/reconciled (`docs/agent-workflow.md:24-35`). Codex is the documented alternative: `codex exec -m <model> … -s read-only …` in a copy (`docs/agent-workflow.md:12-15`).
- Closure: one `RECONCILIATION.md` per review with fixed classes; critical findings reproduced, fail-before/pass-after tests; no second round for low impact (`docs/agent-workflow.md:39-43`); high-risk changes use two reviewers in fresh, unshared sessions (`docs/agent-workflow.md:36-38`).

**Well enough to run without the previous coordinator? Attemptable, not reliably.** Missing/ambiguous: fixed Neon=scientific vs Muse=implementation mapping contradicts “interchangeable … use whichever is available” (`docs/agent-workflow.md:36-38` vs `STATE.md:102-103`); model names are placeholders (`<model>`, `provider/model#variant`) and auth/install is owner/user setup (`docs/agent-workflow.md:23`; `docs/STANDALONE.md:65-73`); the Neon bundle builder and any sanitiser script are referenced but absent here (`docs/agent-workflow.md:19,44-45`); no canonical prompt template; fresh-session flags per tool unspecified; Codex sandbox “may not be able to run pytest” (`docs/agent-workflow.md:15`), so fail-before evidence cannot come from that reviewer alone.

## Five most important documentation fixes (most important first)

1. **Replace layered `STATE.md` with one dated live-state table** (worker HEADs, queue entries, keeper mode, budget, disk, readout markers, verification commands/timestamps); mark all superseded sections inline instead of relying on `STATE.md:5`.
2. **Publish one canonical pin record** (UPB deployed/main, STIT per worker, ledger count/hash, trainer stage/revision, evaluator/scorer) and regenerate `ECOSYSTEM`, `dgx`, `STANDALONE`, `REVIEW_STATUS`, `MODEL_CAPABILITY`, `FINDINGS` from it — eliminating §3 pin contradictions.
3. **Fix release-candidate status everywhere to one truth** (licence decided?, listening-pack location/URL, clean-env done, approval-only remaining) and add the exact upload/verify commands + credential-owner step (`docs/RELEASE_PROCESS.md:60-65` is currently prose).
4. **Make every checklist item executable**: owner, prerequisite, exact command/spec file, expected marker/file, worker and deadline per `[ ]`/`[~]` sub-item; split owner-blocked items from agent items (`STATE.md:38-39` claim vs §6).
5. **Complete the reviewer runbook and export manifest**: fixed channel mapping, concrete model/auth/install steps, working bundle-builder/sanitiser (or remove references), prompt template, fresh-session flags, canary command; and list intentionally-omitted trees (`upbn/`, `tests/`, `experiments/r9/`, `config/`, ledger) so a cold-start agent knows what a full clone must supply.