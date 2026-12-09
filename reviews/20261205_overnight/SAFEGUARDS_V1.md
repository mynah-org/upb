# UPB queue / job safeguards v1 (2026-12-05)

Bounded implementation of the minimal executable safeguards approved after the overnight failure audit
(`reviews/20261205_overnight/out/FAILURE_AUDIT.md`, `SAFEGUARDS.tsv`, `CROSS_REVIEW.md` item 4). CPU only; no GPU job was
started and no research queue entry was edited. All times UTC (worker `date -u`).

- Worker A = `dgx` (host spark-950f, lane dgx1). Worker B = `dgx2` (host edgexpert-944a, lanes dgx2 and dgx2b).
- Deploy: 07:35:33Z (A) / 07:35:35Z (B) for helpers and scripts; 07:40:38Z (both) for `queue_worker.py`.
- Final fault-injection run: 07:40:49Z (both). Restart: 07:43:32Z to 07:44:41Z. Post-restart checks: 07:45:04Z to 07:45:27Z.
- **queue_worker.py sha256 on both machines: `0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c`**
  (before: `5c459fcb4ad3a1e0b5aa5fd9ea1fb3110a55861fc86dc0692f449510c5b628f1`, identical on both).
- Live workers run the new code: dgx1 PID 3344474, dgx2 PID 1416932, dgx2b PID 1416941 (details in "Restart record").

## Status per safeguard

| # | Safeguard (audit IDs) | Status | Where |
|---|---|---|---|
| 1 | Artifact completeness, not markers (F01, F18) | DONE, tested both machines | `jobs/verify_artifacts.py`, `jobs/verify_lib.sh`, queue_worker `expect`, `run_job.sh`, `b40_pregen.sh`, `b40_gen.sh`, G2P `jobs/*.expect.json` |
| 2 | Taxonomy preserved (F09) | DONE, tested both machines | queue_worker: `raw_status`, `taxonomy`, `artifact_state` on every run record and queue entry; wrappers write taxonomy too |
| 3 | Dependency readiness (F02, F09) | DONE, tested both machines (wk_wait.sh on B only) | queue_worker `requires`; `weekend_dgx2/wk_wait.sh` explicit allow-list |
| 4 | Destination preflight (F03) | DONE, tested both machines | `jobs/preflight_dest.sh`; queue_worker `preflight` |
| 5 | Queue write lock + singleton + heartbeat (F12) | DONE, tested both machines; live-lane singleton verified | queue_worker; queue editors `qedit.py`, `qadd.py`, `qins.py`, `qallow.py`, `qappend.py` (x2), `qdeps.py` |
| 6 | Readout input identity (F06, F17) | DONE, tested on B (scripts exist on B only); helper tested on both | `jobs/assert_inputs.py`, `weekend_dgx2/arm_readout.sh`, `weekend_dgx2/wk_b30u2.sh` |
| 7 | Fault-injection tests | DONE: A 25 FIRED + 6 controls PASS (6 N/A = B-only scripts), B 39 FIRED + 10 controls PASS, 0 FAILED | `regression/smoke/qtest_safeguards/test_safeguards.py` |

Nothing was DEFERRED.

## What each safeguard does and how to use it

### 1. Artifact completeness (`verify_artifacts.py`)
- `python3 ~/fable-upb-staging/jobs/verify_artifacts.py RUN_DIR [EXPECT.json] [--expect-results REL=N[:STATUS]]... [--out REPORT.json]`;
  exit 0 VERIFIED, 1 MISMATCH (one `MISMATCH ...` line per failure on stderr), 2 unreadable spec.
- EXPECT spec stages: `results` (status, exact `records`, empty `not_generated`, `fields`, key set), `glob` + `count`
  (zero-byte files fail), `exists`, `nonempty`, `jsonl` (rows, `key_fields` + `keys` / `keys_file` / `key_count`,
  `require_values`), `sha256sums` (+ `require_listed`, `only_listed`); `parent` (RUN_DIR/results.json status);
  `children` (every child results.json below RUN_DIR must be COMPLETE with an empty `not_generated`: catches
  "INCOMPLETE child 0 / 208 under a COMPLETE parent"). Paths relative to RUN_DIR unless absolute; `~`/`$HOME` expanded.
- **queue_worker:** an entry field `"expect": "<path>"` (interpolated like other fields, e.g. `{run_dir}`) or an inline
  object runs the verifier on the run dir after the command (report `RUN_DIR/verify_artifacts.json`, log `verify.log`).
  Only a verified run can be PASS; a mismatch gives `status INCONCLUSIVE`, `taxonomy TECHNICAL_FAILURE`,
  `artifact_state INCOMPLETE`. Entries without `expect` still run as before (legacy statuses unchanged) but get
  `dispatch_warning` and `artifact_state UNVERIFIED`, which cannot satisfy `requires READY`.
- **`g2p_microtrain/run_job.sh`:** COMPLETE only with rc 0 AND the marker on its own line (`grep -x`, both spellings
  `<JOB>_DONE` / `<JOB>_DONE rc=0`) AND `verify_artifacts.py` passing `jobs/<JOB>.expect.json`. No spec means refused
  before any GPU work (`PREFLIGHT_FAILED`, taxonomy BLOCKED). Specs written for the five prepared jobs: E-OLD / E-NEW
  1024 wavs + GEN_DONE, E-BASE6 232 wavs + GEN_DONE, T-OLD / T-NEW endpoint `checkpoint_00016250.pt` listed in the
  milestones SHA256SUMS and matching. Read-only check at 07:40Z: all five existing outputs VERIFIED, so the specs do not
  reject valid outputs (reports: `runs/g2p_spec_check_20261205/`).
- **`b40_pregen.sh` / `b40_gen.sh`** (shared pattern `jobs/verify_lib.sh`: `wk_expect_count`, `wk_verify`,
  `wk_incomplete`): expected records per substage come from the item files (items whose voices hold `host`, times
  seeds, `--only-roles`), because `wk_gen.py` prints `DONE` even when it stops early. pregen writes COMPLETE only when
  every candidate's cand / stress_cand / h1 verifies, otherwise `INCOMPLETE` + TECHNICAL_FAILURE with a per-substage
  READY / INCOMPLETE map (`stage_state`). It also fixes the old `pregenerated` list, which recorded "cand" three times.
  `b40_gen.sh controls` verifies c_base / c_ta / c_kab. `b40_gen.sh cand` reuses a pre-generation only when all three of
  its substages verify (report written in the NEW run dir, never into the historical one), and writes COMPLETE only
  when cand / stress_cand / h1 verify and parity.json, hold/per.json and stress/per.json exist.

### 2. Taxonomy (queue_worker)
- Every queue entry update, `provenance.json` and `runtime_registry.jsonl` row now carry `raw_status` (the child's own
  status, or NO_RESULT / INVALID_RESULT / STALE_RESULT / PREFLIGHT_FAILED / NOT_ADMITTED), `taxonomy`
  (TECHNICAL_FAILURE / BLOCKED / INCONCLUSIVE / FAIL / PASS) and `artifact_state` (READY / INCOMPLETE / UNVERIFIED / NONE),
  plus `killed`, `verified`, `verdict` (copied from the result's `verdict` / `decision`) when set.
- Non-zero rc, timeout or resource-limit kill: `status FAILED`, `taxonomy TECHNICAL_FAILURE`, never PASS, even when the
  child writes COMPLETE and exits 0 after TERM. A result file older than the run start counts as a stale result
  (TECHNICAL_FAILURE). A child's own `taxonomy` field is preserved, except that it can never turn a non-PASS into PASS,
  and TECHNICAL_FAILURE / BLOCKED from the child downgrades a would-be PASS to INCONCLUSIVE.
- TERM path fixed: TERM to the process group, bounded wait (15 s), then KILL of the group. The old resource-limit path
  could raise an unhandled timeout and leave an entry RUNNING.
- Legacy status strings and allow-lists are unchanged (PASS / FAIL / INCONCLUSIVE / FAILED). The new status `BLOCKED`
  is used for preflight failures and non-admissible entries; it is not in the default allow-list, so dependents of a
  BLOCKED entry do not run.

### 3. Dependency readiness
- queue_worker entry field `"requires": [{"id": X, "artifact_state": "READY" | [...], "queue": "<other lane queue>"?,
  "run_id": "..."?, "result_sha256": "..."?}]` (strings are accepted as `{"id": X}`). It is checked in addition to the
  legacy `depends` + `allow_dependency_status`. Admission reads the producer's RECORDED `artifact_state`:
  - producer PENDING / RUNNING / HELD: wait;
  - producer terminal with a state outside the allowed set: consumer `status BLOCKED` with `blocked_reason`;
  - producer ID missing (in this queue, or in `queue` for a cross-lane producer): BLOCKED;
  - a non-READY state (legacy producers have none, i.e. UNKNOWN; or UNVERIFIED) is accepted only when the requirement
    pins the producer's `run_id`. This is the adjudication path for historical producers; the historical producer
    record is never edited.
- A legacy `depends` on an ID absent from the queue now gives BLOCKED instead of a silent permanent PENDING.
- `wk_wait.sh` new call form: `wk_wait.sh RUN_DIR QUEUE_FILE ENTRY_ID MAX_S ALLOW -- command...`, with
  `ALLOW` like `PASS`, `PASS,FAIL` or `PASS,artifact_state=READY`. The command runs only if the producer's status is in
  ALLOW (and its artifact_state matches when required). Missing producer, HELD / INCONCLUSIVE / any status outside
  ALLOW, artifact_state mismatch, timeout, or the **legacy call form without ALLOW**: results.json `BLOCKED` (taxonomy
  BLOCKED), command not run. **New entries must use the new form.** The old form is refused on purpose (fail-safe).

### 4. Destination preflight (`preflight_dest.sh`)
- `bash ~/fable-upb-staging/jobs/preflight_dest.sh REQUIRES_FILE`. Lines: `sha256 <hex> <path>` or a plain sha256sum
  line (checked with `sha256sum -c`), `path <path>` (must resolve to a non-empty file / directory), `smoke <command>`
  (run once after all other checks, must exit 0 within `PREFLIGHT_SMOKE_TIMEOUT_S`, default 600). Exit 0 pass, 1 block.
- queue_worker entry field `"preflight": "<command>"` (e.g. `bash ~/fable-upb-staging/jobs/preflight_dest.sh
  /path/REQUIRES.txt`; timeout `preflight_timeout_s`, default 1800) runs before the main command. rc != 0 gives
  `status BLOCKED`, `taxonomy BLOCKED`, `raw_status PREFLIGHT_FAILED`, `artifact_state NONE`, and the main command is
  never started (log `RUN_DIR/preflight.log`). It composes with the existing `stit_preflight.sh` (use it as the smoke
  line or as the preflight command).

### 5. Queue write lock, singleton, heartbeat
- Every queue read-modify-write in queue_worker holds an exclusive `flock` on `<queue>.lock` (next to the queue file).
  The queue editors take the same lock for their whole read-modify-write: `weekend_dgx2/qedit.py`, `jobs/qadd.py`,
  `jobs/qins.py`, `jobs/qallow.py` (both machines), `cumulative3/cmerge_scratch/qappend.py` (B),
  `voice_inv/queue_rep/qappend.py`, `voice_inv/queue_rep/qdeps.py` (A).
- Singleton: non-blocking flock on `<runtime>/worker.lock` AND `<queue>.worker.lock`. A second worker on the same
  runtime dir or on the same queue file exits rc 3 before opening the queue. On the live lanes this refused a probe
  worker on dgx1, dgx2 and dgx2b at 07:45Z.
- Heartbeat: `<runtime>/heartbeat` (same one-line ISO format as before) is refreshed every 30 s during a running job;
  the new `<runtime>/heartbeat.json` adds state (IDLE / RUNNING), entry, child PID, worker PID and the safeguards version.

### 6. Readout input identity (`assert_inputs.py`)
- Checks, each optional: names distinct (`--candidate`, `--comparator`); inputs exist and are not aliases (`--path
  NAME=PATH`, same realpath or byte-identical file refused; `--delta-sha NAME=HEX`; `--file-sha PATH=HEX`); source token
  rows present for every system and the candidate's rows not identical to a comparator's (`--tokens`); derived token files
  hold exactly the mapped systems' rows (`--derived SRC=DST --map cmerge=<cand> --map ta_orig=<X> ...`); every
  required cell present and finite and every required language covered (`--cells --cells-root --value
  --required-cells --langs`). Exit 1 REFUSED.
- `arm_readout.sh`: names asserted before any aliasing; source tokens asserted after the core readout; each derived
  `vs_X` token file asserted before scoring (a refusal skips that comparator's scoring); each CMERGE asserted for the
  required cells (`WK_REQUIRED_CELLS`, default `ta|ɻ|r,ta|ɭ|l,kab|ðˤ|ð,kab|q|k`). Any refusal: results
  `INCONCLUSIVE` / TECHNICAL_FAILURE, never COMPLETE, and PAIRED.json gets `input_assertions` REFUSED / PASS. Assertion
  reports go into the new run dir. `WK_S` / `WK_DIR` / `WK_E` override the default paths (for the tests only; the
  defaults are unchanged).
- `wk_b30u2.sh` (seed trigger): the four deciding cells finite (q|k with its 95% interval), vs_c1_75 tokens exactly
  b30u (cmerge) vs c1_75 (singles), and optionally `WK_B30U_PAIRED_SHA256` for the exact corrected readout. Any refusal
  gives decision BLOCKED, so no seed is run. `WK_DIR` overrides the default path (tests only).
- Historical outputs untouched. Real-data read-only check: the archived shadowed-name readout
  (`PAIRED_BUGGY_shadowed_name.json`, `vs_c1_75_BUGGY_shadowed_name/`) is refused on its cells and on both token files;
  the corrected `PAIRED.json` / `vs_c1_75/` pass.

## Files changed (before / after sha256; backups `<file>.bak_pre_safeguards_20261205` next to each changed file)

Install method: staged copy, then `cp` to `<file>.tmp_safeguards` and `mv` (atomic; a bash process reading the old file
keeps its inode). Staged bundle and deploy logs: `regression/smoke/qtest_safeguards/stage_20261205/`
(`deploy_scripts.tsv`, `deploy_queue_worker.tsv`).

### Worker A (dgx)
| File | Before | After |
|---|---|---|
| `~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/scripts/queue_worker.py` | `5c459fcb4ad3a1e0b5aa5fd9ea1fb3110a55861fc86dc0692f449510c5b628f1` | `0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c` |
| `~/fable-upb-staging/jobs/verify_artifacts.py` | new | `ef76488e369ea1f74796c220bee06632b07be0d6984d170f3108790af2cc8ba8` |
| `~/fable-upb-staging/jobs/assert_inputs.py` | new | `8d2026e4465cb881165736c27d5c2489bdacd388600b008856bd76d997c387af` |
| `~/fable-upb-staging/jobs/preflight_dest.sh` | new | `e4fad2e40315bea86e4fe7b0fcb2203bc95c339b4a288cf766aae973acf03db2` |
| `~/fable-upb-staging/jobs/verify_lib.sh` | new | `a8755120def884b64a18de6e1217e354377f8efe911da5843bcd76aa43aac57d` |
| `~/fable-upb-staging/jobs/qadd.py` | `29e3fd8647b77cd52804e5db275c5eeeea2747c08da5103f979976a34be7c94f` | `6fe1bb5b93899437e9aa34758bbcac80b54fe80ea160a0e5cd3a65851b10b6a2` |
| `~/fable-upb-staging/jobs/qins.py` | `d987a80679a110cf619bde8cf4a5686605ab79cd3ca5ef438ff6666cfaa39f1f` | `207c6194137eba87655382a382310dd07673eb6b256bd584a967292ed1f3f372` |
| `~/fable-upb-staging/jobs/qallow.py` | `d3b6fb0feeb10151457231f699ef5bcfc471b5f1034040fb11bdde3a3c8ffee6` | `6865eb10a6d40a7ca53ae5d5b7ce39565152665d88580e4ba7b29aeb2aa35dd5` |
| `~/fable-upb-staging/regression/voice_inv/queue_rep/qappend.py` | `7de9c19f41cd54d8ca6a98c1569beda1cfea3fb2678903b2f76bc1e6de4a2f60` | `d1704a0fe22f6607b36a7fa34396d8ac796609b346d7f8862715164a1593724e` |
| `~/fable-upb-staging/regression/voice_inv/queue_rep/qdeps.py` | `e18617cfffd9424ca97a5fc0439c42a1d70b4e1aee986b22ceaa6c323f34f501` | `82b3724793e049f2e407eeff22b41453c2697d561991d4b4fd9247967d959707` |
| `~/fable-upb-staging/regression/smoke/qtest_safeguards/test_safeguards.py` | new | see below |

### Worker B (dgx2)
| File | Before | After |
|---|---|---|
| `~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/scripts/queue_worker.py` | `5c459fcb4ad3a1e0b5aa5fd9ea1fb3110a55861fc86dc0692f449510c5b628f1` | `0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c` |
| `~/fable-upb-staging/jobs/verify_artifacts.py` | new | `ef76488e369ea1f74796c220bee06632b07be0d6984d170f3108790af2cc8ba8` |
| `~/fable-upb-staging/jobs/assert_inputs.py` | new | `8d2026e4465cb881165736c27d5c2489bdacd388600b008856bd76d997c387af` |
| `~/fable-upb-staging/jobs/preflight_dest.sh` | new | `e4fad2e40315bea86e4fe7b0fcb2203bc95c339b4a288cf766aae973acf03db2` |
| `~/fable-upb-staging/jobs/verify_lib.sh` | new | `a8755120def884b64a18de6e1217e354377f8efe911da5843bcd76aa43aac57d` |
| `~/fable-upb-staging/jobs/qadd.py` | `29e3fd8647b77cd52804e5db275c5eeeea2747c08da5103f979976a34be7c94f` | `6fe1bb5b93899437e9aa34758bbcac80b54fe80ea160a0e5cd3a65851b10b6a2` |
| `~/fable-upb-staging/jobs/qins.py` | `d987a80679a110cf619bde8cf4a5686605ab79cd3ca5ef438ff6666cfaa39f1f` | `207c6194137eba87655382a382310dd07673eb6b256bd584a967292ed1f3f372` |
| `~/fable-upb-staging/jobs/qallow.py` | `d3b6fb0feeb10151457231f699ef5bcfc471b5f1034040fb11bdde3a3c8ffee6` | `6865eb10a6d40a7ca53ae5d5b7ce39565152665d88580e4ba7b29aeb2aa35dd5` |
| `~/fable-upb-staging/regression/weekend_dgx2/qedit.py` | `5f3fe5e4ee8c8c3b7c1f6764b52083cbe98d660f756f198ada1d0ea1b2e7e9c4` | `06c77b2f2ac4d4f35cee84def81efe8f1b35f355cba73e935c8061c97bc6e52d` |
| `~/fable-upb-staging/regression/cumulative3/cmerge_scratch/qappend.py` | `7de9c19f41cd54d8ca6a98c1569beda1cfea3fb2678903b2f76bc1e6de4a2f60` | `d1704a0fe22f6607b36a7fa34396d8ac796609b346d7f8862715164a1593724e` |
| `~/fable-upb-staging/regression/weekend_dgx2/wk_wait.sh` | `1d278bfefbc7a68d89547d42d7ec889f7fbc2b4ac89b982f2a75534c6843e5d4` | `bcfa07e21ebcfd9121f83b2c9f6c3124ab8f2eee724f25a005f293b86a554156` |
| `~/fable-upb-staging/regression/weekend_dgx2/arm_readout.sh` | `8ab75e851f186fe4bcc2d23ea4074f7614b24e6fc318fd52f7ba44700bd1e5ee` | `89f1331475b5d437b69b1edd0b52504273f792ed3a8751a198a9a10c381f95fe` |
| `~/fable-upb-staging/regression/weekend_dgx2/wk_b30u2.sh` | `ad9e2b3bf291a143414ee1d00eba89a0a6ba12f64781ddaf5f7dae9c6f66501b` | `56c66a5b0cacfba9b5415f4054b03fbf2964ec190c758222a11aa5e78fae1fa8` |
| `~/fable-upb-staging/regression/weekend_dgx2/b40_pregen.sh` | `ae34b912b0950de35ad2f562efc713c703f4ff089d43669252bdb812ba1df0b6` | `3589cb62b084eacc89c72dc6113eb9844e96c99cb2288a8eaf9ebdc58b9fe923` |
| `~/fable-upb-staging/regression/weekend_dgx2/b40_gen.sh` | `57460935313f8d8db44f6a68e4ba24c72ffa00466dc584abcfdba029f1a9d43f` | `3d0c3beb9aeb9da4174b14ae2dc8448e57bc531958c42582afaaaf0e25e91177` |
| `~/fable-upb-staging/regression/g2p_microtrain/run_job.sh` | `b187fc12f7d595adf662feef8704ee71e0c4f278d0eb7a05aee785803b29d110` | `2e9c84df57864bb9b42e05f0793aacd0990a4a90dc4138ff92287c798cd1ad3f` |
| `~/fable-upb-staging/regression/g2p_microtrain/jobs/g2pmt-E-OLD.expect.json` | new | `552344b02d8305ce5ca13655357fa63cbd3dcfb3604cd688d9ff29477b2c54f5` |
| `~/fable-upb-staging/regression/g2p_microtrain/jobs/g2pmt-E-NEW.expect.json` | new | `783af3cb056dc191dd893cd7fed83879a044bd9e207592dedc0824b4037e1d32` |
| `~/fable-upb-staging/regression/g2p_microtrain/jobs/g2pmt-E-BASE6.expect.json` | new | `a1890b96ea749a71d916b305863890ac402f344d203b3d89f2c9f68449e43f97` |
| `~/fable-upb-staging/regression/g2p_microtrain/jobs/g2pmt-T-OLD.expect.json` | new | `23f6111bfb61fb19a8c00f4de05b71a5f5747895dcb7d6d71b4502900b08944a` |
| `~/fable-upb-staging/regression/g2p_microtrain/jobs/g2pmt-T-NEW.expect.json` | new | `fbcce34d43777aca6aa3da17a6781e5c4bd844f2f4bcf108c14ec3182db2bdbc` |
| `~/fable-upb-staging/regression/smoke/qtest_safeguards/test_safeguards.py` | new | see below |

New runtime files created by the new worker (not edits): `queues/<queue>.lock`, `queues/<queue>.worker.lock`,
`worker-runtime/<lane>/worker.lock`, `worker-runtime/<lane>/heartbeat.json`. The live queue JSON files were not
written by the deploy or the restart (mtimes unchanged: dgx1 07:13:32+01, dgx2 07:02:47+01, dgx2b 07:32:44+01).

Rollback (per file): `mv <file>.bak_pre_safeguards_20261205 <file>`; for queue_worker.py, then restart the lane
workers the same way as below.

## Test command and output

```
cd ~/fable-upb-staging/regression/smoke/qtest_safeguards
python3 test_safeguards.py [--worker <queue_worker.py>] [--out RESULTS.json]
```
The suite uses only temporary queues, runtime dirs and fixtures under `runs/t_<stamp>_<host>/`, with fake jobs (no GPU,
no model, no data). It never writes a live queue. Real-data cases (2e, 9m) are read-only on worker B and write their
reports in the temp dir. Each case prints FIRED (the injected fault was caught as specified), PASS (positive /
compatibility control) or FAILED; scripts that exist only on worker B print N/A on worker A. The run was first done
against the staged `queue_worker.py`, then repeated against the deployed file (output below). Full records:
`TEST_OUTPUT_final_<host>.txt`, `RESULTS_final_<host>.json`.

Test script sha256 (both machines): `2edc22fc710aec9bc7f75db6f537af687c2372bb191e96d619f136b58dcf3259`. Final run started 2026-12-05T07:40:49Z on both.

### Worker B (dgx2), deployed worker: 39 FIRED, 10 PASS, 0 FAILED
```
# safeguards v1 fault-injection tests  host edgexpert-944a  2026-12-05T07:40:49.446630+00:00
# worker /home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/scripts/queue_worker.py sha256 0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c
# temp dir /home/gabriele/fable-upb-staging/regression/smoke/qtest_safeguards/runs/t_20261205T074049Z_edgexpert-944a
FIRED    1a marker present, artifacts absent -> not PASS (queue_worker expect): status INCONCLUSIVE taxonomy TECHNICAL_FAILURE artifact_state INCOMPLETE raw COMPLETE
PASS     1b control: complete artifacts -> PASS / READY: status PASS taxonomy PASS artifact_state READY
FIRED    1c run_job.sh: exact marker but no wavs -> INCOMPLETE, never COMPLETE: INCOMPLETE / TECHNICAL_FAILURE: rc 0 and marker present, but the artifacts do not match jobs/fk-marker.expect.json (verify.log)
FIRED    1d run_job.sh: marker text not on its own line -> FAIL (TECHNICAL_FAILURE): FAIL / TECHNICAL_FAILURE: rc 0 but no exact fk-inline_DONE marker line in job.log
FIRED    1e run_job.sh: no EXPECT spec -> refused before the job (BLOCKED): PREFLIGHT_FAILED / BLOCKED: missing EXPECT spec jobs/fk-nospec.expect.json: completion could not be verified
PASS     1f run_job.sh control: marker + verified artifacts -> COMPLETE / READY: COMPLETE / READY
FIRED    2a verifier: child INCOMPLETE 0 / 208 -> mismatch (exit 1): MISMATCH stage h1/results.json: status INCOMPLETE not in ['COMPLETE'] (records 0 / 208)
FIRED    2b verifier children scan: COMPLETE parent over INCOMPLETE child -> mismatch: MISMATCH child h1/results.json: status INCOMPLETE (records 0 / 208) not acceptable (allowed ['COMPLETE'], not_generated 208)
FIRED    2c queue_worker: partial child under COMPLETE parent -> INCONCLUSIVE / TECHNICAL_FAILURE / INCOMPLETE: status INCONCLUSIVE taxonomy TECHNICAL_FAILURE artifact_state INCOMPLETE
FIRED    2d b40 shared pattern (verify_lib.sh): incomplete child -> INCOMPLETE written, COMPLETE never reached: INCOMPLETE TECHNICAL_FAILURE mismatches ["stage h1/results.json: status INCOMPLETE not in ['COMPLETE'] (records 0 / 208)", 'stage h1/results.json: not_generated lists 208 item(s) (records 0 / 208)', 'stage h1/results.json: records 0 / expected 208']
FIRED    2e REAL DATA (read-only): historical B40-pregen re-verified: targeted600 / b30m600 host 0/208 caught, uniform600 verified: expected counts hold 496 stress 20 host 208; uniform600 rc 0 []; targeted600 rc 1 ["MISMATCH stage h1/results.json: status INCOMPLETE not in ['COMPLETE'] (records 0 / 208)"]; b30m600 rc 1 ["MISMATCH stage h1/results.json: status INCOMPLETE not in ['COMPLETE'] (records 0 / 208)"]
FIRED    3a timeout -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed TIMEOUT rc -15 raw NO_RESULT
FIRED    3b child writes COMPLETE and exits 0 after TERM -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed TIMEOUT rc 0 raw COMPLETE
FIRED    3c child ignores TERM (KILL after grace) -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed TIMEOUT rc -9 raw NO_RESULT
FIRED    3d rc 1 with a COMPLETE results.json -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed None rc 1 raw COMPLETE
FIRED    4 D-missing-depends -> BLOCKED, command never run: status BLOCKED reason dependency ['NO-SUCH-ID'] does not exist in this queue ran False
FIRED    4 D-missing-requires -> BLOCKED, command never run: status BLOCKED reason required producer NO-SUCH-PRODUCER does not exist ran False
FIRED    4b wk_wait missing producer -> BLOCKED, command not run: BLOCKED: prerequisite NO-SUCH-ID does not exist in <tmp>/q4_producers.json
FIRED    4c wk_wait HELD producer, allow PASS -> BLOCKED, command not run: BLOCKED: prerequisite PR-held status HELD is not in the allow-list PASS
FIRED    4d wk_wait INCONCLUSIVE producer, allow PASS -> BLOCKED, command not run: BLOCKED: prerequisite PR-inc status INCONCLUSIVE is not in the allow-list PASS
FIRED    4e wk_wait legacy call without allow-list -> BLOCKED, command not run: BLOCKED: no explicit allow-list: usage wk_wait.sh RUN_DIR QUEUE_FILE ENTRY_ID MAX_S ALLOW -- command
FIRED    4f wk_wait artifact_state required, legacy producer UNKNOWN -> BLOCKED, command not run: BLOCKED: prerequisite PR-legacy artifact_state UNKNOWN, required READY
PASS     4g wk_wait control: PASS producer, allow PASS,artifact_state=READY -> command runs: command executed
FIRED    5a consumer of an INCOMPLETE producer (legacy allow-list would admit it) -> not admitted, BLOCKED: producer INCONCLUSIVE/INCOMPLETE; consumer BLOCKED: producer R-prod-incomplete status INCONCLUSIVE artifact_state INCOMPLETE not in ['READY']
FIRED    5b cross-lane consumer of an INCOMPLETE producer -> BLOCKED: BLOCKED: producer X-INC status INCONCLUSIVE artifact_state INCOMPLETE not in ['READY']
FIRED    5c legacy producer (no artifact_state) accepted without a run_id pin -> BLOCKED: BLOCKED: producer LEGACY artifact_state UNKNOWN is accepted only with a run_id pin
PASS     5d controls: READY producer (same lane, cross lane) and a run_id-pinned legacy producer -> consumer runs: R-cons-of-ready PASS, R-cross-ready PASS, R-cons-legacy-pinned PASS
FIRED    6a every queue editor and the worker wait on the shared <queue>.lock while it is held: editors blocked: [('weekend_dgx2/qedit.py', True), ('jobs/qadd.py', True), ('cmerge_scratch/qappend.py', True)]; worker held off: True
FIRED    6b 16 concurrent appends from the queue editors during 4 worker dispatches: no lost update: appended 16/16 (lost []), lock-test appends 3/3, worker results {'C-1': 'PASS', 'C-2': 'PASS', 'C-3': 'PASS', 'C-4': 'PASS'}, editors ['weekend_dgx2/qedit.py', 'jobs/qadd.py', 'cmerge_scratch/qappend.py']
FIRED    7 second worker on the same runtime (rc 3) and on the same queue with another runtime (rc 3) refused; first worker unaffected: rc same-runtime 3, rc same-queue 3, first worker result PASS
PASS     7b heartbeat refreshed while a job runs: 3 distinct RUNNING heartbeats during a 4 s job (interval 1 s in the test, 30 s live)
FIRED    8a sha256 mismatch -> BLOCKED, main command never run: status BLOCKED taxonomy BLOCKED ran False
FIRED    8b unresolved path -> BLOCKED, main command never run: status BLOCKED taxonomy BLOCKED ran False
FIRED    8c failing smoke command -> BLOCKED, main command never run: status BLOCKED taxonomy BLOCKED ran False
PASS     8d control: verified weights + paths + smoke -> command runs, PASS: status PASS
FIRED    9a missing Tamil cells -> refused: REFUSED required cell ta|ɻ|r: vs_single.delta_d = None is not finite | REFUSED required cell ta|ɭ|l absent or null in cells | REFUSED language ta: no finite required cell present
FIRED    9b non-finite deciding cell -> refused: REFUSED required cell ta|ɻ|r: vs_single.delta_d = nan is not finite
FIRED    9c candidate listed as its own comparator -> refused: REFUSED candidate b30u is also listed as a comparator (alias)
FIRED    9d comparator rows identical to the candidate rows (aliased input) -> refused: REFUSED <tmp>/readout/src_alias.jsonl: candidate b30u rows are identical to comparator c1_75 rows (a
FIRED    9e derived pairing with the wrong system as candidate (the B30U shadowed-name bug) -> refused: REFUSED <tmp>/readout/der_shadow.jsonl: rows of cmerge (6) are not the rows of b30u in the source (6
PASS     9f control: correct pairing and all deciding cells finite -> OK: assert_inputs: OK (0 problem(s); checks: derived readout/der_good.jsonl, cells CM_full.json)
FIRED    9g wk_b30u2.sh seed trigger: PAIRED without Tamil cells -> BLOCKED, no seed-2 training: decision BLOCKED: input assertions refused (assert.log): REFUSED required cell ta|ɻ|r absent or null in paired.c1_75 | REFUSED required cell ta|ɭ|l absent or null in paired.c1_75
PASS     9h wk_b30u2.sh control: complete corrected readout -> RUN_SEED2, training script reached: decision RUN_SEED2
FIRED    9i arm_readout.sh: comparator list contains the candidate -> refused, never COMPLETE: INCONCLUSIVE / TECHNICAL_FAILURE: input identity refused: candidate b30u vs comparators b30u c1_75 (assert.log) 
FIRED    9j arm_readout.sh: comparator token rows alias the candidate's -> refused, never COMPLETE: INCONCLUSIVE / TECHNICAL_FAILURE: input identity refused: source probe tokens lack a system or the candidate rows alias a comparator (assert.log) 
FIRED    9k arm_readout.sh: CMERGE without the Tamil deciding cells -> refused, never COMPLETE: INCONCLUSIVE / TECHNICAL_FAILURE: input assertions refused (assert_failures.txt) ['vs_c1_75: a required cell (ta|ɻ|r,ta|ɭ|l,kab|ðˤ|ð,kab|q|k) is absent or not finite in CMERGE.json', 'vs_targeted: a required cell (ta|ɻ|r,ta|ɭ|l,kab|ðˤ|ð,kab|q|k) is absent or not finite in CMERGE.json']
PASS     9l arm_readout.sh control: correct inputs -> COMPLETE, input_assertions PASS: COMPLETE / PASS
FIRED    9m REAL DATA (read-only): the archived B30U shadowed-name readout is refused (cells and both token files), the corrected one passes: buggy PAIRED rc 1, fixed PAIRED rc 0, buggy derived ta/kab rc [1, 1], fixed derived ta/kab rc [0, 0]
PASS     10 legacy entries (no expect) in a dict-with-entries queue: legacy statuses and allow-lists unchanged, taxonomy added, dispatch_warning set: {'L-ok': ('PASS', 'PASS', 'UNVERIFIED'), 'L-inc': ('INCONCLUSIVE', 'INCONCLUSIVE', 'UNVERIFIED'), 'L-pf': ('INCONCLUSIVE', 'BLOCKED', 'UNVERIFIED'), 'L-after': ('PASS', 'PASS', 'UNVERIFIED')}
# SUMMARY edgexpert-944a: 39 FIRED, 10 PASS (controls), 0 FAILED [], 0 N/A; details <tmp>/RESULTS.json
```

### Worker A (dgx), deployed worker: 25 FIRED, 6 PASS, 0 FAILED, 6 N/A (scripts that exist on worker B only)
```
# safeguards v1 fault-injection tests  host spark-950f  2026-12-05T07:40:49.527952+00:00
# worker /home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/scripts/queue_worker.py sha256 0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c
# temp dir /home/gabriele/fable-upb-staging/regression/smoke/qtest_safeguards/runs/t_20261205T074049Z_spark-950f
FIRED    1a marker present, artifacts absent -> not PASS (queue_worker expect): status INCONCLUSIVE taxonomy TECHNICAL_FAILURE artifact_state INCOMPLETE raw COMPLETE
PASS     1b control: complete artifacts -> PASS / READY: status PASS taxonomy PASS artifact_state READY
N/A      1c-1f run_job.sh: g2p_microtrain/run_job.sh exists on worker B only
FIRED    2a verifier: child INCOMPLETE 0 / 208 -> mismatch (exit 1): MISMATCH stage h1/results.json: status INCOMPLETE not in ['COMPLETE'] (records 0 / 208)
FIRED    2b verifier children scan: COMPLETE parent over INCOMPLETE child -> mismatch: MISMATCH child h1/results.json: status INCOMPLETE (records 0 / 208) not acceptable (allowed ['COMPLETE'], not_generated 208)
FIRED    2c queue_worker: partial child under COMPLETE parent -> INCONCLUSIVE / TECHNICAL_FAILURE / INCOMPLETE: status INCONCLUSIVE taxonomy TECHNICAL_FAILURE artifact_state INCOMPLETE
FIRED    2d b40 shared pattern (verify_lib.sh): incomplete child -> INCOMPLETE written, COMPLETE never reached: INCOMPLETE TECHNICAL_FAILURE mismatches ["stage h1/results.json: status INCOMPLETE not in ['COMPLETE'] (records 0 / 208)", 'stage h1/results.json: not_generated lists 208 item(s) (records 0 / 208)', 'stage h1/results.json: records 0 / expected 208']
N/A      2e real-data B40-pregen re-verification: historical B40-pregen run exists on worker B only
FIRED    3a timeout -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed TIMEOUT rc -15 raw NO_RESULT
FIRED    3b child writes COMPLETE and exits 0 after TERM -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed TIMEOUT rc 0 raw COMPLETE
FIRED    3c child ignores TERM (KILL after grace) -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed TIMEOUT rc -9 raw NO_RESULT
FIRED    3d rc 1 with a COMPLETE results.json -> FAILED / TECHNICAL_FAILURE, never PASS: status FAILED taxonomy TECHNICAL_FAILURE killed None rc 1 raw COMPLETE
FIRED    4 D-missing-depends -> BLOCKED, command never run: status BLOCKED reason dependency ['NO-SUCH-ID'] does not exist in this queue ran False
FIRED    4 D-missing-requires -> BLOCKED, command never run: status BLOCKED reason required producer NO-SUCH-PRODUCER does not exist ran False
N/A      4b-4g wk_wait.sh: weekend_dgx2/wk_wait.sh exists on worker B only
FIRED    5a consumer of an INCOMPLETE producer (legacy allow-list would admit it) -> not admitted, BLOCKED: producer INCONCLUSIVE/INCOMPLETE; consumer BLOCKED: producer R-prod-incomplete status INCONCLUSIVE artifact_state INCOMPLETE not in ['READY']
FIRED    5b cross-lane consumer of an INCOMPLETE producer -> BLOCKED: BLOCKED: producer X-INC status INCONCLUSIVE artifact_state INCOMPLETE not in ['READY']
FIRED    5c legacy producer (no artifact_state) accepted without a run_id pin -> BLOCKED: BLOCKED: producer LEGACY artifact_state UNKNOWN is accepted only with a run_id pin
PASS     5d controls: READY producer (same lane, cross lane) and a run_id-pinned legacy producer -> consumer runs: R-cons-of-ready PASS, R-cross-ready PASS, R-cons-legacy-pinned PASS
FIRED    6a every queue editor and the worker wait on the shared <queue>.lock while it is held: editors blocked: [('jobs/qadd.py', True), ('queue_rep/qappend.py', True)]; worker held off: True
FIRED    6b 16 concurrent appends from the queue editors during 4 worker dispatches: no lost update: appended 16/16 (lost []), lock-test appends 2/2, worker results {'C-1': 'PASS', 'C-2': 'PASS', 'C-3': 'PASS', 'C-4': 'PASS'}, editors ['jobs/qadd.py', 'queue_rep/qappend.py']
FIRED    7 second worker on the same runtime (rc 3) and on the same queue with another runtime (rc 3) refused; first worker unaffected: rc same-runtime 3, rc same-queue 3, first worker result PASS
PASS     7b heartbeat refreshed while a job runs: 3 distinct RUNNING heartbeats during a 4 s job (interval 1 s in the test, 30 s live)
FIRED    8a sha256 mismatch -> BLOCKED, main command never run: status BLOCKED taxonomy BLOCKED ran False
FIRED    8b unresolved path -> BLOCKED, main command never run: status BLOCKED taxonomy BLOCKED ran False
FIRED    8c failing smoke command -> BLOCKED, main command never run: status BLOCKED taxonomy BLOCKED ran False
PASS     8d control: verified weights + paths + smoke -> command runs, PASS: status PASS
FIRED    9a missing Tamil cells -> refused: REFUSED required cell ta|ɻ|r: vs_single.delta_d = None is not finite | REFUSED required cell ta|ɭ|l absent or null in cells | REFUSED language ta: no finite required cell present
FIRED    9b non-finite deciding cell -> refused: REFUSED required cell ta|ɻ|r: vs_single.delta_d = nan is not finite
FIRED    9c candidate listed as its own comparator -> refused: REFUSED candidate b30u is also listed as a comparator (alias)
FIRED    9d comparator rows identical to the candidate rows (aliased input) -> refused: REFUSED <tmp>/readout/src_alias.jsonl: candidate b30u rows are identical to comparator c1_75 rows (alias
FIRED    9e derived pairing with the wrong system as candidate (the B30U shadowed-name bug) -> refused: REFUSED <tmp>/readout/der_shadow.jsonl: rows of cmerge (6) are not the rows of b30u in the source (6): w
PASS     9f control: correct pairing and all deciding cells finite -> OK: assert_inputs: OK (0 problem(s); checks: derived readout/der_good.jsonl, cells CM_full.json)
N/A      9g-9h wk_b30u2.sh: weekend_dgx2/wk_b30u2.sh exists on worker B only
N/A      9i-9l arm_readout.sh: weekend_dgx2/arm_readout.sh exists on worker B only
N/A      9m real-data B30U readout: archived B30U readouts exist on worker B only
PASS     10 legacy entries (no expect) in a dict-with-entries queue: legacy statuses and allow-lists unchanged, taxonomy added, dispatch_warning set: {'L-ok': ('PASS', 'PASS', 'UNVERIFIED'), 'L-inc': ('INCONCLUSIVE', 'INCONCLUSIVE', 'UNVERIFIED'), 'L-pf': ('INCONCLUSIVE', 'BLOCKED', 'UNVERIFIED'), 'L-after': ('PASS', 'PASS', 'UNVERIFIED')}
# SUMMARY spark-950f: 25 FIRED, 6 PASS (controls), 0 FAILED [], 6 N/A; details <tmp>/RESULTS.json
```

Real-data EXPECT spec check (worker B, read-only, 07:40Z): g2pmt-E-OLD, E-NEW, E-BASE6, T-OLD, T-NEW all `VERIFIED (0 mismatch(es))`.

## Restart record

Pre-condition checked right before each TERM: no RUNNING or PENDING entry in the lane's queue (`persistent_dgx1.json`,
`persistent_dgx2.json`, `persistent_dgx2b.json`); no GPU compute process on either machine. Start mechanism kept: the
existing `/tmp/keep.sh <worker PID>` (waits for that PID to exit, then re-runs the same command line from the same cwd
up to 5 times) in a detached tmux session of the `jobq` tmux server, the same way the previous keepers were started.
The old keepers were on their last iteration (dgx1: 5 of 5; dgx2b `lane2b.sh`: 3 of 3) and exited by themselves after
their worker ended. The old dgx2 keeper (1 iteration left) was stopped by explicit PID first, so it could not race the
new keeper. Every kill was by explicit PID (no pkill / pgrep -f).

| Lane | Old worker PID (start) | Old keeper | New keeper (tmux session, PIDs, start) | TERM old worker | New worker PID (start) |
|---|---|---|---|---|---|
| dgx1 (A) | 2873734 (2026-12-05T06:58:44Z) | keep.sh 2025161, 5/5, exited by itself | `upb-queue-dgx1-keep2`, 3302405 / 3302409, 07:43:30Z | 07:43:32Z | **3344474 (07:44:30Z)** |
| dgx2 (B) | 3052211 (2026-12-05T04:03:15Z) | keep.sh 3369838, 1 left: TERM 07:43:43Z | `upb-queue-dgx2-keep2`, 1414707 / 1414710, 07:43:41Z | 07:43:44Z | **1416932 (07:44:41Z)** |
| dgx2b (B) | 3021207 (2026-12-05T03:29:32Z) | lane2b.sh 239513, 3/3, exited by itself | `upb-queue-dgx2b-keep2`, 1414715 / 1414716, 07:43:41Z | 07:43:44Z | **1416941 (07:44:41Z)** |

Lanes dgx1b (A) and dgx2g (B) had no worker before and were not started. When one is started, it runs the new code.

Proof the new code is live (07:45Z):
- every new worker started after the 07:40:38Z deploy;
- each printed the new banner `queue worker <lane> pid <PID> upb-queue-safeguards/1 (2026-12-05)` into the keeper logs
  `/tmp/keep_dgx1.log`, `/tmp/keep_dgx2.log`, `/tmp/keep_dgx2b.log`;
- each writes `heartbeat.json` (a file only the new code writes) with its PID: dgx1 3344474, dgx2 1416932, dgx2b 1416941;
- a probe worker started against each live lane's queue path (temporary runtime) was refused with rc 3
  (`REFUSED: another queue worker holds .../persistent_<lane>.json.worker.lock`) before opening the queue;
- a no-op entry with an inline `expect` on a temporary queue, run by the deployed `queue_worker.py`, gave PASS / PASS /
  READY on both machines (`runs/postrestart_noop_*`).

## Known limits and items left out of scope (with reasons)

- **Safeguard coverage is opt-in for new entries.** Legacy entries without `expect` / `requires` / `preflight` behave as
  before (PASS possible on a results status alone). They are marked `artifact_state UNVERIFIED` + `dispatch_warning`
  and cannot satisfy `requires READY`. Making `expect` mandatory would refuse legacy entries, which the owner excluded.
- **`wk_wait.sh` legacy call form is now refused (BLOCKED).** All existing entries using it are terminal. New entries
  must pass an explicit ALLOW (see section 3).
- **`requires` BLOCKED is final.** A consumer marked BLOCKED (missing producer, or a terminal producer that is not READY)
  stays BLOCKED if the producer is later re-run under the same ID; reset the consumer (qedit `set`) or point it at the
  rerun's ID. A HELD producer makes `requires` wait (not BLOCKED); in wk_wait a HELD producer is BLOCKED unless allowed.
- **G2P EXPECT specs use wav counts + GEN_DONE**, not per-key attempted-key lists (the jobs write to the shared
  `eval/<ARM>` path, as the audit notes). This is exact for a rerun of the same job; a different item set needs a new spec.
- **B40 expected counts** assume `wk_gen.py`'s selection (items whose voices hold the condition, times seeds,
  `--only-roles`). They were validated on the historical pregen run (hold 496, stress 20, host 208) but would need
  updating if `--cond-roles` / `--max-items` were used.
- **Not changed (outside the approved set):**
  - the B40 host-panel budget clock (`GEN_BUDGET_S` measured from the job start, F18 root cause), which is a generation
    behaviour change; the verifier now catches the zero-row result instead;
  - run_id labels in local time with a `Z` suffix (F05): changing them would break the `ls ... | sort | tail -1` lookups
    in the lab scripts;
  - stale-RUNNING reconciliation at worker start: a child may outlive a killed worker, so automatic relabelling could be
    wrong;
  - the watchdog (F10 / F11, coordinator-owned), ledger / GPU accounting (F13), STIT and readout decision contracts
    (F07, F08, F14 to F17).
- **Queue editors left unlocked on purpose** (one-shot appenders for entries that already ran):
  `worker-runtime/shared/add_*.py` (Nov 30, both machines), `cumulative3/cmerge_scratch/append_entries.py`,
  `eos_repair/mk_entries.py` (B). Reuse `qedit.py` / `qadd.py` / `qappend.py`, which now take the lock.
- **`weekend_dgx2/g2pmt_sidelane.sh`** (a second worker serving the main dgx2 queue under runtime dgx2g) is now refused
  by the singleton (rc 3). That double-serving pattern is exactly what F12 forbids. Use a separate lane queue instead.
- **Restart chain:** the new keepers allow 5 more restarts of 8 h each (about 40 h), the same mechanism and limit as before.
- **Stale cross-copies:** `queues/persistent_dgx2.json` on A and `queues/persistent_dgx1.json` on B are Nov 30 copies
  with PENDING entries that no worker serves. They were left untouched. Do not start a worker on them.
- Fault-injection timing in the test (heartbeat interval 1 s, TERM grace 3 s) is set through `UPB_HEARTBEAT_S` /
  `UPB_TERM_GRACE_S`; the live defaults are 30 s and 15 s.
