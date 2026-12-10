## 1. Verdict

Not safe to release, even if CPU and smoke v2 pass.

- Blockers: smoke v2 has vacuous J/Z checks; queue dependencies can remain permanently pending; torn JSONL logs crash restart.
- High-risk defect: resuming from `checkpoint_000000.pt` restores RNG state before the post-initial seeding step, diverging from a straight run.
- The CPU experiment does not compare the full checkpoint/configuration payload.
- R10 A0 lacks the promised EMA evaluation readout, so the “fixed loss weight only” comparison is not fully evidenced.
- No files were modified.

## 2. Neon findings and author fixes

| Finding | Verdict | Evidence |
|---|---|---|
| D-01 | FIXED | [smoke_check.py:52](.../r3/v3/smoke_check.py:52) |
| D-02 | FIXED | [smoke_check.py:115](.../r3/v3/smoke_check.py:115) |
| D-03 | PARTIAL | [smoke_check.py:137](.../r3/v3/smoke_check.py:137); inactive/empty telemetry can still pass |
| D-04 | FIXED | [wait_files.sh:8](.../r3/v3/wait_files.sh:8) |
| D-05 | NOT FIXED | [queue_worker.py:392](.../r3/ops/queue_worker.py:392); failed/disallowed dependencies remain pending |
| D-06 | PARTIAL | [train3.py:45](.../r3/upbn/train3.py:45); guarded, not repaired |
| D-07 | PARTIAL | [acquire3.py:268](.../r3/upbn/acquire3.py:268), [run_acq3_train.sh:17](.../r3/v3/run_acq3_train.sh:17); recovery exists, but torn logs remain unsafe |
| D-08 | FIXED | [acquire3.py:308](.../r3/upbn/acquire3.py:308), [acquire3.py:446](.../r3/upbn/acquire3.py:446) |
| D-09 | FIXED | [acquire3.py:280](.../r3/upbn/acquire3.py:280), [acquire3.py:366](.../r3/upbn/acquire3.py:366) |
| D-10 | FIXED | [objective3.py:218](.../r3/upbn/objective3.py:218) |
| D-11 | PARTIAL | qretry is guarded, but [rewire_smoke_hybrid2_20261210.py:22](.../r3/ops/rewire_smoke_hybrid2_20261210.py:22) remains unsafe |
| D-12 | FIXED | [test_objective3.py:132](.../tests/test_objective3.py:132), [test_objective3.py:239](.../tests/test_objective3.py:239) |
| D-13 | FIXED | [acquire3.py:50](.../r3/upbn/acquire3.py:50), [acquire3.py:196](.../r3/upbn/acquire3.py:196) |
| F01 | FIXED | [reuse_table.py:90](.../r3/acq/reuse_table.py:90) |
| F02 | PARTIAL | [reuse_table.py:62](.../r3/acq/reuse_table.py:62) does not apply drop filtering to content units |
| F03 | PARTIAL | [smoke_check.py:115](.../r3/v3/smoke_check.py:115); exact branch omits telemetry/activity completeness |
| F04 | PARTIAL | [train3.py:45](.../r3/upbn/train3.py:45); only blocked |
| F05 | FIXED | [split_table.py:70](.../r3/acq/split_table.py:70) |
| F06 | FIXED | [reuse_table.py:197](.../r3/acq/reuse_table.py:197) |
| F07 | PARTIAL | [train3.py:45](.../r3/upbn/train3.py:45); only blocked |
| F08 | REJECTED, correctly | [acquire3.py:225](.../r3/upbn/acquire3.py:225); eval mode disables private skip and computes distillation |
| F09 | FIXED | [retro_terms.py:79](.../r3/acq/retro_terms.py:79), [analogy_audit.py:114](.../r3/acq/analogy_audit.py:114) |
| F10 | PARTIAL | [serial_gate.py:42](.../r3/ops/serial_gate.py:42); TOCTOU/global-lock issue remains |
| F11 | NOT FIXED | [rewire_smoke_hybrid2_20261210.py:22](.../r3/ops/rewire_smoke_hybrid2_20261210.py:22) |
| F12 | FIXED | [acquire3.py:366](.../r3/upbn/acquire3.py:366) |
| F13 | FIXED operationally | [run_acq3_train.sh:12](.../r3/v3/run_acq3_train.sh:12); portability concern is avoided by guarded copy |
| F14 | FIXED | [interp_ckpt.py:75](.../r3/acq/interp_ckpt.py:75) |
| F15 | PARTIAL | [train3.py:45](.../r3/upbn/train3.py:45); only blocked |
| F16 | FIXED | [acquire3.py:308](.../r3/upbn/acquire3.py:308), [acquire3.py:611](.../r3/upbn/acquire3.py:611) |
| F17 | FIXED | [reuse_table.py:187](.../r3/acq/reuse_table.py:187) |
| F18 | FIXED | [split_table.py:165](.../r3/acq/split_table.py:165) |
| F19 | FIXED | [acquire3.py:273](.../r3/upbn/acquire3.py:273) |
| F20 | FIXED | [objective3.py:129](.../r3/upbn/objective3.py:129), [objective3.py:214](.../r3/upbn/objective3.py:214) |
| F21 | FIXED | [acquire3.py:513](.../r3/upbn/acquire3.py:513), [acquire3.py:552](.../r3/upbn/acquire3.py:552) |
| F22 | PARTIAL | [smoke_check.py:85](.../r3/v3/smoke_check.py:85); empty/missing telemetry is not rejected |
| F23 | FIXED | [serial_gate.py:27](.../r3/ops/serial_gate.py:27) |
| F24 | PARTIAL | paired recall is fixed, but H-unit weighting/content filtering remain incomplete |
| F25 | FIXED | [split_table.py:26](.../r3/acq/split_table.py:26) |
| F26 | FIXED | [objective3.py:43](.../r3/upbn/objective3.py:43) |
| F27 | FIXED | [test_objective3.py:132](.../tests/test_objective3.py:132) |
| F28 | FIXED | [wait_files.sh:8](.../r3/v3/wait_files.sh:8) |
| F29 | PARTIAL | [train3.py:45](.../r3/upbn/train3.py:45); metadata/functionality not restored |
| F30 | FIXED | [run_acq3_train.sh:12](.../r3/v3/run_acq3_train.sh:12), [run_acq3_train.sh:35](.../r3/v3/run_acq3_train.sh:35) |
| F31 | FIXED | [twin_separation.py:11](.../r3/acq/twin_separation.py:11) |
| F32 | PARTIAL | [interp_ckpt.py:91](.../r3/acq/interp_ckpt.py:91), [interp_ckpt.py:99](.../r3/acq/interp_ckpt.py:99); metadata is written before alpha validation |
| F33 | FIXED | [objective3.py:121](.../r3/upbn/objective3.py:121) |

## 3. New defects

### BLOCKER

| Finding | Scenario | Evidence / minimal fix |
|---|---|---|
| Smoke v2 accepts inactive J/Z paths | Empty `telemetry_joint.jsonl` or `telemetry_replay.jsonl` can satisfy `all(...)` checks | [smoke_check.py:85](.../r3/v3/smoke_check.py:85), [smoke_check.py:150](.../r3/v3/smoke_check.py:150). Require non-empty expected steps and required fields. **CONFIRMED** |
| Dependency deadlock remains | A dependency with `INCONCLUSIVE`, `FAIL`, or another disallowed terminal state leaves dependents pending forever | [queue_worker.py:392](.../r3/ops/queue_worker.py:392), [serial_gate.py:42](.../r3/ops/serial_gate.py:42). Convert all terminal disallowed states to blocked/dead. **CONFIRMED** |

### HIGH

| Finding | Scenario | Evidence / minimal fix |
|---|---|---|
| Step-0 resume is not RNG-equivalent | Resume from `checkpoint_000000.pt` versus straight execution | [acquire3.py:536](.../r3/upbn/acquire3.py:536) saves RNG state before [acquire3.py:540](.../r3/upbn/acquire3.py:540) reseeds Torch. Seed before saving step 0 or save post-seed state. **CONFIRMED** |
| Torn JSONL crashes recovery | Power cut during `progress.jsonl` or `telemetry.jsonl` append | [acquire3.py:203](.../r3/upbn/acquire3.py:203) parses every line as valid JSON. Recover/truncate a malformed final line or use a transactional journal. **CONFIRMED** |
| CPU experiment is incomplete | A wrong resume can pass while changing `config`, `clip_stats`, `cpe_config`, `step`, or non-term telemetry | [run_acq3_cpu_resume.sh:27](.../r3/v3/run_acq3_cpu_resume.sh:27). Compare the full checkpoint/config payload and run single-threaded for the identity test. **CONFIRMED** |
| A0 has no EMA evaluation | A4K has raw and EMA readouts; A0 currently has only raw evaluation | [entries_worker1_R9d_R10.json:339](.../r3/ops/entries_worker1_R9d_R10.json:339). Add the A0 EMA control readout. **CONFIRMED** |

### MEDIUM

| Finding | Scenario | Evidence / minimal fix |
|---|---|---|
| Smoke term threshold is loose | With zero spread, term differences up to `1e-6` pass | [smoke_check.py:123](.../r3/v3/smoke_check.py:123). Use the intended `1e-7` floor consistently. **CONFIRMED** |
| Atomic writes are not durable | Power loss after write/rename can lose the latest JSON/checkpoint | [acquire3.py:196](.../r3/upbn/acquire3.py:196), [acquire3.py:513](.../r3/upbn/acquire3.py:513). Flush/fsync files and parent directory. **CONFIRMED** |
| Smoke output itself is non-atomic | Power cut while writing `smoke.json` can leave a corrupt report | [smoke_check.py:180](.../r3/v3/smoke_check.py:180). Write a temporary report and replace it atomically. **CONFIRMED** |

## 4. Experiment intent and remaining differences

| Arm | Remaining difference from R2 | Declared? |
|---|---|---|
| R10 A4K | Fixed `w_s_t`/log-variance: removed from optimizer, clipping, and EMA; corrected contrast uses flow-diagonal only, applies `p_equal`, shares RNG draws, applies voice dropout, and removes the R2 host replay draw/private-skip cadence | Yes |
| R10 A4K | R3 defaults differ from R2, but the explicit command overrides the material ones (`EMA`, `fbm4`, `joint`, steps, batch, donor share) | Mostly |
| R10 A0 | With the historical flags assumed, the intended mathematical difference is the fixed loss weight and its optimizer/EMA membership; contrast-related differences are inactive because donor share is zero | Yes, conditionally |
| R10 A0 | The exact historical A0 command is not present for a strict equivalence check | No |
| R10 A0 | Missing EMA readout prevents the intended raw-vs-EMA comparison | No |

A0 is therefore a valid fixed-weight isolation only conditionally: the historical command must match, and the missing EMA result must be added.

## 5. Disagreements

- Neon F08 was correctly rejected: current evaluation is in eval mode and does not take the private stochastic skip.
- Neon F13 is harmless on the verified machine, but treating guarded copying as the portable fix is still appropriate.
- The author’s “fixed” status for D-03/F03, D-07, F02, F10, F22, F24, and F32 is too strong; each remains partial for the reasons above.
- Leaving `queue_worker.py` unchanged was not justified: the terminal dependency failure mode remains real.
- The author’s claim that A0 provides a complete fixed-weight control is not supported by the current queue entries because the EMA readout is absent.

## 6. Missing tests

1. End-to-end `acquire3.main` step-0 checkpoint resume versus straight run, including Torch/CUDA/private RNG.
2. Recovery from a deliberately truncated final JSONL line.
3. Smoke rejection for empty/missing J/Z telemetry and missing required per-record fields.
4. Queue-worker integration test for every disallowed terminal dependency status.
5. Full CPU checkpoint/config/telemetry payload comparison, including `clip_stats`, `cpe_config`, and optimizer parameter mapping.