# Cold-start phase 2 report

Date of run: 2026-12-12 UTC. Result: **EXECUTION PASS**. The four-step `CS2` chain completed through the
canonical standalone path. The scientific verdict of the intentionally bounded 12-step arm is **INCONCLUSIVE**
by construction; no capability or release conclusion is drawn.

## Selection and budget

I followed the session-start reading order: `AGENTS.md`, `STATE.md`, the ledger summary, phase 1's report and
disposition, `docs/STANDALONE.md`, the cycle runner, the model registry, and the relevant plan text. The initial
live queue check selected worker 2: it had no `RUNNING` or `PENDING` entries. Worker 1 was not eligible: it was
running `SA-nc1-K0Lb-READ-ZX` and had pending successors. No entry was inserted before or between existing entries.

The repository budget tool, run before queueing with the complete estimate, reported:

| reading | ceiling | used | stage estimate | remaining after stage |
|---|---:|---:|---:|---:|
| before queue (`budget.py 0.3`) | 140.000 GPU-h | 83.358 GPU-h | 0.300 GPU-h | 56.342 GPU-h |
| after retention (`budget.py 0`) | 140.000 GPU-h | 83.754 GPU-h | 0.000 GPU-h | 56.246 GPU-h |

The after reading includes the other worker's concurrent work during the run; it is not treated as a per-arm
consumption measurement. Disk on worker 2 remained at about 1.1 TiB free.

## Commands run on workers

The following is the complete worker-side command sequence, with machine-local home paths rendered as `$HOME`.
The initial status/budget/disk command was run on both workers:

```sh
date -u
python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
cd ~/upb && . standalone/env.sh
python3 standalone/budget.py 0 /tmp/cold_start_phase2_budget.json
df -h ~/upb-runtime
find ~/upb-runtime -maxdepth 4 -iname '*CS2*' -print
```

On worker 2 I then ran the read-only queue/path checks, including the search for the anchor, the panel and any
existing `CS2` name; the v6 source-list and installed-ledger hashes were also checked with `sha256sum`, and the
R6P binding was inspected with `grep`. The final pre-queue check was:

```sh
cd ~/upb && . standalone/env.sh
python3 experiments/r9/qstat.py "$UPB_RUNTIME/queues/standalone.json" | grep -E "RUNNING|PENDING" || true
tmux has-session -t =upb-standalone
python3 standalone/budget.py 0.3 /tmp/cold_start_phase2_budget_prequeue.json
df -h "$UPB_RUNTIME"
grep -n -i CS2 "$UPB_RUNTIME/queues/standalone.json" || true
find "$UPB_RUNTIME/exp/nc1" -maxdepth 2 -iname '*CS2*' -print
sha256sum "$UPB_STAGE/regression/upb_native_r9/v6/SOURCES.sha256" "$UPB_LEDGER"
grep -c '"id"' "$UPB_LEDGER"
grep -n '"R6P"' "$UPB_LEDGER"
sha256sum "$UPB_RUNTIME/exp/nc1/panels/kab_zx2.jsonl"
```

The specification and generated entries were created on the worker as the permitted chain files, then inspected:

```sh
cd ~/upb
python3 experiments/nc1/entries.py experiments/nc1/plan_cs2.json \
  > experiments/nc1/plan_cs2.entries.json
sed -n '1,260p' experiments/nc1/plan_cs2.entries.json
```

The only queue mutation was the canonical append and worker invocation:

```sh
cd ~/upb && . standalone/env.sh
python3 experiments/r9/qadd.py "$UPB_RUNTIME/queues/standalone.json" \
  < experiments/nc1/plan_cs2.entries.json
bash standalone/start_worker.sh standalone
python3 experiments/r9/qstat.py "$UPB_RUNTIME/queues/standalone.json" | grep SA-CS2
```

The worker session already existed, so `start_worker.sh` returned `session upb-standalone exists`; it did not
start a duplicate worker. I waited with a ten-minute delay before the next queue check:

```sh
sleep 600
cd ~/upb && . standalone/env.sh
date -u
python3 experiments/r9/qstat.py "$UPB_RUNTIME/queues/standalone.json" | grep SA-CS2
```

After completion I read the four queue records, each worker result JSON, the step result JSONs, the R6P gate,
the budget guards, source hashes, the probe JSON and the retention manifest with Python `json.load`, then ran:

```sh
cd ~/upb && . standalone/env.sh
python3 standalone/budget.py 0 /tmp/cold_start_phase2_budget_after.json
df -h "$UPB_RUNTIME"
```

## Queued specification

The worker files are `experiments/nc1/plan_cs2.json` and `experiments/nc1/plan_cs2.entries.json`. The generated
entries were, in order, `SA-CS2-SMOKE`, `SA-CS2-TRAIN`, `SA-CS2-READ`, and `SA-CS2-RETAIN`.

```text
tag: CS2
SMOKE: smoke CS2 from the EMA W2-HYBRID anchor, joint scope, seed 20261213, twin weight 0, estimate 0.05 GPU-h
TRAIN: train CS2 for 12 steps, eval every 6, warmup 2, UPB_GATE_STAGE=R6P, depends on SMOKE, estimate 0.10 GPU-h
READ: read CS2 checkpoint_000012.pt on panel kab_zx2, depends on TRAIN, estimate 0.15 GPU-h
RETAIN: retain CS2, depends on READ, estimate 0.00 GPU-h
```

The worker-2 anchor path required the deployed peer copy:
`$UPB_STAGE/regression/upb_native_r9/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt`.
Its hash was `0eedf70c4b1b...da429e5`, matching the registry. The panel hash was
`af8bad116b66...36936456`. The total queued estimate was exactly 0.30 GPU-hours.

## Final statuses and evidence read

All four queue records ended `status: PASS`, `raw_status: COMPLETE`, `returncode: 0`, and `taxonomy: PASS`.
Their queue records also say `artifact_state: UNVERIFIED`; therefore the evidence below comes from the actual
result files and is not inferred from queue status.

| entry | final status | result evidence read |
|---|---|---|
| `SA-CS2-SMOKE` | PASS | Worker result `.../worker/standalone/runs/SA-CS2-SMOKE-.../results.json`: `status=COMPLETE`, `step=smoke`, `rc=0`. Its log tail contains the trainer result `status=COMPLETE`, `steps=6`, and cleanup `removed=1`. |
| `SA-CS2-TRAIN` | PASS | Worker result `.../SA-CS2-TRAIN-.../results.json`: `status=COMPLETE`, `step=train`, `rc=0`. `exp/nc1/CS2/train/results.json` has schema `upb-native-acquisition-result/3`, `status=COMPLETE`, `steps=12`, and `last_checkpoint` at step 12. `gate_R6P.*.json` has `status=COMPLETE`, `stage=R6P`, `findings=397`, `evidence_checked=true`; the gate ledger hash matches the installed 397-finding ledger. |
| `SA-CS2-READ` | PASS | Worker result `.../worker/standalone/runs/SA-CS2-READ-.../results.json`: `status=COMPLETE`, `step=read`, `rc=0`. `gen_zx/results.json` has schema `upb-native-eval/2`, `status=COMPLETE`, `checkpoint_step=12`; parent identity, training source identity, encoder identity, prompt contract, backbone identity and generation parity are all `PASS`. The generated summary has 146 Kabyle rows and cap rate 0.0. `gen_zx_probe.json` has schema `kab-probe-score/1`; its read stats are 292 items, 1,457 tokens, 12 flagged-not-scored, 2 unmapped abstentions, 4 unlocated and 1 alignment abstention. |
| `SA-CS2-RETAIN` | PASS | Worker result `.../worker/standalone/runs/SA-CS2-RETAIN-.../results.json`: `status=COMPLETE`, `step=retain`, `rc=0`. `train/retention.json` has `equal=true`, `proof.model=true`, `proof.ema=true`, `proof.cpe=true`, and `kept=[]`; its `removed` list contains only the full step-12 checkpoint. The retention log reports 146 FLAC conversions, 0 failures and `wav_removed=true`. |

## Retention result on disk

The arm left `train/snapshot_000012.pt`, `train/retention.json`, the training configuration/telemetry and the
readout provenance/results. The full `train/checkpoint_000012.pt` is absent as designed. `gen_zx/flac_manifest.json`
is present with the converted audio; generated audio was retained as FLAC. The anchor was not modified.

## Problems, wrong documents, failed commands and guesses

1. Phase 1's proposed worker-2 anchor path (`.../runs/W2-HYBRID/train/checkpoint_008000.pt`) did not exist. The
   actual worker-2 peer copy is under `.../runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt`; I verified its full
   hash before queueing. The phase-1 companion-file guess `checkpoint_008000.pt.json` was also wrong: the actual
   companion is `checkpoint_008000.json`.
2. The worker does not have `rg`; the first worker-side search using it failed with `rg: command not found`. I
   used `grep`/`find` for the same read-only checks.
3. One pre-queue command had a local quoting error in its `awk` filter. It broke the diagnostic pipeline and
   caused a broken-pipe message from `qstat`; it did not mutate a queue. I reran the check with `grep -E`.
4. `apply_patch` is not installed on the worker. The attempted remote patch failed with `apply_patch: command
   not found`, and the immediate generator then correctly failed because the spec was absent. I then copied the
   permitted specification file to the worker and generated the entries with the repository's `entries.py`.
5. `entries.py` generated `PENDING` entries, as its source specifies, although the general agent instructions
   describe generated entries as `HELD`. I followed the canonical runner and did not hand-edit statuses.
6. The final queue records retain `artifact_state=UNVERIFIED` despite their complete result files. I report this
   explicitly and do not upgrade it to an authoritative verification.
7. The mandatory ledger rebuild initially printed `ledger consistent: 419 findings` because concurrent untracked
   adversarial-review inputs and concurrent source changes appeared during this session. It modified the two
   generated ledger outputs; I restored only those generated outputs to their pre-session HEAD content. The
   concurrently modified tracked `reviews/20261210_neon_r3_audit/build_ledger.py` and
   `reviews/20261211_evening/NIGHT_READOUT.md`, plus newly appearing untracked review/table files, were not
   touched. This means the checkout was not stable during the handover.

No step failed, so no retry was made. No worker code, existing queue entry, existing run, checkpoint or process
was edited, stopped, deleted or retried. No commit or push was made. The only intentional checkout write is this
report; the only worker writes outside runtime outputs are the permitted `CS2` specification and generated-entry
files.

## Not verified

This run does not verify a scientific capability, retention claim, model promotion, release, independent review of
the existing launcher, or authoritative artifact verification. It verifies only that this bounded chain completed
the canonical execution path and that its emitted result/provenance/retention files contain the fields reported
above.

