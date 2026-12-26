# Tamil joint-probe worker commands (dgx1; Mac-prepared 2026-12-26, zero SSH used)

Scripts (this directory): `ta_donor_prep.py`, `ta_probe_extract.py`,
`ta_probe_multiclass.py`, plus `rt_audio_capture.py` (ka pattern, staged
separately when the codec leg runs). Design + gates: `TA_JOINT_PROBE_PLAN.md`.
Local verification: `python3 -m py_compile` OK on both new scripts;
`test_ta_probe_synthetic.py` 9/9 PASS on this Mac (quote in §5).

Conventions (verified in repo): `$STAGE` = `~/fable-upb-staging`
(`docs/dgx.md`); standalone queue `~/upb-runtime/queues/standalone.json`;
Python `$HOME/upb-env/bin/python` = `UPB_PY` (`config/standalone.env.example`);
CPU work via `$STAGE/cpu.sh SCRIPT ARGS`; GPU work only as a queue entry
(one GPU job per machine). `<TA_DIR>` = coordinator-verified FLEURS ta_in
cache dir (TSVs + `audio/<split>/*.wav`) — blocker B3, check before step 1.

## 0. Stage + hash-pin (symmetric both workers, AGENTS rule 11)

On the Mac, record the tested hashes; on dgx1 (and dgx2 identically) verify:

```
cd ~/fable-upb-staging/ta_prep   # create if missing; copy the 4 scripts here
sha256sum ta_donor_prep.py ta_probe_extract.py ta_probe_multiclass.py
# must equal the Mac-side sha256sum of the same files (record both)
df -h ~ | tail -1                 # >=100 GB free required (docs/dgx.md)
ls <TA_DIR>/{train,dev,test}.tsv <TA_DIR>/audio/train | head   # B3 presence
ls ~/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/\
models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json
# snapshot 2c73378... expected; fingerprint the vocab in the extract receipt
```

## 1. Donor prep (CPU via cpu.sh; seconds–minutes)

```
$STAGE/cpu.sh $STAGE/ta_prep/ta_donor_prep.py <TA_DIR> $STAGE/ta_prep/out_v1
# -> out_v1/ta_donor.jsonl, out_v1/ta_dev.jsonl, out_v1/ta_donor.receipt.json
```

## 2. Token extraction, real tier (GPU queue entry — FREECAP contract)

Entry shape mirrors the proven FREECAP entries (`ka_retention_entries.py`:
`id`, `status: PENDING`, `command`, `result_file: {run_dir}/results.json`,
`pass_statuses: [COMPLETE]`, `timeout_s`) with the standalone stage-estimate
prefix `UPB_STAGE_ESTIMATE_H=` used by `experiments/nc1/entries.py`.
`<HULL>` = the it/es/cs replay_h1 manifest already staged for ka probes.

```json
{
  "id": "SA-TAPROBE-EXTRACT-REAL",
  "status": "PENDING",
  "command": "UPB_STAGE_ESTIMATE_H=0.5 $HOME/upb-env/bin/python $HOME/fable-upb-staging/ta_prep/ta_probe_extract.py $HOME/fable-upb-staging/ta_prep/out_v1/ta_donor.jsonl $HOME/fable-upb-staging/ta_prep/out_v1/ta_dev.jsonl <HULL> $HOME/fable-upb-staging/ta_prep/out_v1/ta_tokens_real.jsonl --device cuda && printf '{\"status\":\"COMPLETE\"}' > {run_dir}/results.json",
  "result_file": "{run_dir}/results.json",
  "pass_statuses": ["COMPLETE"],
  "timeout_s": 3600,
  "depends": []
}
```

Submit (dry-run first), then read the receipt, not the exit code:

```
cd ~/upb && python3 experiments/r9/qdryrun.py ~/upb-runtime/queues/standalone.json < entries.json
python3 experiments/r9/qadd.py  ~/upb-runtime/queues/standalone.json < entries.json
python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
# after completion:
cat $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl.receipt.json   # status COMPLETE?
```

CPU fallback (0 GPU-h, plan §3 route; expect ~5–10× slower, still minutes
per 1k utterances — run only if the queue is refused):

```
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_extract.py \
  $STAGE/ta_prep/out_v1/ta_donor.jsonl $STAGE/ta_prep/out_v1/ta_dev.jsonl \
  <HULL> $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl --device cpu
```

## 3. Multiclass calibration, real tier (CPU, seconds)

```
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_multiclass.py \
  $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
  $STAGE/ta_prep/out_v1/probe_multiclass_v1.json
# default: split=both (sentence primary + speaker-proxy labelled), arms
# h12,h8,h16,h20,h12+ac; read results[*][*][family][ctx].verdict — pooled
# cells are descriptive_only and must never be quoted as passes.
```

## 4. Codec round-trip tier (only after the real tier runs)

```
$STAGE/cpu.sh $STAGE/rt_audio_capture.py <TA_DIR> \
  $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
  $STAGE/ta_prep/out_v1/rt_audio/ $STAGE/ta_prep/out_v1/ta_tokens_rt.jsonl
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_multiclass.py \
  $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
  $STAGE/ta_prep/out_v1/probe_multiclass_v1.json \
  --rt-tokens $STAGE/ta_prep/out_v1/ta_tokens_rt.jsonl
# gates: RT AUC-lo95(utterance bootstrap)>=.80, BA>=.75, FA_twin<=.15,
# FA_hull<=.15 (owed leg); real thresholds frozen, RT never calibrates.
```

## 5. Order, runtimes, and what to read

1. Stage+hash (minutes) → 2. donor prep (seconds–minutes, CPU) →
3. extract real (GPU queue, estimate 0.5 GPU-h; ~2,100–3,400 train +
   dev/test rows at ~0.1–0.3 s/utterance on DGX ≈ 10–30 min wall) →
4. multiclass real (seconds, numpy) → 5. RT capture (minutes) + codec
   probe (seconds). Total first screen: well under 1 GPU-h; the 0.5 h
   stage estimate is the charged ceiling, not a prediction.

Read in order: extract receipt (`status`, `tokens` census by
family/cls/ctx, `vocab_sha256`) → probe receipt per cell `verdict`
(real gates AUC≥.90/BA≥.85/FA_twin≤.05/FA_hull≤.10 per plan §2) →
`selected_layer_on_dev` (lowest layer with dev BA≥.85; primary h12).
`stop_voiced` is BLOCKED_NO_SOURCE by construction (plan B2); the nasal
cell is an expected-fail control. A queue PASS alone is not evidence —
the two JSON receipts are.

Local synthetic evidence (this Mac, no model): `ALL_SYNTHETIC_OK 9` —
segmenter replica == `phonetics_v2.segment_word` on `aɪ/aʊ/ʈː/aː/dʒ`
(`aɪ`→`[a, ɪ]`, `ʈː`→`[ʈː]`); context table, fake-Viterbi localisation,
planted-separable h12 passes gates (AUC/BA 1.0, FA 0.0) and the shuffled
control fails (FAIL_REAL); extract CLI fail-closed exit 2 + FAILED
receipt on missing inputs.

## NOT verified (worker-side, coordinator-owned)

- FLEURS ta_in presence/layout/census on dgx1 (B3); recogniser snapshot
  hash and Mimi availability on the worker.
- `rt_audio_capture.py` staging path/name on the worker (ka pattern; the
  exact deployed copy + hash is the coordinator's to pin at stage time).
- Any runtime above beyond precedent order-of-magnitude; no GPU run made.
- `<HULL>` manifest path (reuse the ka hull replay_h1 manifest path).
