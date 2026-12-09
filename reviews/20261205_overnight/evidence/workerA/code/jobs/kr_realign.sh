#!/bin/bash
# KR2 / KR3: realignment of the RELEASED UPB-23 seed1 encoder by distillation against the MERGED Kabyle-adapted backbone
# (checkpoints/kab1b_merged/hf_v3_kab_lora4000). Same recipe / LR / steps as the Tamil B5b-realign-ta800 (jobs/cpe_realign.sh,
# UPB_TRIM_SILENCE=0.10,0.15, lr 3e-4, 800 steps, batch 8, layers 4,12, seed 20261201). $1 run dir, $2 data dir,
# env TRAIN (train | train_replay_only), STEPS (800). The released encoder and the backbone are only read.
# Preflight / SMOKE manifests: data/kab_realign_preflight (16 train rows in speaker pairs + replay, 8 dev rows, subsets of the real ones).
# SMOKE=1 (CPU smoke of this exact script): DEVICE=cpu, the preflight manifests, 2 steps.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs   # pinned: two lanes are active on this host
S=/home/gabriele/fable-upb-staging; RUNDIR=$1; DATA=$2; DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR
MODEL=${KR_MODEL:-$S/checkpoints/kab1b_merged/hf_v3_kab_lora4000}   # KR_MODEL: another MERGED backbone (VI-B CC encoder-path replication)
N=$S/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
export UPB_TRIM_SILENCE=0.10,0.15 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
PFDATA=$S/data/kab_realign_preflight; STEPS=${STEPS:-800}; [ -n "${SMOKE:-}" ] && { DATA=$PFDATA; STEPS=2; }
ARGS=(--arm contextual_factorized --model-dir $MODEL --pocket-root $P --holdout-segments "" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5
  --w-flow 0.25 --w-eos 0.1 --batch-size 8 --lr-cpe ${LR:-3e-4} --warmup 100 --max-seconds 20.0
  --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --feature-version 1 --init-from $S/checkpoints/20261201/bundles/UPB-23-seed1 --device $DEV)
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
# ---- preflight: merged backbone verified, data present, 2 trainer steps on few rows
python3 - <<EOF || pf inputs
import json, os, sys
m = json.load(open("$MODEL/MERGED_FROM.json")); ok = m.get("forward_equivalence_cpu", {}).get("status") == "PASS"
rows = [json.loads(l) for f in ("$DATA/${TRAIN:-train}.jsonl", "$DATA/dev.jsonl") for l in open(f)]
bad = [p for r in rows for p in (r["audio"], r.get("prompt_audio") or r["audio"]) if not os.path.isfile(p)]
print("merged check", ok, "rows", len(rows), "missing", len(bad)); sys.exit(0 if ok and not bad else 1)
EOF
timeout 900 $PY $N/bin/train_cpe_distill.py "${ARGS[@]}" --train-manifest $PFDATA/${TRAIN:-train}.jsonl --dev-manifest $PFDATA/dev.jsonl --steps 2 --eval-every 1000 --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || pf trainer
[ -s $RUNDIR/preflight/cpe_checkpoint.safetensors ] || pf trainer_no_checkpoint
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $N/bin/train_cpe_distill.py "${ARGS[@]}" --train-manifest $DATA/${TRAIN:-train}.jsonl --dev-manifest $DATA/dev.jsonl --steps $STEPS --eval-every 200 --out $RUNDIR > $RUNDIR/train.log 2>&1; RC=$?; tail -5 $RUNDIR/train.log
T2=$(date +%s)
python3 - <<EOF
import json, os
p = "$RUNDIR/results.json"
r = json.load(open(p)) if os.path.isfile(p) and os.path.getsize(p) > 0 else {"status": "INCONCLUSIVE", "note": "trainer wrote no results.json (rc $RC)"}
r.update({"job_start": $T0, "train_start": $T1, "job_end": $T2, "gpu_wall_s": $T2 - $T0, "trainer_rc": $RC, "teacher_model": "$MODEL",
          "train_manifest": "$DATA/${TRAIN:-train}.jsonl", "steps_requested": $STEPS})
json.dump(r, open(p, "w"), indent=1)
print("status", r.get("status"), "elapsed_s", r.get("elapsed_s"), "gpu_wall_s", r["gpu_wall_s"])
EOF
