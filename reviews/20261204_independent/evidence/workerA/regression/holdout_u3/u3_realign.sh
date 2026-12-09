#!/bin/bash
# U3 (= Q5) realignment arms. Copy of jobs/kr_realign.sh (KR2 recipe: --init-from released UPB-23 seed1 or a copy of it,
# teacher = merged Kabyle backbone checkpoints/kab1b_merged/hf_v3_kab_lora4000, 800 steps, lr 3e-4, batch 8, layers 4,12,
# UPB_TRIM_SILENCE=0.10,0.15, seed 20261201), changed only in: data dir, init dir, arm and --holdout-segments come from
# env; outputs refuse to overwrite. Pre-registered: regression/holdout_u3/PREREG_U3_20261204.md.
#   $1 run dir; env ARMDATA (ho | ne), INIT (dir, default released UPB-23 seed1), CPE_ARM (default contextual_factorized),
#   HOLDOUT (comma list for the trainer's held-out dev group; the train rows are already filtered by mk_u3_data.py, the
#   trainer must report removed_train_rows = 0), STEPS (800).
# SMOKE=1 (CPU smoke of this exact script): DEVICE=cpu, the arm's preflight manifests, 2 steps.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; U=$S/regression/holdout_u3; RUNDIR=$1; DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR
MODEL=$S/checkpoints/kab1b_merged/hf_v3_kab_lora4000
N=$S/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
INIT=${INIT:-$S/checkpoints/20261201/bundles/UPB-23-seed1}; CPE_ARM=${CPE_ARM:-contextual_factorized}
export UPB_TRIM_SILENCE=0.10,0.15 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
DATA=$U/data/$ARMDATA; PFDATA=$U/data_preflight/$ARMDATA; STEPS=${STEPS:-800}; [ -n "${SMOKE:-}" ] && { DATA=$PFDATA; STEPS=2; }
ARGS=(--arm $CPE_ARM --model-dir $MODEL --pocket-root $P --holdout-segments "$HOLDOUT" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5
  --w-flow 0.25 --w-eos 0.1 --batch-size 8 --lr-cpe ${LR:-3e-4} --warmup 100 --max-seconds 20.0
  --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --feature-version 1 --init-from $INIT --device $DEV)
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; exit 0; }
[ -e $RUNDIR/cpe_checkpoint.safetensors ] && pf output_exists
[ -n "$ARMDATA" ] && [ -n "$HOLDOUT" ] || pf env_missing
# ---- preflight: merged backbone verified, data present, init dir, 2 trainer steps on few rows
python3 - <<EOF || pf inputs
import json, os, sys
m = json.load(open("$MODEL/MERGED_FROM.json")); ok = m.get("forward_equivalence_cpu", {}).get("status") == "PASS"
rows = [json.loads(l) for f in ("$DATA/train.jsonl", "$DATA/dev.jsonl") for l in open(f)]
bad = [p for r in rows for p in (r["audio"], r.get("prompt_audio") or r["audio"]) if not os.path.isfile(p)]
c = json.load(open("$INIT/cpe_config.json")); armok = c["arm"] == "$CPE_ARM"
ini = os.path.isfile("$INIT/cpe_checkpoint.safetensors")
print("merged check", ok, "rows", len(rows), "missing", len(bad), "init arm", c["arm"], armok, "init weights", ini)
sys.exit(0 if ok and not bad and armok and ini else 1)
EOF
timeout 900 $PY $N/bin/train_cpe_distill.py "${ARGS[@]}" --train-manifest $PFDATA/train.jsonl --dev-manifest $PFDATA/dev.jsonl --steps 2 --eval-every 1000 --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || pf trainer
[ -s $RUNDIR/preflight/cpe_checkpoint.safetensors ] || pf trainer_no_checkpoint
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $N/bin/train_cpe_distill.py "${ARGS[@]}" --train-manifest $DATA/train.jsonl --dev-manifest $DATA/dev.jsonl --steps $STEPS --eval-every 200 --out $RUNDIR > $RUNDIR/train.log 2>&1; RC=$?; tail -5 $RUNDIR/train.log
T2=$(date +%s)
python3 - <<EOF
import json, os
p = "$RUNDIR/results.json"
r = json.load(open(p)) if os.path.isfile(p) and os.path.getsize(p) > 0 else {"status": "INCONCLUSIVE", "note": "trainer wrote no results.json (rc $RC)"}
ho = r.get("holdout") or {}
if r.get("status") == "COMPLETE" and ho.get("removed_train_rows") != 0:
    r["status"] = "INCONCLUSIVE"; r["note"] = f"held-out segments still present in train rows: removed_train_rows={ho.get('removed_train_rows')}"
r.update({"job_start": $T0, "train_start": $T1, "job_end": $T2, "gpu_wall_s": $T2 - $T0, "trainer_rc": $RC, "teacher_model": "$MODEL",
          "train_manifest": "$DATA/train.jsonl", "init_from_dir": "$INIT", "cpe_arm": "$CPE_ARM", "holdout_env": "$HOLDOUT",
          "steps_requested": $STEPS, "prereg": "$U/PREREG_U3_20261204.md"})
json.dump(r, open(p, "w"), indent=1)
print("status", r.get("status"), "elapsed_s", r.get("elapsed_s"), "gpu_wall_s", r["gpu_wall_s"], "holdout", ho)
EOF
