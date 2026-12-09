#!/bin/bash
# A20H-v1 encoder training (PREREG weekend2_dgx1/a20h/PREREG_A20H.md). usage: a20h_train.sh RUNDIR ARM   (hybrid_pharyngeal | hybrid_pharyngeal_perm)
# = weekend_dgx1/a20/a20_realign.sh for A20-enc-ho (KR2/U3 recipe: 800 steps, lr 3e-4, batch 8, warmup 100, layers 4,12, d_enc 256,
# lang dropout .4, z/layer/flow/EOS 1/.5/.25/.1, feature v1, seed 20261201, eval seed 424242, max 20 s, prompt 5 s; held teacher
# hf_v3_a20_held1500 = 7c4df571; rows holdout_u3/data/ho with --holdout-segments ðˤ,ðˤː; init released UPB-23 seed1) with the A20H
# trainer copy (train_cpe_hybrid.py: hybrid arms only added; factorised code path bitwise identical, CPU smoke) and the hybrid arm.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend2_dgx1/a20h; RUNDIR=$1; ARM=$2; DEV=${DEVICE:-cuda}; T0=$(date +%s); mkdir -p $RUNDIR
pf() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json,sys;json.dump({\"status\":\"PREFLIGHT_FAILED\",\"stage\":sys.argv[1]},open(sys.argv[2],\"w\"))" "$1" "$RUNDIR/results.json"; exit 0; }
case "$ARM" in hybrid_pharyngeal|hybrid_pharyngeal_perm) ;; *) pf "arm $ARM not an A20H arm";; esac
(cd $W && sha256sum -c --quiet REQUIRES.sha256) > $RUNDIR/requires.log 2>&1 || pf requires_sha256
[ -e $RUNDIR/cpe_checkpoint.safetensors ] && pf output_exists
MODEL=$S/checkpoints/weekend_a20/hf_v3_a20_held1500; DATA=$S/regression/holdout_u3/data/ho; PFDATA=$S/regression/holdout_u3/data_preflight/ho
INIT=$S/checkpoints/20261201/bundles/UPB-23-seed1
export UPB_TRIM_SILENCE=0.10,0.15 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
ARGS=(--arm $ARM --model-dir $MODEL --pocket-root $P --holdout-segments "ðˤ,ðˤː" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5
  --w-flow 0.25 --w-eos 0.1 --batch-size 8 --lr-cpe 3e-4 --warmup 100 --max-seconds 20.0
  --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --feature-version 1 --init-from $INIT --device $DEV)
timeout 900 $PY $W/train_cpe_hybrid.py "${ARGS[@]}" --train-manifest $PFDATA/train.jsonl --dev-manifest $PFDATA/dev.jsonl --steps 2 --eval-every 1000 --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || pf trainer
[ -s $RUNDIR/preflight/hybrid_config.json ] || pf trainer_no_hybrid_export
echo PREFLIGHT_OK
T1=$(date +%s)
$PY $W/train_cpe_hybrid.py "${ARGS[@]}" --train-manifest $DATA/train.jsonl --dev-manifest $DATA/dev.jsonl --steps 800 --eval-every 200 --out $RUNDIR > $RUNDIR/train.log 2>&1; RC=$?; tail -3 $RUNDIR/train.log
T2=$(date +%s)
python3 - <<PY
import json, os
p = "$RUNDIR/results.json"
r = json.load(open(p)) if os.path.isfile(p) and os.path.getsize(p) > 0 else {"status": "TECHNICAL_FAILURE", "note": "trainer wrote no results.json (rc $RC)"}
exp = {"steps": 800, "cpe_parameters": 896514, "train_rows": 4509}
bad = {k: r.get(k) for k, v in exp.items() if r.get(k) != v}
ho = r.get("holdout") or {}
if r.get("status") == "COMPLETE" and (bad or ho.get("removed_train_rows") != 0 or not os.path.isfile("$RUNDIR/hybrid_config.json")):
    r["status"] = "INCOMPLETE"; r["note"] = f"expect mismatch {bad} / holdout {ho}"
r.update({"expect": exp, "expect_mismatch": bad, "job_start": $T0, "train_start": $T1, "job_end": $T2, "gpu_wall_s": $T2 - $T0, "trainer_rc": $RC,
          "teacher_model": "$MODEL", "train_manifest": "$DATA/train.jsonl", "init_from_dir": "$INIT", "cpe_arm": "$ARM", "prereg": "weekend2_dgx1/a20h/PREREG_A20H.md"})
json.dump(r, open(p, "w"), indent=1)
print("status", r.get("status"), "params", r.get("cpe_parameters"), "holdout", ho, "hybrid", r.get("hybrid"))
PY
