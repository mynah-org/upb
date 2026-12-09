#!/bin/bash
# U7 arm training (K1 recipe: train_r1.py unchanged, arm lora = LoRA r16 all layers + table, target share .5, batch 8,
# cfg dropout .2, w_eos .1, lr 1e-4 / 2e-4, warm-up 200, seed 20261201, UPB_TRIM_SILENCE=0.10,0.15 as K1).
# usage: u7_train.sh RUNDIR ARM STEPS [RESUME_QUEUE_ID]   (sentinel: 1500 steps; full: resume the sentinel to 4000)
set +e
RUNDIR=$1; ARM=$2; STEPS=$3; RES_ID=${4:-}
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
B=$S/run/u7_$ARM; T0=$(date +%s); mkdir -p $RUNDIR
export UPB_TRIM_SILENCE=0.10,0.15
[ -s $B/plan.json ] && [ -s $B/train.jsonl ] || res PREFLIGHT_FAILED "missing plan/manifest in $B"
python3 - "$B" "$U" <<'EOF' || res PREFLIGHT_FAILED "plan / STIT contract / exposure-order check"
import json, sys
b, u = sys.argv[1], sys.argv[2]; arm = b.rsplit("_", 1)[1]
p = json.load(open(f"{b}/plan.json"))
assert p["schema"] == "upb-acquisition-plan/1" and p["status"] == "PASS" and p["u7"]["order_salt"], "plan"
c = json.load(open(f"{u}/stit/contract_{arm}.json"))
v = c.get("verdict") or c.get("status")
assert v in ("PASS", "WARNING"), f"training-contract verdict {v}"
print("plan ok, order", p["u7"]["order_salt"], "contract", v)
EOF
[ -e $RUNDIR/train ] && res PREFLIGHT_FAILED "output exists $RUNDIR/train"
RESUME=()
if [ -n "$RES_ID" ]; then
  SD=$(latest $RES_ID); [ -n "$SD" ] && [ -s $SD/train/factors_last.safetensors ] && [ -s $SD/train/optimizer_last.pt ] || res PREFLIGHT_FAILED "no sentinel checkpoint for $RES_ID"
  RESUME=(--resume $SD/train); echo "resume from $SD/train"
fi
sha256sum $B/plan.json $X/r1_acquisition/train_r1.py | cut -c1-16
timeout 900 $PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora --dry-run --device cuda --out $RUNDIR/preflight "${RESUME[@]}" > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "dry run (see preflight.log)"
echo PREFLIGHT_OK
$PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora --steps $STEPS --ckpt-every 500 --log-every 50 --device cuda --out $RUNDIR/train "${RESUME[@]}" 2>&1 | tail -30
[ -s $RUNDIR/train/results.json ] || res FAILED "trainer wrote no results.json"
python3 - "$RUNDIR" "$ARM" "$STEPS" "$T0" <<'EOF'
import json, sys, time, hashlib
d, arm, steps, t0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
r = json.load(open(f"{d}/train/results.json"))
rows = [json.loads(l) for l in open(f"{d}/train/progress.jsonl")]
tr = [x for x in rows if x.get("kind") == "train"]
f = f"{d}/train/delta_{steps:06d}.safetensors"
ok = r.get("status") == "COMPLETE" and r.get("final_step") == steps
json.dump({"status": "COMPLETE" if ok else "INCOMPLETE", "arm": arm, "steps": steps, "rows": r.get("rows"), "counters": r.get("counters"),
           "target_speakers": r.get("target_speakers"), "plan_sha256": r.get("plan_sha256"), "first": tr[0] if tr else None, "last": tr[-1] if tr else None,
           "delta": f, "delta_sha256": hashlib.sha256(open(f, "rb").read()).hexdigest() if ok else None, "job_wall_s": round(time.time() - t0)},
          open(f"{d}/results.json", "w"), indent=1)
print("JOB_DONE", ok)
EOF
