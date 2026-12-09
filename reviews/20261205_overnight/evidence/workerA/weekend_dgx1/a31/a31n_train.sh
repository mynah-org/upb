#!/bin/bash
# A31N neutral arm (train_r1, A10 b manifest, seed NSEED default 20261203; PREREG_A31 amendment 3) = a10_train.sh with the seed from env; derived from: A10 arm training = u7_train.sh logic with the A10 data root (weekend/donor/u7_ARM), A10 STIT contracts and --seed 20261202.
# usage: a10_train.sh RUNDIR ARM STEPS   (PREREG regression/weekend_dgx1/a10/PREREG_A10.md)
set +e
RUNDIR=$1; ARM=$2; STEPS=$3
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
W=$S/regression/weekend_dgx1/a10; B=$S/weekend/donor/u7_$ARM; T0=$(date +%s); mkdir -p $RUNDIR
SEED=${NSEED:-20261203}
export UPB_TRIM_SILENCE=0.10,0.15
[ -s $B/plan.json ] && [ -s $B/train.jsonl ] || res PREFLIGHT_FAILED "missing plan/manifest in $B"
[ -s $S/regression/weekend_dgx1/a31/PREREG_A31.md ] && grep -q "Amendment 3" $S/regression/weekend_dgx1/a31/PREREG_A31.md || res PREFLIGHT_FAILED "no preregistration (A31 amendment 3)"
python3 - "$B" "$W" "$ARM" <<PY || res PREFLIGHT_FAILED "plan / STIT contract / exposure-order check"
import json, sys
b, w, arm = sys.argv[1:]
p = json.load(open(f"{b}/plan.json"))
assert p["schema"] == "upb-acquisition-plan/1" and p["status"] == "PASS" and p["u7"]["order_salt"], "plan"
sel = json.load(open(p["u7"]["selection"]))
assert sel["status"] == "PASS" and sel["core_salt"] == "core2" and sel["seed"] == 20261202, "selection"
c = json.load(open(f"{w}/stit/contract_{arm}.json"))
v = c.get("verdict") or c.get("status")
assert v in ("PASS", "WARNING"), f"training-contract verdict {v}"
print("plan ok, order", p["u7"]["order_salt"], "contract", v)
PY
USED=$(python3 $S/regression/weekend_dgx1/ledger.py | tail -1 | sed -n "s/.*used \([0-9.]*\) GPU-h.*/\1/p")
python3 -c "import sys;sys.exit(0 if float('${USED:-99}') <= 9.10 else 1)" || res PREFLIGHT_FAILED "budget gate: GPU used ${USED} h > 9.10 h (A31 amendment 3)"
[ -e $RUNDIR/train ] && res PREFLIGHT_FAILED "output exists $RUNDIR/train"
sha256sum $B/plan.json $B/train.jsonl $X/r1_acquisition/train_r1.py $M/model.safetensors | cut -c1-16
timeout 900 $PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora --seed $SEED --dry-run --device ${A31N_DEVICE:-cuda} --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "dry run (see preflight.log)"
echo PREFLIGHT_OK
[ -n "${A31N_DRY_ONLY:-}" ] && res COMPLETE "dry run only (smoke)"
$PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora --seed $SEED --steps $STEPS --ckpt-every 500 --log-every 50 --device cuda --out $RUNDIR/train 2>&1 | tail -30
[ -s $RUNDIR/train/results.json ] || res FAILED "trainer wrote no results.json"
python3 - "$RUNDIR" "$ARM" "$STEPS" "$T0" <<PY
import json, sys, time, hashlib
d, arm, steps, t0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
r = json.load(open(f"{d}/train/results.json"))
rows = [json.loads(l) for l in open(f"{d}/train/progress.jsonl")]
tr = [x for x in rows if x.get("kind") == "train"]
f = f"{d}/train/delta_{steps:06d}.safetensors"
ok = r.get("status") == "COMPLETE" and r.get("final_step") == steps
json.dump({"status": "COMPLETE" if ok else "INCOMPLETE", "arm": arm, "steps": steps, "seed": r.get("config", {}).get("seed", r.get("seed")), "rows": r.get("rows"), "counters": r.get("counters"),
           "target_speakers": r.get("target_speakers"), "plan_sha256": r.get("plan_sha256"), "first": tr[0] if tr else None, "last": tr[-1] if tr else None,
           "trainable": r.get("trainable") or r.get("n_trainable"), "delta": f, "delta_sha256": hashlib.sha256(open(f, "rb").read()).hexdigest() if ok else None, "job_wall_s": round(time.time() - t0)},
          open(f"{d}/results.json", "w"), indent=1)
print("JOB_DONE", ok)
PY
