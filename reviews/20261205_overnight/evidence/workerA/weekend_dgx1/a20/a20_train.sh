#!/bin/bash
# A20 backbone training (held | ceiling) = a10_train.sh logic with the A20 data root (weekend/compose/ARM), A20 STIT contracts,
# the A20 supervision audit (must be PASS) and --seed 20261202; after a COMPLETE run the merge into a research teacher
# (mk_kab_merged.py, CPU) is detached. usage: a20_train.sh RUNDIR ARM STEPS   (PREREG regression/weekend_dgx1/a20/PREREG_A20.md)
set +e
RUNDIR=$1; ARM=$2; STEPS=$3
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
W=$S/regression/weekend_dgx1/a20; B=$S/weekend/compose/$ARM; T0=$(date +%s); mkdir -p $RUNDIR
SEED=20261202
export UPB_TRIM_SILENCE=0.10,0.15
[ -s $B/plan.json ] && [ -s $B/train.jsonl ] || res PREFLIGHT_FAILED "missing plan/manifest in $B"
[ -s $W/PREREG_A20.md ] || res PREFLIGHT_FAILED "no preregistration"
python3 - "$B" "$W" "$ARM" <<PY || res PREFLIGHT_FAILED "plan / STIT contract / exposure-order check"
import json, sys
b, w, arm = sys.argv[1:]
p = json.load(open(f"{b}/plan.json"))
assert p["schema"] == "upb-acquisition-plan/1" and p["status"] == "PASS" and p["a20"]["arm"] == arm, "plan"
au = json.load(open(f"{w}/audit_supervision.json"))
assert au["status"] == "PASS", "A20 supervision audit not PASS"
if arm == "held":
    assert p["a20"]["dh_tokens"] == 0 and p["a20"]["alias_rows"] == 0, "held arm carries the held-out phone"
c = json.load(open(f"{w}/stit/contract_{arm}.json"))
v = c.get("verdict") or c.get("status")
assert v in ("PASS", "WARNING"), f"training-contract verdict {v}"
print("plan ok, arm", arm, "contract", v, "audit", au["status"])
PY
[ -e $RUNDIR/train ] && res PREFLIGHT_FAILED "output exists $RUNDIR/train"
sha256sum $B/plan.json $B/train.jsonl $X/r1_acquisition/train_r1.py $M/model.safetensors | cut -c1-16
timeout 900 $PY $X/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora --seed $SEED --dry-run --device ${A20_DEVICE:-cuda} --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "dry run (see preflight.log)"
echo PREFLIGHT_OK
[ -n "${A20_DRY_ONLY:-}" ] && res COMPLETE "dry run only (smoke)"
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
ST=$(python3 -c "import json;print(json.load(open('$RUNDIR/results.json'))['status'])")
if [ "$ST" = COMPLETE ] && [ -z "${A20_DRY_ONLY:-}" ]; then
  DST=$S/checkpoints/weekend_a20/hf_v3_a20_${ARM}1500
  setsid nohup $S/cpu.sh $S/regression/kab_realign/mk_kab_merged.py $RUNDIR/train/delta_$(printf %06d $STEPS).safetensors $DST $STEPS > $RUNDIR/merge.log 2>&1 < /dev/null &
  echo "merge detached -> $DST"
fi
