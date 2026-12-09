#!/bin/bash
# A31 arm training (MODE pool | identity; train_vi_a31.py = train_vi.py + 4-slot summary, see mk_a31.py); derived from: A31F arm training = a10_train.sh (same A10 data root weekend/donor/u7_b, same checks, seed 20261202) through
# regression/voice_inv/train_vi.py (train_r1.py copy; separate RNG for the extra drop, row sampling identical) with
# --target-voice-drop 0.5. usage: a31f_train.sh RUNDIR b STEPS   (PREREG regression/weekend_dgx1/a31f/PREREG_A31F.md)
set +e
RUNDIR=$1; MODE=$2; STEPS=$3; ARM=b
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
W=$S/regression/weekend_dgx1/a10; B=$S/weekend/donor/u7_$ARM; T0=$(date +%s); mkdir -p $RUNDIR
SEED=${A31_SEED:-20261202}
export UPB_TRIM_SILENCE=0.10,0.15
[ -s $B/plan.json ] && [ -s $B/train.jsonl ] || res PREFLIGHT_FAILED "missing plan/manifest in $B"
[ -s $S/regression/weekend_dgx1/a31/PREREG_A31.md ] || res PREFLIGHT_FAILED "no preregistration"
TR=$S/regression/weekend_dgx1/a31/train_vi_a31.py; EXTRA="--voice-summary $MODE"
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
[ -e $RUNDIR/train ] && res PREFLIGHT_FAILED "output exists $RUNDIR/train"
sha256sum $B/plan.json $B/train.jsonl $TR $M/model.safetensors | cut -c1-16
timeout 900 $PY $TR --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora $EXTRA --seed $SEED --dry-run --device ${A31_DEVICE:-cuda} --out $RUNDIR/preflight > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "dry run (see preflight.log)"
echo PREFLIGHT_OK
[ -n "${A31_DRY_ONLY:-}" ] && res COMPLETE "dry run only (smoke)"
$PY $TR --model-dir $M --pocket-root $P --plan $B/plan.json --train-manifest $B/train.jsonl \
  --arm lora $EXTRA --seed $SEED --steps $STEPS --ckpt-every 500 --log-every 50 --device cuda --out $RUNDIR/train 2>&1 | tail -30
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
