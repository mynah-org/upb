#!/bin/bash
# B20A-mechanism evaluation GPU stage. usage: b20m_eval.sh RUNDIR NEUT_RUNDIR NOR_RUNDIR   (rep BLOCKED by the PREREG matching rule)
# b20m_access.py: parity (realign_ta s11 == B20A-eval-r, 3 items, bitwise), then neut / nor on the 107 ta3_x items x s11/12
# (428 clips). COMPLETE only when complete with parity; CPU scoring + readout detached (b20m_score.sh -> b20m/B20M.{txt,json}).
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh; set +e
RUNDIR=$1; W=$S/regression/weekend2_dgx1/b20m; mkdir -p "$RUNDIR"; T0=$(date +%s)
ENC=""
for spec in "neut=$2" "nor=$3"; do d=${spec#*=}; n=${spec%%=*}
  python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1]+'/results.json')).get('status')=='COMPLETE' else 1)" "$d" || res BLOCKED "encoder $n not COMPLETE ($d)"
  ENC="$ENC $n=$d"; done
[ -e $W/B20M.json ] && res PREFLIGHT_FAILED "readout exists"
ENCODERS="$ENC" $PY $W/b20m_access.py $RUNDIR/gen ${B20M_DEVICE:-cuda} > $RUNDIR/gen.log 2>&1
python3 - "$RUNDIR" "$T0" <<'PY'
import json, sys, time
d, t0 = sys.argv[1], int(sys.argv[2])
try:
    g = json.load(open(f"{d}/gen/results.json"))
except Exception as e:
    json.dump({"status": "TECHNICAL_FAILURE", "note": f"no generation results ({type(e).__name__})"}, open(f"{d}/results.json", "w")); sys.exit()
bad = [k for k, v in g["parity"].items() if v.split("/")[0] != v.split("/")[1]]
st = "COMPLETE" if g["status"] == "COMPLETE" and g["n_records"] == g["n_expected"] == 428 and not bad else ("TECHNICAL_FAILURE" if bad else "INCOMPLETE")
json.dump({"status": st, "expect": {"clips": 428, "records": g["n_records"]}, "parity": g["parity"], "encoder_sha256": g["encoder_sha256"],
           "gpu_stage_s": int(time.time()) - t0}, open(f"{d}/results.json", "w"), indent=1)
print(st)
PY
grep -q '"COMPLETE"' $RUNDIR/results.json && { setsid nohup bash $W/b20m_score.sh $RUNDIR $W/B20M > $RUNDIR/score_detached.log 2>&1 < /dev/null & }
cat $RUNDIR/results.json; echo JOB_DONE
