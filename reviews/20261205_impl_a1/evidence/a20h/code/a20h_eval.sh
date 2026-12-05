#!/bin/bash
# A20H-v1 evaluation GPU stage (PREREG weekend2_dgx1/a20h/PREREG_A20H.md). usage: a20h_eval.sh RUNDIR HYB_RUNDIR HYBP_RUNDIR
# a20h_gen.py: A20 parity (held+fac, ceil+facc s11 bitwise on 3 items), then s11 hyb/hybp and s12 fac/hyb/hybp/upb/table/facc on the
# 297 A20 items (2,376 clips). COMPLETE only if the generation is complete; then CPU scoring (3 shards) + readout detached.
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh; set +e
RUNDIR=$1; HYB=$2; HYBP=$3; W=$S/regression/weekend2_dgx1/a20h; mkdir -p $RUNDIR; T0=$(date +%s)
REQ=${A20H_REQUIRES_FILE:-REQUIRES.sha256}
(cd $W && sha256sum -c --quiet "$REQ") > $RUNDIR/requires.log 2>&1 || res PREFLIGHT_FAILED "REQUIRES sha256 mismatch"
for d in $HYB $HYBP; do python3 -c "import json,sys;r=json.load(open(sys.argv[1]+\"/results.json\"));sys.exit(0 if r.get(\"status\")==\"COMPLETE\" and r.get(\"cpe_parameters\")==896514 else 1)" $d || res BLOCKED "encoder run not COMPLETE: $d"; done
[ -e $W/A20H.json ] && res PREFLIGHT_FAILED "readout exists"
HYB=$HYB HYBP=$HYBP DEVICE=${A20H_DEVICE:-cuda} GEN_BUDGET_S=2400 $PY $W/a20h_gen.py $RUNDIR/gen > $RUNDIR/gen.log 2>&1
python3 - "$RUNDIR" "$T0" <<PY
import json, sys, time
d, t0 = sys.argv[1], int(sys.argv[2])
try:
    g = json.load(open(f"{d}/gen/results.json"))
except Exception as e:
    json.dump({"status": "TECHNICAL_FAILURE", "note": f"no generation results ({type(e).__name__})"}, open(f"{d}/results.json", "w")); sys.exit()
legacy = set(g.get("legacy_parity_drift", []))
par_bad = [k for k, v in g["parity"].items() if v.split("/")[0] != v.split("/")[1] and k not in legacy]
st = "COMPLETE" if g["status"] == "COMPLETE" and g["n_records"] == g["n_expected"] == 2376 and not par_bad else ("TECHNICAL_FAILURE" if par_bad else "INCOMPLETE")
json.dump({"status": st, "expect": {"clips": 2376, "records": g["n_records"]}, "parity": g["parity"], "legacy_parity_drift": g.get("legacy_parity_drift", []), "encoder_sha256": g["encoder_sha256"],
           "gpu_stage_s": int(time.time()) - t0, "note": "CPU scoring + readout detached -> weekend2_dgx1/a20h/A20H.{txt,json}"}, open(f"{d}/results.json", "w"), indent=1)
print(st)
PY
grep -q "\"COMPLETE\"" $RUNDIR/results.json && { setsid nohup bash $W/a20h_score.sh $RUNDIR $W/A20H > $RUNDIR/score_detached.log 2>&1 < /dev/null & }
cat $RUNDIR/results.json; echo JOB_DONE
