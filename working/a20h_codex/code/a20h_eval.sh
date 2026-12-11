#!/bin/bash
# A20H-v1 evaluation GPU stage (PREREG weekend2_dgx1/a20h/PREREG_A20H.md). usage: a20h_eval.sh RUNDIR HYB_RUNDIR HYBP_RUNDIR
# a20h_gen.py: A20 parity (held+fac, ceil+facc s11 bitwise on 3 items), then s11 hyb/hybp and s12 fac/hyb/hybp/upb/table/facc on the
# 297 A20 items (2,376 clips). COMPLETE only if the generation is complete; then CPU scoring (3 shards) + readout detached.
source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh; set +e
RUNDIR=$1; HYB=$2; HYBP=$3; W=$S/regression/weekend2_dgx1/a20h; mkdir -p $RUNDIR; T0=$(date +%s)
(cd $W && sha256sum -c --quiet REQUIRES.sha256) > $RUNDIR/requires.log 2>&1 || res PREFLIGHT_FAILED "REQUIRES sha256 mismatch"
test "$HYB" != "$HYBP" || res BLOCKED "hybrid and permuted encoder paths alias"
python3 - "$HYB" "$HYBP" <<'PY' || res BLOCKED "encoder arm identity / completion mismatch"
import json, sys
for d, expected in zip(sys.argv[1:], ("hybrid_pharyngeal", "hybrid_pharyngeal_perm")):
    r = json.load(open(d + "/results.json"))
    h = json.load(open(d + "/hybrid_config.json"))
    if r.get("status") != "COMPLETE" or r.get("cpe_parameters") != 896514 or r.get("cpe_arm") != expected:
        raise SystemExit(f"bad results for {d}: {r.get('status')} {r.get('cpe_parameters')} {r.get('cpe_arm')}")
    if bool(h.get("perm_train")) != (expected == "hybrid_pharyngeal_perm"):
        raise SystemExit(f"bad hybrid config for {d}: {h}")
PY
[ -e $W/A20H.json ] && res PREFLIGHT_FAILED "readout exists"
HYB=$HYB HYBP=$HYBP DEVICE=${A20H_DEVICE:-cuda} GEN_BUDGET_S=2400 $PY $W/a20h_gen.py $RUNDIR/gen > $RUNDIR/gen.log 2>&1
python3 - "$RUNDIR" "$T0" <<PY
import json, sys, time
d, t0 = sys.argv[1], int(sys.argv[2])
try:
    g = json.load(open(f"{d}/gen/results.json"))
except Exception as e:
    json.dump({"status": "TECHNICAL_FAILURE", "note": f"no generation results ({type(e).__name__})"}, open(f"{d}/results.json", "w")); sys.exit()
par_bad = [k for k, v in g["parity"].items() if v.split("/")[0] != v.split("/")[1]]
st = "COMPLETE" if g["status"] == "COMPLETE" and g["n_records"] == g["n_expected"] == 2376 and not par_bad else ("TECHNICAL_FAILURE" if par_bad else "INCOMPLETE")
json.dump({"status": st, "expect": {"clips": 2376, "records": g["n_records"]}, "parity": g["parity"], "encoder_sha256": g["encoder_sha256"],
           "gpu_stage_s": int(time.time()) - t0, "note": "CPU scoring + readout detached -> weekend2_dgx1/a20h/A20H.{txt,json}"}, open(f"{d}/results.json", "w"), indent=1)
print(st)
PY
grep -q "\"COMPLETE\"" $RUNDIR/results.json && { setsid nohup bash $W/a20h_score.sh $RUNDIR $W/A20H > $RUNDIR/score_detached.log 2>&1 < /dev/null & }
cat $RUNDIR/results.json; echo JOB_DONE
