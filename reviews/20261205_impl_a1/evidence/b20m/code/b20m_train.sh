#!/bin/bash
# B20A-mechanism encoder training (PREREG weekend2_dgx1/b20m/PREREG_B20M.md). usage: b20m_train.sh RUNDIR ARM   (neut | nor | rep)
# = the B20A recipe UNCHANGED: weekend_dgx1/a20/a20_realign.sh (read-only use; it writes only RUNDIR) with TEACHER = merged B11
# (hf_v3_b11_lora4000, 5fcce1d9), CPE_ARM contextual_factorized, init released UPB-23 seed1, 800 steps, batch 8, seed 20261201,
# HOLDOUT empty, DATA_DIR / PF_DIR = data/ARM of this slot. After training the trainer-reported retained rows must equal the
# loader-replica ledger (data/EXPOSURE.json), else INCOMPLETE (exposure not as registered).
set +e
RUNDIR=$1; ARM=$2; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend2_dgx1/b20m; mkdir -p "$RUNDIR"
fail() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RUNDIR/results.json"; echo "PREFLIGHT_FAILED $1"; exit 0; }
case "$ARM" in neut|nor|rep) ;; *) fail arm;; esac
python3 $S/data/eval_open/ta/tools/check_denylist.py $W/data/$ARM/train.jsonl > $RUNDIR/denylist.log 2>&1 || fail eval_only_denylist
TEACHER=$S/checkpoints/weekend_b20/hf_v3_b11_lora4000 DATA_DIR=$W/data/$ARM PF_DIR=$W/data/${ARM}_preflight CPE_ARM=contextual_factorized HOLDOUT="" \
  bash $S/regression/weekend_dgx1/a20/a20_realign.sh "$RUNDIR"
python3 - "$RUNDIR" "$ARM" "$W" <<'PY'
import json, sys
d, arm, w = sys.argv[1:]
r = json.load(open(f"{d}/results.json"))
exp = json.load(open(f"{w}/data/EXPOSURE.json"))["ledger"][arm]["retained"]
r["expect_retained_rows"] = exp
if r.get("status") == "COMPLETE" and r.get("train_rows") != exp:
    r["status"] = "INCOMPLETE"; r["note"] = f"retained rows {r.get('train_rows')} != ledger {exp}"
r["prereg"] = "weekend2_dgx1/b20m/PREREG_B20M.md"; r["b20m_arm"] = arm
json.dump(r, open(f"{d}/results.json", "w"), indent=1)
print(r.get("status"), r.get("train_rows"), exp)
PY
