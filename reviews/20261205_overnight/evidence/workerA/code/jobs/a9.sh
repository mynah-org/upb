#!/bin/bash
# Track A9: joint guidance-rule table (rules a-g x Mixed23 / UPB-23, matched items, seeds, prompts, refit-2 EOS head; served
# setting as reference), then the CPU analysis into regression/night/a9_guidance_joint.{txt,json}. $1 run dir.
# Generation stops starting new units after DEADLINE_MIN (default 80) so the job stays within ~90 GPU-minutes.
set -uo pipefail
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; S=/home/gabriele/fable-upb-staging; D=$S/regression/short_utterance_20261202; N=$S/regression/night; R=$1
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false HEAD2=$S/regression/eos_refit_mixed23/fit_union_tv/head_refit.pt
mkdir -p $N; cd $D
SMOKE=1 SETS=onset,short timeout 900 $PY guidance_joint.py $R/preflight cuda > $R/preflight.log 2>&1 || { echo PREFLIGHT_FAILED; tail -5 $R/preflight.log; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED'},open('$R/results.json','w'))"; exit 0; }
echo PREFLIGHT_OK; head -2 $R/preflight.log
DEADLINE_MIN=${DEADLINE_MIN:-80} timeout 6000 $PY guidance_joint.py $R/gen cuda > $R/gen.log 2>&1; echo "generation rc $?"; tail -3 $R/gen.log
CUDA_VISIBLE_DEVICES="" timeout 900 $PY guidance_joint_an.py $R/gen $N/a9_guidance_joint > $R/analysis.log 2>&1; AN=$?
python3 - <<PYEOF
import json, os
p = "$R/gen/index_0.jsonl"; rows = sum(1 for _ in open(p)) if os.path.exists(p) else 0
st = json.load(open("$R/gen/run_state.json")) if os.path.exists("$R/gen/run_state.json") else {"note": "generation did not finish cleanly"}
plan = json.load(open("$R/gen/plan.json")) if os.path.exists("$R/gen/plan.json") else {}
json.dump({"status": "COMPLETE" if rows and $AN == 0 else "INCONCLUSIVE", "rows": rows, "run_state": st, "head_note": plan.get("head_note"), "analysis_rc": $AN,
           "tables": "$N/a9_guidance_joint.txt"}, open("$R/results.json", "w"), indent=1)
PYEOF
