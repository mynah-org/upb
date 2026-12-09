#!/bin/bash
# U7S2: standalone fresh-panel evaluation of the FROZEN 1500-step U7 sentinel checkpoints (PREREG_U7S2.md).
# usage: u7s2_eval.sh RUNDIR
# Systems base + a b c (core, required) + d (optional). Items u7s2_items.json (frozen; sha list U7S2_FROZEN_sha256.txt).
# Generation u7_gen.py (seeds 11 12) -> scoring u7_score_inlang.py --roles kab2_q,kab2_kctx,kab2_k -> u7_readout.py s2.
# results.json status = COMPLETE (GO) | NO_GO | INCONCLUSIVE | PREFLIGHT_FAILED. A GO is reported only: it never unlocks
# or edits the U7-F-* queue entries.
# smoke hooks (unset in the queued job): U7_DEVICE=cpu, U7_MAXI=N (items per role), U7_OUT=dir, MAX_FRAMES=N, U7S2_NOSHA=1,
#   U7S2_CODE=dir (scorer / readout copies), U7S2_ITEMS=file
set +e
RUNDIR=$1; source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
T0=$(date +%s); export JOB_T0=$T0; mkdir -p $RUNDIR
C2=${U7S2_CODE:-$U}; ITEMS=${U7S2_ITEMS:-$U/u7s2_items.json}; NI=${U7_OUT:-$U/out}; OUT=$NI/U7S2; STEP=1500; TP=U7-S-train
DEV=${U7_DEVICE:-cuda}; MAXI=(); [ -n "${U7_MAXI:-}" ] && MAXI=(--max-items $U7_MAXI)
ROLES=kab2_q,kab2_kctx,kab2_k
for o in $OUT.json $OUT.txt; do [ -e $o ] && res PREFLIGHT_FAILED "output exists $o"; done
if [ -z "${U7S2_NOSHA:-}" ]; then
  (cd $S && sha256sum -c --quiet $U/U7S2_FROZEN_sha256.txt) > $RUNDIR/sha_check.log 2>&1 || res PREFLIGHT_FAILED "frozen U7S2 files changed (sha_check.log)"
fi
SYS=(--system base=base)
for a in a b c d; do
  d=$(latest $TP-$a); f=$d/train/delta_$(printf %06d $STEP).safetensors
  if [ -n "$d" ] && [ -s "$f" ]; then SYS+=(--system $a=$f); echo "system $a = $f"
  elif [ $a = d ]; then echo "SKIPPED optional system d (no checkpoint)"
  else res PREFLIGHT_FAILED "no checkpoint for arm $a"; fi
done
mkdir -p $NI
MAX_FRAMES=${MAX_FRAMES:-60} timeout 900 $PY $U/u7_gen.py $ITEMS $RUNDIR/preflight $DEV "${SYS[@]:0:4}" --cond host --seed 11 --max-items 1 --only-roles kab2_q > $RUNDIR/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight (preflight.log)"
grep -q '^DONE' $RUNDIR/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
echo PREFLIGHT_OK
GEN_BUDGET_S=${GEN_BUDGET_S:-9000} $PY $U/u7_gen.py $ITEMS $RUNDIR/gen $DEV "${MAXI[@]}" "${SYS[@]}" --cond host --seed 11 --seed 12 --only-roles $ROLES > $RUNDIR/gen.log 2>&1
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation crashed (gen.log)"
GST=$(python3 -c "import json;print(json.load(open('$RUNDIR/gen/results.json'))['status'])")
T1=$(date +%s)
timeout 9000 $S/cpu.sh $C2/u7_score_inlang.py $ITEMS $RUNDIR/gen/results.json $RUNDIR/s2 --roles $ROLES > $RUNDIR/score.log 2>&1
grep -q U7_INLANG_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete (score.log)"
timeout 1800 $S/cpu.sh $C2/u7_readout.py s2 $ITEMS $RUNDIR/s2_tokens.jsonl $RUNDIR/gen/results.json $OUT > $RUNDIR/readout.log 2>&1
grep -q U7_READOUT_DONE $RUNDIR/readout.log || res INCONCLUSIVE "readout failed (readout.log)"
python3 - $OUT.json $RUNDIR/results.json $((T1 - T0)) $GST <<'PY'
import json, sys
o = json.load(open(sys.argv[1])); gs, gst = int(sys.argv[3]), sys.argv[4]
st = o["status"] if gst == "COMPLETE" else "INCONCLUSIVE"
json.dump({"status": st, "go": o["go"], "go_detail": o["go_detail"], "generation_status": gst, "units": o["units"], "gen_s": gs,
           "prereg": "regression/u7_redundancy/PREREG_U7S2.md", "note": "standalone U7S2; does NOT unlock or modify U7-F-*; original U7S NO_GO stays",
           "outputs": [sys.argv[1][:-5] + ".txt", sys.argv[1]]}, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
PY
cat $RUNDIR/results.json
echo JOB_DONE
