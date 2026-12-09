#!/bin/bash
# VI-B final readout (CPU only, main lane): waits <= 300 min for every queued VI-B evaluation (out/<label>/source.json,
# lane 2 included), then vib_summary.py -> regression/night/VI_B.{txt,json}. $1 run dir.
set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; N=$S/regression/night; RUNDIR=$1; mkdir -p $RUNDIR
for i in $(seq 1 60); do
  miss=""; for l in base K1 VD FZ RS CC; do [ -s $V/out/$l/source.json ] || miss="$miss $l"; done
  [ -z "$miss" ] && break; sleep 300
done
echo "missing after wait:$miss"
[ -e $N/VI_B.txt ] && { python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','note':'VI_B exists'},open('$RUNDIR/results.json','w'))"; exit 0; }
timeout 1800 $S/cpu.sh $V/vib_summary.py $V/out $S/regression/reuse_h1kv/items_x.json $S/regression/reuse_h1/realcal.json $N/VI_B > $RUNDIR/summary.log 2>&1
grep -q VIB_SUMMARY_DONE $RUNDIR/summary.log && ST=COMPLETE || ST=INCONCLUSIVE
python3 -c "
import json, os
o = json.load(open('$N/VI_B.json')) if os.path.isfile('$N/VI_B.json') else {}
json.dump({'status': '$ST', 'missing_labels': '$miss'.split(), 'readings': o.get('readings'), 'outputs': ['$N/VI_B.txt', '$N/VI_B.json']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
