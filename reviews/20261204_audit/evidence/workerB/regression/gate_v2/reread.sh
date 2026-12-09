#!/bin/bash
# Gate v2 re-reads (RULE §4): v1 re-run (unchanged adapt_gate.py) and v2 (jobs/adapt_gate_v2.sh) on the same inputs.
S=/home/gabriele/fable-upb-staging; R=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs; V=$S/regression/gate_v2
while read EV KIND MODELS; do
  O=$V/$EV; NL=$(python3 -c "import json,re;c=json.load(open(\"$R/$EV/provenance.json\"))[\"command\"];print(re.search(r\"NL=(\S+)\",c).group(1))")
  P=$S/regression/night/probes_$EV.json; case $KIND in ta) PA=(--probes-ta $P);; kab) PA=(--probes-kab $P);; esac
  first=${MODELS%% *}
  [ -e $O/v1_rerun_$first.json ] || $S/cpu.sh $S/regression/adapt_gate.py --gen $R/$EV/gen --manifest $NL/eval.jsonl --adapted $KIND "${PA[@]}" \
     --stit $S/regression/adapt_gate_work/stit/$EV --wait-s 0 --out-json $O/v1_rerun_$first.json --out-txt $O/v1_rerun_$first.txt $MODELS > /dev/null 2>&1
  mkdir -p $O/rd_v2_$first; WAIT_S=0 bash $S/jobs/adapt_gate_v2.sh $O/rd_v2_$first $R/$EV $KIND $MODELS > $O/rd_v2_$first/out.log 2>&1
  echo "DONE $EV"
done <<LIST
PX-kab-eval-20261204T084213Z kab t4000 k2c4000
KC-kab1c-twin-eval-20261204T065758Z kab t4000 t1500 k2c4000
K2-kab1c-eval-20261204T052604Z kab c4000
K1-kab1b-eval-2-20261204T022144Z kab lora4000 replay4000 table4000
PX-k1-eval-20261204T101617Z kab lora4000
PX-ta-eval-20261204T105611Z ta lora4000 lora4000eh
B11-ta3-eval-20261204T034926Z ta lora4000 lora2500 lora1500
B9-ta3-eval-20261203T221345Z ta lora1500 replay1500 lora500
LIST
echo REREAD_ALL_DONE
