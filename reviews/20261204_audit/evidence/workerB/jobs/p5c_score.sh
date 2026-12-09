#!/bin/bash
# score the completed P5c run; $1 = this job's run dir (receives a copy of the summaries)
source "$(dirname "$0")/common.sh"
SRC=$(latest P5C-fable-causal-feature-steering-full)/p5c
score $SRC base
mkdir -p $1; cp $SRC/recognition.json $SRC/preservation.json $1/
python3 -c "import json;json.dump({'status':'COMPLETE','source':'$SRC'},open('$1/results.json','w'))"
