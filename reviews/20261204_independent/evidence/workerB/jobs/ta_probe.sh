#!/bin/bash
# Tamil phones through feature encoders, zero-shot, with the real-speech-calibrated acoustic probe; $1 run dir, then NAME=ENCODER ...
# pairs: ɭ/l (ɭ absent from the backbone), ɳ/n and ʈ/t (retroflex place present through Hindi)
source "$(dirname "$0")/common.sh"; set +e
RUN=$1; shift
for spec in "ɭ l ll" "ɳ n nn" "ʈ t tt"; do set -- $spec "$@"; W=$1; A=$2; T=$3; shift 3
  EXTRA="--probe --allow-shared-readers" DATA=/home/gabriele/fable-upb-staging/data/ta_probe ITEMS=${ITEMS:-40} bash "$(dirname "$0")/cpe_eval2.sh" $RUN/$T "$W" "$A" "$@" | tail -4
  $PY $X/bin/acoustic_contrast.py --train-manifest /home/gabriele/fable-upb-staging/run/ta/ta_train.jsonl --want "$W" --avoid "$A" \
    --results $RUN/$T/cpe/results.json --ctc-model-dir $CTC --out $RUN/$T/acoustic.json | tail -12
done
python3 - <<PYEOF
import json
out={"status":"COMPLETE"}
for t in ("ll","nn","tt"):
    try: out[t]=json.load(open("$RUN/%s/acoustic.json"%t))
    except Exception as e: out[t]={"error":str(e)}
json.dump(out,open("$RUN/results.json","w"),ensure_ascii=False,indent=1)
PYEOF
