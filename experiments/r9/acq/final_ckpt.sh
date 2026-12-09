#!/usr/bin/env bash
# Path of the last planned checkpoint of a run under runs/. usage: final_ckpt.sh NAME
set -euo pipefail
R=/home/gabriele/fable-upb-staging/regression/upb_native_r9/runs/$1/train
python3 -c "import json,sys; print('%s/checkpoint_%06d.pt' % (sys.argv[1], json.load(open(sys.argv[1] + '/config.json'))['steps']))" "$R"
