# shared paths for queued jobs (sourced)
set -euo pipefail
E=/home/gabriele/upb-remote-evacuation-20261129; R=$E/upb-remote; M=$R/hf_v3; P=$E/upb-pocket-tts
X=/home/gabriele/fable-upb-staging/fable-experiments; D=/home/gabriele/fable-upb-staging/data/mls4
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
CTC=$(ls -d $R/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
RUNS=$(ls -dt $E/worker-runtime/*/runs | head -1)
latest() { { ls -d $RUNS/$1-2* 2>/dev/null || true; } | sort | tail -1; }
score() {  # dir reference-model
  $PY $X/bin/score_recognition.py --results $1/results.json --ctc-model-dir $CTC --reference-model $2 --device cuda --out $1/per.json | tail -3 || [ $? -eq 3 ]
  $PY $X/bin/reaggregate_recognition.py --per $1/per.json --reference-model $2 --out $1/recognition.json | tail -3
  $PY $X/r1_acquisition/preservation.py --results $1/results.json --reference-model $2 --out $1/preservation.json
}
