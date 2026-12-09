# U7 shared job environment (sourced). RUNS pinned to worker B main lane (dgx2): every U7 job is queued there (persistent_dgx2.json).
E=/home/gabriele/upb-remote-evacuation-20261129; R=$E/upb-remote; M=$R/hf_v3; P=$E/upb-pocket-tts
S=/home/gabriele/fable-upb-staging; X=$S/fable-experiments; U=$S/regression/u7_redundancy
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
CTC=$(ls -d $R/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
RUNS=$E/worker-runtime/dgx2/runs
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
latest() { { ls -d $RUNS/$1-2* 2>/dev/null || true; } | sort | tail -1; }
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RUNDIR/results.json"; echo "$1: $2"; exit 0; }
