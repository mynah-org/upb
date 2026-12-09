# weekend2_dgx2 GPU job head (sourced after ITEM, JOB, NEED and RD are set). Same semantics as weekend_dgx2/wk_head.sh
# with this track's ledger and hard stop: gpu.lock (flock), foreign-GPU refusal, the 585 GPU-min cap over
# weekend2_dgx2/GPU_LEDGER.tsv, refusal if NEED does not fit before the hard stop (Sun 2026-12-06 11:00 UTC), booking on
# exit (wall minutes from lock acquisition, rounded up), mem_guard. A refusal writes $RD/head_refusal.json and exits 3.
W2=/home/gabriele/fable-upb-staging/regression/weekend2_dgx2; LEDGER=$W2/GPU_LEDGER.tsv; CAP_TOTAL=585
HARD_STOP=2026-12-06T11:00:00Z
S=/home/gabriele/fable-upb-staging; E=/home/gabriele/upb-remote-evacuation-20261129; X=$S/fable-experiments
SH=$S/weekend/shared; L=/home/gabriele/frankenstein-lab; P=$L/phon
CTC=$(ls -d $E/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
refuse() { mkdir -p "$RD"; python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':'BLOCKED','note':sys.argv[2],'item':sys.argv[3],'job':sys.argv[4]},open(sys.argv[5],'w'),indent=1)" "$1" "$2" "$ITEM" "$JOB" "$RD/head_refusal.json"; echo "HEAD_REFUSED $1: $2"; exit 3; }
echo "LOCK_WAIT $(date -u +%FT%TZ)"
exec 9>/home/gabriele/gpu.lock; flock 9
echo "LOCK_ACQUIRED $(date -u +%FT%TZ)"
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v "^$")
[ -z "$apps" ] || refuse PREFLIGHT_FAILED "foreign GPU jobs: $apps"
used=$(awk -F"\t" 'NR>1 && $5!="" {s+=$5} END {print s+0}' $LEDGER)
[ $((used + NEED)) -le $CAP_TOTAL ] || refuse SKIPPED "cap: used $used + need $NEED > $CAP_TOTAL GPU-min"
[ $(( $(date -u +%s) + NEED * 60 )) -le "$(date -u -d $HARD_STOP +%s)" ] || refuse SKIPPED "need $NEED min does not fit before the hard stop $HARD_STOP"
echo "cap ok: used $used + need $NEED <= $CAP_TOTAL"
t0=$(date +%s); export JOB_T0=$t0
book() { m=$(( ($(date +%s) - t0 + 59) / 60 )); printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$ITEM" "$JOB" "$(date -u -d @$t0 +%FT%TZ)" "$(date -u +%FT%TZ)" "$m" "BILLED" "run $RD" >> $LEDGER; echo "GPU_MINUTES $m"; }
trap 'book; [ -n "${MG_PID:-}" ] && kill $MG_PID 2>/dev/null' EXIT
source /home/gabriele/mynah-s2s/repo/v2/scripts/env.sh >/dev/null 2>&1 && { MEM_GUARD_MIB=16000 mem_guard; MG_PID=$!; } || echo "mem_guard unavailable"
PY=${PY_JOB:-/home/gabriele/mynah-s2s/.venv-v2/bin/python}   # after env.sh (it sets PY); g2px jobs pass PY_JOB = the f2 env
