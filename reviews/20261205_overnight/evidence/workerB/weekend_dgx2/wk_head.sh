# Weekend DGX2 GPU job head (sourced after SLOT, JOB, NEED are set; RD = run dir).
# gpu.lock (flock), foreign-GPU refusal, the 585 GPU-min cap over GPU_LEDGER.tsv, booking on exit, mem_guard.
WK=/home/gabriele/fable-upb-staging/regression/weekend_dgx2; LEDGER=$WK/GPU_LEDGER.tsv; CAP_TOTAL=585
S=/home/gabriele/fable-upb-staging; E=/home/gabriele/upb-remote-evacuation-20261129; X=$S/fable-experiments
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; SH=$S/weekend/shared
CTC=$(ls -d $E/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':{'PREFLIGHT_FAILED':'BLOCKED','SKIPPED':'BLOCKED','INCONCLUSIVE':'INCONCLUSIVE'}.get(sys.argv[1],sys.argv[1]),'note':sys.argv[2],'slot':sys.argv[4]},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json" "$SLOT"; echo "$1: $2"; exit 0; }
exec 9>/home/gabriele/gpu.lock; flock 9
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v "^$")
[ -z "$apps" ] || res PREFLIGHT_FAILED "foreign GPU jobs: $apps"
used=$(awk -F"\t" 'NR>1 && $6!="PRE_HANDOFF" && $5!="" {s+=$5} END {print s+0}' $LEDGER)
[ $((used + NEED)) -le $CAP_TOTAL ] || res SKIPPED "cap: used $used + need $NEED > $CAP_TOTAL GPU-min"
[ "$(date -u +%s)" -lt "$(date -u -d '2026-12-05T11:00:00Z' +%s)" ] || res SKIPPED "hard stop Sat 11:00 UTC passed"
echo "cap ok: used $used + need $NEED <= $CAP_TOTAL"
t0=$(date +%s); export JOB_T0=$t0
book() { m=$(( ($(date +%s) - t0 + 59) / 60 )); printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$SLOT" "$JOB" "$(date -u -d @$t0 +%FT%TZ)" "$(date -u +%FT%TZ)" "$m" "BILLED" "run $RD" >> $LEDGER; echo "GPU_MINUTES $m"; }
trap 'book; [ -n "${MG_PID:-}" ] && kill $MG_PID 2>/dev/null' EXIT
source /home/gabriele/mynah-s2s/repo/v2/scripts/env.sh >/dev/null 2>&1 && { MEM_GUARD_MIB=16000 mem_guard; MG_PID=$!; } || echo "mem_guard unavailable"
