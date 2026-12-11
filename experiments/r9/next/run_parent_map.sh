#!/usr/bin/env bash
# Pretrain a shuffled-arm parent with a DECLARED segment map, as the matched parents were trained (the recipe selected
# from wave 1, the same pool, exposure, seed, save and evaluation schedule: v2/run_wave2_train.sh), the only
# difference being the map: the launcher train_parent_map.py replaces the trainer's own derangement in memory.
# Written 2026-12-11; first use is a canary with `--stop-at 20` (result status STOPPED_EARLY), never a parent.
# Writes only under the gap-cycle staging: $G/runs/PARENT/NAME. usage: run_parent_map.sh NAME MAP.json EXPOSURE_ROWS [--stop-at N]
set -euo pipefail
NAME=${1:?}; MAP=${2:?}; EXPOSURE=${3:?}; shift 3
STAGE=/home/gabriele/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next
V2=$R9/v2; DATA=$STAGE/data/mls23clean; MODEL=$STAGE/regression/upb_native/english24l
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ && "$NAME" != .* ]] || { echo "NAME must be a plain directory name" >&2; exit 2; }
# The only option a caller may add is the canary's early stop: anything else (another --out, --steps, --seed, a
# holdout) would make a run that is not the matched parent, or write outside the staging.
if (( $# )); then [[ $# == 2 && "$1" == "--stop-at" && "$2" =~ ^[0-9]+$ ]] || { echo "only '--stop-at N' may follow the exposure" >&2; exit 2; }; fi
RUN=$G/runs/PARENT/$NAME
SEL=$R9/runs/W1_SELECTION.json
test -s "$SEL"; test -s "$MAP"; test -s "$MAP.report.json"; test ! -e "$RUN"
read -r BATCH RECIPE < <(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['batch_size'], s['recipe_args'])" "$SEL")
STEPS=$((EXPOSURE / BATCH))
SAVES=$(python3 -c "import sys; n=int(sys.argv[1]); print(','.join(str(x) for x in sorted({x for x in (2000,4000,6000,8000) if x < n} | {n//2, n})))" "$STEPS")
free=$(df --output=avail -BG "$G" | tail -1 | tr -dc 0-9)
need=$(( 5 * ($(tr ',' '\n' <<< "$SAVES" | wc -l) + 1) ))
(( free >= need + 100 )) || { echo "free-space reserve: ${free} GB free, run needs about ${need} GB + 100 GB reserve" >&2; exit 5; }
ROLL=(); grep -q '"status": "ROLLING_OK"' "$R9/runs/ROLLING-SMOKE/results.json" 2>/dev/null && ROLL=(--rolling-every 250)
POOL=$STAGE/data/r9pool7s
python3 -c "import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if a['status']=='ADMITTED' else 1)" "$POOL/POOL_ADMISSION.json" || { echo "pool not admitted: $POOL" >&2; exit 3; }
TRAIN=$POOL/train.jsonl; DEV=$DATA/dev.jsonl
mkdir -p "$RUN"
sha256sum "$V2"/upbn/*.py "$MODEL/model.safetensors" "$MODEL/tokenizer.json" "$TRAIN" "$DEV" "$DATA/test.jsonl" "$MAP" "$MAP.report.json" "$N/train_parent_map.py" "$N/run_parent_map.sh" > "$RUN/source_hashes.sha256"
# shellcheck disable=SC2086
exec "$PY" "$N/train_parent_map.py" --map "$MAP" --trainer-root "$V2" -- --arm hybrid_v3_shuffled \
  --model-dir "$MODEL" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest "$TRAIN" --dev-manifest "$DEV" --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages en,it,hi,xh,yo,sw,cs --out "$RUN/train" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "${ROLL[@]}" "$@"
