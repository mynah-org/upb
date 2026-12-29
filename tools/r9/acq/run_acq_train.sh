#!/usr/bin/env bash
# Donor admission (Kabyle) on a wave-2 parent. usage: run_acq_train.sh NAME PARENT_CHECKPOINT [acquire options...]
set -euo pipefail
NAME=${1:?}; PARENT=${2:?}; shift 2
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9
RUN=$R9/runs/$NAME
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
test -s "$PARENT"; test ! -e "$RUN/train/results.json"
# Free-space reserve (owner 2026-12-09): a run starts only if its checkpoints fit and 100 GB stay free.
need_gb() { local free; free=$(df --output=avail -BG "$R9" | tail -1 | tr -dc 0-9); if (( free < $1 + 100 )); then
  echo "free-space reserve: ${free} GB free, run needs about $1 GB + 100 GB reserve" >&2; exit 5; fi; }
need_gb 25   # four full states (init, 250, 500, 1K): up to 5 GB each in the joint scope
# replay rows: the admitted sentence-disjoint pool, else the base corpus (never an unadmitted pool)
REPLAY=$STAGE/data/mls23clean/train.jsonl
if python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$STAGE/data/r9pool7s/POOL_ADMISSION.json" 2>/dev/null; then
  REPLAY=$STAGE/data/r9pool7s/train.jsonl
fi
mkdir -p "$RUN"
sha256sum "$R9"/v2/upbn/*.py "$PARENT" "$STAGE/run/kab1b/kab_train.jsonl" "$STAGE/run/kab1b/kab_eval.jsonl" \
  "$REPLAY" > "$RUN/source_hashes.sha256"
cat > "$RUN/DONOR_RECEIPT.json" <<JSON
{"donor": "kab", "source": "Mozilla Common Voice 17.0 Kabyle (field source=cv17-train / cv17 splits in the manifests)",
 "licence": "CC0-1.0 (Common Voice audio and text)", "use": "research training only; no checkpoint or audio release",
 "train_manifest": "$STAGE/run/kab1b/kab_train.jsonl", "eval_manifest": "$STAGE/run/kab1b/kab_eval.jsonl",
 "speaker_disjoint_train_eval": "enforced by the trainer (train / dev speaker overlap is a hard error); 144 vs 288 client ids, 0 shared",
 "labels": "regression/kab_acq/kab_g2p.py rule G2P (own code); spirantisation-flagged tokens are not scored by the probes",
 "not_verified_here": "the Common Voice release tarball hash (audio was fetched 2026-12-03, see data/kab_raw/fetch_audio.log)"}
JSON
exec /home/gabriele/mynah-s2s/.venv-v2/bin/python "$R9/v2/upbn/acquire.py" --parent "$PARENT" \
  --model-dir "$STAGE/regression/upb_native/english24l" --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --donor-manifest "$STAGE/run/kab1b/kab_train.jsonl" --donor-dev-manifest "$STAGE/run/kab1b/kab_eval.jsonl" --donor-language kab \
  --replay-manifest "$REPLAY" --replay-dev-manifest "$STAGE/data/mls23clean/dev.jsonl" \
  --out "$RUN/train" "$@"
