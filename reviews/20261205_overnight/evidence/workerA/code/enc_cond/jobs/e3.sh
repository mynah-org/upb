#!/bin/bash
# E3 (lane 2): matched retrain of UPB-23 seed1. Recipe = jobs/cpe23_all.sh training stage of the released seed1
# (C3-cpe23-full-factorized: UPB_TRIM_SILENCE=0.10,0.15, 6000 steps, d_enc 256, seed 20261201, lr 5e-4, batch 8,
# eval every 500); only the manifests differ.
#   TAG=clean  (default) data/mls23clean        : split rows prompt = start, target = rest (contract-clean)
#   TAG=ovlctl           data/mls23clean_ovlctl : SAME rows/targets/transcripts/hours, split rows prompt = head of
#                                                 their own target (the released recipe's overlap) -> isolates the
#                                                 conditioning from the shorter-target / fewer-hours confound
# $1 run dir. Checkpoint goes to a NEW directory under checkpoints/enc_cond/; released bundles are only read.
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUN=$1; TAG=${TAG:-clean}
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
case $TAG in clean) DATA=/home/gabriele/fable-upb-staging/data/mls23clean;; ovlctl) DATA=/home/gabriele/fable-upb-staging/data/mls23clean_ovlctl;; *) exit 2;; esac
CK=/home/gabriele/fable-upb-staging/checkpoints/enc_cond/UPB-23-$TAG-seed1-$(basename $RUN)
export UPB_TRIM_SILENCE=0.10,0.15
preflight_failed() { echo "PREFLIGHT_FAILED: $1"; python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','stage':'$1'},open('$RUN/results.json','w'))"; exit 0; }
[ -e "$CK" ] && preflight_failed checkpoint_dir_exists
[ -s $DATA/train.jsonl ] && [ -s $DATA/dev.jsonl ] && [ -s $DATA/train_smoke.jsonl ] || preflight_failed manifests_missing
python3 - "$DATA" "$TAG" <<'PYEOF' || preflight_failed contract_check
import json, sys
d, tag = sys.argv[1], sys.argv[2]
n = {"self": 0, "split": 0}
for k in ("train", "dev"):
    for l in open(f"{d}/{k}.jsonl"):
        r = json.loads(l)
        own = bool(r.get("prompt_audio") and r["prompt_audio"] == r["audio"])
        n["self"] += own; n["split"] += bool(r.get("split"))
        if tag == "clean" or k == "dev":
            assert not own, r["filename"]
        else:
            assert own == bool(r.get("split")), r["filename"]
print("contract check ok", tag, n)
PYEOF
ARGS="--arm contextual_factorized --model-dir $M --pocket-root $P --holdout-segments '' --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5 --w-flow 0.25 --w-eos 0.1 --batch-size 8 --lr-cpe 5e-4 --warmup 100 --max-seconds 20.0 --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --device cuda"
eval timeout 1200 $PY $N/bin/train_cpe_distill.py $ARGS --train-manifest $DATA/train_smoke.jsonl --dev-manifest $DATA/dev_smoke.jsonl --steps 4 --dry-run --out $RUN/preflight > $RUN/preflight.log 2>&1 || preflight_failed dry_run
echo PREFLIGHT_OK
mkdir -p $(dirname $CK)
eval $PY $N/bin/train_cpe_distill.py $ARGS --train-manifest $DATA/train.jsonl --dev-manifest $DATA/dev.jsonl --steps ${STEPS:-6000} --eval-every 500 --out $CK | tail -5
[ -f $CK/cpe_checkpoint.safetensors ] || { echo TRAINING_FAILED; exit 1; }
chmod a-w $CK/cpe_checkpoint.safetensors
python3 - "$CK" "$RUN" "$TAG" <<'PYEOF'
import json, sys
ck, run, tag = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(f"{ck}/results.json"))
out = {"status": r["status"], "tag": tag, "checkpoint_dir": ck, "train_rows": r["train_rows"], "eval_rows": r["eval_rows"],
       "dropped": r["dropped"], "steps": r["steps"], "elapsed_s": r["elapsed_s"], "checkpoint_sha256": r["checkpoint_sha256"],
       "final_eval": r["eval_history"][-1], "wrong_text_reference": r["wrong_text_reference"]}
json.dump(out, open(f"{run}/results.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("status", "tag", "checkpoint_dir", "train_rows", "steps", "elapsed_s")}))
PYEOF
