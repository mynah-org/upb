#!/bin/bash
# Gather the text / code / metadata evidence for the overnight Sol review (no audio, no weights). Re-runnable (rsync).
set -e
R=$(cd "$(dirname "$0")" && pwd); E=$R/evidence; U=$(cd "$R/../.." && pwd)
mkdir -p "$E"/{workerA,workerB,runs,ops/queues_dgx1,ops/queues_dgx2,ops/watchdog,notes/prev_audit}
F=(--include='*/' --include='*.md' --include='*.txt' --include='*.json' --include='*.jsonl' --include='*.tsv'
   --include='*.csv' --include='*.py' --include='*.sh' --include='*.log' --include='*.yaml' --include='SHA256SUMS*'
   --include='*.bak*' --include='*.before*' --exclude='*' --max-size=25M --prune-empty-dirs)
S=fable-upb-staging/regression; Q=upb-remote-evacuation-20261129
pull() { rsync -a "${F[@]}" "${1}:${2}" "$3"; }
# worker A
pull dgx "$S/weekend_dgx1/" "$E/workerA/weekend_dgx1/"
for d in voice_inv kab_realign holdout_u3 enc_cond; do pull dgx "$S/$d/" "$E/workerA/code/$d/"; done
pull dgx "fable-upb-staging/jobs/" "$E/workerA/code/jobs/"
# worker B
for d in weekend_dgx2 g2p_microtrain cumulative3 u7_redundancy; do pull dgx2 "$S/$d/" "$E/workerB/$d/"; done
# queue runs since 4 Dec 20:00 UTC (text only)
for h in dgx dgx2; do
  ssh "$h" "cd $Q/worker-runtime && find . -mindepth 3 -maxdepth 3 -path '*/runs/*' -type d -newermt '2026-12-04 20:00:00 UTC'" > "$R/.runs_$h.txt"
  rsync -a "${F[@]}" --files-from=<(sed 's#^\./##' "$R/.runs_$h.txt") -r "${h}:$Q/worker-runtime/" "$E/runs/"
done
# ops: queues, queue worker, job heads, watchdog
rsync -a "dgx:$Q/coordinator/upb_dual_dgx/queues/" "$E/ops/queues_dgx1/"
rsync -a "dgx2:$Q/coordinator/upb_dual_dgx/queues/" "$E/ops/queues_dgx2/"
rsync -a "dgx:$Q/coordinator/upb_dual_dgx/scripts/queue_worker.py" "$E/ops/"
cp "$U/scripts/watchdog/queue_probe.py" "$U/scripts/watchdog/watch.sh" "$E/ops/watchdog/"
# notes
cp "$U"/{NEXT.md,HANDOFF.md,PLAN.md,UNIVERSAL_BACKBONE_ROADMAP.md,STIT_CAPABILITY_MATRIX.md} "$E/notes/"
cp "$U"/reviews/20261204_audit/out/{INDEPENDENT_EXPERIMENT_AUDIT.md,NEXT_TRAINING_PLAN.md} "$U/reviews/20261204_audit/CROSS_REVIEW.md" "$E/notes/prev_audit/"
find "$E" -type f \( -name '*.wav' -o -name '*.safetensors' -o -name '*.pt' -o -name '*.npy' \) -print -delete
du -sh "$E"/*
