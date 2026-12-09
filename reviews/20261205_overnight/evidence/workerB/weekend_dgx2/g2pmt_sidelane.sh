#!/bin/bash
# Spec rule (DGX2_PLAN_REVISED.md B00): "No branch waits for U7G or A2 CPU scoring before a data-qualified G2PMT start."
# The main-lane worker is blocked inside U7G-F-eval-panel (CPU-only h1_score, cpu.sh, CUDA hidden). While that job is
# still in its scoring phase, run ONE main-queue entry at a time with a one-shot queue_worker (--max-runtime-s 5 => it
# exits after its first job) under runtime dir dgx2g. As soon as U7G scoring is done the side lane stops and the main
# worker continues the same queue (strictly serial dependency chain, so only one entry is ever runnable).
C=/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx; Q=$C/queues/persistent_dgx2.json
SL=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/U7G-F-eval-panel-20261204T210245Z/score_panel.log
cd $C
for i in $(seq 1 8); do
  st=$(python3 -c "import json;print({e[\"id\"]:e.get(\"status\") for e in json.load(open(\"$Q\"))}[\"U7G-F-eval-panel\"])")
  if [ "$st" != RUNNING ] || grep -q H1_SCORE_DONE $SL; then echo "$(date -u +%FT%TZ) U7G scoring finished ($st); side lane stops, main worker continues"; exit 0; fi
  nxt=$(python3 - <<PY
import json
q=json.load(open("$Q")); s={e["id"]:e.get("status","PENDING") for e in q}
for e in q:
    if e.get("status")=="PENDING" and all(s.get(d) in set(e.get("allow_dependency_status",["PASS"])) for d in e.get("depends",[])):
        print(e["id"]); break
PY
)
  case "$nxt" in G2PMT-*) ;; *) echo "$(date -u +%FT%TZ) next runnable is '$nxt' (not G2PMT); side lane stops"; exit 0;; esac
  echo "$(date -u +%FT%TZ) side lane runs $nxt"
  python3 scripts/queue_worker.py --queue $Q --runtime /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2g --root /home/gabriele/upb-remote-evacuation-20261129/upb-remote --coord $C --worker dgx2g --commit 91fa20f --python /home/gabriele/mynah-s2s/.venv-v2/bin/python --max-runtime-s 5 --poll-s 1
  sleep 3
done
