#!/bin/bash
# host-to-host copy worker B -> worker A of the Kabyle adapter, plan/manifests, probes and referenced audio. No --delete; never overwrites.
set -u
B=192.168.1.95; K=/home/gabriele/fable-upb-staging; RD=$(ssh $B "ls -d /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/K1-kab1b-lora-2*" | tail -1)
echo "lora run $RD"; date
rsync -rtO --ignore-existing $B:$RD/train/delta_004000.safetensors $B:$RD/train/delta_004000.json $B:$RD/train/results.json $B:$RD/train/progress.jsonl $K/checkpoints/kab1b_deltas/lora/
rsync -rtO --ignore-existing $B:$RD/provenance.json $K/checkpoints/kab1b_deltas/lora/provenance_K1-kab1b-lora.json
echo "$RD" > $K/checkpoints/kab1b_deltas/lora/SOURCE_RUN.txt
rsync -rtO --ignore-existing --exclude dry_lora --exclude superseded_v1 $B:$K/run/kab1b/ $K/run/kab1b/
rsync -rtO --ignore-existing --exclude probe_L12 --exclude alt_plans --exclude gen_cpu_test --exclude gen_cpu_test_v1 $B:$K/regression/kab_acq/ $K/regression/kab_acq/
rsync -rtO --ignore-existing $B:$K/regression/night/probes_K1-kab1b-eval-1-20261204T005830Z.json $B:$K/regression/night/gate_K1-kab1b-eval-1-20261204T005830Z.json $K/regression/kab_realign/from_b/
date; echo AUDIO
rsync -rtO --ignore-existing --files-from=$K/regression/kab_realign/copy_files_rel.txt $B:/home/gabriele/ /home/gabriele/
echo "rc $?"; date; echo COPY_DONE
