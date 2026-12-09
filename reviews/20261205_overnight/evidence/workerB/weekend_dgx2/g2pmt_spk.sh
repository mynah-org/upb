#!/bin/bash
# CPU speaker similarity for the G2PMT evaluations (the in-job WavLM load failed offline: the HF cache splits config /
# preprocessor (revision feb593a6, refs/main) and weights (revision 1bfd64ec) across two snapshots). Same spk_sim.py,
# model given as a local directory joining both files. Output eval/<ARM>/spk_sim_cpu.json (never overwrites).
L=$HOME/frankenstein-lab; C=$L/code-px-28a5f93; K=$C/labs/phoneme_tts; PY=$L/envs/f2/bin/python; G=$HOME/fable-upb-staging/regression/g2p_microtrain/eval
for A in "$@"; do
  O=$G/$A/spk_sim_cpu.json; [ -e $O ] && { echo "exists $O"; continue; }
  (cd $C && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 nice -n 15 env PYTHONPATH=$C:$K $PY $K/spk_sim.py $(for d in $G/$A/*_s*; do echo --dir $d; done) \
     --out $O --model $HOME/fable-upb-staging/regression/weekend_dgx2/wavlm_local --device cpu 2>&1 | tail -3)
  echo "SPK_DONE $A"
done
