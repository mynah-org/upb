#!/bin/bash
# listening pack, worker A part (CPU)
source "$(dirname "$0")/common.sh"; set +e
O=/home/gabriele/fable-upb-staging/run/listening_20261201; LP="/home/gabriele/fable-upb-staging/cpu.sh $X/bin/listening_pack.py --ctc-model-dir $CTC --out $O"
for h in nj:nj ng:ng x:x lj:lj; do
$LP --kind cpe --name R3_heldout_${h%%:*} --results $(latest R3b-cpe-eval-holdout-${h##*:})/cpe/results.json --models teacher,factorized,shuffled --role heldout --per-language 3
done
$LP --kind cpe --name R3_seen_rows_nj_retention --results $(latest R3b-cpe-eval-holdout-nj)/cpe/results.json --models teacher,factorized,shuffled --role seen --per-language 1
$LP --kind steer --name P5c_steering_es --results $(latest P5C-fable-causal-feature-steering-full)/p5c/results.json --models base,natural,donor@L4a2,donor@L6a2,donor@L6a4,donor@L16a2,random@L6,elsewhere@L6 --role t_d --role p_b --role k_g --role d_t --per-language 3
$LP --kind steer --name P5c_steering_it_pt --results $(latest P5C2-steering-two-features-score)/p5c/results.json --models base,natural,donor@L4a2,donor@L6a2,random@L6,elsewhere@L6 --role t_d --per-language 3
echo PACK_DONE
