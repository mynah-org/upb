source /home/gabriele/fable-upb-staging/jobs/common.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6
for L in kab ta; do NL=$( [ $L = kab ] && echo /home/gabriele/fable-upb-staging/run/kab1c_x || echo /home/gabriele/fable-upb-staging/run/ta3_x ); DN=$( [ $L = kab ] && echo k2_004000 || echo b11_004000 )
nice -n 15 $PY $X/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R --plan /home/gabriele/fable-upb-staging/regression/power_x/smoke/plan_$L.json   --eval-manifest $NL/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 --delta m=/home/gabriele/fable-upb-staging/regression/power_x/smoke/rb/train/delta_$DN.safetensors --device cpu --out /home/gabriele/fable-upb-staging/regression/power_x/smoke/gen_$L > /home/gabriele/fable-upb-staging/regression/power_x/smoke/gen_$L.log 2>&1; echo $L rc=$?
done
echo SMOKE_DONE
