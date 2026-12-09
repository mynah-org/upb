#!/usr/bin/env bash
# Machine-local, CPU only: every 30 minutes rebuild a compact listening pack of the newest actual model versions
# of this worker from generations that already exist (no generation here): real reference, voice prompt, the
# unmodified English parent and the released Mixed23 backbone when the recovery pack produced them, the best
# historical jointly trained checkpoints, and every new parent / trimmed / balanced model whose final EMA readout
# is complete. Same text, prompt and seed in a row (panel listen14, seed 11, cfg 2). Each build goes to a new
# dated directory; `latest` points at the newest. Needs no session from outside. Runs 14 h.
# usage: campaign_pack_loop.sh
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
RT=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime
OUT=$R9/listening_packs; mkdir -p "$OUT"
END=$(( $(date +%s) + 50400 ))
last=""
while (( $(date +%s) < END )); do
  SYS=()
  add() { [[ -s "$2/results.json" ]] && grep -q '"status": "COMPLETE"' "$2/results.json" && SYS+=("$1=$2:$3"); }
  rec=$(ls -d "$RT"/*/runs/R9-LISTEN-RECOVERY-*/ 2>/dev/null | tail -1)
  for arm in B C; do
    ref=$(ls -d "$RT"/*/runs/R9-RECOVER-$arm-ORIG-2K-2*/gen 2>/dev/null | tail -1)
    [[ -n "$ref" ]] && { add parent_en_text "$ref" parent_text_cfg2; add "hist-$arm-2K" "$ref" upb_true_cfg2; }
    for k in ORIG-8K LRFORK-CUM6K; do
      d=$(ls -d "$R9"/runs/RECOVER/R9-RECOVER-$arm-$k/gen "$RT"/*/runs/R9-RECOVER-$arm-$k-2*/gen 2>/dev/null | tail -1)
      [[ -n "$d" ]] && add "hist-$arm-$k" "$d" upb_true_cfg2
    done
  done
  [[ -n "$rec" && -s "$rec/mixed23/results.json" ]] && SYS+=("Mixed23=${rec%/}/mixed23:mixed23_cfg2")
  for m in W1-DROP:eval_004000_ema W1-REPRO:eval_004000_ema W2-FLAT:eval_final_ema W2-HYBRID:eval_final_ema W2-SHUF:eval_final_ema \
           W2-ATOMIC:eval_final_ema W2T-FLAT:eval_final_ema W2B-FLAT:eval_final_ema W3R-REPA:eval_004000_ema W3R-SHUF:eval_004000_ema W3R-ZERO:eval_004000_ema; do
    add "${m%%:*}-EMA" "$R9/runs/${m%%:*}/${m##*:}/gen" upb_true_cfg2
  done
  key=$(printf '%s\n' "${SYS[@]}" | sha256sum | cut -c1-12)
  if [[ ${#SYS[@]} -gt 0 && "$key" != "$last" ]]; then
    d=$OUT/pack_$(date -u +%Y%m%dT%H%MZ)
    if python3 "$R9/listening/build_pack.py" "$R9/panels/listen14.json" "$d" "UPB campaign R9 on $(hostname): actual model versions ($(date -u +%F\ %H:%M) UTC)" "${SYS[@]}" > "$d.build.json" 2>> "$OUT/loop.log"; then
      ln -sfn "$d" "$OUT/latest"; last=$key; echo "$(date -u +%FT%TZ) built $d with ${#SYS[@]} systems: $(cat "$d.build.json")" >> "$OUT/loop.log"
    else
      echo "$(date -u +%FT%TZ) build failed for ${#SYS[@]} systems" >> "$OUT/loop.log"
    fi
  fi
  sleep 1800
done
