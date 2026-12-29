#!/usr/bin/env bash
# Machine-local, CPU only: matched Kabyle listening pack of the corrected campaign (flat parent). Every 30 minutes,
# from generations that already exist (no generation here): one row per held-out Kabyle probe sentence fixed by the
# rule of kabyle_pack_loop.sh (5 with q, 5 with ðˤ, 4 with ħ / ʕ; same text, speaker-mate prompt, seed 11, cfg 2),
# one column per system whose readout is COMPLETE: parent EMA, historical arms (revision 2), bridge arms (revision
# 3) raw and EMA, second seed, C1 anchor arms, later stages as they finish. Historical audio that lives on the peer
# worker is read from runs/PEER-AUDIO (copied box to box). Each build goes to a new dated directory;
# `latest_r10` points at the newest. Runs 36 h. usage: r10_pack_loop.sh
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
OUT=$R9/listening_packs; mkdir -p "$OUT"
ROWS=$OUT/kabyle_rows_R10.json
END=$(( $(date +%s) + 129600 ))
last=""
while (( $(date +%s) < END )); do
  if [[ ! -s "$ROWS" && -s "$R9/runs/R10-FLAT-A0/eval/kab/eval_manifest.jsonl" ]]; then
    python3 - "$R9/runs/R10-FLAT-A0/eval/kab/eval_manifest.jsonl" "$ROWS" <<'PY'
import json, sys
m = sorted((json.loads(l) for l in open(sys.argv[1], encoding="utf-8")), key=lambda r: r["filename"])
pick = lambda test, n, used: [r for r in m if test(r["ipa"]) and r["filename"] not in used][:n]
rows = pick(lambda s: "q" in s, 5, set())
rows += pick(lambda s: "ðˤ" in s, 5, {r["filename"] for r in rows})
rows += pick(lambda s: ("ħ" in s or "ʕ" in s) and "q" not in s and "ðˤ" not in s, 4, {r["filename"] for r in rows})
json.dump([{"filename": r["filename"], "language": "kab", "ipa": r["ipa"], "text": r.get("text"), "audio": r["audio"]}
           for r in rows], open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
  fi
  SYS=()
  add() { [[ -s "$2/results.json" && -s "$2/kab/results.json" ]] && grep -q '"status": "COMPLETE"' "$2/results.json" && SYS+=("$1=$2/kab:upb_true_cfg2"); }
  add "parent-EMA" "$R9/runs/PEER-AUDIO/ACQ-FLAT-PE/eval"
  add "r2-A0K-replay-only" "$R9/runs/ACQ-FLAT-A0K/eval"
  add "r2-A4K" "$R9/runs/PEER-AUDIO/ACQ-FLAT-A4K/eval"
  add "r2-A4K-EMA" "$R9/runs/PEER-AUDIO/ACQ-FLAT-A4K/eval_ema"
  for a in A0 A4K A4K-S2 A0-S2 A0-ANC A4K-ANC S-HEAD S-BODY S-NOSPK M-SYM M-LOC; do
    add "r3-$a" "$R9/runs/R10-FLAT-$a/eval"; add "r3-$a-EMA" "$R9/runs/R10-FLAT-$a/eval_ema"
  done
  key=$(printf '%s\n' "${SYS[@]}" | sha256sum | cut -c1-12)
  if [[ -s "$ROWS" && ${#SYS[@]} -gt 0 && "$key" != "$last" ]]; then
    d=$OUT/r10_pack_$(date -u +%Y%m%dT%H%MZ)
    if python3 "$R9/listening/build_pack.py" "$ROWS" "$d" "UPB corrected campaign: Kabyle acquisition arms, flat parent, revision 2 against revision 3 ($(date -u +%F\ %H:%M) UTC)" "${SYS[@]}" > "$d.build.json" 2>> "$OUT/r10_loop.log"; then
      ln -sfn "$d" "$OUT/latest_r10"; last=$key; echo "$(date -u +%FT%TZ) built $d with ${#SYS[@]} systems: $(cat "$d.build.json")" >> "$OUT/r10_loop.log"
    else
      echo "$(date -u +%FT%TZ) build failed for ${#SYS[@]} systems" >> "$OUT/r10_loop.log"
    fi
  fi
  sleep 1800
done
