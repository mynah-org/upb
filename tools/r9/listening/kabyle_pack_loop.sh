#!/usr/bin/env bash
# Machine-local, CPU only: every 30 minutes rebuild a compact Kabyle listening pack for this worker's acquisition
# parent from generations that already exist (no generation here). One row per held-out Kabyle probe sentence
# (same text, speaker-mate prompt and seed 11, cfg 2), one column per arm whose readout is COMPLETE: the untouched
# parent, the 1K / 2K / 4K dose points, the twin-margin arms, the composition arm and the later repeats.
# Rows: 14 probe sentences fixed by rule (sorted by file name; 5 with q, 5 with ðˤ, 4 with ħ or ʕ and neither).
# Each build goes to a new dated directory; `latest_kabyle` points at the newest. Runs 14 h.
# usage: kabyle_pack_loop.sh HYBRID|FLAT
P=${1:?HYBRID or FLAT}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
OUT=$R9/listening_packs; mkdir -p "$OUT"
ROWS=$OUT/kabyle_rows_$P.json
END=$(( $(date +%s) + 50400 ))
last=""
while (( $(date +%s) < END )); do
  if [[ ! -s "$ROWS" && -s "$R9/runs/ACQ-$P-P/eval/kab/eval_manifest.jsonl" ]]; then
    python3 - "$R9/runs/ACQ-$P-P/eval/kab/eval_manifest.jsonl" "$ROWS" <<'E'
import json, sys
m = sorted((json.loads(l) for l in open(sys.argv[1], encoding="utf-8")), key=lambda r: r["filename"])
pick = lambda test, n, used: [r for r in m if test(r["ipa"]) and r["filename"] not in used][:n]
rows = pick(lambda s: "q" in s, 5, set())
rows += pick(lambda s: "ðˤ" in s, 5, {r["filename"] for r in rows})
rows += pick(lambda s: ("ħ" in s or "ʕ" in s) and "q" not in s and "ðˤ" not in s, 4, {r["filename"] for r in rows})
json.dump([{"filename": r["filename"], "language": "kab", "ipa": r["ipa"], "text": r.get("text"), "audio": r["audio"]}
           for r in rows], open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
E
  fi
  SYS=()
  add() { [[ -s "$2/results.json" && -s "$2/kab/results.json" ]] && grep -q '"status": "COMPLETE"' "$2/results.json" && SYS+=("$1=$2/kab:upb_true_cfg2"); }
  add "$P-parent" "$R9/runs/ACQ-$P-P/eval"
  add "$P-parent-EMA" "$R9/runs/ACQ-$P-PE/eval"
  add "$P-A2-1K" "$R9/runs/ACQ-$P-A2/eval"
  add "$P-A2L-2K" "$R9/runs/ACQ-$P-A2L/eval_2000"
  add "$P-A2L-4K" "$R9/runs/ACQ-$P-A2L/eval_4000"
  for a in A2K A2K2 A4K A6E A2X A5; do add "$P-$a-1K" "$R9/runs/ACQ-$P-$a/eval"; done
  key=$(printf '%s\n' "${SYS[@]}" | sha256sum | cut -c1-12)
  if [[ -s "$ROWS" && ${#SYS[@]} -gt 0 && "$key" != "$last" ]]; then
    d=$OUT/kabyle_pack_$(date -u +%Y%m%dT%H%MZ)
    if python3 "$R9/listening/build_pack.py" "$ROWS" "$d" "UPB campaign R9 on $(hostname): Kabyle acquisition arms, $P parent ($(date -u +%F\ %H:%M) UTC)" "${SYS[@]}" > "$d.build.json" 2>> "$OUT/kabyle_loop.log"; then
      ln -sfn "$d" "$OUT/latest_kabyle"; last=$key; echo "$(date -u +%FT%TZ) built $d with ${#SYS[@]} systems: $(cat "$d.build.json")" >> "$OUT/kabyle_loop.log"
    else
      echo "$(date -u +%FT%TZ) build failed for ${#SYS[@]} systems" >> "$OUT/kabyle_loop.log"
    fi
  fi
  sleep 1800
done
