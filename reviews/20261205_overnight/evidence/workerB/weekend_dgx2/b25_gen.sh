#!/bin/bash
# B25 same-run merge screen, GPU part (DGX2_PLAN_REVISED.md B25; PREREG_B25.md). usage: b25_gen.sh RUN_DIR
# One decoder (wk_gen.py = u7_gen.py + optional floor), stock serving settings (24 kHz, temp .3, joint cfg 2, EOS -1 /
# countdown 1, one flow step, cap 375, raw first 5 s prompt), all arms in the same run:
#   parity  : CMERGE-gen parity items, base + B11 (ta_orig) + KC (kab_orig) -> bitwise vs the CMERGE-gen u7_gen parity wavs
#             (same generator) and tolerance vs PX (Amendment 2 rule, informational); includes the discrepant Tamil key
#   dev     : weekend/shared/dev.json (48 ta / 72 kab / 48 legacy), seed 11, arms base ta_orig kab_orig sum11 c75_75 c1_75 conflict
#   stress  : weekend/shared/stress.json, seeds 11 12, the same arms + b11F (B11 + six-frame floor) + baseF (Mixed23 + floor)
#   recognition (score_recognition.py, wav2vec2 espeak CTC) on dev and stress
set +e
RD=$1; SLOT=B25; JOB=B25-gen; NEED=40
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; G=$WK/wk_gen.py; DD=$SH/b25_deltas
CG=$E/worker-runtime/dgx2/runs/CMERGE-gen-20261204T164756Z
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
(cd $SH && sha256sum -c --quiet SPLITS_SHA256SUMS) || res PREFLIGHT_FAILED "frozen splits changed"
(cd $DD && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED "merge variants changed"
echo "a65b2fedfd2ed82d5ce6aa5c7d80893de1a490738a793e208277ab909454bee9  $TA" | sha256sum -c --quiet || res PREFLIGHT_FAILED "B11 sha"
echo "1a90071546fa612b32dfc46b94638ee91c17a96e0f1b75c6e7a353cd4bc33ec4  $KAB" | sha256sum -c --quiet || res PREFLIGHT_FAILED "KC sha"
sha256sum $G $WK/PREREG_B25.md $0 > $RD/code_sha256.txt
for o in parity dev stress; do [ -e $RD/$o ] && res PREFLIGHT_FAILED "output exists $RD/$o"; done
ARMS=(--system base=base --system ta_orig=$TA --system kab_orig=$KAB --system sum11=$DD/delta_sum11.safetensors
      --system c75_75=$DD/delta_c75_75.safetensors --system c1_75=$DD/delta_c1_75.safetensors --system conflict=$DD/delta_conflict.safetensors)
# 1. parity (same generator as CMERGE-gen: expect bitwise identity)
$PY $G $CG/parity_ta.json $RD/parity/ta cuda --system base=base --system lora4000=$TA --cond host --seed 11 > $RD/parity_ta.log 2>&1
$PY $G $CG/parity_kab.json $RD/parity/kab cuda --system base=base --system t4000=$KAB --cond host --seed 11 > $RD/parity_kab.log 2>&1
$PY - $RD $CG <<'PY' > $RD/parity.log 2>&1
import json, sys, numpy as np, soundfile as sf
rd, cg = sys.argv[1:]
rows = []
for sub, ref in (("ta", "par_ta"), ("kab", "par_kab")):
    a = json.load(open(f"{rd}/parity/{sub}/results.json"))["records"]; b = {(r["model"], r["role"], r["filename"], r["seed"]): r for r in json.load(open(f"{cg}/{ref}/results.json"))["records"]}
    for r in a:
        q = b.get((r["model"], r["role"], r["filename"], r["seed"]))
        x = sf.read(f"{rd}/parity/{sub}/{r['file']}", dtype="float32")[0]; y = sf.read(f"{cg}/{ref}/{q['file']}", dtype="float32")[0] if q else None
        n = min(len(x), len(y)) if y is not None else 0
        rows.append({"key": [r["model"], r["role"], r["filename"], r["seed"]], "len": [len(x), None if y is None else len(y)],
                     "identical": bool(y is not None and len(x) == len(y) and np.array_equal(x, y)), "max_abs_common": float(np.abs(x[:n] - y[:n]).max()) if n else None})
ok = bool(rows) and all(r["identical"] for r in rows)
json.dump({"status": "PASS" if ok else "FAIL", "rule": "same generator (u7_gen path) as CMERGE-gen parity: bitwise identity of every row", "summary": {"pairs": len(rows), "identical": sum(r["identical"] for r in rows)}, "rows": rows}, open(f"{rd}/parity.json", "w"), indent=1)
print("PARITY", "PASS" if ok else "FAIL", sum(r["identical"] for r in rows), "/", len(rows))
PY
cat $RD/parity.log
grep -q "PARITY PASS" $RD/parity.log || echo "PARITY not PASS: recorded; readout will mark INCONCLUSIVE (never weakened)"
# 2. dev (seed 11) and stress (seeds 11 12, + floor anchors)
GEN_BUDGET_S=2700 $PY $G $SH/dev.json $RD/dev cuda "${ARMS[@]}" --cond host --seed 11 > $RD/dev.log 2>&1
grep -q '^DONE' $RD/dev.log || res INCONCLUSIVE "dev generation crashed (dev.log)"
WK_FLOOR=b11F:6,baseF:6 $PY $G $SH/stress.json $RD/stress cuda "${ARMS[@]}" --system b11F=$TA --system baseF=base --cond host --seed 11 --seed 12 > $RD/stress.log 2>&1
grep -q '^DONE' $RD/stress.log || echo "stress generation incomplete (stress.log)"
# 3. recognition
for o in dev stress; do
  [ -s $RD/$o/results.json ] && $PY $X/bin/score_recognition.py --results $RD/$o/results.json --ctc-model-dir $CTC --device cuda --out $RD/$o/per.json > $RD/recog_$o.log 2>&1
done
GST=$(python3 -c "import json;print(json.load(open('$RD/dev/results.json'))['status'])" 2>/dev/null || echo MISSING)
PST=$(python3 -c "import json;print(json.load(open('$RD/parity.json'))['status'])" 2>/dev/null || echo MISSING)
[ -s $RD/dev/per.json ] || res INCONCLUSIVE "dev recognition failed"
python3 -c "
import json;json.dump({'status':'COMPLETE' if '$GST'=='COMPLETE' else 'INCONCLUSIVE','slot':'B25','parity':'$PST','dev_generation':'$GST','label':'RESEARCH_ONLY_EOS_LIMITED'},open('$RD/results.json','w'),indent=1)"
cat $RD/results.json; echo JOB_DONE
