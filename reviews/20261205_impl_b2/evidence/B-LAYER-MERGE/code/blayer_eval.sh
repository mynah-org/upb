#!/bin/bash
# B-LAYER-MERGE step 2 (GPU, PREREG_BLAYER.md): render LS and NMS with the existing generator (wk_gen.py, unchanged) on
# dev (seed 11), stress (11 / 12) and DEVX (seed 11); 36-clip bitwise control tie vs the B25 dev controls (same recipe as
# weekend_dgx2/b30us_train.sh); combined dev / stress sets = the B30U-S seed-2 combined set + the B25 conflict variant
# (dev / stress) + LS + NMS; score_recognition PER on the combined dev / stress. Outputs in RUN_DIR only.
# usage: blayer_eval.sh RUN_DIR
set +e
RD=$1; ITEM=BLAYER; JOB=W2-BLAYER-EVAL; NEED=35; mkdir -p $RD
W=/home/gabriele/fable-upb-staging/regression/weekend2_dgx2; B=$W/blayer; MG=$B/merges
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':sys.argv[2],'note':sys.argv[3]},open(sys.argv[4],'w'),indent=1)" "$1" "$2" "$3" "$RD/results.json"; echo "$1 $2: $3"; exit 0; }
SEL=$(python3 -c "import json;print(json.load(open('$B/interference_gpu/SELECTION.json'))['status'])" 2>/dev/null)
[ "$SEL" = SELECTED ] || res PREFLIGHT_FAILED BLOCKED "selection status '$SEL': panel evaluation BLOCKED by the training-only rule (no GPU used)"
[ -s $MG/BUILD.json ] || res PREFLIGHT_FAILED BLOCKED "no LS / NMS build"
LS=$MG/delta_ls.safetensors; NMS=$MG/delta_nms.safetensors
python3 - $MG <<'PY' || res PREFLIGHT_FAILED BLOCKED "LS / NMS sha differ from BUILD.json"
import hashlib, json, sys
b = json.load(open(f"{sys.argv[1]}/BUILD.json"))
for n in ("ls", "nms"):
    assert hashlib.sha256(open(b[n]["file"], "rb").read()).hexdigest() == b[n]["sha256"], n
PY
source $W/w2_head.sh
G=$S/regression/weekend_dgx2/wk_gen.py
B25=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B25-gen-2* 2>/dev/null | sort | tail -1); [ -s $B25/dev/results.json ] || res INCONCLUSIVE TECHNICAL_FAILURE "no B25 dev controls"
BR=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30US-s2-2* 2>/dev/null | sort | tail -1); [ -s $BR/dev/results.json ] || res INCONCLUSIVE TECHNICAL_FAILURE "no B30U-S seed-2 combined dev set"
echo "B25=$B25 BASE_SET=$BR" > $RD/inputs.txt
sha256sum $G $LS $NMS $SH/dev.json $SH/stress.json $SH/devx/devx.json $B25/dev/results.json $BR/dev/results.json $BR/stress/results.json $0 >> $RD/inputs.txt
$PY $G $SH/dev.json $RD/dev_cand cuda --system ls=$LS --system nms=$NMS --cond host --seed 11 > $RD/dev_cand.log 2>&1
$PY $G $SH/stress.json $RD/stress_cand cuda --system ls=$LS --system nms=$NMS --cond host --seed 11 --seed 12 > $RD/stress_cand.log 2>&1
$PY $G $SH/devx/devx.json $RD/devx_cand cuda --system ls=$LS --system nms=$NMS --cond host --seed 11 > $RD/devx_cand.log 2>&1
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
python3 - $SH/dev.json $RD/tie_items.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8")); it = d["items"]
pick = [i for i in it if i["language"] == "ta" and i["role"] != "eval_replay"][:4] + [i for i in it if i["language"] == "kab" and i["role"] != "eval_replay"][:4] + [i for i in it if i["role"] == "eval_replay"][:4]
json.dump({**d, "items": pick}, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
PY
$PY $G $RD/tie_items.json $RD/tie cuda --system base=base --system ta_orig=$TA --system kab_orig=$KAB --cond host --seed 11 > $RD/tie.log 2>&1
$PY - $RD $B25 $BR <<'PY' > $RD/tie_check.log 2>&1
import json, sys, numpy as np, soundfile as sf
from pathlib import Path
rd, b, br = sys.argv[1:]
ref = {(r["model"], r["role"], r["filename"], r["seed"]): f"{b}/dev/{r['file']}" for r in json.load(open(f"{b}/dev/results.json"))["records"]}
rows = []
for r in json.load(open(f"{rd}/tie/results.json"))["records"]:
    p = ref.get((r["model"], r["role"], r["filename"], r["seed"]))
    if p:
        x = sf.read(f"{rd}/tie/{r['file']}", dtype="float32")[0]; y = sf.read(p, dtype="float32")[0]
        rows.append(bool(len(x) == len(y) and np.array_equal(x, y)))
st = "PASS" if len(rows) == 36 and all(rows) else "FAIL"
json.dump({"status": st, "rule": "bitwise identity of 36 control re-renders (12 items x base / ta_orig / kab_orig) vs the B25 dev controls",
           "summary": {"pairs": len(rows), "identical": sum(rows)}}, open(f"{rd}/parity.json", "w"), indent=1)
absf = lambda d, r: {**r, "file": r["file"] if Path(r["file"]).is_absolute() else str(Path(d) / r["file"])}
for sub in ("dev", "stress"):
    j0 = json.load(open(f"{br}/{sub}/results.json"))
    recs = [absf(f"{br}/{sub}", r) for r in j0["records"]]
    have = {r["model"] for r in recs}
    jb = json.load(open(f"{b}/{sub}/results.json"))
    recs += [absf(f"{b}/{sub}", r) for r in jb["records"] if r["model"] == "conflict" and "conflict" not in have]
    jn = json.load(open(f"{rd}/{sub}_cand/results.json"))
    assert not ({r["model"] for r in jn["records"]} & have), "new arm name collides with an existing system"
    recs += [absf(f"{rd}/{sub}_cand", r) for r in jn["records"]]
    Path(f"{rd}/{sub}").mkdir(exist_ok=True)
    json.dump({**{k: v for k, v in j0.items() if k != "records"}, "status": "COMPLETE", "records": recs}, open(f"{rd}/{sub}/results.json", "w"), ensure_ascii=False, indent=1)
    print(sub, len(recs), sorted({r["model"] for r in recs}))
print("TIE", st, sum(rows), "/", len(rows))
PY
cat $RD/tie_check.log
grep -q "TIE PASS" $RD/tie_check.log || res INCONCLUSIVE TECHNICAL_FAILURE "control tie not bitwise (tie_check.log): no reading"
for o in dev stress; do $PY $X/bin/score_recognition.py --results $RD/$o/results.json --ctc-model-dir $CTC --device cuda --out $RD/$o/per.json > $RD/recog_$o.log 2>&1; done
[ -s $RD/dev/per.json ] && [ -s $RD/stress/per.json ] || res INCONCLUSIVE TECHNICAL_FAILURE "recognition failed"
python3 -c "import json;json.dump({'status':'COMPLETE','taxonomy':'PASS','item':'BLAYER','arms':['ls','nms'],'tie':'PASS','label':'RESEARCH_ONLY_EOS_LIMITED'},open('$RD/results.json','w'),indent=1)"
echo JOB_DONE
