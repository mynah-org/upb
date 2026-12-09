#!/bin/bash
# B40 held-out generation (DGX2_PLAN_REVISED.md B40; PREREG_B40.md). One decoder (wk_gen.py), stock settings.
#   b40_gen.sh controls RUN_DIR          base on hold (all), B11 (ta_orig) on hold Tamil, KC (kab_orig) on hold Kabyle;
#                                       seeds 11 12. Candidate-independent: may run before the candidate is chosen.
#   b40_gen.sh cand RUN_DIR NAME DELTA   the frozen dev-selected candidate on hold (all) seeds 11 12 + named stress seeds
#                                       11 12 + host q|k held panel (u7 eval_items h1_qk_held, seed 11); plus a 12-clip
#                                       bitwise re-render of the control run (base / ta_orig / kab_orig) to tie the two
#                                       processes together (same-run requirement).
set +e
MODE=$1; RD=$2; SLOT=B40; JOB=B40-$MODE; NEED=$([ "$MODE" = controls ] && echo 25 || echo 20)
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; G=$WK/wk_gen.py
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
(cd $SH && sha256sum -c --quiet SPLITS_SHA256SUMS) || res PREFLIGHT_FAILED "frozen splits changed"
sha256sum $G $WK/PREREG_B40.md $0 > $RD/code_sha256.txt
python3 - $SH/hold.json $RD <<'PY'
import json, sys
src, rd = sys.argv[1:]; d = json.load(open(src, encoding="utf-8"))
for g, f in (("ta", lambda i: i["language"] == "ta" and i["role"] != "eval_replay"), ("kab", lambda i: i["language"] == "kab" and i["role"] != "eval_replay")):
    json.dump({**d, "items": [i for i in d["items"] if f(i)]}, open(f"{rd}/hold_{g}.json", "w"), ensure_ascii=False, indent=1)
PY
if [ "$MODE" = controls ]; then
  for o in base ta kab; do [ -e $RD/c_$o ] && res PREFLIGHT_FAILED "output exists"; done
  $PY $G $SH/hold.json $RD/c_base cuda --system base=base --cond host --seed 11 --seed 12 > $RD/c_base.log 2>&1
  $PY $G $RD/hold_ta.json $RD/c_ta cuda --system ta_orig=$TA --cond host --seed 11 --seed 12 > $RD/c_ta.log 2>&1
  $PY $G $RD/hold_kab.json $RD/c_kab cuda --system kab_orig=$KAB --cond host --seed 11 --seed 12 > $RD/c_kab.log 2>&1
  ok=1; for o in base ta kab; do grep -q '^DONE' $RD/c_$o.log || ok=0; done
  [ $ok = 1 ] || res INCONCLUSIVE "control generation incomplete"
  python3 -c "import json;json.dump({'status':'COMPLETE','slot':'B40','mode':'controls'},open('$RD/results.json','w'),indent=1)"
  echo JOB_DONE; exit 0
fi
if [ "$MODE" = cand ]; then
  NAME=$3; DELTA=$4; [ -s "$DELTA" ] || res PREFLIGHT_FAILED "no candidate delta $DELTA"
  C=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B40-controls-2* 2>/dev/null | sort | tail -1); [ -s $C/c_base/results.json ] || res PREFLIGHT_FAILED "no B40 controls"
  sha256sum $DELTA >> $RD/code_sha256.txt
  PG=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B40-pregen-2*/$NAME 2>/dev/null | sort | tail -1)
  if [ -n "$PG" ] && [ "$(cut -d' ' -f1 $PG/delta.sha256)" = "$(sha256sum $DELTA | cut -d' ' -f1)" ] && grep -q '^DONE' $PG/cand.log; then
    echo "reusing exact-identity pre-generation $PG" | tee $RD/pregen_reuse.txt
    for x in cand stress_cand h1; do ln -s $PG/$x $RD/$x; done
  else
  $PY $G $SH/hold.json $RD/cand cuda --system $NAME=$DELTA --cond host --seed 11 --seed 12 > $RD/cand.log 2>&1
  grep -q '^DONE' $RD/cand.log || res INCONCLUSIVE "candidate generation incomplete"
  $PY $G $SH/stress.json $RD/stress_cand cuda --system $NAME=$DELTA --cond host --seed 11 --seed 12 > $RD/stress.log 2>&1
  GEN_BUDGET_S=900 $PY $G $S/regression/u7_redundancy/eval_items.json $RD/h1 cuda --system $NAME=$DELTA --cond host --seed 11 --only-roles h1_qk_held > $RD/h1.log 2>&1
  fi
  # bitwise tie to the control process: 4 items per control system, seed 11
  python3 - $SH/hold.json $RD/tie_items.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8")); it = d["items"]
pick = [i for i in it if i["language"] == "ta" and i["role"] != "eval_replay"][:4] + [i for i in it if i["language"] == "kab" and i["role"] != "eval_replay"][:4] + [i for i in it if i["role"] == "eval_replay"][:4]
json.dump({**d, "items": pick}, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
PY
  $PY $G $RD/tie_items.json $RD/tie cuda --system base=base --system ta_orig=$TA --system kab_orig=$KAB --cond host --seed 11 > $RD/tie.log 2>&1
  $PY - $RD $C <<'PY' > $RD/tie_check.log 2>&1
import json, sys, numpy as np, soundfile as sf
rd, c = sys.argv[1:]
mine = json.load(open(f"{rd}/tie/results.json"))["records"]; ref = {}
for sub in ("c_base", "c_ta", "c_kab"):
    for r in json.load(open(f"{c}/{sub}/results.json"))["records"]:
        ref[(r["model"], r["role"], r["filename"], r["seed"])] = f"{c}/{sub}/{r['file']}"
rows = []
for r in mine:
    p = ref.get((r["model"], r["role"], r["filename"], r["seed"]))
    if p is None:
        continue
    x = sf.read(f"{rd}/tie/{r['file']}", dtype="float32")[0]; y = sf.read(p, dtype="float32")[0]
    rows.append(bool(len(x) == len(y) and np.array_equal(x, y)))
st = "PASS" if rows and all(rows) else "FAIL"
json.dump({"status": st, "rule": "bitwise identity of control re-renders vs the B40 control run", "summary": {"pairs": len(rows), "identical": sum(rows)}}, open(f"{rd}/parity.json", "w"), indent=1)
print("TIE", st, sum(rows), "/", len(rows))
PY
  cat $RD/tie_check.log
  # combined hold dir for the readout (records with absolute wav paths), recognition on the combined set
  $PY - $RD $C $NAME <<'PY'
import json, sys
from pathlib import Path
rd, c, name = sys.argv[1:]
recs, refs = [], {}
base = json.load(open(f"{c}/c_base/results.json"))
for d in (f"{c}/c_base", f"{c}/c_ta", f"{c}/c_kab", f"{rd}/cand"):
    j = json.load(open(f"{d}/results.json"))
    for r in j["records"]:
        recs.append({**r, "file": str(Path(d) / r["file"])})
    for x in j.get("references", []):
        refs[x["filename"]] = x
Path(f"{rd}/hold").mkdir(exist_ok=True)
json.dump({**{k: v for k, v in base.items() if k not in ("records", "references", "models")}, "status": "COMPLETE", "combined_from": [c, rd],
           "models": {"base": None, "ta_orig": "B11", "kab_orig": "KC", name: "candidate"}, "references": list(refs.values()), "records": recs},
          open(f"{rd}/hold/results.json", "w"), ensure_ascii=False, indent=1)
print("combined", len(recs))
PY
  $PY $X/bin/score_recognition.py --results $RD/hold/results.json --ctc-model-dir $CTC --device cuda --out $RD/hold/per.json > $RD/recog_hold.log 2>&1
  # stress: candidate + the B25 stress anchors (same generator) combined
  B25=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B25-gen-2* 2>/dev/null | sort | tail -1)
  mkdir -p $RD/stress
  $PY - $RD $B25 <<'PY'
import json, sys
from pathlib import Path
rd, b = sys.argv[1:]
recs = []; j0 = None
for d in (f"{b}/stress", f"{rd}/stress_cand"):
    if not Path(f"{d}/results.json").exists():
        continue
    j = json.load(open(f"{d}/results.json")); j0 = j0 or j
    recs += [{**r, "file": str(Path(d) / r["file"])} for r in j["records"]]
json.dump({**{k: v for k, v in j0.items() if k != "records"}, "records": recs}, open(f"{rd}/stress/results.json", "w"), ensure_ascii=False, indent=1)
PY
  $PY $X/bin/score_recognition.py --results $RD/stress/results.json --ctc-model-dir $CTC --device cuda --out $RD/stress/per.json > $RD/recog_stress.log 2>&1
  python3 -c "import json;json.dump({'status':'COMPLETE','slot':'B40','mode':'cand','candidate':'$NAME','tie':json.load(open('$RD/parity.json'))['status']},open('$RD/results.json','w'),indent=1)"
  echo JOB_DONE; exit 0
fi
res PREFLIGHT_FAILED "unknown mode $MODE"
