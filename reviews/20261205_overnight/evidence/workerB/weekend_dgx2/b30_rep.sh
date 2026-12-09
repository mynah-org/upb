#!/bin/bash
# B30-REP (owner budget order (c); PREREG_B30_REP.md): second-seed replication (optimizer / batch seed 20261202 instead of
# 20261201) of the B30 / B30M arm that passed dev, or else the closest one (best worst-cell lower 95 delta d vs the
# specialists; ties -> lower net harm). Patched copy of b30m_train.sh: same plan / recipe / steps / init as that arm
# (uniform / targeted -> Mixed23; b30m -> Mixed23 + the strongest merged delta); exports vs Mixed23; dev seed 11 + stress;
# combined dev = the B30M combined dev set + rep. usage: b30_rep.sh RUN_DIR
set +e
RD=$1; SLOT=B30REP; JOB=B30-rep-seed2; NEED=40
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; J=$SH/joint; K=$S/regression/kab_contrast; M=$E/upb-remote/hf_v3; P=$E/upb-pocket-tts
(cd $J && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED "frozen joint plans changed"
python3 -c "import json,sys;sys.exit(0 if json.load(open('$J/EXPOSURE.json'))['status']=='PASS' else 1)" || res PREFLIGHT_FAILED "EXPOSURE not PASS"
for a in uniform targeted; do grep -q "stit_preflight: rc=0" $J/stit_preflight_$a.log || res PREFLIGHT_FAILED "STIT preflight $a not rc 0"; done
python3 -c "import json,sys;sys.exit(0 if json.load(open('$J/STIT_COVERAGE_COMPARE.json'))['status']=='PASS' else 1)" || res PREFLIGHT_FAILED "STIT coverage loss targeted vs uniform"
sha256sum $K/train_r1_twin.py $WK/wk_gen.py $WK/PREREG_B30.md $WK/PREREG_B30M.md $WK/PREREG_B30_REP.md $0 > $RD/code_sha256.txt
PRES=$SH/preserved_b25_merges; (cd $PRES && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED "preserved merges changed"
SEL=$(python3 -c "import json;print(json.load(open('$WK/STRONGEST_MERGED.json'))['selected'])")
python3 - $WK $SEL $RD/init_choice.json <<'PY' || res BLOCKED "no B30 / B30M dev decision to replicate"
import json, sys
from pathlib import Path
wk, sel, out = sys.argv[1:]
arms = {}
for tag in ("B30_dev", "B30M_dev"):
    f = Path(wk) / "out" / tag / "DECISION.json"
    if f.exists():
        for a, v in json.load(open(f))["arms"].items():
            arms[a] = v
if not arms:
    sys.exit(1)
ok = [a for a, v in arms.items() if v["status"] in ("PASS", "PASS_PENDING_LISTEN")]
key = lambda a: (arms[a]["status"] != "PASS", -(arms[a]["worst_lower_delta_d"] if arms[a]["worst_lower_delta_d"] is not None else -9),
                 (arms[a]["net_harm"].get("all") or {}).get("net_harm", 9))
pick = sorted(ok or list(arms), key=key)[0]
plan = "targeted" if pick in ("targeted", "b30m") else "uniform"
init = sel if pick == "b30m" else "mixed23"
json.dump({"replicate": pick, "why": "passed dev" if ok else "closest (best worst lower bound, then net harm)", "plan": plan, "init": init, "seed": 20261202,
           "arms_seen": {a: [v["status"], v["worst_lower_delta_d"]] for a, v in arms.items()}}, open(out, "w"), indent=1)
print("REPLICATE", pick, plan, init)
PY
ARM=$(python3 -c "import json;print(json.load(open('$RD/init_choice.json'))['replicate'])"); PLAN=$(python3 -c "import json;print(json.load(open('$RD/init_choice.json'))['plan'])")
INIT=$(python3 -c "import json;print(json.load(open('$RD/init_choice.json'))['init'])")
MD=$M; DC75=$PRES/delta_$SEL.safetensors
if [ "$INIT" != mixed23 ]; then
  MD=$SH/init/${INIT}_$(basename $RD); [ -e $MD ] && res PREFLIGHT_FAILED "init exists $MD"
  mkdir -p $MD; for f in model.yaml tokenizer.json manifest.json README.md g2p; do cp -r $M/$f $MD/; done
  timeout 1800 $S/cpu.sh - $M $DC75 $MD <<'PY' > $RD/init_build.log 2>&1 || res PREFLIGHT_FAILED "scratch base build failed"
import hashlib, json, sys
from pathlib import Path
import torch, safetensors.torch as st
m, dp, md = sys.argv[1:]
W = st.load_file(f"{m}/model.safetensors"); d = st.load_file(dp)
for k, t in d.items():
    mk = next(x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in W)
    W[mk] = (W[mk] + t).contiguous()
st.save_file(W, f"{md}/model.safetensors")
sha = hashlib.sha256(Path(f"{md}/model.safetensors").read_bytes()).hexdigest()
json.dump({"base": "Mixed23 hf_v3 08d0698a", "added": dp, "added_sha256": hashlib.sha256(Path(dp).read_bytes()).hexdigest(), "model_sha256": sha,
           "disposable": True, "never_production": True}, open(f"{md}/INIT.json", "w"), indent=1)
print("INIT_BUILT", sha)
PY
  cat $RD/init_build.log
fi
export UPB_TRIM_SILENCE=0.10,0.15
TW=(--twin-pair "h:ħ" --twin-languages kab --w-twin 5e-4 --twin-margin 6.0)
COMMON=(--model-dir $MD --pocket-root $P --arm lora --lora-rank 16 --lora-alpha 32 --lora-layers all --target-share 0.5 --cfg-dropout 0.2
        --w-eos 0.1 --w-preserve 0 --batch-size 8 --lr-lora 1e-4 --lr-table 2e-4 --warmup 200 --seed 20261202 --max-seconds 20 --prompt-seconds 5 --device cuda)
for a in $PLAN; do
  [ -e $RD/train_$a ] && res PREFLIGHT_FAILED "output exists"
  timeout 900 $PY $K/train_r1_twin.py "${COMMON[@]}" --plan $J/$a/plan.json --train-manifest $J/$a/train.jsonl --dry-run "${TW[@]}" --out $RD/dry_$a > $RD/dry_$a.log 2>&1
  python3 - $RD/dry_$a/dry_run.json <<'PY' || res PREFLIGHT_FAILED "dry run $a"
import json, sys
d = json.load(open(sys.argv[1]))
ok = d["restoration"]["status"] == "PASS" and d["step0_parity_max_abs"] == 0.0 and d["trainable_parameters"] == 10394624 and d["rows"] == {"target": 600, "replay": 480}
print("DRY", sys.argv[1], ok, d["rows"], d["trainable_parameters"], d["step0_parity_max_abs"], d["restoration"]["status"]); sys.exit(0 if ok else 1)
PY
done
echo PREFLIGHT_OK
for a in $PLAN; do
  $PY $K/train_r1_twin.py "${COMMON[@]}" --plan $J/$a/plan.json --train-manifest $J/$a/train.jsonl --steps 600 --ckpt-every 300 --log-every 50 "${TW[@]}" --out $RD/train_$a > $RD/train_$a.log 2>&1
  [ -s $RD/train_$a/delta_000600.safetensors ] || res INCONCLUSIVE "training $a did not reach 600 (train_$a.log)"
done
# export relative to the immutable Mixed23
for a in $PLAN; do for s in 300 600; do
  timeout 1200 $S/cpu.sh - $RD/train_$a/delta_000$s.safetensors $INIT $DC75 $RD/export/rep$s $M <<'PY' >> $RD/export.log 2>&1
import hashlib, json, sys
from pathlib import Path
import torch, safetensors.torch as st
td, init, dc, out, m = sys.argv[1:]
Path(out).mkdir(parents=True, exist_ok=True)
t = st.load_file(td); meta = json.loads(Path(td).with_suffix(".json").read_text())
name = Path(out).name; rep = {"train_delta": td, "init": init}
if init != "mixed23":
    c = st.load_file(dc); assert set(c) == set(t), "key sets differ"
    e = {k: (c[k] + t[k]).contiguous() for k in t}
    W = st.load_file(f"{m}/model.safetensors")
    mk = lambda k: next(x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in W)
    rep["parity_max_abs"] = max(float(((W[mk(k)] + e[k]) - ((W[mk(k)] + c[k]) + t[k])).abs().max()) for k in t)
    rep["parity"] = "PASS" if rep["parity_max_abs"] <= 1e-5 else "FAIL"
else:
    e = t; rep["parity"] = "IDENTITY (trainer delta is already relative to Mixed23)"
p = Path(out) / f"delta_{name}.safetensors"; st.save_file(e, str(p))
meta.update({"arm": name, "base_model_sha256": "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e", "init": init,
             "export": "effective final weights - immutable Mixed23 (fp32)", "never_production": True, "research_lineage": "weekend DGX2 B30",
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
p.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
rep["sha256"] = meta["sha256"]; print("EXPORT", name, json.dumps(rep))
PY
done; done
cat $RD/export.log
grep -q '"parity": "FAIL"' $RD/export.log && res INCONCLUSIVE "export parity FAIL"
# render: dev (seed 11) + stress (11/12) for B30M 600; tie re-render vs B25 controls; combined dev for the readout
B25=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B25-gen-2* 2>/dev/null | sort | tail -1); [ -s $B25/dev/results.json ] || res INCONCLUSIVE "no B25 dev controls"
B30=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30M-train-2* 2>/dev/null | sort | tail -1); [ -s $B30/dev/results.json ] || res INCONCLUSIVE "no B30M combined dev set"
G=$WK/wk_gen.py; M6=$RD/export/rep600/delta_rep600.safetensors
$PY $G $SH/dev.json $RD/dev_cand cuda --system rep=$M6 --cond host --seed 11 > $RD/dev_cand.log 2>&1
grep -q '^DONE' $RD/dev_cand.log || res INCONCLUSIVE "dev generation failed"
$PY $G $SH/stress.json $RD/stress_cand cuda --system rep=$M6 --cond host --seed 11 --seed 12 > $RD/stress_cand.log 2>&1
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
python3 - $SH/dev.json $RD/tie_items.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8")); it = d["items"]
pick = [i for i in it if i["language"] == "ta" and i["role"] != "eval_replay"][:4] + [i for i in it if i["language"] == "kab" and i["role"] != "eval_replay"][:4] + [i for i in it if i["role"] == "eval_replay"][:4]
json.dump({**d, "items": pick}, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
PY
$PY $G $RD/tie_items.json $RD/tie cuda --system base=base --system ta_orig=$TA --system kab_orig=$KAB --cond host --seed 11 > $RD/tie.log 2>&1
$PY - $RD $B25 $B30 $SEL <<'PY' > $RD/tie_check.log 2>&1
import json, sys, numpy as np, soundfile as sf
from pathlib import Path
rd, b, b30, sel = sys.argv[1:]
ref = {(r["model"], r["role"], r["filename"], r["seed"]): f"{b}/dev/{r['file']}" for r in json.load(open(f"{b}/dev/results.json"))["records"]}
rows = []
for r in json.load(open(f"{rd}/tie/results.json"))["records"]:
    p = ref.get((r["model"], r["role"], r["filename"], r["seed"]))
    if p:
        x = sf.read(f"{rd}/tie/{r['file']}", dtype="float32")[0]; y = sf.read(p, dtype="float32")[0]
        rows.append(bool(len(x) == len(y) and np.array_equal(x, y)))
st = "PASS" if rows and all(rows) else "FAIL"
json.dump({"status": st, "rule": "bitwise identity of 12 control re-renders vs the B25 dev controls", "summary": {"pairs": len(rows), "identical": sum(rows)}}, open(f"{rd}/parity.json", "w"), indent=1)
abs_ = lambda d, r: {**r, "file": r["file"] if Path(r["file"]).is_absolute() else str(Path(d) / r["file"])}
for sub, srcs in (("dev", [(f"{b30}/dev", None), (f"{rd}/dev_cand", None)]),
                  ("stress", [(f"{b30}/stress", None), (f"{rd}/stress_cand", None)])):
    recs, j0 = [], None
    for d, keep in srcs:
        if not Path(f"{d}/results.json").exists():
            continue
        j = json.load(open(f"{d}/results.json")); j0 = j0 or j
        recs += [abs_(d, r) for r in j["records"] if keep is None or r["model"] in keep]
    Path(f"{rd}/{sub}").mkdir(exist_ok=True)
    json.dump({**{k: v for k, v in j0.items() if k != "records"}, "status": "COMPLETE", "records": recs}, open(f"{rd}/{sub}/results.json", "w"), ensure_ascii=False, indent=1)
print("TIE", st, sum(rows), "/", len(rows))
PY
cat $RD/tie_check.log
for o in dev stress; do $PY $X/bin/score_recognition.py --results $RD/$o/results.json --ctc-model-dir $CTC --device cuda --out $RD/$o/per.json > $RD/recog_$o.log 2>&1; done
[ -s $RD/dev/per.json ] || res INCONCLUSIVE "dev recognition failed"
python3 -c "
import json;json.dump({'status':'COMPLETE','slot':'B30REP','replicate':'$ARM','plan':'$PLAN','seed':20261202,'init':'$INIT','tie':json.load(open('$RD/parity.json'))['status'],'label':'RESEARCH_ONLY_EOS_LIMITED'},open('$RD/results.json','w'),indent=1)"
cat $RD/results.json; echo JOB_DONE
