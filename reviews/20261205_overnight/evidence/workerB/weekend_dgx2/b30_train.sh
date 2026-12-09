#!/bin/bash
# B30 matched joint consolidation with targeted replay (DGX2_PLAN_REVISED.md B30; PREREG_B30.md). usage: b30_train.sh RUN_DIR
# 1. init choice ONCE, before either run, from regression/weekend_dgx2/out/B25_dev/DECISION.json: c75_75 qualifies iff its
#    q|k and ɻ|r point gains over Mixed23 are > 0, parity PASS (clean matched controls), clip not FAIL and no stress
#    severe signature (no observed severe dev defect) -> fresh disposable (.75,.75) scratch base under weekend/shared/init/;
#    otherwise both arms start at Mixed23.
# 2. preflights: frozen plans (SHA256SUMS), EXPOSURE PASS, STIT preflight rc 0 on both arms' used rows, trainer dry run
#    per arm with the run's own arguments (two steps, zero-init step-0 parity 0, restoration PASS, 10,394,624 trainables,
#    rows target 600 / replay 480 = the trainer's own loader accepts every row: data gate).
# 3. train uniform then targeted: train_r1_twin.py (KC recipe), 600 steps, ckpt 300 / 600, batch 8, target share .5,
#    LoRA r16 a32 all 24 layers + table, lr 1e-4 / 2e-4, warmup 200, cfg dropout .2, w_eos .1, w_preserve 0, seed 20261201,
#    max target 20 s, prompt 5 s, UPB_TRIM_SILENCE=0.10,0.15, h:ħ margin 6 weight 5e-4 on Kabyle rows; stock head frozen.
# 4. export evaluation deltas relative to the immutable Mixed23 (fp32): Mixed23 init -> the trainer delta as is;
#    c75_75 init -> c75_75 delta + trainer delta, with numeric parity (Mixed23 + export vs scratch base + trainer delta).
# 5. render both 600-step endpoints on the B25 dev panel (seed 11) and the stress keys (seeds 11/12) with wk_gen.py, tie
#    to the B25 controls by a 12-clip bitwise re-render, combine with the B25 dev controls (base / ta_orig / kab_orig),
#    recognition; 300-step endpoints on stress only if the budget allows.
set +e
RD=$1; SLOT=B30; JOB=B30-train-eval; NEED=60
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; J=$SH/joint; K=$S/regression/kab_contrast; M=$E/upb-remote/hf_v3; P=$E/upb-pocket-tts
(cd $J && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED "frozen joint plans changed"
python3 -c "import json,sys;sys.exit(0 if json.load(open('$J/EXPOSURE.json'))['status']=='PASS' else 1)" || res PREFLIGHT_FAILED "EXPOSURE not PASS"
for a in uniform targeted; do grep -q "stit_preflight: rc=0" $J/stit_preflight_$a.log || res PREFLIGHT_FAILED "STIT preflight $a not rc 0"; done
python3 -c "import json,sys;sys.exit(0 if json.load(open('$J/STIT_COVERAGE_COMPARE.json'))['status']=='PASS' else 1)" || res PREFLIGHT_FAILED "STIT coverage loss targeted vs uniform"
sha256sum $K/train_r1_twin.py $WK/wk_gen.py $WK/PREREG_B30.md $0 > $RD/code_sha256.txt
D25=$WK/out/B25_dev/DECISION.json
python3 - $D25 $RD/init_choice.json <<'PY'
import json, sys
from pathlib import Path
d25, out = sys.argv[1:]
ch = {"init": "mixed23", "why": []}
if not Path(d25).exists():
    ch["why"].append("no B25 decision")
else:
    d = json.load(open(d25)); a = d["arms"].get("c75_75", {})
    g = a.get("gains_vs_base", {})
    ok = (d.get("parity") == "PASS" and all((g.get(c) or 0) > 0 for c in ("kab|q|k", "ta|ɻ|r")) and a.get("clip") != "FAIL" and not a.get("stress_severe"))
    ch["why"].append(f"c75_75: parity {d.get('parity')} gains {g} clip {a.get('clip')} stress_severe {a.get('stress_severe')}")
    if ok:
        ch["init"] = "c75_75"
json.dump(ch, open(out, "w"), indent=1, ensure_ascii=False); print("INIT", ch)
PY
INIT=$(python3 -c "import json;print(json.load(open('$RD/init_choice.json'))['init'])")
MD=$M; DC75=$SH/b25_deltas/delta_c75_75.safetensors
if [ "$INIT" = c75_75 ]; then
  MD=$SH/init/c75_75_$(basename $RD); [ -e $MD ] && res PREFLIGHT_FAILED "init exists $MD"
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
        --w-eos 0.1 --w-preserve 0 --batch-size 8 --lr-lora 1e-4 --lr-table 2e-4 --warmup 200 --seed 20261201 --max-seconds 20 --prompt-seconds 5 --device cuda)
for a in uniform targeted; do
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
for a in uniform targeted; do
  $PY $K/train_r1_twin.py "${COMMON[@]}" --plan $J/$a/plan.json --train-manifest $J/$a/train.jsonl --steps 600 --ckpt-every 300 --log-every 50 "${TW[@]}" --out $RD/train_$a > $RD/train_$a.log 2>&1
  [ -s $RD/train_$a/delta_000600.safetensors ] || res INCONCLUSIVE "training $a did not reach 600 (train_$a.log)"
done
# export relative to the immutable Mixed23
for a in uniform targeted; do for s in 300 600; do
  timeout 1200 $S/cpu.sh - $RD/train_$a/delta_000$s.safetensors $INIT $DC75 $RD/export/${a}$s $M <<'PY' >> $RD/export.log 2>&1
import hashlib, json, sys
from pathlib import Path
import torch, safetensors.torch as st
td, init, dc, out, m = sys.argv[1:]
Path(out).mkdir(parents=True, exist_ok=True)
t = st.load_file(td); meta = json.loads(Path(td).with_suffix(".json").read_text())
name = Path(out).name; rep = {"train_delta": td, "init": init}
if init == "c75_75":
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
# render: dev (seed 11) + stress (11/12) for the 600-step endpoints; tie re-render of 12 B25 control clips
B25=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B25-gen-2* 2>/dev/null | sort | tail -1); [ -s $B25/dev/results.json ] || res INCONCLUSIVE "no B25 dev controls"
G=$WK/wk_gen.py; U6=$RD/export/uniform600/delta_uniform600.safetensors; T6=$RD/export/targeted600/delta_targeted600.safetensors
$PY $G $SH/dev.json $RD/dev_cand cuda --system uniform=$U6 --system targeted=$T6 --cond host --seed 11 > $RD/dev_cand.log 2>&1
grep -q '^DONE' $RD/dev_cand.log || res INCONCLUSIVE "dev generation failed"
$PY $G $SH/stress.json $RD/stress_cand cuda --system uniform=$U6 --system targeted=$T6 --cond host --seed 11 --seed 12 > $RD/stress_cand.log 2>&1
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
python3 - $SH/dev.json $RD/tie_items.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8")); it = d["items"]
pick = [i for i in it if i["language"] == "ta" and i["role"] != "eval_replay"][:4] + [i for i in it if i["language"] == "kab" and i["role"] != "eval_replay"][:4] + [i for i in it if i["role"] == "eval_replay"][:4]
json.dump({**d, "items": pick}, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
PY
$PY $G $RD/tie_items.json $RD/tie cuda --system base=base --system ta_orig=$TA --system kab_orig=$KAB --cond host --seed 11 > $RD/tie.log 2>&1
$PY - $RD $B25 <<'PY' > $RD/tie_check.log 2>&1
import json, sys, numpy as np, soundfile as sf
from pathlib import Path
rd, b = sys.argv[1:]
ref = {(r["model"], r["role"], r["filename"], r["seed"]): f"{b}/dev/{r['file']}" for r in json.load(open(f"{b}/dev/results.json"))["records"]}
rows = []
for r in json.load(open(f"{rd}/tie/results.json"))["records"]:
    p = ref.get((r["model"], r["role"], r["filename"], r["seed"]))
    if p:
        x = sf.read(f"{rd}/tie/{r['file']}", dtype="float32")[0]; y = sf.read(p, dtype="float32")[0]
        rows.append(bool(len(x) == len(y) and np.array_equal(x, y)))
st = "PASS" if rows and all(rows) else "FAIL"
json.dump({"status": st, "rule": "bitwise identity of 12 control re-renders vs the B25 dev controls", "summary": {"pairs": len(rows), "identical": sum(rows)}}, open(f"{rd}/parity.json", "w"), indent=1)
# combined dev + stress dirs for the readout
for sub, srcs in (("dev", [f"{b}/dev", f"{rd}/dev_cand"]), ("stress", [f"{b}/stress", f"{rd}/stress_cand"])):
    recs, j0 = [], None
    for d in srcs:
        if not Path(f"{d}/results.json").exists():
            continue
        j = json.load(open(f"{d}/results.json")); j0 = j0 or j
        recs += [{**r, "file": str(Path(d) / r["file"])} for r in j["records"] if not (d.startswith(b) and r["model"] not in ("base", "ta_orig", "kab_orig", "b11F", "baseF"))]
    Path(f"{rd}/{sub}").mkdir(exist_ok=True)
    json.dump({**{k: v for k, v in j0.items() if k != "records"}, "status": "COMPLETE", "records": recs}, open(f"{rd}/{sub}/results.json", "w"), ensure_ascii=False, indent=1)
print("TIE", st, sum(rows), "/", len(rows))
PY
cat $RD/tie_check.log
for o in dev stress; do $PY $X/bin/score_recognition.py --results $RD/$o/results.json --ctc-model-dir $CTC --device cuda --out $RD/$o/per.json > $RD/recog_$o.log 2>&1; done
# 300-step endpoints on stress only, if budget remains in this slot
if [ $(( $(date +%s) - t0 )) -lt 3600 ]; then
  $PY $G $SH/stress.json $RD/stress_300 cuda --system uniform300=$RD/export/uniform300/delta_uniform300.safetensors --system targeted300=$RD/export/targeted300/delta_targeted300.safetensors --cond host --seed 11 --seed 12 > $RD/stress_300.log 2>&1
fi
[ -s $RD/dev/per.json ] || res INCONCLUSIVE "dev recognition failed"
python3 -c "
import json;json.dump({'status':'COMPLETE','slot':'B30','init':'$INIT','tie':json.load(open('$RD/parity.json'))['status'],'label':'RESEARCH_ONLY_EOS_LIMITED'},open('$RD/results.json','w'),indent=1)"
cat $RD/results.json; echo JOB_DONE
