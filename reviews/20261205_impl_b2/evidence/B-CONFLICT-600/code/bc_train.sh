#!/bin/bash
# B-CONFLICT-600 arm (GPU; PREREG_BCONFLICT.md). usage: bc_train.sh RUN_DIR MODE   (MODE = ordinary | pcgrad | normmatch)
# dry run (rows / trainables / step-0 parity / restoration) -> 600 steps (ckpt 300 / 600) -> export vs Mixed23 (sum11 +
# trainer delta, parity) -> renders dev / stress / DEVX (wk_gen.py) -> 36-clip control tie vs B25 -> combined dev / stress
# (B30U-S seed-2 combined set + this arm) -> PER. Outputs in RUN_DIR only.
set +e
RD=$1; MODE=$2; mkdir -p $RD
case $MODE in ordinary) NM=bcord;; pcgrad) NM=bcpcg;; normmatch) NM=bcnmo;; *) echo "mode?"; exit 2;; esac
ITEM=BCONFLICT; JOB=W2-BC-$MODE; NEED=28
W=/home/gabriele/fable-upb-staging/regression/weekend2_dgx2; BC=$W/bconflict; MD=$W/init/sum11_w2; PC=$W/preserved_candidates
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':sys.argv[2],'note':sys.argv[3],'arm':sys.argv[4]},open(sys.argv[5],'w'),indent=1)" "$1" "$2" "$3" "$NM" "$RD/results.json"; echo "$1 $2: $3"; exit 0; }
NREF=()
if [ $MODE = normmatch ]; then
  PR=$(ls -d /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2*/runs/W2-BC-pcgrad-2* 2>/dev/null | sort | tail -1)
  [ -s $PR/train/grad_log.jsonl ] || res PREFLIGHT_FAILED BLOCKED "no PCG grad_log for normmatch"
  NREF=(--norm-ref $PR/train/grad_log.jsonl); echo "norm-ref $PR" > $RD/norm_ref.txt
fi
python3 -c "import json,sys;sys.exit(0 if json.load(open('$MD/INIT.json'))['model_sha256']=='03078725c660c825979803af11f4b88f1232b7b408a75265bf78484e734940a3' else 1)" || res PREFLIGHT_FAILED BLOCKED "scratch base INIT.json sha"
source $W/w2_head.sh
J=$SH/joint_b30u; M=$E/upb-remote/hf_v3; POCKET=$E/upb-pocket-tts
(cd $J && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED BLOCKED "frozen joint plan changed"
sha256sum $BC/code/train_r1_twin_pcgrad.py $S/regression/weekend_dgx2/wk_gen.py $W/PREREG_BCONFLICT.md $0 $MD/model.safetensors > $RD/code_sha256.txt
grep -q "^03078725c660c825979803af11f4b88f1232b7b408a75265bf78484e734940a3 " $RD/code_sha256.txt || res PREFLIGHT_FAILED BLOCKED "scratch base model sha"
export UPB_TRIM_SILENCE=0.10,0.15
TW=(--twin-pair "h:ħ" --twin-languages kab --w-twin 5e-4 --twin-margin 6.0)
COMMON=(--model-dir $MD --pocket-root $POCKET --arm lora --lora-rank 16 --lora-alpha 32 --lora-layers all --target-share 0.5 --cfg-dropout 0.2
        --w-eos 0.1 --w-preserve 0 --batch-size 8 --lr-lora 1e-4 --lr-table 2e-4 --warmup 200 --seed 20261201 --max-seconds 20 --prompt-seconds 5
        --device cuda --plan $J/plan.json --train-manifest $J/train.jsonl --grad-mode $MODE "${NREF[@]}")
timeout 900 $PY $BC/code/train_r1_twin_pcgrad.py "${COMMON[@]}" "${TW[@]}" --dry-run --out $RD/dry > $RD/dry.log 2>&1
python3 - $RD/dry/dry_run.json <<'PY' || res PREFLIGHT_FAILED BLOCKED "dry run (dry.log)"
import json, sys
d = json.load(open(sys.argv[1]))
ok = d["restoration"]["status"] == "PASS" and d["step0_parity_max_abs"] == 0.0 and d["trainable_parameters"] == 10394624 and d["rows"] == {"target": 600, "replay": 480}
print("DRY", ok, d["rows"], d["trainable_parameters"], d["step0_parity_max_abs"], d["restoration"]["status"], d.get("grad_mode")); sys.exit(0 if ok else 1)
PY
echo PREFLIGHT_OK
$PY $BC/code/train_r1_twin_pcgrad.py "${COMMON[@]}" "${TW[@]}" --steps 600 --ckpt-every 300 --log-every 50 --out $RD/train > $RD/train.log 2>&1
[ -s $RD/train/delta_000600.safetensors ] || res INCONCLUSIVE TECHNICAL_FAILURE "training did not reach 600 (train.log)"
[ "$(wc -l < $RD/train/grad_log.jsonl)" -ge 600 ] || res INCONCLUSIVE TECHNICAL_FAILURE "grad_log incomplete"
for s in 300 600; do
  timeout 1200 $S/cpu.sh - $RD/train/delta_000$s.safetensors $PC/delta_sum11.safetensors $RD/export/${NM}$s $M <<'PY' >> $RD/export.log 2>&1
import hashlib, json, sys
from pathlib import Path
import safetensors.torch as st
td, dc, out, m = sys.argv[1:]
Path(out).mkdir(parents=True, exist_ok=True)
t = st.load_file(td); meta = json.loads(Path(td).with_suffix(".json").read_text()); name = Path(out).name
c = st.load_file(dc); assert set(c) == set(t), "key sets differ"
e = {k: (c[k] + t[k]).contiguous() for k in t}
W = st.load_file(f"{m}/model.safetensors")
mk = lambda k: next(x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in W)
pm = max(float(((W[mk(k)] + e[k]) - ((W[mk(k)] + c[k]) + t[k])).abs().max()) for k in t)
p = Path(out) / f"delta_{name}.safetensors"; st.save_file(e, str(p))
meta.update({"arm": name, "base_model_sha256": "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e", "init": "sum11 76faf5a6",
             "export": "effective final weights - immutable Mixed23 (fp32)", "never_production": True, "research_lineage": "weekend2 B-CONFLICT-600",
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
p.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
print("EXPORT", name, json.dumps({"parity_max_abs": pm, "parity": "PASS" if pm <= 1e-5 else "FAIL", "sha256": meta["sha256"]}))
PY
done
cat $RD/export.log
grep -q '"parity": "FAIL"' $RD/export.log && res INCONCLUSIVE TECHNICAL_FAILURE "export parity FAIL"
[ "$(grep -c '"parity": "PASS"' $RD/export.log)" = 2 ] || res INCONCLUSIVE TECHNICAL_FAILURE "export incomplete"
G=$S/regression/weekend_dgx2/wk_gen.py; M6=$RD/export/${NM}600/delta_${NM}600.safetensors
B25=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B25-gen-2* 2>/dev/null | sort | tail -1); BR=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30US-s2-2* 2>/dev/null | sort | tail -1)
$PY $G $SH/dev.json $RD/dev_cand cuda --system $NM=$M6 --cond host --seed 11 > $RD/dev_cand.log 2>&1
$PY $G $SH/stress.json $RD/stress_cand cuda --system $NM=$M6 --cond host --seed 11 --seed 12 > $RD/stress_cand.log 2>&1
$PY $G $SH/devx/devx.json $RD/devx_cand cuda --system $NM=$M6 --cond host --seed 11 > $RD/devx_cand.log 2>&1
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
json.dump({"status": st, "rule": "bitwise identity of 36 control re-renders vs the B25 dev controls", "summary": {"pairs": len(rows), "identical": sum(rows)}}, open(f"{rd}/parity.json", "w"), indent=1)
absf = lambda d, r: {**r, "file": r["file"] if Path(r["file"]).is_absolute() else str(Path(d) / r["file"])}
for sub in ("dev", "stress"):
    j0 = json.load(open(f"{br}/{sub}/results.json")); recs = [absf(f"{br}/{sub}", r) for r in j0["records"]]; have = {r["model"] for r in recs}
    jn = json.load(open(f"{rd}/{sub}_cand/results.json"))
    assert not ({r["model"] for r in jn["records"]} & have), "arm name collides"
    recs += [absf(f"{rd}/{sub}_cand", r) for r in jn["records"]]
    Path(f"{rd}/{sub}").mkdir(exist_ok=True)
    json.dump({**{k: v for k, v in j0.items() if k != "records"}, "status": "COMPLETE", "records": recs}, open(f"{rd}/{sub}/results.json", "w"), ensure_ascii=False, indent=1)
    print(sub, len(recs))
print("TIE", st, sum(rows), "/", len(rows))
PY
cat $RD/tie_check.log
grep -q "TIE PASS" $RD/tie_check.log || res INCONCLUSIVE TECHNICAL_FAILURE "control tie not bitwise: no reading"
for o in dev stress; do $PY $X/bin/score_recognition.py --results $RD/$o/results.json --ctc-model-dir $CTC --device cuda --out $RD/$o/per.json > $RD/recog_$o.log 2>&1; done
[ -s $RD/dev/per.json ] && [ -s $RD/stress/per.json ] || res INCONCLUSIVE TECHNICAL_FAILURE "recognition failed"
python3 -c "import json;json.dump({'status':'COMPLETE','taxonomy':'PASS','item':'BCONFLICT','arm':'$NM','grad_mode':'$MODE','tie':'PASS','label':'RESEARCH_ONLY_EOS_LIMITED'},open('$RD/results.json','w'),indent=1)"
echo JOB_DONE
