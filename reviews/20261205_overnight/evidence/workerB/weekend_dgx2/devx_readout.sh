#!/bin/bash
# DEVX readout (CPU, lane 2; EXPLORATORY, PREREG_DEVX.md). usage: devx_readout.sh RUN_DIR
RD=$1; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx2; E=/home/gabriele/upb-remote-evacuation-20261129; mkdir -p $RD
GR=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-DEVX-gen-2* 2>/dev/null | sort | tail -1); G=$GR/devx; O=$W/out/DEVX
python3 -c "import json,sys;sys.exit(0 if json.load(open('$GR/results.json')).get('status')=='COMPLETE' else 1)" 2>/dev/null || { python3 -c "import json;json.dump({'status':'BLOCKED','taxonomy':'BLOCKED','note':'no complete DEVX generation'},open('$RD/results.json','w'),indent=1)"; exit 0; }
[ -e $O ] && { python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','taxonomy':'BLOCKED','note':'output exists'},open('$RD/results.json','w'),indent=1)"; exit 0; }
mkdir -p $O
timeout 12000 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $G/results.json $O/probes_kab.json --manifest $S/weekend/shared/devx/devx_manifest.jsonl \
  --manifest $S/run/kab1/kab_train.jsonl --manifest $S/run/kab1c_x/kab_eval.jsonl --threads 8 --tokens-out $O/probes_kab_tokens.jsonl > $O/probes_kab.log 2>&1
grep -q KAB_PROBE_SCORE_DONE $O/probes_kab.log || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','taxonomy':'TECHNICAL_FAILURE','note':'kab probe scoring incomplete'},open('$RD/results.json','w'),indent=1)"; exit 0; }
: > $O/empty_ta_tokens.jsonl
PTA=$W/out/B25_dev/probes_ta.json
python3 -c "import json;json.dump({'status':'PASS','summary':{'note':'DEVX: same generator, no parity rows (exploratory)'}},open('$O/parity_na.json','w'))"
run_vs() {  # run_vs CAND SINGLE TAG : CAND renamed cmerge, SINGLE in the kab_orig role, base kept
  mkdir -p $O/$3
  python3 - $O $1 $2 $3 <<'PY'
import json, sys
o, c, s, tag = sys.argv[1:]
with open(f"{o}/{tag}/kab_tokens.jsonl", "w", encoding="utf-8") as w:
    for l in open(f"{o}/probes_kab_tokens.jsonl", encoding="utf-8"):
        t = json.loads(l); m = t["model"]
        if m == c: w.write(json.dumps({**t, "model": "cmerge"}, ensure_ascii=False) + "\n")
        if m == s: w.write(json.dumps({**t, "model": "kab_orig"}, ensure_ascii=False) + "\n")
        if m == "base" and s != "base": w.write(l if l.endswith("\n") else l + "\n")
PY
  timeout 3600 $S/cpu.sh $S/regression/cumulative3/cmerge_readout.py $S/weekend/shared/devx/devx.json $O/empty_ta_tokens.jsonl $O/$3/kab_tokens.jsonl $PTA $O/parity_na.json $O/$3/CMERGE > $O/$3/readout.log 2>&1
}
for c in c1_75 sum11 b30m b30u b30u2 base; do run_vs $c kab_orig vsKC_$c; done
for c in b30m b30u b30u2; do run_vs $c c1_75 vsC175_$c; done
timeout 3600 $S/cpu.sh $W/wk_triage.py $G $O/triage.json "kab=kab_orig,*=base" c1_75,sum11,b30m,b30u,b30u2 > $O/triage.log 2>&1
python3 - $O <<'PY'
import json, glob, os
o = __import__("sys").argv[1]; res = {"label": "EXPLORATORY (PREREG_DEVX.md): estimates only, no verdict", "comparisons": {}}
for d in sorted(glob.glob(f"{o}/vs*")):
    f = f"{d}/CMERGE.json"
    if not os.path.exists(f): continue
    c = json.load(open(f)); tag = os.path.basename(d)
    res["comparisons"][tag] = {k: {"units": [v["units_marked"], v["units_plain"]], "delta_d": v["vs_single"]["delta_d"], "ci95": v["vs_single"]["delta_d_ci95"],
                                   "fa": v["vs_single"]["delta_fa"], "fa_ci95": v["vs_single"]["delta_fa_ci95"],
                                   "all_item_ci95": (v.get("vs_single_all_item") or {}).get("delta_d_ci95"),
                                   "ci_width": round(v["vs_single"]["delta_d_ci95"][1] - v["vs_single"]["delta_d_ci95"][0], 3)}
                               for k, v in c["cells"].items() if k.startswith("kab") and v.get("vs_single")}
json.dump(res, open(f"{o}/DEVX_ESTIMATES.json", "w"), indent=1, ensure_ascii=False)
L = ["# DEVX exploratory estimates (Kabyle only; no verdict)", "", "comparison | cell | units m/p | delta d [95 %] | width | all-item [95 %]", "---|---|---|---|---|---"]
for tag, cells in res["comparisons"].items():
    for k, v in cells.items():
        L.append(f"{tag} | {k} | {v['units'][0]}/{v['units'][1]} | {v['delta_d']:+.3f} {v['ci95']} | {v['ci_width']} | {v['all_item_ci95']}")
open(f"{o}/DEVX_ESTIMATES.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
PY
python3 -c "import json;json.dump({'status':'COMPLETE','label':'EXPLORATORY','out':'$O/DEVX_ESTIMATES.md'},open('$RD/results.json','w'),indent=1)"
echo JOB_DONE
