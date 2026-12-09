#!/bin/bash
# B30U-S readout (CPU, lane 2; PREREG_B30US.md, EXPLORATORY). usage: b30us_readout.sh RUN_DIR
# 1. dev (Tamil direction + all cells): arm_readout.sh for b30us (vs sum11, b30u) and b30us2 (vs sum11, b30us, b30u2);
# 2. DEVX (powered Kabyle cells): Kabyle probe on the two arms' DEVX renders, tokens joined with the DEVX run tokens (same
#    generator / probe), frozen cmerge_readout with the comparator in the single role: vs sum11, vs KC, vs b30u / b30u2 / b30us.
RD=$1; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx2; E=/home/gabriele/upb-remote-evacuation-20261129; mkdir -p $RD
WK_RUN=WKD2-B30US-train WK_NM=b30us WK_VS="sum11 b30u" WK_TAG=B30US_dev bash $W/arm_readout.sh $RD/s1 > $RD/s1.log 2>&1
WK_RUN=WKD2-B30US-s2 WK_NM=b30us2 WK_VS="sum11 b30us b30u2" WK_TAG=B30US2_dev bash $W/arm_readout.sh $RD/s2 > $RD/s2.log 2>&1
O=$W/out/DEVX_B30US; [ -e $O ] && { python3 -c "import json;json.dump({'status':'PREFLIGHT_FAILED','taxonomy':'BLOCKED','note':'output exists $O'},open('$RD/results.json','w'))"; exit 0; }
mkdir -p $O
R1=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30US-train-2* | sort | tail -1); R2=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30US-s2-2* 2>/dev/null | sort | tail -1)
python3 - $O $R1 $R2 <<'PY'
import json, sys
from pathlib import Path
o, *runs = sys.argv[1:]
recs, j0 = [], None
for r in runs:
    f = Path(r) / "devx_cand/results.json"
    if f.exists():
        j = json.load(open(f)); j0 = j0 or j
        recs += [{**x, "file": str(Path(r) / "devx_cand" / x["file"])} for x in j["records"]]
json.dump({**{k: v for k, v in j0.items() if k != "records"}, "records": recs}, open(f"{o}/devx_new_results.json", "w"), ensure_ascii=False)
print("records", len(recs))
PY
timeout 7200 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $O/devx_new_results.json $O/probes_kab_new.json --manifest $S/weekend/shared/devx/devx_manifest.jsonl \
  --manifest $S/run/kab1/kab_train.jsonl --manifest $S/run/kab1c_x/kab_eval.jsonl --threads 8 --tokens-out $O/probes_kab_new_tokens.jsonl > $O/probes.log 2>&1
grep -q KAB_PROBE_SCORE_DONE $O/probes.log || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','taxonomy':'TECHNICAL_FAILURE','note':'DEVX probe scoring incomplete'},open('$RD/results.json','w'))"; exit 0; }
cat $W/out/DEVX/probes_kab_tokens.jsonl $O/probes_kab_new_tokens.jsonl > $O/probes_kab_tokens.jsonl; : > $O/empty_ta_tokens.jsonl
python3 -c "import json;json.dump({'status':'PASS','summary':{'note':'DEVX: same generator, no parity rows (exploratory)'}},open('$O/parity_na.json','w'))"
run_vs() {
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
  timeout 3600 $S/cpu.sh $S/regression/cumulative3/cmerge_readout.py $S/weekend/shared/devx/devx.json $O/empty_ta_tokens.jsonl $O/$3/kab_tokens.jsonl $W/out/B25_dev/probes_ta.json $O/parity_na.json $O/$3/CMERGE > $O/$3/readout.log 2>&1
}
for c in b30us b30us2; do run_vs $c sum11 vsSum11_$c; run_vs $c kab_orig vsKC_$c; done
run_vs b30us b30u vsB30U_b30us; run_vs b30us2 b30u2 vsB30U2_b30us2; run_vs b30us2 b30us vsSeed1_b30us2
python3 - $O <<'PY'
import json, glob, os, sys
o = sys.argv[1]; res = {"label": "EXPLORATORY (PREREG_B30US.md): estimates only, no verdict", "comparisons": {}}
for d in sorted(glob.glob(f"{o}/vs*")):
    f = f"{d}/CMERGE.json"
    if not os.path.exists(f): continue
    c = json.load(open(f)); tag = os.path.basename(d)
    res["comparisons"][tag] = {k: {"units": [v["units_marked"], v["units_plain"]], "delta_d": v["vs_single"]["delta_d"], "ci95": v["vs_single"]["delta_d_ci95"],
                                   "all_item_ci95": (v.get("vs_single_all_item") or {}).get("delta_d_ci95")} for k, v in c["cells"].items() if k.startswith("kab") and v.get("vs_single")}
json.dump(res, open(f"{o}/ESTIMATES.json", "w"), indent=1, ensure_ascii=False)
L = ["# B30U-S on the DEVX Kabyle panel (EXPLORATORY; no verdict)", "", "comparison | cell | units m/p | delta d [95 %] | all-item [95 %]", "---|---|---|---|---"]
for tag, cells in res["comparisons"].items():
    for k, v in cells.items():
        L.append(f"{tag} | {k} | {v['units'][0]}/{v['units'][1]} | {v['delta_d']:+.3f} {v['ci95']} | {v['all_item_ci95']}")
open(f"{o}/ESTIMATES.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
PY
python3 -c "import json;json.dump({'status':'COMPLETE','label':'EXPLORATORY','devx':'$O/ESTIMATES.md','dev':['$W/out/B30US_dev','$W/out/B30US2_dev']},open('$RD/results.json','w'),indent=1)"
echo JOB_DONE
