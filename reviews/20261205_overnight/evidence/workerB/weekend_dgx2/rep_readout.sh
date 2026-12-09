#!/bin/bash
# B30-REP dev readout (CPU, lane 2; PREREG_B30_REP.md): candidate rep vs specialists + paired rep - original arm. usage: rep_readout.sh RUN_DIR
# 1. wk_readout.sh on the combined B30M dev set, candidate b30m (frozen cmerge_readout vs B11 / KC, triage, wk_decide with
#    the B30 selection rule), paired clip tails b30m vs the merged start;
# 2. primary paired comparisons with the SAME frozen cmerge_readout: the comparator X (merged start; B30 targeted; B30
#    uniform) takes the "single" role in both languages (tokens renamed), so "cmerge - single" = b30m - X per cell, with the
#    paired item-cluster bootstrap; and triage pairs b30m vs X.
RD=$1; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx2; E=/home/gabriele/upb-remote-evacuation-20261129; mkdir -p $RD
GR=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30-rep-2* 2>/dev/null | sort | tail -1)
python3 -c "import json,sys;sys.exit(0 if json.load(open('$GR/results.json')).get('status')=='COMPLETE' else 1)" 2>/dev/null || {
  python3 -c "import json;json.dump({'status':'BLOCKED','taxonomy':'BLOCKED','note':'no complete replication run'},open('$RD/results.json','w'),indent=1)"; exit 0; }
SEL=$(python3 -c "import json;print(json.load(open('$GR/init_choice.json'))['replicate'])")
WK_SELECT=b30 WK_PAIR=rep:$SEL bash $W/wk_readout.sh $RD/core $GR $S/weekend/shared/dev.json rep B30REP_dev $GR/parity.json > $RD/core.log 2>&1
O=$W/out/B30REP_dev
[ -s $O/probes_ta_tokens.jsonl ] && [ -s $O/probes_kab_tokens.jsonl ] || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','taxonomy':'TECHNICAL_FAILURE','note':'probe tokens missing (core.log)'},open('$RD/results.json','w'),indent=1)"; exit 0; }
for X in $SEL; do
  mkdir -p $O/vs_$X
  python3 - $O $X <<'PY'
import json, sys
o, x = sys.argv[1:]
for f in ("probes_ta_tokens.jsonl", "probes_kab_tokens.jsonl"):
    with open(f"{o}/vs_{x}/{f}", "w", encoding="utf-8") as w:
        for l in open(f"{o}/{f}", encoding="utf-8"):
            t = json.loads(l)
            if t["model"] == "rep":
                t["model"] = "cmerge"; w.write(json.dumps(t, ensure_ascii=False) + "\n")
            elif t["model"] == "base":
                w.write(l if l.endswith("\n") else l + "\n")
            elif t["model"] == x:
                for nm in ("ta_orig", "kab_orig"):
                    w.write(json.dumps({**t, "model": nm}, ensure_ascii=False) + "\n")
PY
  timeout 3600 $S/cpu.sh $S/regression/cumulative3/cmerge_readout.py $S/weekend/shared/dev.json $O/vs_$X/probes_ta_tokens.jsonl $O/vs_$X/probes_kab_tokens.jsonl \
    $O/probes_ta.json $GR/parity.json $O/vs_$X/CMERGE > $O/vs_$X/readout.log 2>&1
  printf "# NOTE: in this file 'cmerge' = rep (seed 20261202) and both singles 'ta_orig' / 'kab_orig' = %s (seed 20261201; paired comparison rep - %s)\n" $X $X > $O/vs_$X/README.txt
  timeout 3600 $S/cpu.sh $W/wk_triage.py $GR/dev $O/vs_$X/triage_pair.json "*=$X" rep > $O/vs_$X/triage.log 2>&1
done
python3 - $O $SEL $RD <<'PY'
import json, sys
from pathlib import Path
o, sel, rd = sys.argv[1:]
res = {"status": "COMPLETE", "decision_core": json.load(open(f"{o}/DECISION.json")) if Path(f"{o}/DECISION.json").exists() else None, "paired": {}}
for x in (sel,):
    f = Path(f"{o}/vs_{x}/CMERGE.json")
    if f.exists():
        c = json.load(open(f))
        res["paired"][x] = {k: (v.get("vs_single") or {}).get("delta_d_ci95") and {"rep_minus_original_d": v["vs_single"]["delta_d"], "ci95": v["vs_single"]["delta_d_ci95"],
                                "fa": v["vs_single"]["delta_fa"], "fa_ci95": v["vs_single"]["delta_fa_ci95"]} for k, v in c["cells"].items()}
    t = Path(f"{o}/vs_{x}/triage_pair.json")
    if t.exists():
        res["paired"].setdefault(x, {})["clip_net_harm"] = json.load(open(t))["arms"].get("rep", {}).get("net_harm")
json.dump(res, open(f"{o}/PAIRED.json", "w"), indent=1, ensure_ascii=False)
d = res["decision_core"] or {}
json.dump({"status": "COMPLETE", "decision": d.get("status"), "selected": d.get("selected"), "paired": str(Path(o) / "PAIRED.json")}, open(f"{rd}/results.json", "w"), indent=1)
print(json.dumps(res["paired"], ensure_ascii=False)[:3000])
PY
echo JOB_DONE
