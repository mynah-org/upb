#!/bin/bash
# VI-A amendment A2: generate ONLY the conditions VI-A did not finish (T_rand, D_mark1, D_mark2, D_all) plus R_host as a
# parity check against the original run (same via_gen.py, items, checkpoint, seed). Reuse every complete VI-A generation.
# $1 run dir. Outputs regression/night/VI_A2.{txt,json}, VI_A2_scores.json, VI_A2_layers.json.
set +e
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; H=$S/regression/reuse_h1; K=$S/regression/reuse_h1kv; N=$S/regression/night; RUNDIR=$1
ORIG=$(ls -d /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/VI-A-voicegate-patching-2* | tail -1)
T0=$(date +%s); export JOB_T0=$T0 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false GEN_BUDGET_S=${GEN_BUDGET_S:-5400}; mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUNDIR/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
for f in $N/VI_A2.txt $N/VI_A2.json $N/VI_A2_layers.json $N/VI_A2_scores.json; do [ -e $f ] && res PREFLIGHT_FAILED "output_exists $f"; done
[ -s $ORIG/gen/results.json ] || res PREFLIGHT_FAILED "original VI-A generation missing"
sha256sum $V/via_gen.py $V/via_summary.py | cut -c1-16
$PY $V/via_gen.py $K/items_x.json $RUNDIR/gen cuda --conds R_host,T_rand,D_mark1,D_mark2,D_all > $RUNDIR/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
grep -q '^DONE' $RUNDIR/gen.log || res INCONCLUSIVE "generation incomplete"
python3 - $ORIG/gen $RUNDIR/gen $RUNDIR/merged > $RUNDIR/merge.log 2>&1 <<'PY' || res INCONCLUSIVE "parity or merge failed (merge.log)"
import json, sys, os, hashlib
o, n, m = sys.argv[1:4]
go, gn = json.load(open(f"{o}/results.json")), json.load(open(f"{n}/results.json"))
for k in ("items", "encoder", "delta", "seed", "windows"):
    assert go.get(k) == gn.get(k), f"config mismatch {k}: {go.get(k)} vs {gn.get(k)}"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ro = {r["text_id"]: r for r in go["records"] if r["condition"] == "R_host"}
rn = [r for r in gn["records"] if r["condition"] == "R_host"]
same = sum(sha(f"{o}/{r['file']}") == sha(f"{n}/{ro[r['text_id']]['file']}".replace(n, n)) if False else sha(f"{o}/{ro[r['text_id']]['file']}") == sha(f"{n}/{r['file']}") for r in rn)
print("R_host parity", same, "/", len(rn))
assert len(rn) > 0 and same == len(rn), "R_host not bit-identical to the original run"
os.makedirs(m, exist_ok=True)
recs = []
for r in go["records"]:
    if r["condition"] != "T_rand":
        r = dict(r); r["file"] = os.path.relpath(f"{o}/{r['file']}", m); recs.append(r)
for r in gn["records"]:
    if r["condition"] != "R_host":
        r = dict(r); r["file"] = os.path.relpath(f"{n}/{r['file']}", m); recs.append(r)
g = dict(go); g["records"] = recs; g["n_records"] = len(recs); g["not_generated"] = gn.get("not_generated", [])
g["conditions"] = go["conditions"]; g["dir_norms"] = gn.get("dir_norms"); g["fold_positions"] = gn.get("fold_positions"); g["cross_fit_ok"] = gn.get("cross_fit_ok")
g["note"] = "A2 merge: original VI-A records (T_rand partial dropped) + new T_rand / D_* records"
json.dump(g, open(f"{m}/results.json", "w"), ensure_ascii=False)
print("merged", len(recs))
PY
timeout 12000 $S/cpu.sh $H/h1_score.py $K/items_x.json $RUNDIR/merged/results.json $N/VI_A2_scores.json > $RUNDIR/score.log 2>&1
grep -q H1_SCORE_DONE $RUNDIR/score.log || res INCONCLUSIVE "scoring incomplete"
timeout 900 $S/cpu.sh $V/via_summary.py $K/items_x.json $H/realcal.json $N/VI_A2_scores.json $RUNDIR/merged/results.json $N/VI_A2 > $RUNDIR/summary.log 2>&1
grep -q VIA_SUMMARY_DONE $RUNDIR/summary.log || res INCONCLUSIVE "summary failed"
python3 -c "
import json
o = json.load(open('$N/VI_A2.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'n_pairs': o.get('n_pairs'), 'outputs': ['$N/VI_A2.txt', '$N/VI_A2.json']}, open('$RUNDIR/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
