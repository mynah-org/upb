#!/bin/bash
# C-MERGE Amendment 2 (PREREG_CMERGE_AMEND2.md; research lineage RESEARCH_ONLY_EOS_LIMITED, never a CUM3 / production input).
#   cmerge_amend.sh localise RUN_DIR   GPU (~2 min): the single parity key that differed (lora4000 / eval_twin /
#                                      taf_07894_01855865634 / seed 11) re-generated TWICE with the same u7_gen call as the
#                                      CMERGE-gen parity step (same tokenizer, sampler, decode path, prompt, EOS settings);
#                                      run1 vs run2 (repeat-run nondeterminism), each vs the PX wav and vs the CMERGE-gen
#                                      parity wav -> RUN_DIR/localise.json
#   cmerge_amend.sh readout RUN_DIR    CPU (~1 h): amended parity (tolerance rule) from the ORIGINAL CMERGE-gen parity rows +
#                                      the localisation, then the FROZEN cmerge_jobs.sh readout, unchanged, on the original
#                                      CMERGE-gen outputs and PX comparators -> out_cmerge_A2/CMERGE.{txt,json}.
# The historical out_cmerge/CMERGE.* (INCONCLUSIVE) is never touched. Smoke hooks: CM_DEVICE=cpu MAX_FRAMES=N CM_OUT_A2=dir CM_LOC=dir
set +e
S=/home/gabriele/fable-upb-staging; W=$S/regression/cumulative3; E=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; U7=$S/regression/u7_redundancy/u7_gen.py
STAGE=$1; RD=$2; mkdir -p $RD; export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2],'label':'RESEARCH_ONLY_EOS_LIMITED'},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
PXTA=$E/worker-runtime/dgx2/runs/PX-ta-eval-20261204T105611Z
G=$E/worker-runtime/dgx2/runs/CMERGE-gen-20261204T164756Z
KEY_FN=taf_07894_01855865634; KEY_ROLE=eval_twin; TOL=2e-3
NO=${CM_OUT_A2:-$W/out_cmerge_A2}
(cd $S && sha256sum -c --quiet $W/CMERGE_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || res PREFLIGHT_FAILED "frozen C-MERGE files changed (sha_check.log)"
sha256sum $W/PREREG_CMERGE_AMEND2.md $W/cmerge_amend.sh >> $RD/sha_check.log

if [ "$STAGE" = localise ]; then
  python3 - $G/parity_ta.json $RD/key.json $KEY_FN $KEY_ROLE <<'PY' || res PREFLIGHT_FAILED "key item not found in the CMERGE-gen parity items"
import json, sys
src, out, fn, role = sys.argv[1:]
it = [i for i in json.load(open(src, encoding="utf-8"))["items"] if i["filename"] == fn and i["role"] == role]
assert len(it) == 1, len(it)
json.dump({"schema": "cmerge-items/1", "items": it}, open(out, "w"), ensure_ascii=False, indent=1)
PY
  for k in 1 2; do
    [ -e $RD/run$k ] && res PREFLIGHT_FAILED "output exists $RD/run$k"
    $PY $U7 $RD/key.json $RD/run$k ${CM_DEVICE:-cuda} --system lora4000=$TA --cond host --seed 11 > $RD/run$k.log 2>&1
    grep -q '^DONE' $RD/run$k.log || res INCONCLUSIVE "generation run$k failed"
  done
  $PY - $RD $G $PXTA $KEY_FN <<'PY'
import json, sys
import numpy as np, soundfile as sf
rd, g, px, fn = sys.argv[1:]
def wav(d, model="lora4000"):
    r = [x for x in json.load(open(f"{d}/results.json"))["records"] if x["model"] == model and x["filename"] == fn and x["seed"] == 11 and x["role"] == "eval_twin"]
    assert len(r) == 1, (d, len(r))
    return sf.read(f"{d}/{r[0]['file']}", dtype="float32")[0]
w = {"run1": wav(f"{rd}/run1"), "run2": wav(f"{rd}/run2"), "cmerge_gen_parity_u7": wav(f"{g}/par_ta"), "px_generate_acquisition": wav(f"{px}/gen")}
cmp = {}
names = list(w)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        x, y = w[a], w[b]; n = min(len(x), len(y))
        cmp[f"{a}|{b}"] = {"len": [len(x), len(y)], "identical": bool(len(x) == len(y) and np.array_equal(x, y)),
                           "max_abs_common": float(np.abs(x[:n] - y[:n]).max()) if n else None}
rep = cmp["run1|run2"]
json.dump({"key": ["lora4000", "eval_twin", fn, 11], "pairs": cmp,
           "repeat_run_nondeterminism": "NONE (bitwise identical)" if rep["identical"] else f"PRESENT (max |diff| {rep['max_abs_common']:.3g})",
           "path_difference_u7_vs_px": cmp["run1|px_generate_acquisition"]}, open(f"{rd}/localise.json", "w"), indent=1)
print(json.dumps(cmp, indent=1))
PY
  [ -s $RD/localise.json ] || res INCONCLUSIVE "comparison failed"
  python3 -c "import json;l=json.load(open('$RD/localise.json'));json.dump({'status':'COMPLETE','label':'RESEARCH_ONLY_EOS_LIMITED','repeat_run_nondeterminism':l['repeat_run_nondeterminism'],'pairs':l['pairs']},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; echo JOB_DONE; exit 0
fi

if [ "$STAGE" = readout ]; then
  L=${CM_LOC:-$(ls -d $E/worker-runtime/dgx2*/runs/CMERGE-A2-localise-2* 2>/dev/null | sort | tail -1)}
  [ -n "$L" ] && [ -s $L/localise.json ] || res PREFLIGHT_FAILED "no localisation (CMERGE-A2-localise)"
  for o in $NO/CMERGE.json $NO/CMERGE.txt $NO/combined; do [ -e $o ] && res PREFLIGHT_FAILED "output exists $o"; done
  # shim runs root: the original CMERGE-gen outputs (read-only links) + the amended parity.json; the frozen readout finds it
  # through its own CM_RUNS hook (latest CMERGE-gen-2*); nothing of the original run is modified
  SH=$RD/runs_shim/CMERGE-gen-$(basename $G | sed 's/^CMERGE-gen-//'); mkdir -p $SH
  for x in gen h1 merge results.json; do ln -s $G/$x $SH/$x; done
  python3 - $G/parity.json $L/localise.json $SH/parity.json $TOL <<'PY'
import json, sys
par, loc, out, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
p = json.load(open(par)); l = json.load(open(loc))
rows = p["rows"]
num = [r for r in rows if r["status"] == "DIFFERENT" and r["len"][0] == r["len"][1] and r["max_abs_common"] is not None and r["max_abs_common"] <= tol]
bad = [r for r in rows if r["status"] != "IDENTICAL" and r not in num]
ok = bool(rows) and not bad
summ = {"IDENTICAL": sum(r["status"] == "IDENTICAL" for r in rows), "WITHIN_TOLERANCE": len(num), "FAIL": len(bad), "pairs": len(rows)}
json.dump({"status": "PASS" if ok else "FAIL", "summary": summ, "rule": f"Amendment 2: every pair recorded, equal length, max |diff| <= {tol}",
           "historical_exact_parity": p["status"], "localisation": {k: l[k] for k in ("key", "repeat_run_nondeterminism", "path_difference_u7_vs_px")},
           "rows": rows}, open(out, "w"), indent=1, ensure_ascii=False)
print("AMENDED PARITY", "PASS" if ok else "FAIL", summ)
PY
  cp $SH/parity.json $RD/parity_amended.json
  mkdir -p $NO
  CM_RUNS=$RD/runs_shim CM_OUT=$NO timeout 21000 bash $W/cmerge_jobs.sh readout $RD/frozen_readout CMERGE-gen > $RD/frozen_readout.log 2>&1
  [ -s $NO/CMERGE.json ] || res INCONCLUSIVE "frozen readout produced no CMERGE.json (frozen_readout.log)"
  python3 -c "
import json
o = json.load(open('$NO/CMERGE.json')); f = json.load(open('$RD/frozen_readout/results.json'))
json.dump({'status': o['status'], 'reason': o['reason'], 'label': 'RESEARCH_ONLY_EOS_LIMITED', 'parity_rule': 'Amendment 2 (tolerance)', 'parity': o['parity'],
           'cells': {k: v['verdict'] for k, v in o['cells'].items()}, 'outcome': o.get('outcome'), 'frozen_readout': f,
           'historical': 'out_cmerge/CMERGE.* INCONCLUSIVE (exact parity) kept unchanged', 'outputs': ['$NO/CMERGE.txt', '$NO/CMERGE.json']},
          open('$RD/results.json', 'w'), indent=1, ensure_ascii=False)"
  cat $RD/results.json; echo JOB_DONE; exit 0
fi
res PREFLIGHT_FAILED "unknown stage $STAGE"
