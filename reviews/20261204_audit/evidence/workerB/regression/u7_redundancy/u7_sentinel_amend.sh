#!/bin/bash
# U7 sentinel amendment A150 (see PREREG_U7_AMEND_SENTINEL150.md). usage: u7_sentinel_amend.sh RUNDIR
set +e
RUNDIR=$1; source /home/gabriele/fable-upb-staging/regression/u7_redundancy/u7_env.sh
T0=$(date +%s); export JOB_T0=$T0; mkdir -p $RUNDIR
ITEMS=$U/eval_items.json; NI=$U/out; STEP=1500; TP=U7-S-train
ORIG=$(latest U7-S-eval)
for o in $NI/U7S_A150.json $NI/U7S_A150_fresh.json; do [ -e $o ] && res PREFLIGHT_FAILED "output exists $o"; done
[ -s $ORIG/panel_scores.json ] && [ -s $ORIG/inlang_tokens.jsonl ] || res PREFLIGHT_FAILED "original sentinel outputs missing ($ORIG)"
SYS=(--system base=base)
for a in a b c d; do
  d=$(latest $TP-$a); f=$d/train/delta_$(printf %06d $STEP).safetensors
  if [ -n "$d" ] && [ -s "$f" ]; then SYS+=(--system $a=$f); echo "system $a = $f"; else res PREFLIGHT_FAILED "no checkpoint for arm $a"; fi
done
sha256sum $U/PREREG_U7_AMEND_SENTINEL150.md $U/u7_readout.py $ITEMS | cut -c1-16
GEN_BUDGET_S=9000 $PY $U/u7_gen.py $ITEMS $RUNDIR/gen_inlang cuda "${SYS[@]}" --cond host --seed 11 --max-items 150 --only-roles kab_q,ar_q > $RUNDIR/gen_inlang.log 2>&1
grep -q '^DONE' $RUNDIR/gen_inlang.log || res INCONCLUSIVE "in-language generation incomplete"
T1=$(date +%s)
timeout 7200 $S/cpu.sh $U/u7_score_inlang.py $ITEMS $RUNDIR/gen_inlang/results.json $RUNDIR/inlang > $RUNDIR/score_inlang.log 2>&1
grep -q U7_INLANG_SCORE_DONE $RUNDIR/score_inlang.log || res INCONCLUSIVE "scoring incomplete"
python3 - $ORIG/inlang_tokens.jsonl $RUNDIR/inlang_tokens.jsonl $RUNDIR/inlang_tokens_fresh.jsonl <<'PY'
import json, sys
old = {json.loads(l)["item"] for l in open(sys.argv[1], encoding="utf-8")}
n = 0
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for l in open(sys.argv[2], encoding="utf-8"):
        if json.loads(l)["item"] not in old:
            f.write(l); n += 1
print("fresh tokens", n, "original items", len(old))
PY
timeout 1800 $S/cpu.sh $U/u7_readout.py sentinel $U/items_u7.json $RUNDIR/inlang_tokens.jsonl $ORIG/panel_scores.json $NI/U7S_A150 > $RUNDIR/readout.log 2>&1
timeout 1800 $S/cpu.sh $U/u7_readout.py sentinel $U/items_u7.json $RUNDIR/inlang_tokens_fresh.jsonl $ORIG/panel_scores.json $NI/U7S_A150_fresh > $RUNDIR/readout_fresh.log 2>&1
grep -q U7_READOUT_DONE $RUNDIR/readout.log && grep -q U7_READOUT_DONE $RUNDIR/readout_fresh.log || res INCONCLUSIVE "readout failed"
python3 - $NI $RUNDIR/results.json $((T1 - T0)) <<'PY'
import json, sys
ni, out, gs = sys.argv[1:4]
a = json.load(open(f"{ni}/U7S_A150.json")); f = json.load(open(f"{ni}/U7S_A150_fresh.json"))
fresh_ok = all((f["inlang"]["kab_q|q|k"].get(s, {}).get("delta_d_vs_base") or {}).get("value", -1) >= .15 for s in ("a", "b", "c"))
go = bool(a["go"]) and fresh_ok
json.dump({"status": "COMPLETE" if go else "NO_GO", "go_a150": a["go"], "go_detail_a150": a["go_detail"], "fresh90_point_ok": fresh_ok,
           "go_detail_fresh90": f["go_detail"], "gen_s": int(gs), "note": "does NOT unlock full training automatically",
           "outputs": [f"{ni}/U7S_A150.txt", f"{ni}/U7S_A150_fresh.txt"]}, open(out, "w"), indent=1, ensure_ascii=False)
PY
echo JOB_DONE
