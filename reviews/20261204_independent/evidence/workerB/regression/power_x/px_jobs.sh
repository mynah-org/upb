#!/bin/bash
# Power follow-up (2026-12-04): extended independent evaluation of the Kabyle / Tamil candidates under the FROZEN gate
# (regression/adapt_gate.py sha dd3d752c, unchanged). Pre-registration: regression/power_x/PREREG_20261204.md.
#   px_jobs.sh rebind-kab RUN_DIR        K2 c4000 + KC t4000 deltas bound to run/kab1c_x (px_rebind.py checks)
#   px_jobs.sh rebind-k1  RUN_DIR        K1 lora4000 bound to run/kab1b_x (known-bad reference)
#   px_jobs.sh rebind-ta  RUN_DIR        B11 lora4000 (required) + TAE refit candidate (only if TAE2-fit is COMPLETE) -> run/ta3_x
#   px_jobs.sh probes     RUN_DIR EVALID ta|kab   preserve_gate.py + detached probe scoring (copy of jobs/preserve_gate.sh;
#                                        Kabyle: the extended manifest is passed so the new rows' G2P flags apply)
#   px_jobs.sh select     RUN_DIR kab|ta  deterministic selector over the extended full gate (see PREREG)
# Preflight failure -> results.json {"status": "PREFLIGHT_FAILED"}, exit 0.
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs   # pinned: worker B lane
S=/home/gabriele/fable-upb-staging; W=$S/regression/power_x; STAGE=$1; RD=$2
pf() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
(cd $S && sha256sum -c --quiet $W/PX_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || pf "extended plans / scripts changed since pre-registration"
ok() { python3 -c "import json;json.dump({'status':'COMPLETE',**json.load(open('$RD/train/../rebind.json'))},open('$RD/results.json','w'),indent=1)"; cat $RD/results.json; exit 0; }

case $STAGE in
rebind-kab)
  K2=$(latest K2-kab1c-lora)/train/delta_004000.safetensors; KC=$(latest KC-kab1c-twin-lora)/train/delta_004000.safetensors
  $S/cpu.sh $W/px_rebind.py $RD k2_004000=$K2:$S/run/kab1c/plan.json:$S/run/kab1c_x/plan.json \
    kc_004000=$KC:$S/run/kab1c/plan.json:$S/run/kab1c_x/plan.json > $RD/rebind.log 2>&1 || pf "rebind refused: $(tail -1 $RD/rebind.log)"
  ok;;
rebind-k1)
  K1=$(latest K1-kab1b-lora)/train/delta_004000.safetensors
  $S/cpu.sh $W/px_rebind.py $RD k1_004000=$K1:$S/run/kab1b/plan.json:$S/run/kab1b_x/plan.json > $RD/rebind.log 2>&1 || pf "rebind refused: $(tail -1 $RD/rebind.log)"
  ok;;
rebind-ta)
  B11=$(latest B11-ta3-lora4000)/train/delta_004000.safetensors; TF=$(latest TAE2-fit); SPEC=(b11_004000=$B11:$S/run/ta3/plan.json:$S/run/ta3_x/plan.json)
  TAE_ST=$(python3 -c "import json;print(json.load(open('$TF/results.json')).get('status'))" 2>/dev/null || echo ABSENT)
  if [ "$TAE_ST" = COMPLETE ] && [ -f $TF/train/delta_004000.safetensors ]; then SPEC+=(tae_004000=$TF/train/delta_004000.safetensors:$S/run/ta3/plan.json:$S/run/ta3_x/plan.json); fi
  $S/cpu.sh $W/px_rebind.py $RD "${SPEC[@]}" > $RD/rebind.log 2>&1 || pf "rebind refused: $(tail -1 $RD/rebind.log)"
  python3 -c "import json;r=json.load(open('$RD/rebind.json'));json.dump({'status':'COMPLETE','tae2_fit_status':'$TAE_ST','tae_candidate_present':'tae_004000' in r['rebound'],**r},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; exit 0;;
probes)
  EID=$3; KIND=$4; EV=$(latest $EID); E=$EV/gen
  [ -f "$E/per.json" ] || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','reason':'no per.json in $E'},open('$RD/results.json','w'))"; exit 0; }
  shift 4
  python3 $S/regression/preserve_gate.py $E $RD/results.json "$@" | tee $RD/gate.txt
  mkdir -p $S/regression/night; cp $RD/results.json $S/regression/night/gate_$(basename $EV).json
  T=$S/regression/night/probes_$(basename $EV)
  if [ "$KIND" = ta ]; then setsid nohup $S/cpu.sh $S/regression/ssl_probe_score.py $E/results.json $S/regression/ta_acq/ssl_probe_v2 $S/run/ta2/ta_train_used.jsonl $T.json > $T.log 2>&1 < /dev/null &
  else NL=$(python3 -c "import json,re;print(re.search(r'NL=(\S+)',json.load(open('$EV/provenance.json'))['command']).group(1))")
    setsid nohup $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $E/results.json $T.json --manifest $S/run/kab1/kab_train.jsonl \
      --manifest $NL/kab_eval.jsonl > $T.log 2>&1 < /dev/null &
  fi
  exit 0;;
select)
  L=$3
  python3 - "$L" "$RD" "$W" "$RUNS" <<'PY'
import json, glob, sys
L, rd, w, runs = sys.argv[1:]
def latest(i):
    d = sorted(glob.glob(f"{runs}/{i}-2*")); return d[-1] if d else None
def res(i):
    d = latest(i)
    try: return d, json.load(open(d + "/results.json"))
    except Exception: return d, None
LIM = ["leakage_evaluator_uncalibrated", "contrast_original_languages_not_measured",
       "probes validated on Kabyle / Tamil speech only", "no listening"]
out = {"language": L, "preference_order": None, "selected": None, "limitations": LIM}
if L == "kab":
    out["preference_order"] = ["t4000 (KC contrastive, KC-kab1c-twin-lora 4000)", "k2c4000 (K2 balanced, K2-kab1c-lora 4000)"]
    gd, g = res("PX-kab-fullgate"); kd, k = res("PX-k1-fullgate"); ev = latest("PX-kab-eval")
    out.update(gate_run=gd, reference_k1_run=kd, evaluation_run=ev)
    if not g or not k: out["status"] = "PREFLIGHT_FAILED"; out["reason"] = "gate results missing"
    elif k.get("status") != "FAIL":
        out["status"] = "REFERENCE_SANITY_FAILED"; out["reason"] = f"known-bad K1 is {k.get('status')} on the extended set, pre-registered to FAIL"
    elif g.get("status") == "PASS" and g.get("selected") in ("t4000", "k2c4000") and g.get("evaluation_run") == ev:
        sel = g["selected"]
        out.update(status="PASS", selected=sel, flags=g.get("flags"), recipe=("kc_twin" if sel == "t4000" else "k2_balanced"),
                   train_job=("KC-kab1c-twin-lora" if sel == "t4000" else "K2-kab1c-lora"), kab_plan="run/kab1c",
                   twin_args=(["--w-twin", "5e-4", "--twin-margin", "6.0"] if sel == "t4000" else []),
                   first_choice_status=g.get("first_choice_status"))
    else:
        out["status"] = "NO_CANDIDATE_PASSED"; out["gate_status"] = g.get("status"); out["first_choice_status"] = g.get("first_choice_status")
else:
    out["preference_order"] = ["tae (B11 lora4000 + EOS head refit, TAE2-fit)", "b11 (B11 lora4000)"]
    gd, g = res("PX-ta-fullgate"); ev = latest("PX-ta-eval"); out.update(gate_run=gd, evaluation_run=ev)
    if not g: out["status"] = "PREFLIGHT_FAILED"; out["reason"] = "gate results missing"
    elif g.get("status") == "PASS" and g.get("selected") in ("lora4000eh", "lora4000") and g.get("evaluation_run") == ev:
        sel = g["selected"]
        out.update(status="PASS", selected=sel, flags=g.get("flags"), eos_head_refit=(sel == "lora4000eh"),
                   ta_delta_job="B11-ta3-lora4000", ta_steps=4000, first_choice_status=g.get("first_choice_status"))
    else:
        out["status"] = "NO_CANDIDATE_PASSED"; out["gate_status"] = g.get("status"); out["first_choice_status"] = g.get("first_choice_status")
json.dump(out, open(f"{rd}/results.json", "w"), indent=1, ensure_ascii=False)
json.dump(out, open(f"{w}/selection_{L}.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False))
PY
  exit 0;;
costs)
  python3 - "$RD" "$W" "$RUNS" <<'PY'
import json, glob, sys, datetime as dt
rd, w, runs = sys.argv[1:]
out = {"status": "COMPLETE", "runs": {}}
for i in ("TAE-dump", "TAE2-fit", "PX-kab-eval", "PX-k1-eval", "PX-ta-eval"):
    d = sorted(glob.glob(f"{runs}/{i}-2*"))
    if not d: out["runs"][i] = None; continue
    p = json.load(open(d[-1] + "/provenance.json")); r = {}
    try:
        res = json.load(open(d[-1] + "/gen/results.json")); r["generation_s"] = round(sum(x["elapsed_s"] for x in res["records"]), 1); r["utterances"] = len(res["records"])
    except Exception: pass
    f = lambda s: dt.datetime.fromisoformat(s)
    if p.get("started_at") and p.get("finished_at"): r["job_wall_s"] = round((f(p["finished_at"]) - f(p["started_at"])).total_seconds(), 1)
    out["runs"][i] = {"run": d[-1], **r}
out["gpu_wall_s_total"] = round(sum((v or {}).get("job_wall_s", 0) for k, v in out["runs"].items() if k != "TAE2-fit"), 1)
json.dump(out, open(rd + "/results.json", "w"), indent=1); json.dump(out, open(w + "/px_costs.json", "w"), indent=1); print(json.dumps(out))
PY
  exit 0;;
esac
pf "unknown stage $STAGE"
