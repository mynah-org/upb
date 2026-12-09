#!/bin/bash
# KC = K2 (run/kab1c h-balanced plan, lora r16 all layers + table, 4000 steps, seed 20261201, corrected replay,
# UPB_TRIM_SILENCE=0.10,0.15, ckpt every 500) + the twin-contrastive h <-> ħ hinge of
# regression/kab_contrast/train_r1_twin.py (w_twin 5e-4, margin 6.0, Kabyle target rows only). K2 is the matched control.
# Runs only after AGK3 (K2 full gate) ended FAIL or INCONCLUSIVE (queue allow list); in-job CPU preflights:
#   0. AGK3 results.json is a real gate readout (decides c4000, status FAIL / INCONCLUSIVE), not a plumbing failure
#   1. run/kab1c plan / manifests unchanged (regression/kab_twin/kab1c_FROZEN_sha256.txt)
#   2. trainer + this script unchanged since the CPU unit check (regression/kab_contrast/kc_FROZEN_sha256.txt)
#   3. plan status PASS;  4. STIT preflight rc 0
#   5. GPU dry run of the twin trainer with the run's own arguments (two steps + restoration self-test)
# Any failure -> results.json {"status": "PREFLIGHT_FAILED"} and exit 0.  $1 run dir
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs   # pinned: worker B lane only
S=/home/gabriele/fable-upb-staging; RD=$1; NLDIR=$S/run/kab1c; K=$S/regression/kab_contrast
pf() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
AK=$(latest AGK3-kab1c-c4000-fullgate)
[ -n "$AK" ] && [ -f "$AK/results.json" ] || pf "no AGK3 result"
python3 -c "import json,sys;r=json.load(open('$AK/results.json'));sys.exit(0 if r.get('status') in ('FAIL','INCONCLUSIVE') and (r.get('selected') or r.get('decides'))=='c4000' and 'models' in r else 1)" || pf "AGK3 is not a FAIL / INCONCLUSIVE gate readout of c4000"
# the branch targets h / ħ: it runs only if K2's twin-confusion dimension (5a) is not PASS (FAIL or INCONCLUSIVE)
python3 -c "import json,sys;r=json.load(open('$AK/results.json'));s=r['models']['c4000']['5_contrast']['a_twin_confusion']['status'];print('AGK3 c4000 5a',s);sys.exit(0 if s!='PASS' else 1)" > $RD/agk3_5a.log 2>&1 || pf "K2 twin confusion (5a) already PASS: the h/ħ objective is not the open problem"
(cd $S && sha256sum -c --quiet regression/kab_twin/kab1c_FROZEN_sha256.txt) > $RD/sha_kab1c.log 2>&1 || pf plan_changed
(cd $S && sha256sum -c --quiet regression/kab_contrast/kc_FROZEN_sha256.txt) > $RD/sha_kc.log 2>&1 || pf trainer_changed
python3 -c "import json,sys;sys.exit(0 if json.load(open('$NLDIR/plan.json'))['status']=='PASS' else 1)" || pf plan_status
STIT_WORKERS=4 timeout 1800 bash $S/jobs/stit_preflight.sh $NLDIR $RD/stit_preflight > $RD/stit_preflight.log 2>&1 || pf stit_preflight
export UPB_TRIM_SILENCE=0.10,0.15
TW=(--twin-pair "h:ħ" --twin-languages kab --w-twin 5e-4 --twin-margin 6.0)
timeout 900 $PY $K/train_r1_twin.py --model-dir $M --pocket-root $P --plan $NLDIR/plan.json --train-manifest $NLDIR/train.jsonl \
  --arm lora --dry-run --device cuda "${TW[@]}" --out $RD/preflight > $RD/preflight.log 2>&1 || pf dry_run
echo PREFLIGHT_OK
$PY $K/train_r1_twin.py --model-dir $M --pocket-root $P --plan $NLDIR/plan.json --train-manifest $NLDIR/train.jsonl \
  --arm lora --steps 4000 --ckpt-every 500 --log-every 50 --device cuda "${TW[@]}" --out $RD/train | tail -30
python3 - "$RD" <<'PY'
import json, sys
rd = sys.argv[1]
rows = [json.loads(l) for l in open(rd + "/train/progress.jsonl")]
tr = [r for r in rows if r.get("kind") == "train"]; st = next(r for r in rows if r.get("kind") == "start")
traj = [{k: r.get(k) for k in ("step", "flow", "twin_hinge", "twin_delta_h", "twin_delta_ħ", "twin_active_frac")} for r in tr if r["step"] in (1, 50, 500, 1000, 1500, 2000, 3000, 4000)]
json.dump({"status": "COMPLETE" if tr and tr[-1]["step"] == 4000 else "INCOMPLETE", "arm": "lora+twin", "steps": tr[-1]["step"] if tr else 0,
           "train_loop_elapsed_s": tr[-1]["elapsed_s"] if tr else None, "twin": st.get("twin"), "rows": st.get("rows"), "counters": st.get("counters"),
           "first": tr[0] if tr else None, "last": tr[-1] if tr else None, "twin_trajectory": traj,
           "limitations": ["twin term = teacher-forced likelihood margin on training audio, not a constraint on free-running generation",
                           "the effect on generated h / ħ is measured only by the Kabyle probe (validated on Kabyle speech only), no listening"]},
          open(rd + "/results.json", "w"), indent=1, ensure_ascii=False)
PY
head -c 1500 $RD/results.json; exit 0
