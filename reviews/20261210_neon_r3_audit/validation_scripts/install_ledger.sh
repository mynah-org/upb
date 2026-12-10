set -uo pipefail
W=$1; LANE=$2; shift 2; STAGES="$*"
R9=$HOME/fable-upb-staging/regression/upb_native_r9; Q=$HOME/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_$LANE.json
ST=$R9/staging_ledger; WF=""; [ "$W" = w2 ] && WF="--worker w2"
date -u +%FT%TZ
if python3 $R9/qstat.py $Q | grep -E '^RUNNING' | grep -q "GATE\|SMOKE"; then echo "a gate or smoke job is running: not installing"; exit 9; fi
gates() { for s in $STAGES; do python3 $R9/v3/audit_ledger.py gate $R9/audit/AUDIT_LEDGER.json $s /tmp/gate_$1_$s.json --evidence-root $R9 $WF > /dev/null 2>&1; python3 - /tmp/gate_$1_$s.json $s <<PY
import json,sys
d=json.load(open(sys.argv[1])); print(sys.argv[2], d["status"], json.dumps(sorted(str(x)[:160] for k in ("problems","unresolved","evidence_problems") for x in (d.get(k) or []))))
PY
done; }
gates before > /tmp/gates_before.txt
TS=$(date -u +%Y%m%dT%H%M%S); B=$R9/staging_ledger/backup_$TS; mkdir -p $B
FILES="audit/AUDIT_LEDGER.json runs/AUDIT-EVIDENCE/tests_repo.json v3/audit_ledger.py v3/budget_guard.py v3/stage_smoke_check.py v3/run_acq3_stage_smoke.sh v3/readout_check.py night/morning_tables.sh night/night_keeper.sh acq/xz/xz_table.py"
[ "$W" = w2 ] && FILES="$FILES runs/AUDIT-EVIDENCE/tests_linux.json"
for f in $FILES; do [ -e $R9/$f ] && { mkdir -p $B/$(dirname $f); cp -p $R9/$f $B/$f; }; done
for f in $FILES; do cp -p $ST/$(basename $f) $R9/$(dirname $f)/.$(basename $f).new && mv $R9/$(dirname $f)/.$(basename $f).new $R9/$f; done
( cd $R9/v3 && sha256sum -c SOURCES.sha256 --quiet ) || echo "PINNED SOURCES CHANGED"
python3 $R9/v3/audit_ledger.py check $R9/audit/AUDIT_LEDGER.json
gates after > /tmp/gates_after.txt
python3 - <<PY
import json
def load(p):
    out={}
    for l in open(p):
        s,st,pr=l.rstrip("\n").split(" ",2); out[s]=(st,set(json.loads(pr)))
    return out
b,a=load("/tmp/gates_before.txt"),load("/tmp/gates_after.txt")
bad=[]
for s in b:
    if s not in a: bad.append((s,"missing after")); continue
    new={p for p in a[s][1]-b[s][1] if "tests_repo" not in p and "TESTS-REPO" not in p}
    if b[s][0]=="COMPLETE" and a[s][0]!="COMPLETE": bad.append((s,"was COMPLETE, now "+a[s][0], sorted(a[s][1])[:4]))
    elif new: bad.append((s,"new problems", sorted(new)[:4]))
    print(s, b[s][0], "->", a[s][0], len(b[s][1]), "->", len(a[s][1]), "problems")
open("/tmp/gates_verdict.txt","w").write("BAD\n"+json.dumps(bad) if bad else "OK\n")
print("VERDICT", "REGRESSION "+json.dumps(bad)[:600] if bad else "OK")
PY
if grep -q '^BAD' /tmp/gates_verdict.txt; then
  for f in $FILES; do [ -e $B/$f ] && cp -p $B/$f $R9/$(dirname $f)/.$(basename $f).rb && mv $R9/$(dirname $f)/.$(basename $f).rb $R9/$f; done
  echo "ROLLED BACK to $B"; python3 $R9/v3/audit_ledger.py check $R9/audit/AUDIT_LEDGER.json; exit 8
fi
echo "installed; backup in $B"
