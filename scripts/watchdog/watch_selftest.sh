#!/usr/bin/env bash
# Fault-injection test for the watchdog: (1) decision function on synthetic probes, (2) the probe's admission logic on
# a synthetic queue directory (no ssh, no GPU: nvidia-smi absent -> telemetry errors, never idle).
set -eu
D=$(cd "$(dirname "$0")" && pwd); fail=0
chk() { local got; got=$(bash "$D/watch.sh" --decide "$2"); [ "$got" = "$3" ] && echo "ok   $1 -> $got" || { echo "FAIL $1: got $got want $3"; fail=1; }; }
base='"lanes":["x"],"missing_lanes":[],"running":[],"pending_runnable":[],"waiting":[],"gpu":[0],"gpu_errors":0,"utc":"00:00"'
chk blocked   "{$base,\"blocked\":[\"x:a\"],\"stall\":[],\"gpu_max\":50}" BLOCKED
chk stall     "{$base,\"blocked\":[],\"stall\":[\"x:a\"],\"gpu_max\":50}" STALL
chk idle      "{$base,\"blocked\":[],\"stall\":[],\"gpu_max\":0}" IDLE
chk telemetry "{$base,\"blocked\":[],\"stall\":[],\"gpu_max\":null}" TELEM
chk busy      "{$base,\"blocked\":[],\"stall\":[],\"gpu_max\":80}" OK
chk nolane    "{\"lanes\":[\"x\"],\"missing_lanes\":[\"x\"],\"blocked\":[],\"stall\":[],\"gpu_max\":80}" BLOCKED
# probe admission on a synthetic queue
T=$(mktemp -d); mkdir -p "$T/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues"
cat > "$T/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_l1.json" <<'EOF'
[{"id":"p","status":"INCONCLUSIVE"},
 {"id":"run_default","status":"PENDING","depends":["p"]},
 {"id":"blk_allow","status":"PENDING","depends":["p"],"allow_dependency_status":["PASS"]},
 {"id":"blk_missing","status":"PENDING","depends":["nope"]},
 {"id":"wait","status":"PENDING","depends":["run_default"]}]
EOF
o=$(HOME="$T" PATH=/usr/bin:/bin python3 - l < "$D/queue_probe.py")
python3 - "$o" <<'EOF' || fail=1
import json,sys; o=json.loads(sys.argv[1])
exp={'pending_runnable':['l1:run_default'],'waiting':['l1:wait'],'stall':['l1:run_default']}
ok=all(o[k]==v for k,v in exp.items()) and len(o['blocked'])==2 and o['gpu_max'] is None and o['gpu_errors']==6
print(('ok  ' if ok else 'FAIL')+' probe admission/telemetry', {k:o[k] for k in ('pending_runnable','waiting','stall','blocked','gpu_max','gpu_errors')})
sys.exit(0 if ok else 1)
EOF
rm -rf "$T"; [ $fail = 0 ] && echo "SELFTEST PASS" || { echo "SELFTEST FAIL"; exit 1; }
