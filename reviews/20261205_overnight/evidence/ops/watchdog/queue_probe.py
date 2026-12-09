"""Queue/GPU probe run ON a worker (stdin to `ssh host python3 -`). Prints one JSON line:
blocked PENDING entries (a dependency ended in a non-pass terminal state), runnable-but-idle state, GPU utilisation."""
import json, os, glob, subprocess, time
Q = os.path.expanduser('~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/')
TERMINAL_NONPASS = {'FAIL', 'FAILED', 'INCONCLUSIVE', 'PREFLIGHT_FAILED', 'HELD', 'NO_GO', 'SKIPPED', 'TIMEOUT', 'BLOCKED'}
host_lane = {'dgx1', 'dgx1b'} if os.path.exists(os.path.expanduser('~/upb-remote-evacuation-20261129/worker-runtime/dgx1')) and not os.path.exists(os.path.expanduser('~/upb-remote-evacuation-20261129/worker-runtime/dgx2b')) else {'dgx2', 'dgx2b'}
out = {'blocked': [], 'running': [], 'pending_runnable': [], 'gpu': []}
for f in sorted(glob.glob(Q + 'persistent_*.json')):
    lane = os.path.basename(f)[len('persistent_'):-5]
    if lane not in host_lane: continue
    d = json.load(open(f)); es = d['entries'] if isinstance(d, dict) else d
    st = {e['id']: e.get('status') for e in es}
    for e in es:
        s = e.get('status')
        if s == 'RUNNING': out['running'].append(f"{lane}:{e['id']}")
        if s != 'PENDING': continue
        deps = e.get('depends') or []
        bad = [x for x in deps if st.get(x) in TERMINAL_NONPASS or (st.get(x) not in (None,) and st.get(x) not in ('PASS', 'COMPLETE', 'PENDING', 'RUNNING') and st.get(x) not in (e.get('allow_dependency_status') or ['PASS']))]
        if bad: out['blocked'].append(f"{lane}:{e['id']} <- {[(x, st.get(x)) for x in bad]}")
        elif all(st.get(x) in (e.get('allow_dependency_status') or ['PASS']) for x in deps): out['pending_runnable'].append(f"{lane}:{e['id']}")
for _ in range(4):
    r = subprocess.run("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.strip()
    out['gpu'].append(int(r) if r.isdigit() else -1); time.sleep(5)
out['gpu_mean'] = sum(out['gpu']) / len(out['gpu'])
out['utc'] = time.strftime('%H:%M', time.gmtime())
print(json.dumps(out))
