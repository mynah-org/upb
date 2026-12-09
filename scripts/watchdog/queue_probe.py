"""Queue/GPU probe run ON a worker: `ssh host python3 - PREFIX [PREFIX ...] < queue_probe.py`. Prints one JSON line.
Lanes = every queues/persistent_<lane>.json whose lane name starts with a given host prefix (dgx1 -> dgx1, dgx1b;
dgx2 -> dgx2, dgx2b and any side lane such as dgx2g when its queue file exists).

Admission mirrors the dispatcher (queue_worker.choose): a PENDING entry is runnable when every dependency status is in
its allow_dependency_status list (dispatcher default list when absent). It is BLOCKED when a dependency is missing
from the lane's queue, or is terminal and outside the allow list; WAITING while a dependency is still PENDING/RUNNING.
A STALL is a lane with a runnable entry and nothing RUNNING on that same lane (each lane has its own worker).
GPU telemetry: 6 samples x 5 s per device; failed samples are recorded as errors, never as idle (v2, 2026-12-05,
after the overnight audit F10/F11)."""
import json, os, glob, subprocess, sys, time, importlib.util
Q = os.path.expanduser('~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/')
QW = os.path.expanduser('~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/scripts/queue_worker.py')
try:   # reuse the dispatcher's own requires check (safeguards v1); fall back to depends-only if absent
    _sp = importlib.util.spec_from_file_location('qw', QW); qw = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(qw)
    requirement_check = qw.requirement_check
except Exception:
    requirement_check = None
DEFAULT_ALLOW = ["PASS", "FAIL", "INCONCLUSIVE", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE",
                 "COMPLETE_NEGATIVE", "COMPLETE_HISTORY"]          # = queue_worker.choose default
LIVE = {'PENDING', 'RUNNING'}
prefixes = sys.argv[1:]
lanes = sorted({os.path.basename(f)[len('persistent_'):-5] for f in glob.glob(Q + 'persistent_*.json')
                if any(os.path.basename(f)[len('persistent_'):-5].startswith(p) for p in prefixes)})
if not prefixes or not lanes:
    print(json.dumps({'error': f'no lanes for prefixes {prefixes}'})); sys.exit(0)
cache = {}
out = {'admission': 'queue_worker.requirement_check' if requirement_check else 'depends-only', 'lanes': lanes, 'blocked': [], 'running': [], 'pending_runnable': [], 'waiting': [], 'stall': [], 'missing_lanes': []}
for lane in lanes:
    f = Q + f'persistent_{lane}.json'
    if not os.path.exists(f):
        out['missing_lanes'].append(lane); continue
    d = json.load(open(f)); es = d['entries'] if isinstance(d, dict) else d
    st = {e['id']: e.get('status', 'PENDING') for e in es}
    running = [e['id'] for e in es if e.get('status') == 'RUNNING']
    out['running'] += [f'{lane}:{x}' for x in running]
    runnable = []
    for e in es:
        if e.get('status', 'PENDING') != 'PENDING':
            continue
        allow = set(e.get('allow_dependency_status') or DEFAULT_ALLOW)
        deps = e.get('depends') or []
        missing = [x for x in deps if x not in st]
        dead = [x for x in deps if x in st and st[x] not in LIVE and st[x] not in allow]
        if missing or dead:
            out['blocked'].append(f"{lane}:{e['id']} <- missing {missing} / disallowed {[(x, st[x]) for x in dead]}"); continue
        if not all(st[x] in allow for x in deps):
            out['waiting'].append(f"{lane}:{e['id']}"); continue
        reqs = e.get('requires') or []
        if reqs and requirement_check is None:
            out['waiting'].append(f"{lane}:{e['id']} (requires unchecked)"); continue
        verdicts = [requirement_check(r, {x['id']: x for x in es}, cache) for r in reqs]
        bad = [why for v, why in verdicts if v == 'BLOCKED']
        if bad:
            out['blocked'].append(f"{lane}:{e['id']} <- {'; '.join(bad)}")
        elif any(v == 'WAIT' for v, _ in verdicts):
            out['waiting'].append(f"{lane}:{e['id']}")
        else:
            runnable.append(e['id'])
    out['pending_runnable'] += [f'{lane}:{x}' for x in runnable]
    if runnable and not running:
        out['stall'].append(f'{lane}:{runnable[0]}')
samples, errors = [], 0
for _ in range(6):
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10)
        vals = [int(x) for x in r.stdout.split()] if r.returncode == 0 else []
        if vals: samples.append(max(vals))
        else: errors += 1
    except Exception:
        errors += 1
    time.sleep(5)
out['gpu'] = samples
out['gpu_errors'] = errors
out['gpu_max'] = max(samples) if samples else None          # max over 30 s: bursty generation is not idle
out['gpu_mean'] = round(sum(samples) / len(samples), 1) if samples else None
out['utc'] = time.strftime('%H:%M', time.gmtime())
print(json.dumps(out))
