import json, os, shlex
X = os.path.expanduser("~/upb-runtime/exp/nc1")
q = json.load(open(os.path.expanduser("~/upb-runtime/queues/standalone.json")))
n = bad = 0
for e in q:
    if e.get("status") not in ("PENDING", "BLOCKED") or not e["id"].startswith(("SA-ema-", "SA-n2-", "SA-mix-", "SA-c1-", "SA-probe-", "SA-e1-")): continue
    t = shlex.split(e["command"]); i = next(k for k, x in enumerate(t) if x.endswith("/run.sh")); step, a = t[i + 1], t[i + 3:]
    if step in ("gen", "read", "gen-lang"): d = f"{X}/{a[0]}/gen_{a[2]}"
    elif step == "preserve": d = f"{X}/{a[0]}/gen_pv"
    elif step == "train": d = f"{X}/{a[0]}/train"
    elif step == "modscale": d = f"{X}/{a[0]}/chimera.pt"
    else: continue
    n += 1
    if os.path.exists(d): bad += 1; print("  EXISTS BEFORE ITS ENTRY:", e["id"], d.replace(os.path.expanduser("~"), "~"), sorted(os.listdir(d))[:4] if os.path.isdir(d) else "")
print(os.uname().nodename, "pending entries with an output path:", n, "| output already present:", bad)
