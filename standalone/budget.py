#!/usr/bin/env python3
"""GPU-hour guard for standalone work: the campaign's guard (experiments/r9/v3/budget_guard.py, unchanged) fed with
BOTH kinds of queue on BOTH machines — campaign lanes and standalone queues — and the owner's authorisation file.

usage: budget.py STAGE_ESTIMATE_H OUT.json          exit 0 = the stage fits under the ceiling; anything else = refuse
Environment (config/local.env): UPB_RUNTIME, UPB_CAMPAIGN_QUEUE (this machine's campaign lane), UPB_PEER_CAMPAIGN_SNAPSHOT
(the peer lane's synchronised copy, with snapshot_at.txt beside it), UPB_PEER_SSH (ssh name of the peer; its standalone
queue is fetched now), UPB_BUDGET_CEILING (the owner's authorisation file; never written by this tool).
Fail closed: the ceiling on the command line is 0, so without a valid authorisation file nothing fits; a peer whose
standalone queue cannot be fetched, an unreadable queue or a missing snapshot time refuses. Counted: every entry whose
id starts with R10 (campaign) or SA (standalone), wall time as GPU time (an upper bound: CPU steps count too). A
standalone queue (local or the peer's) holding an entry whose id does not start with SA- is refused: it would run
uncounted."""
import importlib.util
import json
import os
import subprocess
import sys
import time


def uncounted(entries, where):
    """The guard counts entries by id prefix. A standalone entry under another name would run uncounted: refuse."""
    bad = [str(e.get("id")) if isinstance(e, dict) else repr(e)[:40] for e in entries if not (isinstance(e, dict) and str(e.get("id", "")).startswith("SA-"))]
    if bad:
        raise SystemExit(f"refused: {where} holds entries whose id does not start with SA- (their GPU time would not be counted): {bad[:5]}")


def main(a):
    est, out = float(a[0]), a[1]
    env = os.environ
    rt = env["UPB_RUNTIME"]
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("budget_guard", os.path.join(os.path.dirname(here), "experiments", "r9", "v3", "budget_guard.py"))
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    work = os.path.join(rt, "guard"); os.makedirs(os.path.join(work, "peer"), exist_ok=True)
    local = []
    for q in (env["UPB_CAMPAIGN_QUEUE"], os.path.join(rt, "queues", "standalone.json")):
        if os.path.exists(q):
            entries = json.load(open(q))
            if q != env["UPB_CAMPAIGN_QUEUE"]:
                uncounted(entries, q)
            local += entries
        elif q == env["UPB_CAMPAIGN_QUEUE"]:
            raise SystemExit(f"refused: the campaign queue {q} is not readable")
    merged = os.path.join(work, "local_merged.json")
    json.dump(local, open(merged + ".tmp", "w")); os.replace(merged + ".tmp", merged)
    peer_sa = os.path.join(work, "peer", "standalone.json")
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", env["UPB_PEER_SSH"], "cat ~/upb-runtime/queues/standalone.json 2>/dev/null || echo '[]'"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"refused: the peer's standalone queue cannot be fetched ({r.stderr.strip()[:200]})")
    uncounted(json.loads(r.stdout), "the peer's standalone queue")      # must be a queue, not an error page
    open(peer_sa + ".tmp", "w").write(r.stdout); os.replace(peer_sa + ".tmp", peer_sa)
    open(os.path.join(work, "peer", "snapshot_at.txt"), "w").write(f"{time.time():.0f}\n")
    return g.main([out, "0", str(est), "R10,SA", merged, env["UPB_PEER_CAMPAIGN_SNAPSHOT"], peer_sa], ceiling_file=env["UPB_BUDGET_CEILING"])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
