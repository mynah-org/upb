#!/usr/bin/env python3
"""GPU-hour guard for standalone work: the campaign's guard (experiments/r9/v3/budget_guard.py, unchanged) fed with
BOTH kinds of queue on BOTH machines — campaign lanes and standalone queues — and the owner's authorisation file.

usage: budget.py STAGE_ESTIMATE_H OUT.json          exit 0 = the stage fits under the ceiling; anything else = refuse
Environment (config/local.env): UPB_RUNTIME, UPB_CAMPAIGN_QUEUE (this machine's campaign lane), UPB_PEER_CAMPAIGN_SNAPSHOT
(the peer lane's synchronised copy, with snapshot_at.txt beside it), UPB_PEER_SSH (ssh name of the peer; its standalone
queue is fetched now), UPB_BUDGET_CEILING (the owner's authorisation file; never written by this tool).
Fail closed: the ceiling on the command line is 0, so without a valid authorisation file nothing fits; a peer whose
standalone queue cannot be fetched or read, a MISSING or unreadable local queue (campaign or standalone), a queue
that is not a JSON list, a missing snapshot time, and an estimate that is negative or not finite all refuse. Counted: every entry whose
id starts with R10 (campaign) or SA (standalone), wall time as GPU time (an upper bound: CPU steps count too). A
standalone queue (local or the peer's) holding an entry whose id does not start with SA- is refused: it would run
uncounted."""
import importlib.util
import json
import math
import os
import subprocess
import sys
import time


def check_fresh(out, started_at):
    """Refuse to let a stale OUT file pose as a fresh reading (2026-12-29 incident: wrong argv order
    failed silently under `2>/dev/null` and an old output file was quoted as current budget)."""
    try:
        mtime = os.path.getmtime(out)
    except OSError:
        raise SystemExit(f"refused: budget output {out} was not written by this run (missing)")
    if mtime < started_at - 5:
        raise SystemExit(f"refused: budget output {out} predates this run (stale file, not a fresh reading)")


def uncounted(entries, where):
    """The guard counts entries by id prefix. A standalone entry under another name would run uncounted: refuse."""
    bad = [str(e.get("id")) if isinstance(e, dict) else repr(e)[:40] for e in entries if not (isinstance(e, dict) and str(e.get("id", "")).startswith("SA-"))]
    if bad:
        raise SystemExit(f"refused: {where} holds entries whose id does not start with SA- (their GPU time would not be counted): {bad[:5]}")


def parse_queue(text, where):
    """A queue is a JSON list of entries; anything else (an error page, an empty answer, an object) is refused."""
    try:
        entries = json.loads(text)
    except Exception as exc:
        raise SystemExit(f"refused: {where} is not readable JSON ({type(exc).__name__})")
    if not isinstance(entries, list):
        raise SystemExit(f"refused: {where} is not a list of entries")
    return entries


def read_queue(path):
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as exc:
        raise SystemExit(f"refused: the queue {path} is not readable ({type(exc).__name__}): its hours would be counted as zero")
    return parse_queue(text, f"the queue {path}")


def main(a):
    _t0 = time.time()
    est, out = float(a[0]), a[1]
    if not (math.isfinite(est) and est >= 0):                 # a negative or non-finite estimate would lower or disable the test
        raise SystemExit(f"refused: the stage estimate {a[0]!r} is not a finite number >= 0")
    env = os.environ
    rt = env["UPB_RUNTIME"]
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("budget_guard", os.path.join(os.path.dirname(here), "experiments", "r9", "v3", "budget_guard.py"))
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    work = os.path.join(rt, "guard"); os.makedirs(os.path.join(work, "peer"), exist_ok=True)
    local = []
    for q in (env["UPB_CAMPAIGN_QUEUE"], os.path.join(rt, "queues", "standalone.json")):
        entries = read_queue(q)                               # BOTH local histories must be readable lists: a missing one is not "no hours"
        if q != env["UPB_CAMPAIGN_QUEUE"]:
            uncounted(entries, q)
        local += entries
    merged = os.path.join(work, "local_merged.json")
    json.dump(local, open(merged + ".tmp", "w")); os.replace(merged + ".tmp", merged)
    peer_sa = os.path.join(work, "peer", "standalone.json")
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", env["UPB_PEER_SSH"], "cat ~/upb-runtime/queues/standalone.json"],            # no fallback: an unreadable peer history is not an empty one
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"refused: the peer's standalone queue cannot be fetched ({r.stderr.strip()[:200]})")
    uncounted(parse_queue(r.stdout, "the peer's standalone queue"), "the peer's standalone queue")      # must be a queue, not an error page
    open(peer_sa + ".tmp", "w").write(r.stdout); os.replace(peer_sa + ".tmp", peer_sa)
    open(os.path.join(work, "peer", "snapshot_at.txt"), "w").write(f"{time.time():.0f}\n")
    rc = g.main([out, "0", str(est), "R10,SA", merged, env["UPB_PEER_CAMPAIGN_SNAPSHOT"], peer_sa], ceiling_file=env["UPB_BUDGET_CEILING"])
    check_fresh(out, _t0)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
