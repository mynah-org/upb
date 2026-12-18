#!/usr/bin/env python3
"""Bounded extra checks (read-only): TRIM PV caps assignment, failed-entry details,
stray SEQDIST-S11 dir on dgx2, smoke/FROM-PEER config replay fields.

Usage: cpu.sh check_extra.py WORKER
"""
import json
import os
import sys

worker = sys.argv[1]
ROOT = os.path.expanduser("~/upb-runtime/exp/nc1")


def caps_of(rec_path):
    """Count at_cap items overall and per language from a recognition.json."""
    try:
        with open(rec_path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception as e:
        return f"UNREADABLE {e}"
    # find item lists generically
    hits = []

    def walk(o):
        if isinstance(o, dict):
            if "at_cap" in o:
                hits.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(d)
    if not hits:
        return "no at_cap items found; top keys=" + ",".join(sorted(d)[:12]) if isinstance(d, dict) else "?"
    total = sum(1 for h in hits if h.get("at_cap") is True)
    by_lang = {}
    for h in hits:
        lang = h.get("language") or h.get("lang") or "?"
        by_lang.setdefault(lang, [0, 0])
        by_lang[lang][1] += 1
        if h.get("at_cap") is True:
            by_lang[lang][0] += 1
    return f"items={len(hits)} at_cap_total={total} by_lang(cap/total)={dict(sorted(by_lang.items()))}"


for arm in ("TRIM-S11PV500-EMA", "TRIM-S23PV500-EMA"):
    p = os.path.join(ROOT, arm, f"{arm}_preserve", "recognition.json")
    print(f"CAPS {worker} {arm}: {caps_of(p)}")

# failed queue entries detail
qpath = os.path.expanduser("~/upb-runtime/queues/standalone.json")
with open(qpath, encoding="utf-8") as f:
    q = json.load(f)
entries = q.get("entries", q) if isinstance(q, dict) else q
for e in entries:
    if e.get("id") in ("SA-E1-DGX-SEQREP23C-TRAIN", "SA-E1-DGX2-SEQDISTZ23-TRAIN"):
        keys = {k: e[k] for k in ("id", "status", "error", "rc", "exit_code", "recorded_at", "finished_at") if k in e}
        print(f"FAILEDENTRY {worker}: {json.dumps(keys, default=str)[:400]}")

# stray dirs of interest
for name in ("SEQDIST-S11", "SEQDISTZ-S11", "SEQREP-S23C"):
    d = os.path.join(ROOT, name)
    if os.path.isdir(d):
        sub = []
        for dp, _dn, fn in os.walk(d):
            for x in fn:
                if x.endswith(".pt") or x == "config.json" or x == "results.json":
                    sub.append(os.path.relpath(os.path.join(dp, x), d))
        print(f"DIR {worker} {name}: exists; files(pt/config/results)={sorted(sub)[:12]}")
    else:
        print(f"DIR {worker} {name}: absent")

# smoke + FROM-PEER configs: replay fields only
print(f"--- extra configs on {worker} ---")
extra = []
for dp, _dn, fn in os.walk(ROOT):
    rel = os.path.relpath(dp, ROOT)
    parts = rel.split(os.sep)
    if "config.json" in fn and (
        (parts[0] == "_smoke") or parts[0] == "FROM-PEER"
    ):
        extra.append(os.path.join(dp, "config.json"))
for p in sorted(extra):
    arm = os.path.relpath(os.path.dirname(os.path.dirname(p)), ROOT)
    try:
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
    except Exception as e:
        print(f"EXTRA {worker} {arm}: UNPARSEABLE {e}")
        continue
    print(
        f"EXTRA {worker} {arm} mtime={os.stat(p).st_mtime:.0f} "
        f"replay={c.get('replay_manifest','')} rl={c.get('replay_languages','')} "
        f"rows={c.get('replay_rows','')} by_lang={sorted((c.get('replay_rows_by_language') or {}).keys())} "
        f"steps={c.get('steps','')}"
    )
