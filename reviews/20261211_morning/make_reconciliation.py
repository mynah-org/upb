#!/usr/bin/env python3
"""Status report of EVERY finding of the audit ledger (generated; the ledger stays the source of truth).
usage: make_reconciliation.py AUDIT_LEDGER.json OUT.md"""
import collections
import json
import sys

L = json.load(open(sys.argv[1], encoding="utf-8"))
F = L["findings"]
SEV = {"BLOCKER": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
DEPLOY = {"W2_DEPLOY": "worker revision 3 of the queue tools: NOT deployed (stage W2_DEPLOY blocked)"}


def impact(f):
    c, st, d = f["class"], f["status"], (f["description"] + " " + f.get("verification", "")).lower()
    out = []
    if c.startswith("trainer"):
        out.append("future training")
        if f["source"].startswith("Neon training review") or "revision 2" in d or "revision-2" in d:
            out.append("historical results trained with revision 2")
    if c in ("readout", "experiment", "telemetry"):
        out.append("current evaluations / how results are read")
    if c in ("queue / ops", "process", "documentation"):
        out.append("infrastructure only")
    if c == "check":
        out.append("gates and verification (not a model result by itself)")
    return ", ".join(out) or "infrastructure only"


def short(s, n=330):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


by = collections.Counter(f["status"] for f in F)
open_ = [f for f in F if f["status"] not in ("VERIFIED", "REJECTED")]
open_.sort(key=lambda f: (SEV.get(f["severity"], 9), f["status"], f["id"]))
o = ["# Audit ledger reconciliation — 2026-12-11", "",
     f"Generated from `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json` ({len(F)} findings; repository commit {L['final_revision']['repo_commit']}). The ledger is the source of truth; nothing is closed here. "
     "PATCHED means a correction exists; it is VERIFIED only with a regression test, a mutation test or execution evidence on the final revision.", "",
     "## 1. Counts", "", "| status | findings |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(by.items())] + ["",
     "| unresolved (not VERIFIED, not REJECTED) by severity | BLOCKER | HIGH | MEDIUM | LOW |", "|---|---|---|---|---|"]
for st in ("PATCHED", "CONFIRMED", "DEFERRED", "OPEN"):
    row = [sum(1 for f in open_ if f["status"] == st and f["severity"] == s) for s in ("BLOCKER", "HIGH", "MEDIUM", "LOW")]
    if sum(row):
        o.append(f"| {st} | " + " | ".join(map(str, row)) + " |")
o += ["", "Deployment: the trainer revisions 3 (pinned digest `3195989e…`), 4 (`b007b630…`) and 5 (`473ee7de…`) are deployed side by side on the workers; the corrected gate / readout tools were installed on both workers "
      "on 2026-12-10 20:50 UTC; the queue-worker revision 3 (stage W2_DEPLOY) is NOT deployed; the workers still hold the 218-finding ledger of commit 91c665b (their stage gates are unaffected by the later entries, "
      "which concern readout tools, analysis and the undeployed worker).", "",
      "## 2. Unresolved findings (every one)", "",
      "| id | sev | status | class | blocks | affects | finding | mitigation / what remains |", "|---|---|---|---|---|---|---|---|"]
for f in open_:
    rem = f.get("mitigation") or ""
    rem = (short(rem, 200) + " — " if rem else "") + ("remains: verification on the final revision (test / mutation / execution evidence)" if f["status"] == "PATCHED" else
                                                      "remains: correction" if f["status"] == "CONFIRMED" else "deferred: " + short(f.get("rationale") or f.get("verification"), 160))
    dep = "; ".join(DEPLOY.get(b, b) for b in f.get("blocks") or []) or "-"
    o.append(f"| {f['id']} | {f['severity']} | {f['status']} | {f['class']} | {short(dep, 90)} | {impact(f)} | {short(f['description'], 260)} | {rem} |")
o += ["", "## 3. All findings (id, severity, status)", ""]
grp = collections.defaultdict(list)
for f in F:
    grp[f["source"]].append(f)
for src, fs in grp.items():
    o.append(f"**{src}** ({len(fs)}): " + ", ".join(f"{f['id']} {f['severity'][0]}/{f['status']}" for f in fs))
    o.append("")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(o) + "\n")
print(len(F), "findings;", len(open_), "unresolved")
