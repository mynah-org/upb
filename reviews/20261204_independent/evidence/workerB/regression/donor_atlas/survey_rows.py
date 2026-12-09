"""Survey of the Mixed23 manifest: per language, source family, speaker-id availability (CPU, text only)."""
import json, re, sys, collections
M = sys.argv[1]
def lang_of(r):
    p = r["path"]; m = re.search(r"/data/([a-z]{2,3})(?:\.[a-z0-9_]+)?/", p) or re.search(r"/mls_([a-z]{2})", p)
    return r.get("lang") or (m.group(1) if m else None)
def fam(p):
    if "/mls_" in p: return "mls"
    if "common_voice" in p: return "cv"
    if "/pilot_xhsn/" in p: return "pilot_fleurs"
    return "/".join(p.split("/")[4:7])
S = collections.defaultdict(lambda: collections.Counter()); SID = collections.defaultdict(set); EX = {}
for l in open(M):
    r = json.loads(l); lg = lang_of(r); f = fam(r["path"]); S[lg][f] += 1; EX.setdefault((lg, f), r["path"])
    if "sid" in r: SID[lg].add(r["sid"])
for lg in sorted(S, key=str):
    print(lg, dict(S[lg]), "sid:", len(SID[lg]) if lg in SID else "-", [EX[(lg, f)] for f in S[lg]][:2])
