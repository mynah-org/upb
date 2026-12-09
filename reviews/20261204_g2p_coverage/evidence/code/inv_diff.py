import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import upb_phonetics as U
cfg = U.SegmenterConfig(); LANGS = {"zu","xh","sn","yo","ha","lg","rw","sw","am"}
def inv(path):
    c = collections.defaultdict(collections.Counter); seen = set()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); p = r["path"]
        if p in seen: continue
        seen.add(p); parts = p.split("/data/"); L = parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else None
        if L in LANGS:
            for t in U.segment_utterance(r["transcript"], cfg): c[L][t.text.replace("ˈ","").replace("ˌ","")] += 1
    return c
o, n = inv(sys.argv[1]), inv(sys.argv[2])
for L in sorted(LANGS):
    add = {k: v for k, v in n[L].items() if k not in o[L]}; gone = {k: v for k, v in o[L].items() if k not in n[L]}
    print(L, "NEW-ONLY", sorted(add.items(), key=lambda x: -x[1])[:12], "| OLD-ONLY", sorted(gone.items(), key=lambda x: -x[1])[:12])
