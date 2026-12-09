"""Do the African labels parse cleanly with the UPB feature segmenter (v1 and v2)? Old vs relabelled, per language:
unknown characters, segments with no base, distinct segments. usage: upb_check.py OLD_MANIFEST NEW_MANIFEST"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import upb_phonetics as U
LANGS = {"zu", "xh", "sn", "yo", "ha", "lg", "rw", "sw", "am"}
cfg = U.SegmenterConfig()
def scan(path):
    st = collections.defaultdict(lambda: {"segs": 0, "unk_v1": collections.Counter(), "unk_v2": collections.Counter(), "nobase": collections.Counter(), "inv": set()})
    seen = set()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); p = r["path"]
        if p in seen: continue
        seen.add(p); parts = p.split("/data/")
        L = parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else None
        if L not in LANGS: continue
        s = st[L]
        for t in U.segment_utterance(r["transcript"], cfg):
            seg = t.text; s["segs"] += 1; s["inv"].add(seg)
            a, b = U._parse_segment(seg, 1), U._parse_segment(seg, 2)
            for c in a.unknown: s["unk_v1"][c] += 1
            for c in b.unknown: s["unk_v2"][c] += 1
            if not b.bases and "_punct" not in b.flags and not b.tones: s["nobase"][seg] += 1
    return st
old, new = scan(sys.argv[1]), scan(sys.argv[2])
for L in sorted(LANGS):
    o, n = old[L], new[L]
    f = lambda s: f"segs {s['segs']} inv {len(s['inv'])} unk_v1 {sum(s['unk_v1'].values())} {s['unk_v1'].most_common(5)} unk_v2 {sum(s['unk_v2'].values())} {s['unk_v2'].most_common(5)} nobase {s['nobase'].most_common(4)}"
    print(L, "OLD", f(o)); print(L, "NEW", f(n))
