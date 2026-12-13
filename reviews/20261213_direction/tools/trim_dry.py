# Dry run of the trainer's trim (same rule as train_cpe_distill.trim_edges: 20 ms frames, 5 % of the peak frame RMS, margins 0.10 / 0.15 s) on sampled training targets.
import json, os, sys, collections, numpy as np, soundfile as sf
sys.path.insert(0, os.path.expanduser("~/upb"))
from upbn import phonetics_v2 as P
H = os.path.expanduser; cfg = P.SegmenterConfig()
obs = collections.defaultdict(dict)
for l in open(H("~/upb-runtime/audit/train_tail_obs.jsonl")):
    r = json.loads(l); obs[(r["system"], r["item"].rsplit("#s", 1)[0])][r["measure"]] = r["value"]
def final_class(ipa):
    w = [x for x in ipa.split() if any(P._parse_segment(s).bases for s in P.segment_word(x, cfg))]
    if not w: return "?"
    s = [x for x in P.segment_word(w[-1], cfg) if P._parse_segment(x).bases][-1]
    b = P.BASES.get(P._parse_segment(s).bases[-1], {})
    if "manner" not in b: return "vowel"
    v = b.get("voice", 1); m = b["manner"]
    return ("voiceless " if not v else "voiced ") + ("stop" if m in ("plosive", "stop", "affricate") else "fricative" if "fric" in m else "sonorant")
G = collections.defaultdict(list)
for l in open(H("~/upb-runtime/audit/train_tail_manifest.jsonl")):
    r = json.loads(l); x, sr = sf.read(r["audio"], dtype="float32", always_2d=True); x = x.mean(1)
    hop = int(0.02 * sr); n = len(x) // hop
    e = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)); thr = max(float(e.max()) * 0.05, 1e-4)
    act = np.nonzero(e > thr)[0]
    if not len(act): continue
    end_fr = min(n, act[-1] + 1 + int(0.15 / 0.02)); start_fr = max(0, act[0] - int(0.10 / 0.02))
    floor = float(np.sort(e)[: max(1, n // 10)].mean()) + 1e-7
    tail = e[end_fr:]; lead = e[:start_fr]
    ev = lambda z: int((z > max(4 * floor, 0.01 * e.max())).sum())          # frames clearly above the noise floor yet below the trim threshold
    o = obs.get((r["system"], r["item"]), {})
    stit_end = (o.get("duration_s") or n * 0.02) - (o.get("trail_s_est") or 0)
    G[(r["system"].split("_")[0], final_class(r["ipa"]))].append(dict(trail_removed=(n - end_fr) * 0.02, lead_removed=start_fr * 0.02, tail_events=ev(tail), lead_events=ev(lead),
        cut_before_stit_end=stit_end - end_fr * 0.02, lang=r["lang"]))
print("group | n | trailing removed mean s | clips with >=2 above-floor frames in the REMOVED tail | same in the removed LEAD (control) | clips where the cut is > 0.05 s BEFORE STIT's speech end")
tot = collections.defaultdict(list)
for k, v in G.items(): tot[("ALL", k[1])] += v
for k, v in sorted({**G, **tot}.items()):
    n = len(v); print(k, n, "%.2f" % np.mean([a["trail_removed"] for a in v]), "%d (%.0f%%)" % (sum(a["tail_events"] >= 2 for a in v), 100 * np.mean([a["tail_events"] >= 2 for a in v])),
        "%d (%.0f%%)" % (sum(a["lead_events"] >= 2 for a in v), 100 * np.mean([a["lead_events"] >= 2 for a in v])), sum(a["cut_before_stit_end"] > 0.05 for a in v))
