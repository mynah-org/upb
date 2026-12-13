import torch, os, sys, json, collections, numpy as np
torch.set_num_threads(8); H = os.path.expanduser; sys.path.insert(0, H("~/upb"))
from upbn import encoder as E, phonetics_v2 as v2
seg_cfg = v2.SegmenterConfig(stress="attach", feature_version=2)
def types(path, cap):
    c = collections.Counter(); n = 0
    for l in open(H(path)):
        n += 1
        if n > cap: break
        for t in v2.segment_utterance(json.loads(l)["ipa"], seg_cfg):
            k = "".join(ch for ch in t.text if ch not in v2.STRESS)
            if v2._parse_segment(k, 2).bases: c[k] += 1
    return c
def enc_of(path, ema=True):
    ck = torch.load(H(path), map_location="cpu", weights_only=False); st = dict(ck["cpe"])
    if ema and ck.get("ema"): st.update({k[4:]: v.float() for k, v in ck["ema"].items() if k.startswith("cpe.")})
    e = E.build_encoder(ck["cpe_config"], st).eval(); del ck; return e
def table(enc, ts):
    V = {}
    with torch.no_grad():
        for t in ts:
            try:
                p = enc.featurize_texts([t], [None], unknown_language="null"); V[t] = (p["features"][0, 0].numpy().copy(), enc.forward(p)[0, 0].double().numpy())
            except Exception: pass
    return V
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
R = "~/fable-upb-staging/regression/upb_native_r9/runs/"
C7 = types("~/fable-upb-staging/data/r9pool7s/train.jsonl", 10**9); CK = types("~/fable-upb-staging/run/kab1b/kab_train.jsonl", 3000)
for name, path, cnt in (("G1 hybrid", R + "W2-HYBRID/train/checkpoint_008000.pt", C7), ("flat parent", R + "W2-FLAT/train/checkpoint_008000.pt", C7)):
    enc = enc_of(path); ts = [t for t, n in cnt.items() if n >= 30]; V = table(enc, ts); ks = list(V)
    d1 = []; d2 = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            h = int((np.abs(V[a][0] - V[b][0]) > 0).sum())
            if h <= 2: d1.append((cos(V[a][1], V[b][1]), a, b))
            elif h <= 4: d2.append(cos(V[a][1], V[b][1]))
    c1 = np.array([x[0] for x in d1])
    print("==", name, "| pairs differing in one feature value (two bits):", len(d1), "cosine median %.3f p10 %.3f p90 %.3f | pairs differing in two: median %.3f" % (np.median(c1), np.quantile(c1, .1), np.quantile(c1, .9), np.median(d2)))
    print("   closest one-feature pairs:", " ".join("%s~%s %.3f" % (a, b, c) for c, a, b in sorted(d1, reverse=True)[:8]))
    for a, b in (("s", "z"), ("t", "d"), ("k", "ɡ"), ("i", "u"), ("p", "b"), ("f", "v")):
        if a in V and b in V: print("   %s~%s %.3f" % (a, b, cos(V[a][1], V[b][1])), end="")
    print()
enc = enc_of("~/upb-runtime/exp/nc1/PXZS1/train/checkpoint_002000.pt", ema=False)
cnt = C7 + collections.Counter({k: v for k, v in CK.items() if k not in ("zˤ", "sˤ", "zˤː", "sˤː")}); ts = [t for t, n in cnt.items() if n >= 30]; V = table(enc, set(ts) | {"zˤ", "sˤ"})
print("== block C1 encoder (PXZS1, raw): nearest TRAINED types to each held-out phone, and the base")
for t in ("zˤ", "sˤ"):
    s = sorted(((cos(V[t][1], V[u][1]), u, cnt[u]) for u in ts), reverse=True)[:8]
    print("  ", t, "->", " ".join("%s %.3f (n=%d)" % (u, c, n) for c, u, n in s), "| base", t[0], "%.3f" % cos(V[t][1], V[t[0]][1]))
print("   trained emphatics present:", " ".join("%s:%d" % (u, cnt[u]) for u in ts if "ˤ" in u))
