# How compositional is the learned encoder map, and how well does the training design support each unseen phone? (CPU, weights + text only)
import torch, os, sys, json, collections, numpy as np
torch.set_num_threads(8); H = os.path.expanduser; sys.path.insert(0, H("~/upb"))
from upbn import encoder as E, phonetics_v2 as v2
R = H("~/fable-upb-staging/regression/upb_native_r9/runs/")
seg_cfg = v2.SegmenterConfig(stress="attach", feature_version=2)
def counts(paths, drop=()):
    c = collections.Counter()
    for p in paths:
        n = 0
        for l in open(H(p)):
            n += 1
            if n > 3000 and "kab" in p: break
            for t in v2.segment_utterance(json.loads(l)["ipa"], seg_cfg):
                k = "".join(ch for ch in t.text if ch not in v2.STRESS)
                if v2._parse_segment(k, 2).bases and k not in drop: c[k] += 1
    return c
C7 = counts(["~/fable-upb-staging/data/r9pool7s/train.jsonl"])
CK = counts(["~/fable-upb-staging/data/r9pool7s/train.jsonl", "~/fable-upb-staging/run/kab1b/kab_train.jsonl"], drop=("zˤ", "sˤ", "zˤː", "sˤː"))
zs = json.load(open(H("~/upb-runtime/exp/zs1/inventory.json")))["summary"]
unseen = collections.Counter()
for L, d in zs.items():
    for cl in ("C_types", "F_types"):
        for t, n in d[cl].items(): unseen[t] += n
def load(arm, weights="ema"):
    ck = torch.load(R + arm + "/train/checkpoint_008000.pt", map_location="cpu", weights_only=False)
    st = {k[4:]: v.float() for k, v in ck["ema"].items() if k.startswith("cpe.")} if weights == "ema" else ck["cpe"]
    full = dict(ck["cpe"]); full.update(st)
    enc = E.build_encoder(ck["cpe_config"], full).eval(); del ck; return enc
def vecs(enc, types):
    out = {}
    with torch.no_grad():
        for t in types:
            try:
                pack = enc.featurize_texts([t], [None], unknown_language="null")
                x = pack["features"][0, 0].double().numpy(); fr = enc.front(pack)[0, 0].double().numpy(); z = enc.forward(pack)[0, 0].double().numpy()
                parts = None
                if enc.arm.startswith("hybrid_v3"):
                    a, b = E.v3.LANES["modifier"]; xx = pack["features"]
                    core = enc.additive(torch.cat([xx[..., :a], xx[..., b:]], dim=-1)); gate = torch.sigmoid(enc.mod_gate(core)) * xx[..., a:b]
                    mod = enc.mod_scale * (gate @ enc.modifier); inter = enc.inter_out(torch.nn.functional.gelu(enc.inter_in(xx), approximate="tanh"))
                    parts = [float(v[0, 0].norm()) for v in (core, mod, inter)]
                out[t] = (x, fr, z, parts)
            except Exception as e:
                out[t] = None
    return out
def loo(V, cnt, which):
    ts = [t for t in cnt if V.get(t)]; X = np.stack([V[t][0] for t in ts]); Y = np.stack([V[t][which] for t in ts]); w = np.sqrt(np.array([cnt[t] for t in ts], float))
    X1 = np.hstack([X, np.ones((len(ts), 1))]); res = []
    for i, t in enumerate(ts):
        m = np.arange(len(ts)) != i; A = X1[m] * w[m, None]; B = Y[m] * w[m, None]
        W = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ B); p = X1[i] @ W; y = Y[i]
        res.append((t, cnt[t], float(p @ y / (np.linalg.norm(p) * np.linalg.norm(y) + 1e-12)), float(np.linalg.norm(p - y) / (np.linalg.norm(y) + 1e-12))))
    return res, X1, w, ts
out = {}
for arm in ("W2-HYBRID", "W2-FLAT"):
    enc = load(arm); print("==", arm, enc.arm)
    V = vecs(enc, set(C7) | set(CK) | set(unseen) | {"q", "zˤ", "sˤ"})
    if enc.arm.startswith("hybrid_v3"):
        tot = sum(C7[t] for t in C7 if V.get(t)); m = lambda j: sum(C7[t] * V[t][3][j] for t in C7 if V.get(t)) / tot
        print("hybrid lanes, token-weighted mean norms: additive core %.2f | modifier %.2f | interaction residual %.2f  (mod_scale %.3f)" % (m(0), m(1), m(2), float(enc.mod_scale)))
        big = sorted(((V[t][3][2] / (V[t][3][0] + 1e-9), t, C7[t]) for t in C7 if V.get(t) and C7[t] >= 50), reverse=True)[:8]
        print("largest interaction / core among trained types:", " ".join("%s %.2f" % (t, r) for r, t, n in big))
    for which, name in ((1, "front (before language and context)"), (2, "encoder output")):
        res, X1, w, ts = loo(V, {t: n for t, n in C7.items() if n >= 30}, which)
        cs = np.array([r[2] for r in res]); er = np.array([r[3] for r in res])
        print("leave-one-type-out ADDITIVE prediction of the", name, ": types", len(res), "cosine median %.3f p10 %.3f | relative error median %.3f p90 %.3f" % (np.median(cs), np.quantile(cs, .1), np.median(er), np.quantile(er, .9)))
        print("   worst predicted:", " ".join("%s %.2f" % (r[0], r[2]) for r in sorted(res, key=lambda r: r[2])[:8]))
        out[arm + "|" + name] = res
    # nearest trained type to each unseen type in encoder-output space
    tr = [t for t in C7 if V.get(t) and C7[t] >= 30]; Z = np.stack([V[t][2] for t in tr]); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    for t in ["zˤ", "sˤ", "q"] + [u for u, _ in unseen.most_common(14)]:
        if V.get(t):
            z = V[t][2] / np.linalg.norm(V[t][2]); s = Z @ z; j = np.argsort(-s)[:2]
            print("   unseen %-4s nearest trained: %s %.3f, %s %.3f" % (t, tr[j[0]], s[j[0]], tr[j[1]], s[j[1]]))
# design support (leverage) of unseen types under the training design, hybrid feature space
enc = load("W2-HYBRID"); V = vecs(enc, set(C7) | set(CK) | set(unseen) | {"q", "zˤ", "sˤ"})
for name, cnt in (("seven languages", C7), ("seven + Kabyle without the held-out pair", CK)):
    ts = [t for t in cnt if V.get(t) and cnt[t] >= 30]; X = np.stack([V[t][0] for t in ts]); w = np.array([cnt[t] for t in ts], float); w /= w.sum()
    act = X.T @ w > 0; G = (X * w[:, None]).T @ X; Gi = np.linalg.inv(G + 1e-4 * np.eye(G.shape[0]))
    hosts = (X > 0).sum(0)
    print("== design:", name, "| types", len(ts), "| active feature values", int(act.sum()), "of", X.shape[1])
    for t in ["zˤ", "sˤ", "q"] + [u for u, _ in unseen.most_common(16)]:
        if not V.get(t): continue
        x = V[t][0]; new = [E.v3.FEATURE_NAMES[i] if hasattr(E.v3, "FEATURE_NAMES") else str(i) for i in np.nonzero((x > 0) & ~act)[0]]
        minhost = int(min(hosts[i] for i in np.nonzero(x > 0)[0])) if (x > 0).any() else 0
        print("   %-4s leverage %8.2f | fewest hosts of any of its feature values %3d | unsupported values: %s%s" % (t, float(x @ Gi @ x), minhost, ",".join(new) or "-", "  [in training]" if t in cnt else ""))
