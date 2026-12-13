# Where is the emphatic mark realised: on the consonant or on the following vowel? Signal measures on existing audio (CPU).
import json, os, sys, glob, collections, numpy as np, soundfile as sf
H = os.path.expanduser; X = H("~/upb-runtime/exp/nc1/")
def spec_centroid(x, sr, lo, hi):
    if len(x) < 256: return None
    w = np.hanning(len(x)); S = np.abs(np.fft.rfft(x * w)) ** 2; f = np.fft.rfftfreq(len(x), 1 / sr); m = (f >= lo) & (f < hi)
    return float((f[m] * S[m]).sum() / (S[m].sum() + 1e-12)) if S[m].sum() > 0 else None
def find_wav(arm, row):
    for base in (X + arm + "/gen_zx/wav/", X + arm + "/gen_zx/"):
        p = base + row["file"]
        if os.path.exists(p): return p
    g = glob.glob(X + arm + "/gen_zx/**/" + row["file"], recursive=True)
    return g[0] if g else None
def measures(path, win):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1); a, b = int(win[0] * 0.02 * sr), int((win[1] + 1) * 0.02 * sr)
    c = x[a:b]; v = x[b:b + int(0.08 * sr)]
    return spec_centroid(c, sr, 1000, 10000), spec_centroid(v, sr, 500, 3000)
def load(arm, model=None, syms=("zˤ", "z")):
    out = {}
    try: rows = [json.loads(l) for l in open(X + arm + "/id_zx.jsonl")]
    except Exception as e: return out
    for r in rows:
        if r["sym"] in syms and r.get("window") and r.get("probe_status") == "ok" and (model is None or r["model"] == model):
            out[(r["model"], r["sym"], r["filename"], r["j"], r["file"])] = r
    return out
def stats(a, b, name):
    a = np.array([x for x in a if x is not None], float); b = np.array([x for x in b if x is not None], float)
    if len(a) < 5 or len(b) < 5: print("   ", name, "too few", len(a), len(b)); return
    d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-9)
    print("    %-38s n %3d / %3d | means %6.0f / %6.0f Hz | standardised difference %+.2f" % (name, len(a), len(b), a.mean(), b.mean(), d))
def tab(arm, syms):
    out = {}
    for k, r in load(arm, None, syms).items():
        p = X + arm + "/gen_zx/wav/" + r["file"]
        if os.path.exists(p): out[(r["sym"], r["filename"], r["j"])] = measures(p, r["window"])
    return out
for seed in ("PXZS1", "PXZS2", "PXZS3", "PXZS4"):
    A = tab(seed, ("zˤ", "z", "ð", "ðˤ")); B = tab(seed + "-M000", ("zˤ",)); print("==", seed, "tokens", len(A), "strength-0 tokens", len(B))
    for idx, nm in ((0, "CONSONANT window, centroid 1-10 kHz"), (1, "FOLLOWING 80 ms, centroid 0.5-3 kHz")):
        g = lambda sym: [v[idx] for k, v in A.items() if k[0] == sym]
        stats(g("ðˤ"), g("ð"), "trained pair ðˤ vs ð | " + nm[:9]); stats(g("zˤ"), g("z"), "held-out zˤ vs plain-z twins | " + nm[:9])
        common = [k for k in A if k[0] == "zˤ" and k in B and A[k][idx] is not None and B[k][idx] is not None]
        d = np.array([A[k][idx] - B[k][idx] for k in common])
        if len(d) > 5:
            rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            print("    %-38s paired n %3d | strength 1 minus strength 0: %+6.0f Hz [%+.0f, %+.0f] | %s" % ("held-out zˤ, same items", len(d), d.mean(), np.quantile(bs, .025), np.quantile(bs, .975), nm))
