# How well are consonant contrasts realised in GENERATED speech, against the same panel's real recordings? Same signal measures, same fixed windows (CPU).
import json, os, collections, numpy as np, soundfile as sf
H = os.path.expanduser; X = H("~/upb-runtime/exp/nc1/"); RAW = H("~/fable-upb-staging/data/kab_raw/wav/")
def meas(path, c):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1); a, b = int((c - 0.04) * sr), int((c + 0.04) * sr)
    if a < 0 or b > len(x): return None
    z = x[a:b]; S = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2; f = np.fft.rfftfreq(len(z), 1 / sr); k = f < 8000; S, f = S[k], f[k]; m = f >= 500
    return np.array([(f[m] * S[m]).sum() / (S[m].sum() + 1e-12), S[f < 400].sum() / (S.sum() + 1e-12), S[f >= 4000].sum() / (S.sum() + 1e-12)])
def auc(a, b):
    a, b = np.asarray(a), np.asarray(b); r = np.argsort(np.argsort(np.concatenate([a, b]))) + 1; u = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2; v = u / (len(a) * len(b)); return v
def table(arm, model, wavdir, fn):
    out = collections.defaultdict(list)
    for l in open(X + arm + "/gen_zx_tokens.jsonl"):
        r = json.loads(l)
        if r.get("rec") == "token" and r["model"] == model and r.get("status") == "ok" and r.get("centre_s") is not None:
            p = wavdir + fn(r)
            if os.path.exists(p):
                m = meas(p, r["centre_s"])
                if m is not None: out[r["sym"]].append(m)
    return {k: np.array(v) for k, v in out.items()}
pairs = (("s", "z", 1, "voicing: s vs z, share < 400 Hz"), ("s", "ð", 2, "sibilance: s vs ð, share > 4 kHz"), ("z", "ð", 2, "sibilance: z vs ð, share > 4 kHz"), ("k", "q", 0, "place: k vs q, spectral centre"), ("t", "k", 0, "place: t vs k, spectral centre"), ("χ", "ʁ", 1, "voicing: χ vs ʁ, share < 400 Hz"), ("ħ", "ʕ", 1, "voicing: ħ vs ʕ, share < 400 Hz"), ("t", "s", 2, "manner: t vs s, share > 4 kHz"))
R = table("PXZS1", "real_reference", RAW, lambda r: r["file"])
print("signed AUC (0.5 = no separation; the SIGN must match real speech) | real | generated, four seeds")
G = {a: table(a, a, X + a + "/gen_zx/wav/", lambda r: r["file"]) for a in ("PXZS1", "PXZS2", "PXZS3", "PXZS4")}
for a, b, i, nm in pairs:
    if a in R and b in R and min(len(R[a]), len(R[b])) >= 6:
        g = ["%.2f" % auc(G[s][a][:, i], G[s][b][:, i]) if a in G[s] and b in G[s] and min(len(G[s][a]), len(G[s][b])) >= 6 else "n/a" for s in G]
        print("  %-42s n %3d / %3d | real %.2f | generated %s" % (nm, len(R[a]), len(R[b]), auc(R[a][:, i], R[b][:, i]), " ".join(g)))
