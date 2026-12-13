import json, os, collections, numpy as np, soundfile as sf
H = os.path.expanduser; X = H("~/upb-runtime/exp/nc1/")
def meas(path, c):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1); c1 = int((c + 0.05) * sr); v1 = int((c + 0.13) * sr); c0 = int((c - 0.05) * sr)
    if c0 < 0 or v1 > len(x): return None
    def sp(z):
        S = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2; f = np.fft.rfftfreq(len(z), 1 / sr); k = f < 8000; return S[k], f[k]
    S, f = sp(x[c0:c1]); sib = S[f >= 4000].sum() / (S.sum() + 1e-12)
    S2, f2 = sp(x[c1:v1]); m2 = (f2 >= 500) & (f2 < 3000); return np.array([(f2[m2] * S2[m2]).sum() / (S2[m2].sum() + 1e-12), sib])
print("following-vowel spectral centre (Hz) | consonant share above 4 kHz ; REAL: zˤ 874 / z 1117")
for arm in ("PFZS1", "PFZS2", "PFZS3", "PFZS4", "PXZS1", "PXZS4", "PYZS1"):
    fn = X + arm + "/gen_zx_tokens.jsonl"
    if not os.path.exists(fn): print(arm, "no token export here"); continue
    T = collections.defaultdict(list)
    for l in open(fn):
        r = json.loads(l)
        if r.get("rec") == "token" and r["model"] == arm and r.get("status") == "ok" and r.get("centre_s") is not None and r["sym"] in ("zˤ", "z", "ðˤ", "ð", "tˤ", "t"):
            p = X + arm + "/gen_zx/wav/" + r["file"]
            if os.path.exists(p):
                m = meas(p, r["centre_s"])
                if m is not None: T[r["sym"]].append(m)
    T = {k: np.array(v) for k, v in T.items()}
    print("  %-6s" % arm, " | ".join("%s n=%d %4.0f Hz, %.2f" % (k, len(T[k]), T[k][:, 0].mean(), T[k][:, 1].mean()) for k in ("zˤ", "z", "ðˤ", "ð", "tˤ", "t") if k in T))
