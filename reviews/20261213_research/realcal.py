# Calibration of the signal measures on REAL speech (emphatic against plain sibilant), same fixed windows as for generated audio. CPU.
import json, os, numpy as np, soundfile as sf
H = os.path.expanduser; X = H("~/upb-runtime/exp/nc1/"); RAW = H("~/fable-upb-staging/data/kab_raw/wav/")
def meas(path, centre_s):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1); c0 = int((centre_s - 0.05) * sr); c1 = int((centre_s + 0.05) * sr); v1 = int((centre_s + 0.13) * sr)
    if c0 < 0 or v1 > len(x): return None
    def sp(z):
        S = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2; f = np.fft.rfftfreq(len(z), 1 / sr); k = f < 8000; return S[k], f[k]
    S, f = sp(x[c0:c1]); m = f >= 1000; cog = (f[m] * S[m]).sum() / (S[m].sum() + 1e-12); sib = S[f >= 4000].sum() / (S.sum() + 1e-12); voi = S[f < 400].sum() / (S.sum() + 1e-12)
    S2, f2 = sp(x[c1:v1]); m2 = (f2 >= 500) & (f2 < 3000); vc = (f2[m2] * S2[m2]).sum() / (S2[m2].sum() + 1e-12)
    return np.array([cog, vc, sib, voi])
def tokens(arm, model, wavdir):
    out = {"zˤ": [], "z": [], "sˤ": [], "s": []}
    for l in open(X + arm + "/gen_zx_tokens.jsonl"):
        r = json.loads(l)
        if r.get("rec") == "token" and r["model"] == model and r["sym"] in out and r.get("status") == "ok" and r.get("centre_s") is not None:
            p = wavdir + r["file"]
            if os.path.exists(p):
                m = meas(p, r["centre_s"])
                if m is not None: out[r["sym"]].append(m)
    return {k: np.array(v) for k, v in out.items() if len(v)}
names = ["consonant centre 1-8 kHz (Hz)", "following 80 ms centre 0.5-3 kHz (Hz)", "consonant share > 4 kHz", "consonant share < 400 Hz"]
def report(T, label):
    print("==", label, {k: len(v) for k, v in T.items()})
    for a, b in (("zˤ", "z"), ("sˤ", "s")):
        if a in T and b in T and len(T[a]) > 4 and len(T[b]) > 4:
            for i, nm in enumerate(names):
                x, y = T[a][:, i], T[b][:, i]; d = (x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2 + 1e-12)
                fmt = "%7.0f / %7.0f" if i < 2 else "%7.3f / %7.3f"
                print(("   %s vs %s | %-38s " + fmt + " | difference %+.2f sd") % (a, b, nm, x.mean(), y.mean(), d))
report(tokens("PXZS1", "real_reference", RAW), "REAL recordings (emphatic against plain, different sentences)")
for arm in ("PXZS1-M000", "PXZS1", "PXZS4-M000", "PXZS4"):
    T = tokens(arm, arm.split("-")[0], X + arm + "/gen_zx/wav/")
    print("==", arm, "held-out zˤ tokens", len(T.get("zˤ", [])), "| " + " | ".join("%s %.3f" % (nm.split(" (")[0][:22], T["zˤ"][:, i].mean()) for i, nm in enumerate(names)) if "zˤ" in T else "none")
    if "z" in T: print("      generated plain z twins", len(T["z"]), "| " + " | ".join("%.3f" % T["z"][:, i].mean() for i in range(4)))
