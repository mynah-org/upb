# Dose-response of the emphatic modifier on a held-out host: targeted property against base properties (CPU, existing audio).
import json, os, sys, numpy as np, soundfile as sf
H = os.path.expanduser; X = H("~/upb-runtime/exp/nc1/")
def meas(path, win):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1); a, b = int(win[0] * 0.02 * sr), int((win[1] + 1) * 0.02 * sr)
    c = x[a:b]; v = x[b:b + int(0.08 * sr)]
    if len(c) < 256 or len(v) < 256: return None
    def sp(z):
        S = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2; f = np.fft.rfftfreq(len(z), 1 / sr); return S, f
    S, f = sp(c); m = (f >= 1000) & (f < 10000); cog = (f[m] * S[m]).sum() / (S[m].sum() + 1e-12)
    voi = S[f < 400].sum() / (S.sum() + 1e-12); fric = S[f >= 4000].sum() / (S.sum() + 1e-12)
    S2, f2 = sp(v); m2 = (f2 >= 500) & (f2 < 3000); vc = (f2[m2] * S2[m2]).sum() / (S2[m2].sum() + 1e-12)
    return np.array([cog, vc, voi, fric, (b - a) / sr])
SYM = sys.argv[1]
def tab(arm):
    out = {}
    try: rows = [json.loads(l) for l in open(X + arm + "/id_zx.jsonl")]
    except Exception: return out
    for r in rows:
        if r["sym"] == SYM and r.get("window") and r.get("probe_status") == "ok":
            p = X + arm + "/gen_zx/wav/" + r["file"]
            if os.path.exists(p):
                m = meas(p, r["window"])
                if m is not None: out[(r["filename"], r["j"])] = (m, r.get("decode_symbol"))
    return out
names = ["consonant centre 1-10 kHz (Hz) [TARGET]", "following-vowel centre 0.5-3 kHz (Hz) [TARGET]", "consonant energy share < 400 Hz [base: voicing]", "consonant energy share > 4 kHz [base: sibilance]", "consonant window (s)"]
rng = np.random.default_rng(0)
for seed in ("PXZS1", "PXZS2", "PXZS3", "PXZS4"):
    T = {s: tab(seed + suf) for s, suf in ((0, "-M000"), (0.5, "-M050"), (0.75, "-M075"), (1.0, ""), (1.25, "-M125"), (1.5, "-M150"))}
    print("==", seed, {s: len(v) for s, v in T.items()}, "| decoded as z:", {s: sum(1 for m, d in v.values() if d == "z") for s, v in T.items()})
    for i, nm in enumerate(names):
        line = []
        for s in (0.5, 0.75, 1.0, 1.25, 1.5):
            ks = [k for k in T[s] if k in T[0]]
            if len(ks) < 10: line.append("  n/a"); continue
            d = np.array([T[s][k][0][i] - T[0][k][0][i] for k in ks]); bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]
            fmt = "%+.0f[%+.0f,%+.0f]" if i < 2 else "%+.3f[%+.3f,%+.3f]"
            line.append(fmt % (d.mean(), np.quantile(bs, .025), np.quantile(bs, .975)))
        base = np.mean([m[i] for m, d in T[0].values()]) if T[0] else float("nan")
        print("   %-48s at 0: %8.3f | change at 0.5, 0.75, 1, 1.25, 1.5: %s" % (nm, base, "  ".join(line)))
