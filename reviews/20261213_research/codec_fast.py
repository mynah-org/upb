# Does the codec round trip preserve FAST consonant contrasts? Signal measures on real Kabyle tokens, raw against round-tripped (CPU).
import json, os, collections, numpy as np, soundfile as sf
H = os.path.expanduser; M = H("~/upb-runtime/audit/measures_20261213/M1/"); RAW = H("~/fable-upb-staging/data/kab_raw/wav/")
tok = collections.defaultdict(list); models = collections.Counter()
for l in open(M + "codec_eval_tokens.jsonl"):
    r = json.loads(l)
    if r.get("rec") == "token" and r.get("status") == "ok" and r.get("centre_s") is not None:
        models[r["model"]] += 1; tok[(r["model"], r["sym"])].append(r)
print("systems in the export:", dict(models)); print("symbols:", dict(collections.Counter(k[1] for k in tok for _ in tok[k])))
def meas(path, c):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1); a, b = int((c - 0.04) * sr), int((c + 0.04) * sr)
    if a < 0 or b > len(x): return None
    z = x[a:b]; S = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2; f = np.fft.rfftfreq(len(z), 1 / sr); k = f < 8000; S, f = S[k], f[k]; m = f >= 500
    return np.array([(f[m] * S[m]).sum() / (S[m].sum() + 1e-12), S[f < 400].sum() / (S.sum() + 1e-12), S[f >= 4000].sum() / (S.sum() + 1e-12), 10 * np.log10(S.sum() + 1e-12)])
def auc(a, b):
    a, b = np.asarray(a), np.asarray(b); r = np.argsort(np.argsort(np.concatenate([a, b]))) + 1; u = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2; v = u / (len(a) * len(b)); return max(v, 1 - v)
names = ["spectral centre 0.5-8 kHz", "share < 400 Hz", "share > 4 kHz", "level dB"]
real_model = [m for m in models if "real" in m]; codec_model = [m for m in models if "CODEC" in m.upper()]
print("real:", real_model, "codec:", codec_model)
def table(model, wavdir, file_of):
    out = {}
    for (m, sym), rs in tok.items():
        if m != model: continue
        v = [meas(wavdir + file_of(r), r["centre_s"]) for r in rs if os.path.exists(wavdir + file_of(r))]
        v = [x for x in v if x is not None]
        if v: out[sym] = np.array(v)
    return out
if real_model and codec_model:
    A = table(real_model[0], RAW, lambda r: r["filename"] + ".wav"); B = table(codec_model[0], M + "codec_eval/wav/", lambda r: r["file"] if os.path.exists(M + "codec_eval/wav/" + r["file"]) else r["filename"] + ".wav")
    print("tokens real:", {k: len(v) for k, v in A.items()}, "codec:", {k: len(v) for k, v in B.items()})
    for a, b in (("k", "q"), ("t", "k"), ("s", "z"), ("s", "ð"), ("z", "ð"), ("χ", "ʁ"), ("ħ", "ʕ"), ("zˤ", "z"), ("t", "tˤ")):
        if a in A and b in A and a in B and b in B and min(len(A[a]), len(A[b]), len(B[a]), len(B[b])) >= 6:
            print("  %s vs %s (n %d / %d): AUC real -> codec | " % (a, b, len(A[a]), len(A[b])) + " | ".join("%s %.2f -> %.2f" % (nm, auc(A[a][:, i], A[b][:, i]), auc(B[a][:, i], B[b][:, i])) for i, nm in enumerate(names)))
