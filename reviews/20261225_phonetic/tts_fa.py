"""TTS-domain baseline FA for the Georgian ejective probe.

Trains per-place probes on REAL ka tokens (multiclass recipe: balanced
ASP+VOI negatives, dev threshold FA_ASP<=.05), then extracts plain-stop
tokens [p t k] from GENERATED Portuguese audio (FREECAP/pt/ev wav, D3A3000)
using the same recognizer alignment, and reports probe FA on those
unaspirated TTS stops (the deployment failure mode). Also reports score
distributions by place. CPU.

usage: tts_fa.py REAL_TOKENS FREECAP_EV_DIR MANIFEST OUT.json
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REAL_P, EV_DIR, MAN_P, OUT = sys.argv[1:5]
PRIMARY = {"intervocalic", "initial"}
PLACE_OF = {"p": "lab", "t": "cor", "k": "vel"}


def part(r):
    return int(hashlib.sha256(r["filename"].encode()).hexdigest(), 16) % 3


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones, viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ARM = "h16"

    real = [json.loads(l) for l in open(REAL_P) if l.strip()]

    def subset(rows, cls, place, split):
        return [r for r in rows if r["source"] == "ka" and r["cls"] == cls
                and r["place"] == place and r["ctx"] in PRIMARY and part(r) == split]

    models = {}
    for place in ["lab", "cor", "vel"]:
        tr_p = subset(real, "EJ", place, 0)
        tr_n = []
        for c in ("ASP", "VOI"):
            sub = subset(real, c, place, 0)
            sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
            tr_n.extend(sub[:2 * len(tr_p)])
        Xtr = np.array([np.array(r[ARM], dtype=np.float64) for r in tr_p + tr_n])
        ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
        m = ridge_fit(Xtr, ytr)
        dv_p = subset(real, "EJ", place, 1)
        dv_a = subset(real, "ASP", place, 1)
        s_p = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in dv_p]))
        s_a = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in dv_a]))
        best_t, best_rec = None, -1
        for t in np.quantile(s_p, np.linspace(0.02, 0.995, 80)):
            if len(s_a) and float((s_a >= t).mean()) > 0.05:
                continue
            rec = float((s_p >= t).mean())
            if rec > best_rec:
                best_rec, best_t = rec, float(t)
        models[place] = (m, best_t if best_t is not None else float(np.quantile(s_p, 0.99)))
        print(place, "thr", models[place][1], "dev recall", best_rec, flush=True)

    # extract TTS plain stops from generated PT audio
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval().to(dev)
    man = {}
    for l in open(MAN_P):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    traces = [json.loads(l) for l in open(os.path.join(EV_DIR, "eos_traces.jsonl")) if l.strip()]

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    VOW = {"ɑ", "ɛ", "i", "ɔ", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "a", "e", "o"}
    scores = {"lab": [], "cor": [], "vel": []}
    TOKENS = []
    n_items = 0
    for tr in traces:
        fn = tr.get("filename")
        row = man.get(fn)
        if row is None:
            continue
        stem = os.path.splitext(os.path.basename(fn))[0]
        wavp = None
        for cand in (os.path.join(EV_DIR, "wav", stem + ".wav"),
                     os.path.join(EV_DIR, "wav", fn + ".wav")):
            if os.path.exists(cand):
                wavp = cand
                break
        if wavp is None:
            g = glob.glob(os.path.join(EV_DIR, "wav", "*" + stem + "*"))
            wavp = g[0] if g else None
        if wavp is None:
            continue
        toks = [p for w in (row.get("ipa") or "").split() for p in expected_phones(w)]
        # alignment-only: strip combining tilde, drop phones absent from vocab
        toks = [t.replace("̃", "") for t in toks]
        toks = [t for t in toks if t in voc or t.replace("ː", "") in NEUTRAL]
        ids, _, _ = to_ids(toks, voc, neutral=True)
        if ids is None or len(ids) < 3:
            continue
        x = read16(wavp)
        inp = fx(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            out = model(inp, output_hidden_states=True)
        lp = torch.log_softmax(out.logits[0].float(), -1).cpu().numpy()
        hid = out.hidden_states[16][0].float().cpu().numpy()
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            continue
        n_items += 1
        for idx, tok in enumerate(toks):
            if tok not in PLACE_OF or idx >= len(ids):
                continue
            prev_t = toks[idx - 1] if idx > 0 else "|"
            next_t = toks[idx + 1] if idx + 1 < len(toks) else "|"
            ctx = ("intervocalic" if prev_t in VOW and next_t in VOW
                   else "initial" if prev_t == "|" and next_t in VOW else "other")
            if ctx not in PRIMARY:
                continue
            frames = [t for t, s in enumerate(vit) if s == idx]
            if not frames:
                continue
            lo, hi = max(0, frames[0] - 1), min(len(hid), frames[-1] + 2)
            feat = hid[lo:hi].mean(0)
            place = PLACE_OF[tok]
            m, thr = models[place]
            s = float(ridge_pred(m, feat[None].astype(np.float64))[0])
            scores[place].append(s)
            TOKENS.append({"filename": fn, "tok": tok, "place": place,
                           "ctx": ctx, "h16": feat.astype(np.float32).tolist()})
        if n_items % 25 == 0:
            print("items", n_items, {k: len(v) for k, v in scores.items()}, flush=True)
    res = {"n_items": n_items, "devices": dev}
    for place, ss in scores.items():
        m, thr = models[place]
        arr = np.array(ss)
        res[place] = {"n": len(ss), "thr": thr,
                      "fa_tts": float((arr >= thr).mean()) if len(arr) else None,
                      "score_median": float(np.median(arr)) if len(arr) else None}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    tok_out = OUT.replace("tts_fa_v1.json", "tts_tokens_pt_v1.jsonl")
    with open(tok_out, "w") as fh:
        for t in TOKENS:
            fh.write(json.dumps(t) + "\n")
    print("tokens written", len(TOKENS), tok_out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
