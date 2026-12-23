"""Sec.69c front-end sweep on REAL PT speech only (worker CPU via cpu.sh).

One lv60 forward per pool wav (all hidden layers). For each candidate
layer {6,8,10,12,16,20} x pooling {mean, centre3}: LDA (shrinkage=auto)
trained on segments from train speakers, AUC on held-out speakers
overall and per base-vowel pair. Selection gates per sec.69c prereg:
AUC >= 0.80 overall AND >= 0.70 per pair with >= 30 held segments.
No generated wav is touched. Output JSON to stdout-final file arg.
usage: cpu.sh sweep69c.py POOL_JSONL MODEL_SNAPSHOT STIT_SRC OUT_JSON [--threads 3]
"""
import hashlib
import json
import os
import statistics
import sys
import unicodedata
from collections import Counter

LAYERS = [6, 8, 10, 12, 16, 20]
POOLS = ["mean", "centre3"]


def base_glyph(phone):
    return "".join(ch for ch in phone if not unicodedata.category(ch).startswith("M"))


ORAL_BASES = {"a", "ɐ", "e", "ɛ", "i", "ɪ", "o", "ɔ", "u", "ʊ", "ɨ", "ə", "ɘ", "y", "ø", "ɯ", "ɤ"}
NASAL_PRECOMPOSED = {"ã", "ẽ", "ĩ", "õ", "ũ", "ɐ̃", "ɔ̃"}


def is_nasal(phone):
    return "̃" in phone or phone in NASAL_PRECOMPOSED


def is_oral_vowel(phone):
    return (not is_nasal(phone)) and base_glyph(phone) in ORAL_BASES and len(base_glyph(phone)) == 1


def main(argv):
    pool_path, model_dir, stit_src, out_path = argv[1:5]
    threads = 3
    if "--threads" in argv:
        threads = int(argv[argv.index("--threads") + 1])
    sys.path.insert(0, os.path.abspath(stit_src))
    from stit.ctc_tail import expected_phones, map_phones, viterbi_states
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import roc_auc_score
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()

    def extract_all(wav):
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x16 = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
        inp = fx(x16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        hs = {L: out.hidden_states[L][0].float().numpy() for L in LAYERS}
        lp = torch.log_softmax(out.logits[0].float(), dim=-1).numpy()
        return hs, lp

    def align(ipa, lp):
        flat = [p for w in ipa.split() for p in expected_phones(w)]
        mapped = map_phones(flat, vocab)
        if mapped["unmapped"] or mapped.get("dropped") or mapped.get("collapsed"):
            return None, flat
        ids = [int(x) for x in mapped["ids"]]
        path = viterbi_states(lp, ids, blank)
        if path is None:
            return None, flat
        return (ids, path), flat

    rows = [json.loads(l) for l in open(pool_path) if l.strip()]
    rows = [r for r in rows if r.get("language") == "pt"]
    # seg records: (held, label, base, {layer_pool: feature})
    segs = []
    reasons = Counter()
    span_lens = []
    for r in rows:
        wav = str(r["audio"])
        if not os.path.exists(wav):
            reasons["audio_missing"] += 1
            continue
        held = int(hashlib.md5(str(r.get("speaker") or "").encode()).hexdigest(), 16) % 3 == 0
        try:
            hs, lp = extract_all(wav)
        except Exception:  # noqa: BLE001
            reasons["extract_error"] += 1
            continue
        got, flat = align(str(r.get("ipa") or ""), lp)
        if got is None:
            reasons["align_abstain"] += 1
            continue
        _ids, path = got
        for j, ph in enumerate(flat):
            if is_nasal(ph):
                lab = 1
            elif is_oral_vowel(ph):
                lab = 0
            else:
                continue
            frames = [t for t, s in enumerate(path) if s == j]
            if not frames:
                reasons["empty_span"] += 1
                continue
            span_lens.append(len(frames))
            feats = {}
            for L in LAYERS:
                h = hs[L]
                feats[f"{L}_mean"] = h[frames].mean(axis=0)
                c = len(frames) // 2
                lo, hi = max(0, c - 1), min(len(frames), c + 2)
                feats[f"{L}_centre3"] = h[frames[lo:hi]].mean(axis=0)
            segs.append((held, lab, base_glyph(ph), feats))
    results = {}
    for L in LAYERS:
        for pool in POOLS:
            key = f"{L}_{pool}"
            Xtr = np.array([s[3][key] for s in segs if not s[0] and s[1] in (0, 1)])
            ytr = np.array([s[1] for s in segs if not s[0]])
            Xte = np.array([s[3][key] for s in segs if s[0]])
            yte = np.array([s[1] for s in segs if s[0]])
            if len(set(ytr.tolist())) < 2 or len(set(yte.tolist())) < 2:
                results[key] = {"error": "single class"}
                continue
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(Xtr, ytr)
            scores = clf.decision_function(Xte)
            auc = float(roc_auc_score(yte, scores))
            held_segs = [s for s in segs if s[0]]
            per_pair = {}
            for base in sorted({s[2] for s in held_segs}):
                idx = [i for i, s in enumerate(held_segs) if s[2] == base]
                yy = yte[idx]
                if len(idx) >= 30 and len(set(yy.tolist())) == 2:
                    per_pair[base] = {"n": len(idx),
                                      "auc": float(roc_auc_score(yy, scores[idx]))}
            results[key] = {"auc": auc, "per_pair": per_pair,
                            "train_n": int(len(ytr)), "held_n": int(len(yte))}
            print(key, round(auc, 4), per_pair, flush=True)
    out = {"results": results, "n_segments": len(segs),
           "nasal": sum(s[1] for s in segs), "reasons": dict(reasons),
           "span_len_median": statistics.median(span_lens) if span_lens else None,
           "span_len_p10": sorted(span_lens)[len(span_lens) // 10] if span_lens else None}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out)[:500])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
