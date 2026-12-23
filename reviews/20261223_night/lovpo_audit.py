"""D1b cross-vowel audit (Neon night Q1): per-pair AUCs, pooled non-schwa
AUC, and leave-one-vowel-pair-out transfer across lv60 layers, on real PT
pool speech with the FIXED span convention. CPU worker script (cpu.sh),
same extraction as sweep69c.py but segment records are kept for analysis.

usage: cpu.sh lovpo_audit.py POOL_JSONL MODEL_SNAPSHOT STIT_SRC OUT_JSON [--threads 3]
Output JSON: per layer {overall_auc, per_pair{base:{n,pos,neg,auc}},
pooled_non_schwa_auc, lovpo{fit_schwa_test_rest, fit_rest_test_schwa},
context{oral_only_auc, nasal_adjacent_auc}} + reasons + n_segments.
Schwa base glyph is the pool's most frequent vowel base (reported, not
assumed): the pair labelled by base_glyph(phone) with the most segments.
"""
import hashlib
import json
import os
import statistics
import sys
import unicodedata
from collections import Counter

LAYERS = [6, 8, 10, 12, 16, 20]


def base_glyph(phone):
    return "".join(ch for ch in phone if not unicodedata.category(ch).startswith("M"))


ORAL_BASES = {"a", "ɐ", "e", "ɛ", "i", "ɪ", "o", "ɔ", "u", "ʊ", "ɨ", "ə", "ɘ", "y", "ø", "ɯ", "ɤ"}
NASAL_PRECOMPOSED = {"ã", "ẽ", "ĩ", "õ", "ũ", "ɐ̃", "ɔ̃"}


def is_nasal(phone):
    return "̃" in phone or phone in NASAL_PRECOMPOSED


def is_oral_vowel(phone):
    return (not is_nasal(phone)) and base_glyph(phone) in ORAL_BASES and len(base_glyph(phone)) == 1


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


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
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()

    rows = [json.loads(l) for l in open(pool_path) if l.strip()]
    rows = [r for r in rows if r.get("language") == "pt"]
    segs = []  # dicts: held, lab, base, ctx_nasal_adj, feats{layer: vec}
    reasons = Counter()
    for r in rows:
        wav = str(r["audio"])
        if not os.path.exists(wav):
            reasons["audio_missing"] += 1
            continue
        held = int(hashlib.md5(str(r.get("speaker") or "").encode()).hexdigest(), 16) % 3 == 0
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x16 = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
        inp = fx(x16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out_m = model(**inp, output_hidden_states=True)
        hs = {L: out_m.hidden_states[L][0].float().numpy() for L in LAYERS}
        lp = torch.log_softmax(out_m.logits[0].float(), dim=-1).numpy()
        flat = [p for w in str(r.get("ipa") or "").split() for p in expected_phones(w)]
        mapped = map_phones(flat, vocab)
        if mapped["unmapped"] or mapped.get("dropped") or mapped.get("collapsed"):
            reasons["align_abstain"] += 1
            continue
        ids = [int(v) for v in mapped["ids"]]
        path = viterbi_states(lp, ids, blank)
        if path is None:
            reasons["align_abstain"] += 1
            continue
        owner = mapped["owner"]
        for j, ph in enumerate(flat):
            if is_nasal(ph):
                lab = 1
            elif is_oral_vowel(ph):
                lab = 0
            else:
                continue
            toks = {t for t, o in enumerate(owner) if o == j}
            frames = [t for t, s in enumerate(path) if s in toks]
            if not frames:
                reasons["empty_span"] += 1
                continue
            prev_nasal = is_nasal(flat[j - 1]) if j > 0 else False
            span = toks
            frame_idx = [t for t, s in enumerate(path) if s in span]
            feats = {L: hs[L][frame_idx].mean(axis=0) for L in LAYERS}
            segs.append({"held": held, "lab": lab, "base": base_glyph(ph),
                         "ctx": bool(prev_nasal), "feats": feats})
    bases = Counter(s["base"] for s in segs)
    schwa = bases.most_common(1)[0][0] if bases else None
    results = {}
    for L in LAYERS:
        def XY(subset):
            X = np.array([s["feats"][L] for s in subset])
            y = np.array([s["lab"] for s in subset])
            return X, y
        tr = [s for s in segs if not s["held"]]
        te = [s for s in segs if s["held"]]
        entry = {}
        if tr and te:
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(*XY(tr))
            scores = clf.decision_function(XY(te)[0])
            entry["overall_auc"] = _auc([s["lab"] for s in te], scores)
            per_pair = {}
            for b in sorted({s["base"] for s in te}):
                idx = [i for i, s in enumerate(te) if s["base"] == b]
                yy = [te[i]["lab"] for i in idx]
                per_pair[b] = {"n": len(idx), "pos": int(sum(yy)),
                               "neg": int(len(yy) - sum(yy)),
                               "auc": _auc(yy, [scores[i] for i in idx])}
            entry["per_pair"] = per_pair
            rest = [i for i, s in enumerate(te) if s["base"] != schwa]
            entry["pooled_non_schwa_auc"] = _auc(
                [te[i]["lab"] for i in rest], [scores[i] for i in rest]) if rest else None
            # context stratification (held segments): nasal-adjacent vs not
            for name, flag in (("nasal_adjacent", True), ("oral_only", False)):
                idx = [i for i, s in enumerate(te) if s["ctx"] == flag]
                entry[f"context_{name}_auc"] = _auc(
                    [te[i]["lab"] for i in idx], [scores[i] for i in idx]) if idx else None
                entry[f"context_{name}_n"] = len(idx)
            # LOVPO both directions
            for name, tr_sub, te_sub in (
                    ("fit_schwa_test_rest",
                     [s for s in tr if s["base"] == schwa], [s for s in te if s["base"] != schwa]),
                    ("fit_rest_test_schwa",
                     [s for s in tr if s["base"] != schwa], [s for s in te if s["base"] == schwa])):
                try:
                    c2 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                    c2.fit(*XY(tr_sub))
                    entry[f"lovpo_{name}_auc"] = _auc(
                        [s["lab"] for s in te_sub], c2.decision_function(XY(te_sub)[0]))
                    entry[f"lovpo_{name}_n_train"] = len(tr_sub)
                    entry[f"lovpo_{name}_n_test"] = len(te_sub)
                except Exception:
                    entry[f"lovpo_{name}_auc"] = None
        results[str(L)] = entry
    out = {"schwa_base": schwa, "n_segments": len(segs),
           "nasal": int(sum(s["lab"] for s in segs)),
           "reasons": dict(reasons), "results": results}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: {"overall": v.get("overall_auc"),
                           "rest": v.get("pooled_non_schwa_auc"),
                           "lovpo_sr": v.get("lovpo_fit_schwa_test_rest_auc"),
                           "lovpo_rs": v.get("lovpo_fit_rest_test_schwa_auc")}
                      for k, v in results.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
