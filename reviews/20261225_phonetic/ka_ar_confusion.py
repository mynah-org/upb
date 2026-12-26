"""AR interference decomposition: substitution confusion by reference
token class, parent vs ka-D1000 vs FS0 (paired items, pinned recognizer
greedy decode, Levenshtein alignment attribution).

usage: ka_ar_confusion.py OUT.json PARENT_DIR D1000_DIR FS0_DIR
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT, PDIR, DDIR, FDIR = sys.argv[1:5]
PHAR = {"ʕ", "ħ"}
UVUL = {"q", "χ", "ʁ", "ɣ"}
EMPH = {"tˤ", "dˤ", "sˤ", "zˤ", "ðˤ", "θˤ"}
VOWELS = {"a", "e", "i", "o", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "ɛ", "ɔ", "ɑ", "y", "ø"}


def cls_of(tok):
    t = tok.replace("̃", "").replace("ː", "")
    if t in PHAR:
        return "PHAR"
    if t in UVUL:
        return "UVULAR"
    if t in EMPH or "ˤ" in tok or "ˠ" in tok:
        return "EMPHATIC"
    if t in VOWELS:
        return "VOWEL"
    if t in {"p", "t", "k", "b", "d", "ɡ", "ʔ"}:
        return "STOP"
    if t in {"f", "v", "s", "z", "ʃ", "ʒ", "x", "h", "θ", "ð"}:
        return "FRIC"
    if t in {"m", "n", "ŋ"}:
        return "NASAL"
    if t in {"l", "r", "ɾ", "j", "w"}:
        return "LIQ"
    return "OTHER"


def align_counts(ref, hyp):
    """Levenshtein alignment; returns Counter of (ref_tok, hyp_tok) ops."""
    m, n = len(ref), len(hyp)
    D = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        D[i][0] = i
    for j in range(n + 1):
        D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops = Counter()
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops[(ref[i - 1], hyp[j - 1])] += 1
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops[(ref[i - 1], "<del>")] += 1
            i -= 1
        else:
            ops[("<ins>", hyp[j - 1])] += 1
            j -= 1
    return ops


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    id2tok = {v: k for k, v in voc.items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval()

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    def decode_ids(x):
        logits = model(fx(x, sampling_rate=16000,
                          return_tensors="pt").input_values).logits[0]
        ids = logits.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != blank and i in id2tok:
                out.append(id2tok[i])
            prev = i
        return out

    arms = {}
    for label, evdir in (("parent", PDIR), ("d1000", DDIR), ("fs0", FDIR)):
        res = json.load(open(os.path.join(evdir, "results.json")))
        by_class = defaultdict(Counter)
        tot = Counter()
        for r in res.get("records", []):
            wav = os.path.join(evdir, r.get("wav_file", ""))
            if not os.path.exists(wav):
                continue
            toks = [t for w in (r.get("ipa") or "").split() for t in expected_phones(w)]
            toks_a = [t.replace("̃", "") for t in toks]
            keep = [j for j, t in enumerate(toks_a)
                    if t in voc or t.replace("ː", "") in NEUTRAL]
            ref = [toks_a[j] for j in keep]
            if len(ref) < 3:
                continue
            hyp = decode_ids(read16(wav))
            for (rt_, ht), c in align_counts(ref, hyp).items():
                if rt_ == "<ins>":
                    by_class["INS"][ht] += c
                    tot["err"] += c
                else:
                    cl = cls_of(rt_)
                    tot["ref_tokens"] += c
                    if rt_ != ht:
                        by_class[cl][(rt_, ht)] += c
                        tot["err"] += c
                    else:
                        tot["correct"] += c
        arms[label] = {"totals": dict(tot),
                       "by_class": {k: {str(kk): vv for kk, vv in v.most_common(12)}
                                    for k, v in by_class.items()}}
        print(label, dict(tot), flush=True)
    with open(OUT, "w") as fh:
        json.dump(arms, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
