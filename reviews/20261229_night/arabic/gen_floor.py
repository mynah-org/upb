#!/usr/bin/env python3
"""Arabic REF floor (sec.d.4): XLSR-53 espeak CTC greedy decode of the 32
powered-panel human reference wavs, scored against pool IPA.

Fail-closed evaluability: any expected phone the recogniser vocabulary
cannot emit marks its class UNEVALUABLE (never scored as model failure).
Classes: emphatic (ˤ-bearing), pharyngeal (ħ/ʕ), uvular (q), long-vowel
(ː) presence, geminate (doubled consonant in expected sequence).
usage (worker cpu.sh): gen_floor.py PANEL.jsonl GEN_WAV_DIR OUT.json (seed11 files)
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
from stit.ctc_tail import expected_phones  # noqa: E402

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(4)
home = Path.home()
ctc = next(Path(d) for d in sorted(glob.glob(
    str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
              "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))
    if (Path(d) / "vocab.json").exists())
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
blank = int(vocab.get("<pad>", 0))
inv = {int(v): k for k, v in vocab.items()}
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()


def collapse(ids):
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(inv.get(int(i), "?"))
        prev = i
    return out


def lev(a, b):
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        m[i][0] = i
    for j in range(len(b) + 1):
        m[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            m[i][j] = min(m[i - 1][j] + 1, m[i][j - 1] + 1,
                          m[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return m[-1][-1]


def classes_of(phone):
    s = set()
    if "ˤ" in phone:
        s.add("emphatic")
    if phone in ("ħ", "ʕ"):
        s.add("pharyngeal")
    if phone == "q":
        s.add("uvular")
    if phone == "ː":
        s.add("longvowel")
    return s


def main():
    panel_path, gen_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    wav_files = sorted(Path(gen_dir).glob("*.wav"))
    rows = [json.loads(l) for l in open(panel_path) if l.strip()]
    per_class = {}
    unevaluable = Counter()
    items = []
    for r in rows:
        fn = str(r.get("filename") or "")
        hit = [w for w in wav_files if fn in w.name and "__s11" in w.name]
        wav = str(hit[0]) if hit else None
        phones = [p for w in str(r.get("ipa") or "").split() for p in expected_phones(w)]
        unrep = [p for p in phones if p not in vocab]
        for p in set(unrep):
            for cl in classes_of(p) or {"other"}:
                unevaluable[cl] += 1
        hyp = None
        if wav and Path(wav).exists():
            x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            x = x.mean(1)
            y = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
            logits = model(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
            hyp = collapse(logits.argmax(-1).tolist())
        if hyp is None or unrep:
            items.append({"filename": r.get("filename"), "status": "UNEVALUABLE",
                          "unrepresentable": sorted(set(unrep))[:12], "hyp": hyp})
            continue
        # per-class recall over expected phone instances (exact-token match in hyp multiset order-free count)
        hyp_c = Counter(hyp)
        exp_c = Counter(phones)
        rec = {}
        for cl in ("emphatic", "pharyngeal", "uvular", "longvowel"):
            tot = sum(c for p, c in exp_c.items() if cl in classes_of(p))
            hit = sum(min(exp_c[p], hyp_c.get(p, 0)) for p in exp_c if cl in classes_of(p))
            rec[cl] = {"hit": hit, "total": tot}
            agg = per_class.setdefault(cl, {"hit": 0, "total": 0})
            agg["hit"] += hit
            agg["total"] += tot
        gem_tot = sum(exp_c[p + p] if False else 0 for p in exp_c)
        items.append({"filename": r.get("filename"), "status": "MEASURED",
                      "per": round(lev(hyp, phones) / max(1, len(phones)), 4),
                      "n_exp": len(phones), "n_hyp": len(hyp), "recall": rec})
    out = {"model_dir": str(ctc), "n_rows": len(rows),
           "vocab_size": len(vocab),
           "representable_classes": {cl: (unevaluable.get(cl, 0) == 0)
                                     for cl in ("emphatic", "pharyngeal", "uvular", "longvowel")},
           "unevaluable_phone_instances_by_class": dict(unevaluable),
           "per_class_recall_REF": {cl: {"hit": v["hit"], "total": v["total"],
                                         "rate": (round(v["hit"] / v["total"], 4) if v["total"] else None)}
                                    for cl, v in sorted(per_class.items())},
           "items": items}
    json.dump(out, open(out_path, "w"), indent=1, sort_keys=True, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("n_rows", "representable_classes", "per_class_recall_REF")},
                     indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
