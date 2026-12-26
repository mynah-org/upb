"""KA screen retention/EOS legs: paired PER + duration stats per arm.

For each LABEL=EV_DIR (eval_upb_native output with results.json +
wav/): EOS stats from records (duration_ratio bands, cap rate) and
recognizer collapse-free PER (greedy CTC decode vs vocab-filtered
expected_phones target; ejectives mapped to plain twins, labelled
collapse-PER as in ka_floor). Paired per-filename deltas vs the FIRST
arm (parent control). CPU on worker via cpu.sh.

usage: ka_retention_analyze.py OUT.json LABEL1=DIR1 [LABEL2=DIR2 ...]
"""
import glob
import json
import os
import sys
from pathlib import Path

OUT = sys.argv[1]
ARMS = []
for a in sys.argv[2:]:
    lab, _, d = a.partition("=")
    ARMS.append((lab, d))


def edit(a, b):
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n]


EJ2PLAIN = {"pʼ": "p", "tʼ": "t", "kʼ": "k"}


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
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
    for label, evdir in ARMS:
        res = json.load(open(os.path.join(evdir, "results.json")))
        recs = res.get("records", [])
        ratios = [r["duration_ratio"] for r in recs if r.get("duration_ratio")]
        eos = {
            "n": len(recs),
            "ratio_median": float(np.median(ratios)) if ratios else None,
            "frac_lt_0.8": float(np.mean([r < 0.8 for r in ratios])) if ratios else None,
            "frac_gt_1.25": float(np.mean([r > 1.25 for r in ratios])) if ratios else None,
            "frac_cap": float(np.mean([bool(r.get("hit_max_frames")) for r in recs])) if recs else None,
        }
        per_item = {}
        err = refn = 0
        for r in recs:
            wav = os.path.join(evdir, r.get("wav_file", ""))
            if not os.path.exists(wav):
                continue
            toks = [t for w in (r.get("ipa") or "").split()
                    for t in expected_phones(w)]
            toks_a = [EJ2PLAIN.get(t.replace("̃", ""), t.replace("̃", ""))
                      for t in toks]
            keep = [j for j, t in enumerate(toks_a)
                    if t in voc or t.replace("ː", "") in NEUTRAL]
            ref = [toks_a[j] for j in keep]
            if len(ref) < 3:
                continue
            hyp = decode_ids(read16(wav))
            hyp_c = [EJ2PLAIN.get(h, h) for h in hyp]
            e = edit(ref, hyp_c)
            err += e
            refn += len(ref)
            per_item[r["filename"]] = {"err": e, "ref": len(ref),
                                       "ratio": r.get("duration_ratio")}
        arms[label] = {
            "ev_dir": evdir, "eos": eos,
            "collapse_PER": err / max(refn, 1), "ref_tokens": refn,
            "n_scored": len(per_item), "per_item": per_item,
        }
        print(label, "PER", round(err / max(refn, 1), 4),
              "n", len(per_item), "eos", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in eos.items()}, flush=True)

    # paired deltas vs first arm
    base_label = ARMS[0][0]
    base = arms[base_label]["per_item"]
    paired = {}
    for label, _ in ARMS[1:]:
        cur = arms[label]["per_item"]
        common = sorted(set(base) & set(cur))
        dper = [(cur[f]["err"] / cur[f]["ref"]) - (base[f]["err"] / base[f]["ref"])
                for f in common]
        prat = [(cur[f]["err"] - base[f]["err"]) for f in common]
        paired[label] = {
            "n_common": len(common),
            "median_dPER": float(np.median(dper)) if dper else None,
            "mean_dPER": float(np.mean(dper)) if dper else None,
            "err_delta_total": int(np.sum(prat)) if prat else None,
            "base_err_total": int(np.sum([base[f]["err"] for f in common])),
            "cur_err_total": int(np.sum([cur[f]["err"] for f in common])),
            "base_ref_total": int(np.sum([base[f]["ref"] for f in common])),
        }
    body = {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_item"}
                     for k, v in arms.items()},
            "paired_vs_" + base_label: paired,
            "note": ("collapse-PER (ejectives mapped to plain twins in ref "
                     "and hyp); paired on filename; EOS bands from eval "
                     "records duration_ratio (proxy, not content)")}
    with open(OUT, "w") as fh:
        json.dump(body, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
