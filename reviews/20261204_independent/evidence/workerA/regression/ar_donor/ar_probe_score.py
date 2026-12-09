#!/usr/bin/env python3
"""Score REAL Arabic recordings with the unchanged Kabyle L12 neutral probes (U6 + label accuracy). CPU.

Same method as regression/kab_acq/kab_probe_score.py (its functions are imported, nothing refitted): neutral CTC
Viterbi timing of the expected phones, layer-12 centre +-1 frame mean, LDA score > 0 = judged marked. Added here
(why a new script: the Kabyle scorer keys cells by model / novelty, not by speaker / source, and has no recogniser
readout): per token the speaker, source, and the recogniser's most probable non-blank token over the aligned frames
(descriptive realisation evidence, UNSUPPORTED as a classifier). Pre-registered reading rule:
PREREG_U6_label_accuracy.md.

usage: ar_probe_score.py MANIFEST.jsonl OUT_DIR [--threads 5]
Outputs: tokens.jsonl (one line per token x probe), summary.json (cells per source x pair x member).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
K = HOME / "fable-upb-staging/regression/kab_acq"
sys.path.insert(0, str(HOME / "stit-integration/src"))
sys.path.insert(0, str(K))
from stit.ctc_tail import expected_phones, viterbi_states  # noqa: E402
from kab_probe import LAYER, OK_FLAGS, RULE_TWINS, position, to_ids  # noqa: E402

VALID_POS = {"ħ|h": ["*"], "ħ|χ": ["*"], "ʕ|ħ": ["*"], "ʕ|ʁ": ["initial", "medial"], "ðˤ|ð": ["medial", "final"],
             "sˤ|s": ["*"], "zˤ|z": ["*"], "q|k": ["*"], "tˤ|t": []}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--probe-dir", type=Path, default=K / "probe_L12_neutral")
    ap.add_argument("--summary", type=Path, default=K / "kab_calibration_summary.json")
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    summ = json.loads(a.summary.read_text(encoding="utf-8"))
    assert "neutral" in summ["alignment"]
    probes = {}
    for key, cell in summ["pairs"].items():
        want, avoid = key.split("|")
        f = a.probe_dir / f"probe_{want}_{avoid}_L{LAYER}.npz"
        z = np.load(f)
        probes[key] = {"want": want, "avoid": avoid, "mu": z["mu"], "sd": z["sd"], "w": z["w"], "b": float(z["b"]),
                       "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "cells": cell["cells"],
                       "usable": cell["usable"]}
    of_sym = collections.defaultdict(list)
    for k, p in probes.items():
        of_sym[p["want"]].append(k)
        of_sym[p["avoid"]].append(k)

    ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    inv = {v: k for k, v in vocab.items()}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    stats = collections.Counter()
    tf = open(a.out / "tokens.jsonl", "w", encoding="utf-8")
    toks = []
    for n, r in enumerate(rows):
        words = r["ipa"].split()
        flags = r.get("ipa_flags")
        phones, meta = [], []
        for wi, w in enumerate(words):
            ph = expected_phones(w)
            fl = flags[wi] if flags is not None and len(flags[wi]) == len(ph) else None
            for j, p in enumerate(ph):
                phones.append(p)
                meta.append((w, position(j, len(ph)), None if fl is None else fl[j]))
        want = [j for j, p in enumerate(phones) if p.replace("ː", "") in of_sym]
        if not want:
            stats["no_probed_phone"] += 1
            continue
        stats["items"] += 1
        ids, owner, _ = to_ids(phones, voc, neutral=True)
        if ids is None:
            stats["abstained_unmapped"] += 1
            continue
        x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != 16000:
            x = resample_poly(x, 16000, sr).astype("float32")
        o = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True)
        lp = torch.log_softmax(o.logits[0].float(), -1).numpy()
        vpath = viterbi_states(lp, ids, blank)
        if vpath is None:
            stats["abstained_alignment"] += 1
            continue
        frames = {}
        for t, s in enumerate(vpath):
            if s >= 0:
                frames.setdefault(owner[s], []).append(t)
        H = o.hidden_states[LAYER][0].numpy()
        T = H.shape[0]
        for j in want:
            sym = phones[j].replace("ː", "")
            w, pos, fl = meta[j]
            if fl is None:
                stats["flags_absent_not_scored"] += 1
                continue
            if not (fl in OK_FLAGS or (fl == "spirant_rule" and sym in RULE_TWINS)):
                stats["flagged_not_scored"] += 1
                continue
            fr = frames.get(j)
            if not fr or not 1 <= fr[len(fr) // 2] < T - 1:
                stats["unlocated"] += 1
                continue
            c = fr[len(fr) // 2]
            v = H[c - 1:c + 2].mean(0)
            m = lp[fr].mean(0).copy()
            m[blank] = -1e9
            rec = inv[int(m.argmax())]
            for key in of_sym[sym]:
                p = probes[key]
                s = float(((v - p["mu"]) / p["sd"]) @ p["w"] + p["b"])
                t = {"pair": key, "phone": sym, "member": "marked" if sym == p["want"] else "plain", "position": pos,
                     "speaker": r["speaker"], "source": r["source"].split("-")[0] if r["source"].startswith("cv17") else "fleurs_ar_eg",
                     "item": r["filename"], "score": round(s, 4), "judged_marked": s > 0, "recognised": rec,
                     "geminate": "ː" in phones[j]}
                toks.append(t)
                tf.write(json.dumps(t, ensure_ascii=False) + "\n")
            stats["tokens"] += 1
        if n % 100 == 0:
            print(n, len(rows), dict(stats), flush=True)
    tf.close()

    rng = random.Random(0)

    def boot(rs, unit):
        by = collections.defaultdict(list)
        for t in rs:
            by[t[unit]].append(t["judged_marked"])
        keys = list(by)
        if len(keys) < 2:
            return None
        vals = []
        for _ in range(1000):
            s = [rng.choice(keys) for _ in keys]
            vals.append(sum(sum(by[k]) for k in s) / sum(len(by[k]) for k in s))
        vals.sort()
        return [round(vals[25], 3), round(vals[974], 3)]

    cells = {}
    groups = collections.defaultdict(list)
    for t in toks:
        groups[(t["source"], t["pair"], t["member"])].append(t)
    for (src, key, mem), rs in sorted(groups.items()):
        vp = VALID_POS[key]
        valid = [t for t in rs if "*" in vp or t["position"] in vp]
        d = {"source": src, "pair": key, "member": mem, "n_tokens_all_positions": len(rs),
             "rate_all_positions_not_for_conclusions": round(float(np.mean([t["judged_marked"] for t in rs])), 3),
             "validated_positions": vp, "n_tokens": len(valid), "n_items": len({t["item"] for t in valid}),
             "n_speakers": len({t["speaker"] for t in valid}),
             "recognised_top": collections.Counter(t["recognised"] for t in valid).most_common(6)}
        if valid:
            d["rate_judged_marked"] = round(float(np.mean([t["judged_marked"] for t in valid])), 3)
            d["ci95_item"] = boot(valid, "item")
            if src == "cv17":
                d["ci95_speaker"] = boot(valid, "speaker")
            d["by_position"] = {p: [len(x), round(float(np.mean([t["judged_marked"] for t in x])), 3)]
                                for p in ("initial", "medial", "final")
                                for x in [[t for t in rs if t["position"] == p]] if x}
        cells[f"{src}|{key}|{mem}"] = d
    rep = {"schema": "ar-probe-score/1", "manifest": str(a.manifest),
           "manifest_sha256": hashlib.sha256(a.manifest.read_bytes()).hexdigest(), "probe_dir": str(a.probe_dir),
           "probes": {k: {"sha256": p["sha256"], "usable_on_kabyle": p["usable"]} for k, p in probes.items()},
           "stats": dict(stats), "cells": cells}
    (a.out / "summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(stats)))
    for k, d in cells.items():
        print(f"{k:<28} n={d['n_tokens']:>5} spk={d['n_speakers']:>4} rate={d.get('rate_judged_marked')} "
              f"ci={d.get('ci95_item')} rec={d['recognised_top'][:3]}")
    print("AR_PROBE_SCORE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
