#!/usr/bin/env python3
"""Independent ACOUSTIC cross-check of the q|k hidden-state probe under a change of speaker (owner 2026-12-10).

The probe that reads the acquired uvular stop was validated on real Kabyle speakers; under a host-language voice
its recall falls. This measures the same tokens on the WAVEFORM, without the probe's hidden states:
  release spectrum   spectral centroid and high-minus-low tilt (stit.dsp_features balance) over the last 30 ms
                     of the consonant and the 10 ms after it (uvular release: lower centre of gravity than velar)
  adjacent vowels    F1 and F2 (stit.dsp_features LPC formants, reliable frames only) 10-50 ms after and before
                     the consonant, when the neighbour is a vowel (uvular: F1 raised, F2 lowered)
NOT independent: the token is located with the same label-independent CTC alignment as the probe (q and k share
one recogniser token, so the alignment itself cannot tell them apart). The measurement is experimental: it is
calibrated here on real Kabyle recordings with speakers split in two halves (fit on one, test on the other) and
used only if the held-out AUC says it separates q from k on unseen real speakers.

measure: q_acoustic.py measure OUT.jsonl [--real MANIFEST.jsonl --max-real N] [LABEL=probe_input.json ...]
analyse: q_acoustic.py analyse TOKENS.jsonl [TOKENS.jsonl ...]
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
K = HOME / "fable-upb-staging/regression/kab_acq"
sys.path.insert(0, str(HOME / "stit-integration/src"))
sys.path.insert(0, str(K))
VOWELS = set("aeiouəɛɔæɑɪʊ")
FEATS = ["centroid_hz", "tilt_db", "next_F1", "next_F2", "prev_F1", "prev_F2"]


def measure(argv):
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    from stit.ctc_tail import expected_phones, viterbi_states
    from stit.dsp_features import BALANCE_CFG, FORMANT_CFG, balance_tracks, formant_tracks
    from kab_probe import OK_FLAGS, RULE_TWINS, to_ids
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    out = Path(argv[0])
    rest, real, max_real = argv[1:], None, 400
    if "--real" in rest:
        real = rest[rest.index("--real") + 1]
        rest = [a for i, a in enumerate(rest) if a != "--real" and rest[i - 1] != "--real"]
    if "--max-real" in rest:
        max_real = int(rest[rest.index("--max-real") + 1])
        rest = [a for i, a in enumerate(rest) if a != "--max-real" and rest[i - 1] != "--max-real"]
    man = {}
    for m in (HOME / "fable-upb-staging/run/kab1b/kab_train.jsonl", HOME / "fable-upb-staging/run/kab1b/kab_eval.jsonl"):
        for line in open(m, encoding="utf-8"):
            r = json.loads(line)
            man[r["filename"]] = r
    jobs = []
    if real:
        rows = [json.loads(x) for x in open(real, encoding="utf-8") if x.strip()]
        rows = [r for r in rows if "q" in r["ipa"] or "k" in r["ipa"]]
        rows.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        jobs += [("real", r["filename"], r["ipa"], Path(r["audio"]), r["speaker"]) for r in rows[:max_real]]
    for spec in rest:
        label, path = spec.split("=", 1)
        for r in json.load(open(path, encoding="utf-8"))["records"]:
            jobs.append((label, r["filename"], r["ipa"], Path(path).parent / r["file"], None))
    ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    def win_mean(track, hop, off, t0, t1, ok=None):
        i0, i1 = int(np.ceil((t0 - off) / hop)), int(np.floor((t1 - off) / hop))
        i0, i1 = max(i0, 0), min(i1, len(track) - 1)
        if i1 < i0:
            return None
        v = track[i0:i1 + 1]
        if ok is not None:
            v = v[ok[i0:i1 + 1]]
        v = v[np.isfinite(v)]
        return round(float(v.mean()), 1) if len(v) else None

    n_tok = 0
    with out.open("w", encoding="utf-8") as f:
        for n, (label, fname, ipa, path, spk) in enumerate(jobs):
            row = man.get(fname)
            words = ipa.split()
            flags = row["ipa_flags"] if row is not None and row["ipa"].split() == words else None
            if isinstance(flags, str):
                flags = json.loads(flags.replace("'", '"'))
            phones, fl = [], []
            for wi, w in enumerate(words):
                ph = expected_phones(w)
                ok = flags is not None and len(flags[wi]) == len(ph)
                phones += ph
                fl += list(flags[wi]) if ok else [None] * len(ph)
            want = [j for j, p in enumerate(phones) if p.replace("ː", "") in ("q", "k")]
            if not want or not path.exists():
                continue
            ids, owner, _ = to_ids(phones, voc, neutral=True)
            if ids is None:
                continue
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            x = x.mean(1)
            if len(x) < 0.2 * sr:
                continue
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype("float32")
            lp = torch.log_softmax(model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float(), -1).numpy()
            vp = viterbi_states(lp, ids, blank)
            if vp is None:
                continue
            frames = {}
            for t, s in enumerate(vp):
                if s >= 0:
                    frames.setdefault(owner[s], []).append(t)
            xd = x.astype(np.float64)
            bal = balance_tracks(xd, 16000, BALANCE_CFG)
            fm = formant_tracks(xd, 16000, FORMANT_CFG)
            F, rel = fm["formant_hz"][0], fm["reliable"][0]
            bh, bo = BALANCE_CFG["hop_s"], BALANCE_CFG["win_s"] / 2
            fh, fo = FORMANT_CFG["hop_s"], FORMANT_CFG["win_s"] / 2
            for j in want:
                sym = phones[j].replace("ː", "")
                if fl[j] is not None and not (fl[j] in OK_FLAGS or (fl[j] == "spirant_rule" and sym in RULE_TWINS)):
                    continue
                fr = frames.get(j)
                if not fr:
                    continue
                t0, t1 = fr[0] * 0.02, (fr[-1] + 1) * 0.02
                rec = {"label": label, "filename": fname, "tok": j, "phone": sym, "speaker": spk, "flags": fl[j] is not None,
                       "cons_s": round(t1 - t0, 3),
                       "centroid_hz": win_mean(bal["centroid_hz"][0], bh, bo, t1 - 0.03, t1 + 0.01),
                       "tilt_db": win_mean(bal["tilt_db"][0], bh, bo, t1 - 0.03, t1 + 0.01)}
                nxt = phones[j + 1][0] in VOWELS if j + 1 < len(phones) else False
                prv = phones[j - 1][0] in VOWELS if j > 0 else False
                for name, on, a, b in (("next", nxt, t1 + 0.01, t1 + 0.05), ("prev", prv, t0 - 0.05, t0 - 0.01)):
                    rec[f"{name}_F1"] = win_mean(F[:, 0], fh, fo, a, b, rel) if on else None
                    rec[f"{name}_F2"] = win_mean(F[:, 1], fh, fo, a, b, rel) if on else None
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_tok += 1
            if n % 50 == 0:
                print(n, len(jobs), n_tok, flush=True)
    print("Q_ACOUSTIC_MEASURE_DONE", n_tok)


def auc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i = {}, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            rank[k] = (i + j + 1) / 2
        i = j
    rp = sum(rank[k] for k, (_, c) in enumerate(allv) if c)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def analyse(paths):
    toks = [json.loads(x) for p in paths for x in open(p, encoding="utf-8")]
    real = [t for t in toks if t["label"] == "real"]
    half = lambda t: int(hashlib.sha256(str(t["speaker"]).encode()).hexdigest(), 16) % 2  # noqa: E731
    print(f"real tokens: q {sum(t['phone'] == 'q' for t in real)}, k {sum(t['phone'] == 'k' for t in real)}, "
          f"speakers {len({t['speaker'] for t in real})}")
    print("-- single features on real speech (AUC q above k; < .5 = q lower), all speakers / each speaker half")
    for ft in FEATS:
        row = []
        for sel in (lambda t: True, lambda t: half(t) == 0, lambda t: half(t) == 1):
            q = [t[ft] for t in real if sel(t) and t["phone"] == "q" and t.get(ft) is not None]
            k = [t[ft] for t in real if sel(t) and t["phone"] == "k" and t.get(ft) is not None]
            a = auc(q, k)
            row.append(f"{a:.2f} ({len(q)}:{len(k)})" if a is not None else "-")
        print(f"  {ft:12s} " + "  ".join(row))
    # combined score: standardised LDA on the features every token has (release spectrum) plus following-vowel formants when present
    for name, use in (("release", ["centroid_hz", "tilt_db"]), ("release+next vowel", ["centroid_hz", "tilt_db", "next_F1", "next_F2"])):
        full = lambda t: all(t.get(u) is not None for u in use)  # noqa: E731
        tr = [t for t in real if half(t) == 0 and full(t)]
        te = [t for t in real if half(t) == 1 and full(t)]
        if min(sum(t["phone"] == p for t in s) for s in (tr, te) for p in "qk") < 10:
            print(f"-- {name}: too few real tokens for a split calibration")
            continue
        X = np.array([[t[u] for u in use] for t in tr], float)
        y = np.array([t["phone"] == "q" for t in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
        Sw = np.cov(Z[y].T) * (y.sum() - 1) + np.cov(Z[~y].T) * ((~y).sum() - 1)
        w = np.linalg.solve(Sw / (len(y) - 2) + 1e-3 * np.eye(len(use)), Z[y].mean(0) - Z[~y].mean(0))
        b = -w @ (Z[y].mean(0) + Z[~y].mean(0)) / 2
        score = lambda t: float(((np.array([t[u] for u in use], float) - mu) / sd) @ w + b)  # noqa: E731
        a = auc([score(t) for t in te if t["phone"] == "q"], [score(t) for t in te if t["phone"] == "k"])
        rq = np.mean([score(t) > 0 for t in te if t["phone"] == "q"])
        rk = np.mean([score(t) > 0 for t in te if t["phone"] == "k"])
        print(f"-- {name}: fit on speaker half 0 ({int(y.sum())} q, {int((~y).sum())} k); held-out speakers AUC {a:.2f}, "
              f"judged q: real q {rq:.2f}, real k {rk:.2f}")
        for label in sorted({t["label"] for t in toks if t["label"] != "real"}):
            g = [t for t in toks if t["label"] == label and full(t)]
            q = [score(t) for t in g if t["phone"] == "q"]
            k = [score(t) for t in g if t["phone"] == "k"]
            if q:
                print(f"     {label:28s} q judged q {np.mean([s > 0 for s in q]):.2f} (n={len(q)}, median score {np.median(q):+.2f})   "
                      + (f"k judged q {np.mean([s > 0 for s in k]):.2f} (n={len(k)}, median {np.median(k):+.2f})" if k else "k: none"))
    print("-- raw medians per label (q | k): " + ", ".join(FEATS))
    for label in ["real"] + sorted({t["label"] for t in toks if t["label"] != "real"}):
        parts = []
        for ft in FEATS:
            q = [t[ft] for t in toks if t["label"] == label and t["phone"] == "q" and t.get(ft) is not None]
            k = [t[ft] for t in toks if t["label"] == label and t["phone"] == "k" and t.get(ft) is not None]
            parts.append(f"{np.median(q):.0f}|{np.median(k):.0f}" if q and k else "-")
        print(f"  {label:28s} " + "  ".join(parts))


if __name__ == "__main__":
    {"measure": measure, "analyse": analyse}[sys.argv[1]](sys.argv[2:])
