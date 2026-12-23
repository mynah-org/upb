"""Sec.69c locked-measurer scoring (worker CPU via cpu.sh).

Trains the LDA probe on real PT pool speech at the LOCKED front-end
(--layer L --pool mean|centre3, chosen by sweep69c under the sec.69c
selection rule, blind to steered cells), then scores generated wavs:
per-pair M at the differing segment, non-target oral-vowel shift
(C1-C9), muffled-clean_host negative control (4 kHz brick-wall
lowpass), anchor real-distribution overlap, and decide69c verdict.
Random-vector control is NOT produced here (needs GPU generation);
controls["random_median"] stays None unless --random-dir is given.
usage: cpu.sh acoustic_probe69c.py REAL_POOL_JSONL ANCHOR_WAV_DIR \
    CELL_C9_DIR CELL_C2_DIR CELL_C1_DIR CELL_C3_DIR \
    MODEL_SNAPSHOT STIT_SRC OUT_JSON --layer L --pool mean|centre3 \
    [--threads 3] [--panel PANEL_JSONL] [--random-dir DIR]
"""
import hashlib
import json
import os
import statistics
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acoustic_leg import SOURCES, decide69c, find_wav  # noqa: E402

ORAL_BASES = {"a", "ɐ", "e", "ɛ", "i", "ɪ", "o", "ɔ", "u", "ʊ", "ɨ", "ə", "ɘ", "y", "ø", "ɯ", "ɤ"}
NASAL_PRECOMPOSED = {"ã", "ẽ", "ĩ", "õ", "ũ", "ɐ̃", "ɔ̃"}


def base_glyph(phone):
    return "".join(ch for ch in phone if not unicodedata.category(ch).startswith("M"))


def is_nasal(phone):
    return "̃" in phone or phone in NASAL_PRECOMPOSED


def is_oral_vowel(phone):
    return (not is_nasal(phone)) and base_glyph(phone) in ORAL_BASES and len(base_glyph(phone)) == 1


def segment_features(hidden, path, n_phones, pool):
    import numpy as np
    out = {}
    for j in range(n_phones):
        frames = [t for t, s in enumerate(path) if s == j]
        if not frames:
            continue
        if pool == "centre3":
            c = len(frames) // 2
            frames = frames[max(0, c - 1):min(len(frames), c + 2)]
        out[j] = hidden[frames].mean(axis=0)
    return out


def main(argv):
    (pool_path, anchor_dir, c9_dir, c2_dir, c1_dir, c3_dir,
     model_dir, stit_src, out_path) = argv[1:10]
    layer, pool, threads = 12, "mean", 3
    panel_path, random_dir = None, None
    if "--layer" in argv:
        layer = int(argv[argv.index("--layer") + 1])
    if "--pool" in argv:
        pool = argv[argv.index("--pool") + 1]
    if "--threads" in argv:
        threads = int(argv[argv.index("--threads") + 1])
    if "--panel" in argv:
        panel_path = argv[argv.index("--panel") + 1]
    if "--random-dir" in argv:
        random_dir = argv[argv.index("--random-dir") + 1]
    assert pool in ("mean", "centre3")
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

    def extract_x(x16):
        inp = fx(x16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        hidden = out.hidden_states[layer][0].float().numpy()
        lp = torch.log_softmax(out.logits[0].float(), dim=-1).numpy()
        return hidden, lp

    def read16(wav):
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    def lowpass4k(x16):
        X = np.fft.rfft(x16)
        f = np.fft.rfftfreq(len(x16), 1.0 / 16000.0)
        X[f > 4000.0] = 0
        return np.fft.irfft(X, len(x16)).astype("float32")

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
    X_tr, y_tr, X_te, y_te = [], [], [], []
    reasons = Counter()
    for r in rows:
        wav = str(r["audio"])
        if not os.path.exists(wav):
            reasons["audio_missing"] += 1
            continue
        held = int(hashlib.md5(str(r.get("speaker") or "").encode()).hexdigest(), 16) % 3 == 0
        try:
            hidden, lp = extract_x(read16(wav))
        except Exception:  # noqa: BLE001
            reasons["extract_error"] += 1
            continue
        got, flat = align(str(r.get("ipa") or ""), lp)
        if got is None:
            reasons["align_abstain"] += 1
            continue
        _ids, path = got
        feats = segment_features(hidden, path, len(flat), pool)
        for j, ph in enumerate(flat):
            if j not in feats:
                reasons["train_empty_span"] += 1
                continue
            if is_nasal(ph):
                lab = 1
            elif is_oral_vowel(ph):
                lab = 0
            else:
                continue
            (X_te if held else X_tr).append(feats[j])
            (y_te if held else y_tr).append(lab)
    auc = None
    clf = None
    held_scores = []
    if X_tr and X_te and len(set(y_tr)) == 2 and len(set(y_te)) == 2:
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(np.array(X_tr), np.array(y_tr))
        held_scores = clf.decision_function(np.array(X_te))
        auc = float(roc_auc_score(y_te, held_scores))
    print(json.dumps({"train": len(y_tr), "held": len(y_te), "auc": auc,
                     "layer": layer, "pool": pool}), flush=True)
    if clf is None:
        print(json.dumps({"verdict": "INCONCLUSIVE-measurer-training"}))
        return 0
    q1, q3 = (float(np.percentile(held_scores, 25)), float(np.percentile(held_scores, 75)))
    iqr = q3 - q1
    lo_b, hi_b = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    ipas = {}
    for line in open(panel_path or pool_path):
        if line.strip():
            r = json.loads(line)
            ipas[r["filename"]] = str(r.get("ipa") or "")
    pairs = sorted({fn[:-len("__base")] for fn in ipas if fn.endswith("__base")})
    cell_dirs = {"C9": c9_dir, "C2": c2_dir, "C1": c1_dir, "C3": c3_dir}
    if random_dir:
        cell_dirs["CRAND"] = random_dir
    records, nontarget_dM, greasons = {}, {}, Counter()
    muff_diffs, rand_diffs = [], []
    for pair in pairs:
        host_ipa = ipas.get(pair + "__base", "")
        mod_ipa = ipas.get(pair + "__replace_nasal", "")
        if not host_ipa or not mod_ipa:
            greasons["pair_ipa_missing"] += 1
            records[pair] = {s: None for s in SOURCES}
            continue
        fh = [p for w in host_ipa.split() for p in expected_phones(w)]
        fm = [p for w in mod_ipa.split() for p in expected_phones(w)]
        mh, mm = map_phones(fh, vocab), map_phones(fm, vocab)
        if mh["unmapped"] or mm["unmapped"] or mh.get("dropped") or mh.get("collapsed"):
            greasons["unmapped_or_dropped"] += 1
            records[pair] = {s: None for s in SOURCES}
            continue
        ih = [int(x) for x in mh["ids"]]
        im = [int(x) for x in mm["ids"]]
        if len(ih) != len(im):
            greasons["length_mismatch"] += 1
            records[pair] = {s: None for s in SOURCES}
            continue
        diffs = [i for i, (a, b) in enumerate(zip(ih, im)) if a != b]
        if len(diffs) != 1:
            greasons[f"diff_{len(diffs)}"] += 1
            records[pair] = {s: None for s in SOURCES}
            continue
        j = diffs[0]
        wavs = {"clean_host": find_wav(anchor_dir, pair, "base"),
                "clean_mod": find_wav(anchor_dir, pair, "replace_nasal"),
                "muffled": find_wav(anchor_dir, pair, "base")}
        for cell, d in cell_dirs.items():
            wavs[cell] = find_wav(d, pair, "base")
        rec, nt_by_src = {}, {}
        for src, wav in wavs.items():
            if wav is None:
                greasons[f"wav_missing_{src}"] += 1
                if src != "muffled":
                    rec[src] = None
                continue
            x16 = read16(wav)
            if src == "muffled":
                x16 = lowpass4k(x16)
            hidden, lp = extract_x(x16)
            got, flat = align(host_ipa, lp)
            if got is None:
                greasons[f"align_abstain_{src}"] += 1
                if src != "muffled":
                    rec[src] = None
                continue
            _ids, path = got
            feats = segment_features(hidden, path, len(flat), pool)
            if j not in feats:
                greasons[f"empty_span_{src}"] += 1
                if src != "muffled":
                    rec[src] = None
                continue
            score = float(clf.decision_function(feats[j].reshape(1, -1))[0])
            nt_vals = [float(clf.decision_function(f.reshape(1, -1))[0])
                       for jj, f in feats.items()
                       if jj != j and jj < len(flat) and is_oral_vowel(flat[jj])]
            nt_by_src[src] = statistics.mean(nt_vals) if nt_vals else None
            if src == "muffled":
                rec.setdefault("_muffled_M", score)
            elif src == "CRAND":
                rec.setdefault("_rand_M", score)
            else:
                rec[src] = {"M": score}
        for s in SOURCES:
            rec.setdefault(s, None)
        if rec.get("_muffled_M") is not None and rec.get("clean_host"):
            muff_diffs.append(rec["_muffled_M"] - rec["clean_host"]["M"])
        if rec.get("_rand_M") is not None and rec.get("C9"):
            rand_diffs.append(rec["_rand_M"] - rec["C9"]["M"])
        if nt_by_src.get("C1") is not None and nt_by_src.get("C9") is not None:
            nontarget_dM[pair] = nt_by_src["C1"] - nt_by_src["C9"]
        records[pair] = {s: rec[s] for s in SOURCES}
    ch = [records[p]["clean_host"]["M"] for p in pairs if records[p].get("clean_host")]
    cm = [records[p]["clean_mod"]["M"] for p in pairs if records[p].get("clean_mod")]
    anchor_ok = bool(ch and cm and lo_b <= statistics.median(ch) <= hi_b
                     and lo_b <= statistics.median(cm) <= hi_b)
    controls = {"muffled_median": statistics.median(muff_diffs) if muff_diffs else None,
                "random_median": statistics.median(rand_diffs) if rand_diffs else None}
    decision = decide69c(records, controls=controls, nontarget_dM=nontarget_dM,
                         anchor_in_real_iqr=anchor_ok)
    decision["probe"] = {"held_out_auc": auc, "layer": layer, "pool": pool,
                         "train_segments": len(y_tr), "held_segments": len(y_te),
                         "real_iqr_bounds": [lo_b, hi_b]}
    out = {"records": records, "nontarget_dM": nontarget_dM, "controls": controls,
           "reasons": dict(greasons), "decision": decision}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({"decision": decision, "reasons": dict(greasons)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
