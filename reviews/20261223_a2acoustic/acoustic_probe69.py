"""Sec.69b acoustic probe measurer (worker CPU via cpu.sh).

Front-end: frozen lv60 wav2vec2 (snapshot ae45363b), hidden layer 12.
Alignment: stit.ctc_tail forced viterbi on expected_phones(IPA).
Segments: vowel phones from the alignment; label nasal iff the phone
string carries combining tilde U+0303 (or is a precomposed nasal
vowel glyph), oral iff its base (diacritic-stripped) is in the oral
vowel inventory observed in the pool.
Probe: LDA (sklearn, shrinkage=auto) on segment-mean features,
speaker-disjoint train/held-out split (speaker hash % 3 == 0 held out).
M_ac for a generated wav = LDA decision value at the differing
segment (host-alignment span frames, segment-mean feature).

Calibration (evaluated and printed BEFORE steered contrasts):
held-out real AUC; clean anchor separation. Decision = sec.69 rule
with M_ac in place of M (decide() imported from acoustic_leg.py).

Usage:
  cpu.sh acoustic_probe69.py REAL_POOL_JSONL ANCHOR_WAV_DIR \
      CELL_C9_DIR CELL_C2_DIR CELL_C1_DIR CELL_C3_DIR \
      MODEL_SNAPSHOT STIT_SRC OUT_JSON [--threads 3] [--layer 12]
"""
import glob
import hashlib
import json
import os
import statistics
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acoustic_leg import SOURCES, decide, find_wav  # noqa: E402

ORAL_BASES = {"a", "ɐ", "e", "ɛ", "i", "ɪ", "o", "ɔ", "u", "ʊ", "ɨ", "ə", "ɘ", "y", "ø", "ɯ", "ɤ"}
NASAL_PRECOMPOSED = {"ã", "ẽ", "ĩ", "õ", "ũ", "ɐ̃", "ɔ̃", "ĩ"}


def base_glyph(phone):
    return "".join(ch for ch in phone if not unicodedata.category(ch).startswith("M"))


def is_nasal(phone):
    return "̃" in phone or phone in NASAL_PRECOMPOSED


def is_oral_vowel(phone):
    return (not is_nasal(phone)) and base_glyph(phone) in ORAL_BASES and len(base_glyph(phone)) == 1


def segment_features(hidden, path, n_phones):
    """{phone_idx: mean feature} over frames assigned to that phone state."""
    import numpy as np
    out = {}
    for j in range(n_phones):
        frames = [t for t, s in enumerate(path) if s == j]
        if frames:
            out[j] = hidden[frames].mean(axis=0)
    return out


def main(argv):
    (pool_path, anchor_dir, c9_dir, c2_dir, c1_dir, c3_dir,
     model_dir, stit_src, out_path) = argv[1:10]
    threads = 3
    layer = 12
    if "--threads" in argv:
        threads = int(argv[argv.index("--threads") + 1])
    if "--layer" in argv:
        layer = int(argv[argv.index("--layer") + 1])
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

    def extract(wav):
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x16 = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
        inp = fx(x16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        hidden = out.hidden_states[layer][0].float().numpy()
        lp = torch.log_softmax(out.logits[0].float(), dim=-1).numpy()
        return hidden, lp

    def align(ipa, lp):
        flat = [p for w in ipa.split() for p in expected_phones(w)]
        mapped = map_phones(flat, vocab)
        if mapped["unmapped"] or mapped.get("dropped") or mapped.get("collapsed"):
            return None, flat, None
        ids = [int(x) for x in mapped["ids"]]
        path = viterbi_states(lp, ids, blank)
        if path is None:
            reasons["align_infeasible"] += 1
            continue
        return (ids, path), flat, mapped

    # --- real-pool segment corpus ---
    rows = [json.loads(l) for l in open(pool_path) if l.strip()]
    rows = [r for r in rows if r.get("language") == "pt"]
    X_tr, y_tr, X_te, y_te = [], [], [], []
    reasons = Counter()
    vowel_inventory = Counter()
    for r in rows:
        wav = str(r["audio"])
        if not os.path.exists(wav):
            reasons["audio_missing"] += 1
            continue
        speaker = str(r.get("speaker") or "")
        held = int(hashlib.md5(speaker.encode()).hexdigest(), 16) % 3 == 0
        try:
            hidden, lp = extract(wav)
        except Exception:  # noqa: BLE001
            reasons["extract_error"] += 1
            continue
        got, flat, _ = align(str(r.get("ipa") or ""), lp)
        if got is None:
            reasons["align_abstain"] += 1
            continue
        ids, path = got
        feats = segment_features(hidden, path, len(ids))
        for j, ph in enumerate(flat):
            if is_nasal(ph) or is_oral_vowel(ph):
                vowel_inventory[ph] += 1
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
    if X_tr and X_te and len(set(y_tr)) == 2 and len(set(y_te)) == 2:
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(np.array(X_tr), np.array(y_tr))
        auc = float(roc_auc_score(y_te, clf.decision_function(np.array(X_te))))
    print(json.dumps({"train_segments": len(y_tr), "held_segments": len(y_te),
                      "nasal_train": sum(y_tr), "held_auc": auc,
                      "vowel_inventory_top": vowel_inventory.most_common(12),
                      "reasons": dict(reasons)}), flush=True)
    if clf is None:
        print(json.dumps({"verdict": "INCONCLUSIVE-measurer-training"}))
        return 0

    # --- generated wav scoring ---
    panel_path = pool_path
    if "--panel" in argv:
        panel_path = argv[argv.index("--panel") + 1]
    ipas = {}
    for line in open(panel_path):
        if line.strip():
            r = json.loads(line)
            ipas[r["filename"]] = str(r.get("ipa") or "")
    pairs = sorted({fn[:-len("__base")] for fn in ipas if fn.endswith("__base")})
    cell_dirs = {"C9": c9_dir, "C2": c2_dir, "C1": c1_dir, "C3": c3_dir}
    records = {}
    greasons = Counter()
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
                "clean_mod": find_wav(anchor_dir, pair, "replace_nasal")}
        for cell, d in cell_dirs.items():
            wavs[cell] = find_wav(d, pair, "base")
        rec = {}
        for src, wav in wavs.items():
            if wav is None:
                greasons[f"wav_missing_{src}"] += 1
                rec[src] = None
                continue
            hidden, lp = extract(wav)
            got, _flat, _ = align(host_ipa, lp)
            if got is None:
                greasons[f"align_abstain_{src}"] += 1
                rec[src] = None
                continue
            _ids, path = got
            feats = segment_features(hidden, path, len(ih))
            if j not in feats:
                greasons[f"empty_span_{src}"] += 1
                rec[src] = None
                continue
            score = float(clf.decision_function(feats[j].reshape(1, -1))[0])
            # context: LDA score averaged over non-target vowel segments
            ctx_vals = [float(clf.decision_function(f.reshape(1, -1))[0])
                        for jj, f in feats.items() if jj != j]
            rec[src] = {"M": score, "context": statistics.mean(ctx_vals) if ctx_vals else None}
        records[pair] = rec
    decision = decide(records)
    decision["probe"] = {"held_out_auc": auc, "train_segments": len(y_tr),
                         "held_segments": len(y_te), "layer": layer,
                         "front_end": "lv60 wav2vec2 hidden"}
    out = {"records": records, "reasons": dict(greasons), "decision": decision}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({"decision": decision, "reasons": dict(greasons)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
