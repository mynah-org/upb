"""ES PER floor re-measure: lv60 greedy CTC decode vs expected mapped ids.

Recognizer competence gate for the ES v4 battery (pre-registered floor:
report PER on >=100 real held-out pool rows; admissibility discussion in
V4_BATTERY_DESIGN.md). Same STIT pin mapping rules as census (strict:
rows with unmapped/bad-collapsed phones abstain and are counted).

usage: cpu.sh es_per_floor.py POOL_JSONL MODEL_SNAPSHOT STIT_SRC OUT_JSON [--threads 3] [--max-items N]
"""
import hashlib
import json
import os
import statistics
import sys
from collections import Counter

MAP_CFG = {"equiv": {"ʊ̃": "ʊ"}}
SR16K = 16000


def bad_collapsed(mapped):
    out = []
    for c in mapped.get("collapsed") or []:
        if len(c) >= 3 and c[0] == "ʊ̃" and c[2] == "equiv":
            continue
        out.append(c)
    return out


def edit_distance(a, b):
    """Levenshtein on id sequences (pure)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main(argv):
    pool_path, model_dir, stit_src, out_path = argv[1:5]
    threads = int(argv[argv.index("--threads") + 1]) if "--threads" in argv else 3
    max_items = int(argv[argv.index("--max-items") + 1]) if "--max-items" in argv else 0
    sys.path.insert(0, os.path.abspath(stit_src))
    from stit.ctc_tail import expected_phones, map_phones
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    vocab = {k: int(v) for k, v in json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()
    rows = []
    seen = set()
    for line in open(pool_path):
        r = json.loads(line)
        if r.get("language") != "es" or not r.get("filename") or r["filename"] in seen:
            continue
        seen.add(r["filename"])
        rows.append(r)
    rows = sorted(rows, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
    if max_items:
        rows = rows[:max_items]
    pool_dir = os.path.dirname(os.path.abspath(pool_path))
    pers, reasons = [], Counter()
    tot_err = tot_ref = 0
    for r in rows:
        p = str(r.get("audio") or "")
        wav = p if os.path.isabs(p) and os.path.exists(p) else os.path.join(pool_dir, p)
        if not os.path.exists(wav):
            reasons["missing_audio"] += 1
            continue
        phones = [q for w in str(r.get("ipa") or "").split() for q in expected_phones(w)]
        mapped = map_phones(phones, vocab, MAP_CFG) if phones else None
        if not phones or mapped is None or mapped["unmapped"] or mapped.get("dropped") \
                or bad_collapsed(mapped) or not mapped["ids"]:
            reasons["abstain_mapping"] += 1
            continue
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x16 = x if sr == SR16K else resample_poly(x, SR16K, sr).astype("float32")
        inp = fx(x16, sampling_rate=SR16K, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inp).logits[0]
        pred = logits.argmax(dim=-1).tolist()
        dec = []
        prev = None
        for t in pred:
            if t != prev and t != blank:
                dec.append(int(t))
            prev = t
        ref = [int(v) for v in mapped["ids"]]
        err = edit_distance(dec, ref)
        pers.append(err / max(len(ref), 1))
        tot_err += err
        tot_ref += len(ref)
    out = {"status": "COMPLETE", "n_selected": len(rows), "n_measured": len(pers),
           "abstain_reasons": dict(reasons),
           "PER_micro": tot_err / max(tot_ref, 1),
           "PER_median_row": statistics.median(pers) if pers else None,
           "PER_mean_row": statistics.mean(pers) if pers else None}
    json.dump(out, open(out_path, "w"), indent=1)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
