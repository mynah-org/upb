"""Extract stop tokens from Georgian real speech for contrast-probe validation.

For each selected utterance: letter-route IPA (deterministic Mkhedruli map,
same table as ka_gate.py), CTC forced alignment with the PINNED recognizer
(xlsr-53-espeak-cv-ft@2c733782da) using COLLAPSED ids (ejectives->plain twin,
aspiration stripped where NEUTRAL applies) via STIT viterbi_states
(phone-index convention, post S69-04 fix). Per target stop token (pʼ tʼ kʼ /
pʰ tʰ kʰ / b d g, labial+coronal+velar) records:
- span frames (recognizer 50 Hz) + samples,
- hidden-state means (layers 8/12/16/20) over span+-1 frame,
- acoustic features: closure frames, pre-burst voicing ratio, burst energy
  rise, post-burst aspiration-noise energy, spectral tilt of burst frame,
  post-release 60 ms high-frequency energy ratio,
- context: intervocalic / word-initial / cluster-adjacent, preceding/following
  phone class, word position.

Also extracts hull unaspirated stops [p t k] from it/es/cs replay_h1 rows
(intervocalic) as hard negatives (same pipeline, source=hull).

Selection: ka rows with >=1 target stop in singleton context (vowel letters
adjacent in letter route), cap per row, deterministic order. Writes JSONL.

usage: ka_probe_extract.py KA_SPEECH_DIR(HF snapshot data/ka_ge) KA_RECEIPT
       HULL_MANIFEST(p replay_h1) OUT.jsonl [max_ka_rows]
GPU intended (cuda if available else cpu).
"""
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

# --- letter route (copied from ka_gate.py for self-containment) ---
LETTER2IPA = {
    "ა": "ɑ", "ბ": "b", "გ": "ɡ", "დ": "d", "ე": "ɛ", "ვ": "v", "ზ": "z",
    "თ": "tʰ", "ი": "i", "კ": "kʰ", "ლ": "l", "მ": "m", "ნ": "n", "ო": "ɔ",
    "პ": "pʼ", "ჟ": "ʒ", "რ": "r", "ს": "s", "ტ": "tʼ", "უ": "u", "ფ": "pʰ",
    "ქ": "kʼ", "ღ": "ʁ", "ყ": "qʼ", "შ": "ʃ", "ჩ": "tʃʰ", "ც": "tsʰ",
    "ძ": "dz", "წ": "tsʼ", "ჭ": "tʃʼ", "ხ": "χ", "ჯ": "dʒ", "ჰ": "h",
}
VOWELS = {"ɑ", "ɛ", "i", "ɔ", "u"}
EJ = {"pʼ", "tʼ", "kʼ"}
ASP = {"pʰ", "tʰ", "kʰ"}
VOI = {"b", "d", "ɡ"}
PLACE = {"pʼ": "lab", "pʰ": "lab", "b": "lab", "tʼ": "cor", "tʰ": "cor",
         "d": "cor", "kʼ": "vel", "kʰ": "vel", "ɡ": "vel"}
COLLAPSE = {"pʼ": "p", "tʼ": "t", "kʼ": "k", "pʰ": "p", "tʰ": "t", "kʰ": "k",
            "tsʼ": "ts", "tʃʼ": "tʃ", "tsʰ": "ts", "tʃʰ": "tʃ", "qʼ": "k"}
PUNCT = set(".,!?;:—«»„“”‘’()[]{}<>\"'")


def to_ipa(text):
    toks = []
    for ch in text:
        if ch in LETTER2IPA:
            toks.append(LETTER2IPA[ch])
        elif ch.isspace() or ch in PUNCT:
            toks.append("|")
    return toks


def acoustic_feats(x, a_samp, b_samp, sr=16000):
    import numpy as np
    seg = x[a_samp:b_samp]
    if len(seg) < 16:
        return None
    # closure voicing: fraction of 5ms frames with rms > 30% of seg max rms (pre-burst half)
    def rms_frames(s, win=80):
        if len(s) < win:
            return np.array([float(np.sqrt((s ** 2).mean()))]) if len(s) else np.array([0.0])
        return np.array([float(np.sqrt((s[i:i + win] ** 2).mean()))
                         for i in range(0, len(s) - win + 1, win)])
    closure = seg[:max(1, len(seg) // 2)]
    fr = rms_frames(closure)
    voicing = float((fr > 0.3 * max(fr.max(), 1e-9)).mean()) if len(fr) else 0.0
    # burst: max energy-rise point in seg
    fr_all = rms_frames(seg)
    if len(fr_all) < 2:
        return None
    rise = int(np.argmax(np.diff(fr_all)))
    burst_pos = rise * 80
    # aspiration noise: HF energy ratio in 0-60ms after burst vs burst frame energy
    post = x[a_samp + burst_pos:a_samp + burst_pos + int(0.06 * sr)]
    burst_fr = x[a_samp + burst_pos:a_samp + burst_pos + 80]
    def hf_ratio(s):
        if len(s) < 32:
            return 0.0
        sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        hi = sp[len(sp) // 2:].sum()
        tot = sp.sum() + 1e-12
        return float(hi / tot)
    return {
        "closure_voicing": voicing,
        "burst_rise_frame": int(rise),
        "post60_hf_ratio": hf_ratio(post),
        "burst_hf_ratio": hf_ratio(burst_fr),
        "seg_rms": float(np.sqrt((seg ** 2).mean())),
        "span_ms": float(len(seg) / sr * 1000),
    }


def main():
    ka_dir, receipt_p, hull_man_p, out_p = sys.argv[1:5]
    max_ka = int(sys.argv[5]) if len(sys.argv) > 5 else 1200
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones, viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval().to(dev)
    LAYERS = [8, 12, 16, 20]

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    def run_rec(x):
        inp = fx(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            out = model(inp, output_hidden_states=True)
        lp = torch.log_softmax(out.logits[0].float(), -1).cpu().numpy()
        hid = {L: out.hidden_states[L][0].float().cpu().numpy() for L in LAYERS}
        return lp, hid

    def process(x, toks_collapsed, toks_orig, meta, source):
        """Return records for target stops in this utterance."""
        ids, _, _ = to_ids(toks_collapsed, voc, neutral=True)
        if ids is None or len(ids) < 3:
            return [], "unrepresentable"
        lp, hid = run_rec(x)
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            return [], "viterbi_fail"
        recs = []
        for idx, tok in enumerate(toks_orig):
            cls = None
            if tok in EJ:
                cls = "EJ"
            elif tok in ASP:
                cls = "ASP"
            elif tok in VOI:
                cls = "VOI"
            elif source == "hull" and tok in ("p", "t", "k"):
                cls = "HULLPLAIN"
            if cls is None or idx >= len(ids):
                continue
            prev_tok = toks_orig[idx - 1] if idx > 0 else "|"
            next_tok = toks_orig[idx + 1] if idx + 1 < len(toks_orig) else "|"
            ctx = ("intervocalic" if prev_tok in VOWELS and next_tok in VOWELS
                   else "initial" if prev_tok == "|" and next_tok in VOWELS
                   else "other")
            frames_of = [t for t, s_ in enumerate(vit) if s_ == idx]
            if not frames_of:
                continue
            (f0, f1) = frames_of[0], frames_of[-1]
            a_s, b_s = int(f0 * 320), int((f1 + 1) * 320)
            feats = acoustic_feats(x, a_s, min(b_s, len(x)))
            if feats is None:
                continue
            rec = dict(meta)
            rec.update({
                "source": source, "cls": cls, "tok": tok,
                "place": PLACE.get(tok, "hull"),
                "ctx": ctx, "prev": prev_tok, "next": next_tok,
                "frame0": int(f0), "frame1": int(f1),
                **feats,
            })
            for L in LAYERS:
                h = hid[L]
                lo, hi = max(0, f0 - 1), min(len(h), f1 + 2)
                rec[f"h{L}"] = h[lo:hi].mean(0).astype(np.float32).tolist()
            recs.append(rec)
        return recs, "ok"

    out = []
    stats = Counter()
    # --- Georgian ---
    rec = json.loads(Path(receipt_p).read_text(encoding="utf-8"))
    ka_rows = rec["donor"] + rec["pool_head"] + rec["eval"]
    # expand pool: receipt only stored pool_head; read full split tsvs via KA dir
    ka_dir_p = Path(ka_dir)
    all_rows = []
    for split in ("train", "dev", "test"):
        tsv = ka_dir_p / f"{split}.tsv"
        if not tsv.exists():
            continue
        for line in open(tsv, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            all_rows.append({"id": parts[0], "wav": parts[1],
                             "text": parts[3], "gender": parts[6],
                             "split": split})
    print(f"ka rows total {len(all_rows)}", flush=True)
    done = 0
    for r in all_rows:
        if done >= max_ka:
            break
        toks = to_ipa(r["text"])
        toks_nosep = [t for t in toks if t != "|"]
        if not any(t in EJ or t in ASP or t in VOI for t in toks_nosep):
            continue
        wav_path = ka_dir_p / "audio" / r["split"] / r["wav"]
        if not wav_path.exists():
            # receipt-mounted layout fallback (KA-GATE/audio/<split>)
            wav_path = Path(ka_dir) / "audio" / r["split"] / r["wav"]
        if not wav_path.exists():
            stats["missing_wav"] += 1
            continue
        toks_coll = [COLLAPSE.get(t, t) for t in toks_nosep]
        meta = {"filename": f"ka_{r['split']}_{r['wav']}", "speaker": f"{r['gender']}_{r['id']}",
                "gender": r["gender"], "split": r["split"]}
        try:
            recs, why = process(read16(str(wav_path)), toks_coll, toks_nosep, meta, "ka")
        except Exception as e:
            stats[f"err_{type(e).__name__}"] += 1
            continue
        stats[why] += len(recs) if recs else 1
        out.extend(recs)
        done += 1
        if done % 100 == 0:
            print(f"ka done {done} tokens {len(out)}", flush=True)
    # --- Hull negatives (it/es/cs intervocalic plain stops) ---
    hull_rows = [json.loads(l) for l in open(hull_man_p) if l.strip()]
    hull_done = 0
    for r in hull_rows:
        if r.get("language") not in ("it", "es", "cs"):
            continue
        toks = [ph for w in (r.get("ipa") or "").split() for ph in expected_phones(w)]
        if not any(t in ("p", "t", "k") for t in toks):
            continue
        meta = {"filename": r.get("filename"), "speaker": str(r.get("speaker")),
                "gender": "?", "split": "hull"}
        try:
            recs, why = process(read16(r["audio"]), toks, toks, meta, "hull")
        except Exception as e:
            stats[f"hull_err_{type(e).__name__}"] += 1
            continue
        keep = [x for x in recs if x["cls"] == "HULLPLAIN"]
        out.extend(keep)
        hull_done += 1
        if hull_done >= 2500:
            break
    with open(out_p, "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("stats:", dict(stats))
    print("tokens:", Counter((r["source"], r["cls"]) for r in out))
    print("WROTE", out_p, len(out))


if __name__ == "__main__":
    main()
