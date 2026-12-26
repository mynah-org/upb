"""Georgian screen readout: domain-probe scoring of generated ka audio.

Trains the frozen per-place domain probes (lab/cor: RT positives; vel:
real+RT positives; negatives RT ASP/VOI + TTS-PT plain) from worker token
files, extracts stop tokens from a generation ev-dir (letter-route IPA from
its eval_manifest), scores them, and reports per-place recall on EJ tokens
+ FA on ASP/VOI twin tokens in generated audio, with Wilson CIs and
alignment coverage. CPU (recognizer on CPU) unless cuda visible.

usage: ka_readout.py RT_TOK REAL_TOK TTSPT_TOK EV_DIR OUT.json

Retrofit (2026-12-26): same argv and aggregate JSON as ka_readout.py
(original untouched), plus a per-token dump for ka_paired_bootstrap.py at
<OUT minus trailing .json>_pertoken.jsonl (e.g. readout.json ->
readout_pertoken.jsonl). One row per scored token: {item_id, sentence_id,
place, cls, segment, ctx, following_vowel, score, thr, aligned: true,
frames} with item_id == sentence_id == manifest filename (the readout has
no separate item/sentence ids), segment = tok, following_vowel = next
token (a vowel for every primary-context scored token, by construction).
checkpoint/arm/gen_seed/prompt_id (COMPOSITIONAL_DESIGN sec.6) are NOT
emitted: they are not in scope in ka_readout.py, deriving them from
EV_DIR would fabricate values, and ka_paired_bootstrap.py treats them as
optional. One {item_id, sentence_id, aligned: false, reason} row per
trace exiting before alignment completes; reasons: no_manifest_row,
wav_not_found, ids_none, ids_too_short, ids_len_mismatch,
viterbi_failed. Aligned items yielding zero primary scored tokens emit
no row (the bootstrap loader has no aligned-zero-token row form); the
aggregate coverage formula is unchanged. A trace without a filename, or
a scored token that cannot be mapped, raises (fail closed).
"""
import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

RT_P, REAL_P, TTSPT_P, EV_DIR, OUT = sys.argv[1:6]
PRIMARY = {"intervocalic", "initial"}
PLACE_OF = {"pʼ": "lab", "pʰ": "lab", "b": "lab", "tʼ": "cor", "tʰ": "cor",
            "d": "cor", "kʼ": "vel", "kʰ": "vel", "ɡ": "vel"}
CLS_OF = {"pʼ": "EJ", "tʼ": "EJ", "kʼ": "EJ", "pʰ": "ASP", "tʰ": "ASP",
          "kʰ": "ASP", "b": "VOI", "d": "VOI", "ɡ": "VOI"}
COLLAPSE = {"pʼ": "p", "tʼ": "t", "kʼ": "k", "pʰ": "p", "tʰ": "t", "kʰ": "k",
            "tsʼ": "ts", "tʃʼ": "tʃ", "tsʰ": "ts", "tʃʰ": "tʃ", "qʼ": "k"}

# Per-token dump helpers (retrofit). Pure stdlib so they unit-test without
# torch/the CTC model; schema matches ka_paired_bootstrap.normalize_dump.
DUMP_PLACES = ("lab", "cor", "vel")
DUMP_CLASSES = ("EJ", "ASP", "VOI")
DUMP_VOWELS = {"ɑ", "ɛ", "i", "ɔ", "u"}  # mirrors VOW inside main()


def pertoken_path(out):
    """Dump path convention: OUT minus trailing .json, plus _pertoken.jsonl."""
    s = str(out)
    return s[:-5] + "_pertoken.jsonl" if s.endswith(".json") else s + "_pertoken.jsonl"


def scored_row(item_id, place, cls, segment, ctx, following_vowel,
               score, thr, frames):
    """One aligned dump row; raises ValueError on any unmappable field."""
    if not item_id:
        raise ValueError("scored_row: missing item_id (trace filename)")
    if place not in DUMP_PLACES:
        raise ValueError(f"scored_row: bad place {place!r}")
    if cls not in DUMP_CLASSES:
        raise ValueError(f"scored_row: bad cls {cls!r}")
    if not segment:
        raise ValueError("scored_row: missing segment")
    if ctx not in PRIMARY:
        raise ValueError(f"scored_row: non-primary ctx {ctx!r} cannot be scored")
    if following_vowel not in DUMP_VOWELS:
        raise ValueError(f"scored_row: following_vowel {following_vowel!r} not a vowel")
    if not (isinstance(score, (int, float)) and math.isfinite(score)):
        raise ValueError(f"scored_row: non-finite score {score!r}")
    if not (isinstance(thr, (int, float)) and math.isfinite(thr)):
        raise ValueError(f"scored_row: non-finite thr {thr!r}")
    frames = list(frames) if frames is not None else []
    if not frames or not all(isinstance(f, int) for f in frames):
        raise ValueError("scored_row: missing/invalid frames")
    return {"item_id": str(item_id), "sentence_id": str(item_id),
            "place": place, "cls": cls, "segment": segment, "ctx": ctx,
            "following_vowel": following_vowel, "score": float(score),
            "thr": float(thr), "aligned": True, "frames": frames}


def unaligned_row(item_id, reason):
    """One unaligned dump row; raises ValueError on missing id/reason."""
    if not item_id:
        raise ValueError("unaligned_row: missing item_id (trace filename)")
    if not reason:
        raise ValueError("unaligned_row: missing reason")
    return {"item_id": str(item_id), "sentence_id": str(item_id),
            "aligned": False, "reason": str(reason)}


def ids_failure_reason(ids, n_toks):
    """Reason for the ids gate in main(), or None when ids are usable."""
    if ids is None:
        return "ids_none"
    if len(ids) < 3:
        return "ids_too_short"
    if len(ids) != n_toks:
        return "ids_len_mismatch"
    return None


def write_pertoken_dump(rows, out):
    """Write rows as JSONL to pertoken_path(out); return the dump path."""
    path = pertoken_path(out)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def part(fn):
    return int(hashlib.sha256(fn.encode()).hexdigest(), 16) % 3


def ridge_fit(X, y, lam=10.0):
    import numpy as np
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def load(p):
        return [json.loads(l) for l in open(p) if l.strip()]

    rt, real, tts_pt = load(RT_P), load(REAL_P), load(TTSPT_P)

    def rt_sub(rows, cls, place, split):
        return [r for r in rows if r["source"] == "ka" and r["cls"] == cls
                and r["place"] == place and r["ctx"] in PRIMARY
                and part(r["filename"]) == split]

    def tts_sub(place, split):
        return [r for r in tts_pt if r["place"] == place and r["ctx"] in PRIMARY
                and part(r["filename"]) == split]

    probes = {}
    for place in ["lab", "cor", "vel"]:
        pool_real = (place == "vel")
        tr_p = rt_sub(rt + real if pool_real else rt, "EJ", place, 0)
        tr_n = []
        for src_rows, c in ((rt, "ASP"), (rt, "VOI")):
            sub = rt_sub(src_rows, c, place, 0)
            sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
            tr_n.extend(sub[:2 * len(tr_p)])
        sub = tts_sub(place, 0)
        sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n.extend(sub[:2 * len(tr_p)])
        Xtr = np.array([np.array(r["h16"], dtype=np.float64) for r in tr_p + tr_n])
        ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
        m = ridge_fit(Xtr, ytr)
        dv_p = rt_sub(rt + real if pool_real else rt, "EJ", place, 1)
        dv_a = rt_sub(rt, "ASP", place, 1)
        dv_t = tts_sub(place, 1)
        s_p = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_p]))
        s_a = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_a]))
        s_t = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_t])) if dv_t else np.array([])
        best_t, best_rec = None, -1
        for t in np.quantile(s_p, np.linspace(0.02, 0.995, 80)):
            if len(s_a) and float((s_a >= t).mean()) > 0.05:
                continue
            if len(s_t) and float((s_t >= t).mean()) > 0.10:
                continue
            rec = float((s_p >= t).mean())
            if rec > best_rec:
                best_rec, best_t = rec, float(t)
        probes[place] = (m, best_t if best_t is not None else float(np.quantile(s_p, 0.99)))
        print(place, "thr", probes[place][1], "dev recall", best_rec, flush=True)

    # extract tokens from generated audio
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval().to(dev)
    man = {}
    for l in open(os.path.join(EV_DIR, "eval_manifest.jsonl")):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    traces = [json.loads(l) for l in open(os.path.join(EV_DIR, "eos_traces.jsonl")) if l.strip()]
    VOW = {"ɑ", "ɛ", "i", "ɔ", "u"}

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    scored = []  # (place, cls, score, thr)
    dump_rows = []  # per-token dump rows (retrofit; see module docstring)
    n_aligned = n_items = 0
    for tr in traces:
        fn = tr.get("filename")
        if not fn:
            raise ValueError("ka_readout2: trace without filename; "
                             "per-token dump mapping impossible (fail closed)")
        row = man.get(fn)
        if row is None:
            dump_rows.append(unaligned_row(fn, "no_manifest_row"))
            continue
        stem = os.path.splitext(os.path.basename(fn))[0]
        wavp = None
        for cand in (os.path.join(EV_DIR, "wav", f"upb_true_cfg2__{stem}__s11.wav"),
                     os.path.join(EV_DIR, "wav", stem + ".wav")):
            if os.path.exists(cand):
                wavp = cand
                break
        if wavp is None:
            g = glob.glob(os.path.join(EV_DIR, "wav", "*" + stem + "*"))
            wavp = g[0] if g else None
        if wavp is None:
            dump_rows.append(unaligned_row(fn, "wav_not_found"))
            continue
        toks = (row.get("ipa") or "").split()
        toks_coll = [COLLAPSE.get(t, t) for t in toks]
        ids, _, _ = to_ids(toks_coll, voc, neutral=True)
        ids_reason = ids_failure_reason(ids, len(toks_coll))
        if ids_reason is not None:
            dump_rows.append(unaligned_row(fn, ids_reason))
            continue
        x = read16(wavp)
        inp = fx(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            out_m = model(inp, output_hidden_states=True)
        lp = torch.log_softmax(out_m.logits[0].float(), -1).cpu().numpy()
        hid = out_m.hidden_states[16][0].float().cpu().numpy()
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            dump_rows.append(unaligned_row(fn, "viterbi_failed"))
            continue
        n_aligned += 1
        for idx, tok in enumerate(toks):
            if tok not in PLACE_OF or idx >= len(ids):
                continue
            prev_t = toks[idx - 1] if idx > 0 else "|"
            next_t = toks[idx + 1] if idx + 1 < len(toks) else "|"
            ctx = ("intervocalic" if prev_t in VOW and next_t in VOW
                   else "initial" if prev_t == "|" and next_t in VOW else "other")
            if ctx not in PRIMARY:
                continue
            frames = [t for t, s in enumerate(vit) if s == idx]
            if not frames:
                continue
            lo, hi = max(0, frames[0] - 1), min(len(hid), frames[-1] + 2)
            feat = hid[lo:hi].mean(0)
            place = PLACE_OF[tok]
            m, thr = probes[place]
            s = float(ridge_pred(m, feat[None].astype(np.float64))[0])
            scored.append((place, CLS_OF[tok], s, thr))
            dump_rows.append(scored_row(fn, place, CLS_OF[tok], tok, ctx,
                                         next_t, s, thr, frames))
        n_items += 1
    res = {"ev_dir": EV_DIR, "n_items_aligned": n_aligned, "n_items": n_items,
           "coverage": n_aligned / max(len(traces), 1)}
    for place in ["lab", "cor", "vel"]:
        cell = {}
        for cls in ("EJ", "ASP", "VOI"):
            ss = [s for (p_, c_, s, t_) in scored if p_ == place and c_ == cls]
            thr = probes[place][1]
            k = sum(1 for s in ss if s >= thr)
            cell[cls] = {"n": len(ss), "rate": (k / len(ss)) if ss else None,
                         "wilson95": wilson(k, len(ss)),
                         "score_median": float(np.median(ss)) if ss else None}
        res[place] = cell
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    dump_path = write_pertoken_dump(dump_rows, OUT)
    print(f"ka_readout2: per-token dump: {dump_path} ({len(dump_rows)} rows)",
          file=sys.stderr)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
