"""Extract Tamil retroflex tokens from real speech for joint-probe validation.

Mirror of reviews/20261225_phonetic/ka_probe_extract.py for Tamil
(design: TA_JOINT_PROBE_PLAN.md in this directory). For each utterance in
the ta_donor/ta_dev manifests (ta_donor_prep.py output rows: filename,
audio, ipa, text, speaker, gender, duration, split): CTC forced alignment
with the pinned recognizer (wav2vec2-xlsr-53-espeak-cv-ft, snapshot checked
below) using COLLAPSED ids (retroflex -> alveolar twin, geminate C-too-long
stripped to C) via STIT viterbi_states, label-independent localisation.
Per target token records span frames, hidden-state means over span+-1
frame (layers 8/12/16/20; probe primary is h12 per plan, h16 kept for ka
parity), the ka acoustic features, and context.

Classes (plan S1, ka-schema-compatible keys tok/segment/source/cls/place/
ctx/prev/next/frame0/frame1/h8/h12/h16/h20/filename/speaker/gender/split):
  RET       retroflex positive (family in `family`: stop_voiceless,
            stop_voiced [BLOCKED: no letter route emits the voiced pair],
            nasal, approximant, lateral)
  TWIN      same-family plain twin (t, d, n, r, l)
  HULLPLAIN plain stop from it/es/cs hull rows (place lab/cor/vel;
            p/k serve as other-place hard negatives for stop_voiceless)
`prov` flags tokens whose letter used a PROVISIONAL mapping in
ta_donor_prep (n from the colliding nasal letters, r from the colliding
rhotic letters; see PROV_TOKENS below).

Contexts (plan S1: never pooled-blind; per-family cells in the probe):
  intervocalic  prev and next are vowels        (primary: all families)
  initial       prev is word boundary / utterance start, next is vowel
                (ka semantics; primary: all families)
  final         prev is a vowel, next is word boundary / utterance end
                (primary for lateral: the validated cell; reported for all)
  geminate      token is C-long (geminate, ctx overridden, prev/next kept;
                enters stop cells only as its collapsed twin span)
  other         everything else (cluster-adjacent etc.; kept, never a cell)
Word boundaries are re-derived per word from `text` with
ta_donor_prep.to_ipa when importable (the manifest `ipa` field has no
separators); otherwise the flat manifest stream is used and initial/final
mean utterance-initial/final only (receipt limitation).

IPA token -> segments: phonetics_v2.segment_word splits "aI" (a + U+026A)
to ["a", "I"] (no diphthong base in BASES; verified locally) while keeping
"C-too-long" as one segment. This script prefers the real segmenter
(upbn.phonetics_v2) and falls back to a bundled replica of its
attach-spacing-modifiers rule; the receipt records which was used.

usage: ta_probe_extract.py DONOR.jsonl DEV.jsonl HULL.jsonl OUT.jsonl
       [--device cuda|cpu|auto] [--max-rows N] [--max-hull N]
       [--layers 8,12,16,20] [--receipt PATH]
       [--model-snapshot DIR]   (or env UPB_WAV2VEC2_SNAPSHOT)
Fail-closed: missing snapshot/vocab, unavailable requested device, missing
STIT/torch import, or zero tokens -> receipt status FAILED, exit 2.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

VOWEL_BASES = {"a", "i", "u", "e", "o", "ɪ", "ʊ", "ə", "ɛ", "ɔ", "ɑ"}  # incl. diphthong halves
LONG = "ː"  # U+02D0
# segment -> (family, cls, place). Place = articulatory place of the token.
TOKEN_CLASS = {
    "ʈ": ("stop_voiceless", "RET", "retroflex"),
    "t": ("stop_voiceless", "TWIN", "alveolar"),
    "ɖ": ("stop_voiced", "RET", "retroflex"),   # BLOCKED cell, plan S4-B2
    "d": ("stop_voiced", "TWIN", "alveolar"),   # BLOCKED cell, plan S4-B2
    "ɳ": ("nasal", "RET", "retroflex"),
    "n": ("nasal", "TWIN", "alveolar"),
    "ɻ": ("approximant", "RET", "retroflex"),
    "r": ("approximant", "TWIN", "alveolar"),
    "ɭ": ("lateral", "RET", "retroflex"),
    "l": ("lateral", "TWIN", "alveolar"),
}
# Collapsed-ID map for localisation: retroflex -> alveolar twin (plan S1).
COLLAPSE_BASE = {"ʈ": "t", "ɖ": "d", "ɳ": "n", "ɭ": "l", "ɻ": "r", "ʂ": "s"}
# Tokens whose only letter route is PROVISIONAL (ta_donor_prep CONS table):
# n <- U+0BA8/U+0BA9 collision, r <- U+0BB0/U+0BB1 collision. l/t are CONFIRMED.
PROV_TOKENS = {"n", "r"}
HULL_PLACE = {"p": "labial", "t": "alveolar", "k": "velar"}
SPACING_MODIFIERS = set("ːˑʰʱʷʲˠˤˁ˞ⁿʼˡ")  # phonetics_v2.SPACING_MODIFIERS keys


# --- pure helpers (unit-tested without a model; see test_ta_probe_synthetic.py) ---

def segment_ipa_token(tok):
    """Split one IPA token into segments: spacing modifiers attach to the
    preceding base; every other char starts a new segment. Replica of
    phonetics_v2.segment_word for this alphabet ('aɪ' -> ['a','ɪ'],
    'ʈː' -> ['ʈː']); the real segmenter is preferred when importable."""
    out = []
    for ch in unicodedata.normalize("NFD", tok):
        if ch in SPACING_MODIFIERS and out:
            out[-1] += ch
        else:
            out.append(ch)
    return [unicodedata.normalize("NFC", s) for s in out]


def expand_ipa(ipa_str, seg_fn=None):
    """Manifest ipa (space-joined tokens) -> flat segment list."""
    seg_fn = seg_fn or segment_ipa_token
    segs = []
    for tok in (ipa_str or "").split():
        segs.extend(seg_fn(tok))
    return segs


def load_word_segments(row, to_ipa_fn=None, seg_fn=None):
    """Segments with '|' word separators when the letter route is available
    (ka parity); else the flat manifest stream. Returns (segs, mode)."""
    seg_fn = seg_fn or segment_ipa_token
    if to_ipa_fn is not None and (row.get("text") or "").strip():
        segs = []
        for wi, word in enumerate(row["text"].split()):
            if wi:
                segs.append("|")
            toks, _unm, _prov = to_ipa_fn(word)
            for t in toks:
                segs.extend(seg_fn(t))
        if segs:
            return segs, "per_word_letter_route"
    return expand_ipa(row.get("ipa") or "", seg_fn), "flat_manifest_ipa"


def base_of(seg):
    return seg[0] if seg else seg


def is_vowel(seg):
    return seg is not None and base_of(seg) in VOWEL_BASES


def is_geminate(seg):
    return seg is not None and LONG in seg


def collapse_token(seg):
    """Collapsed-ID form for CTC localisation: strip length, retroflex->twin."""
    core = seg.replace(LONG, "").replace("ˑ", "")
    return COLLAPSE_BASE.get(core, core)


def classify(seg, source):
    """(family, cls, place) or None. Hull plain stops are HULLPLAIN."""
    if source == "hull":
        if base_of(seg) in HULL_PLACE and not is_geminate(seg):
            return ("stop_voiceless", "HULLPLAIN", HULL_PLACE[base_of(seg)])
        return None
    core = seg.replace(LONG, "")
    return TOKEN_CLASS.get(core)


def ctx_of(segs, idx):
    """(ctx, prev, next) per the context definitions in the docstring."""
    prev = segs[idx - 1] if idx > 0 else "|"
    nxt = segs[idx + 1] if idx + 1 < len(segs) else "|"
    if is_geminate(segs[idx]):
        return "geminate", prev, nxt
    if is_vowel(prev) and is_vowel(nxt):
        return "intervocalic", prev, nxt
    if prev == "|" and is_vowel(nxt):
        return "initial", prev, nxt
    if is_vowel(prev) and nxt == "|":
        return "final", prev, nxt
    return "other", prev, nxt


def frames_of(vit, idx):
    return [t for t, s in enumerate(vit) if s == idx]


def span_mean(h, f0, f1):
    """Hidden-state mean over span+-1 frame, clipped (ka semantics)."""
    import numpy as np
    lo, hi = max(0, f0 - 1), min(len(h), f1 + 2)
    return h[lo:hi].mean(0).astype("float32")


def acoustic_feats(x, a_samp, b_samp, sr=16000):
    """Copied verbatim from ka_probe_extract.acoustic_feats (ka parity arm)."""
    import numpy as np
    seg = x[a_samp:b_samp]
    if len(seg) < 16:
        return None

    def rms_frames(s, win=80):
        if len(s) < win:
            return np.array([float(np.sqrt((s ** 2).mean()))]) if len(s) else np.array([0.0])
        return np.array([float(np.sqrt((s[i:i + win] ** 2).mean()))
                         for i in range(0, len(s) - win + 1, win)])
    closure = seg[:max(1, len(seg) // 2)]
    fr = rms_frames(closure)
    voicing = float((fr > 0.3 * max(fr.max(), 1e-9)).mean()) if len(fr) else 0.0
    fr_all = rms_frames(seg)
    if len(fr_all) < 2:
        return None
    rise = int(np.argmax(np.diff(fr_all)))
    burst_pos = rise * 80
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


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_snapshot(explicit):
    """Pinned XLSR snapshot dir (fail-closed caller). Env/arg wins, else the
    worker hf_models glob used by ka_probe_extract."""
    cands = []
    if explicit:
        cands.append(Path(explicit))
    if os.environ.get("UPB_WAV2VEC2_SNAPSHOT"):
        cands.append(Path(os.environ["UPB_WAV2VEC2_SNAPSHOT"]))
    home = Path.home()
    cands += [Path(d) for d in sorted(glob.glob(str(
        home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
        "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))]
    for d in cands:
        if (d / "vocab.json").exists() and (d / "config.json").exists():
            return d
    return None


def write_receipt(path, rec):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("donor", help="ta_donor.jsonl (ta_donor_prep output)")
    ap.add_argument("dev", help="ta_dev.jsonl (ta_donor_prep output)")
    ap.add_argument("hull", help="hull manifest jsonl (it/es/cs rows)")
    ap.add_argument("out", help="output token JSONL")
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = all ta rows")
    ap.add_argument("--max-hull", type=int, default=2500)
    ap.add_argument("--layers", default="8,12,16,20")
    ap.add_argument("--receipt", default=None, help="default: OUT + .receipt.json")
    ap.add_argument("--model-snapshot", default=None)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    receipt_p = args.receipt or (args.out + ".receipt.json")
    rec = {"script": "ta_probe_extract.py", "status": "FAILED", "reason": None,
           "inputs": {}, "layers": layers, "stats": {}}
    for k in ("donor", "dev", "hull"):
        p = getattr(args, k)
        if not Path(p).exists():
            rec["reason"] = f"missing input {k}: {p}"
            write_receipt(receipt_p, rec)
            print("FAIL", rec["reason"], file=sys.stderr)
            return 2
        rec["inputs"][k] = {"path": p, "sha256": sha256_file(p)}
    # Letter route (same staging dir on the worker) for word boundaries.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    to_ipa_fn, seg_mode = None, "flat_manifest_ipa"
    try:
        import ta_donor_prep
        to_ipa_fn = ta_donor_prep.to_ipa
    except Exception:
        pass
    # Real segmenter preferred when the checkout is importable (receipted).
    try:
        from upbn.phonetics_v2 import SegmenterConfig, segment_word
        _cfg = SegmenterConfig()
        def seg_tok(t):
            return segment_word(t, _cfg)
        seg_mode = "upbn.phonetics_v2.segment_word"
    except Exception:
        seg_tok = segment_ipa_token
        seg_mode = "bundled_replica_of_segment_word"
    rec["segmenter"] = seg_mode
    snap = find_snapshot(args.model_snapshot)
    if snap is None:
        rec["reason"] = ("no wav2vec2-xlsr-53-espeak-cv-ft snapshot with "
                         "vocab.json+config.json found (arg/env/glob)")
        write_receipt(receipt_p, rec)
        print("FAIL", rec["reason"], file=sys.stderr)
        return 2
    rec["model_snapshot"] = str(snap)
    rec["vocab_sha256"] = sha256_file(snap / "vocab.json")
    try:
        sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/kab_acq"))
        sys.path.insert(0, str(Path.home() / "stit-integration/src"))
        import numpy as np
        import soundfile as sf
        import torch
        from kab_probe import to_ids
        from scipy.signal import resample_poly
        from stit.ctc_tail import expected_phones, viterbi_states
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    except Exception as e:
        rec["reason"] = f"import failed ({type(e).__name__}: {e})"
        write_receipt(receipt_p, rec)
        print("FAIL", rec["reason"], file=sys.stderr)
        return 2
    if args.device == "cuda" and not torch.cuda.is_available():
        rec["reason"] = "--device cuda requested but CUDA unavailable"
        write_receipt(receipt_p, rec)
        print("FAIL", rec["reason"], file=sys.stderr)
        return 2
    dev = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    rec["device"] = dev
    vocab = json.loads((snap / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(snap))
    model = Wav2Vec2ForCTC.from_pretrained(str(snap)).eval().to(dev)

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    def run_rec(x):
        inp = fx(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            out_m = model(inp, output_hidden_states=True)
        lp = torch.log_softmax(out_m.logits[0].float(), -1).cpu().numpy()
        hid = {L: out_m.hidden_states[L][0].float().cpu().numpy() for L in layers}
        return lp, hid

    def process(x, segs, meta, source):
        """Records for target tokens; localisation on collapsed ids (ka parity)."""
        nosep = [(i, s) for i, s in enumerate(segs) if s != "|"]
        collapsed = [collapse_token(s) for _i, s in nosep]
        ids, _x, _y = to_ids(collapsed, voc, neutral=True)
        if ids is None or len(ids) < 3 or len(ids) != len(nosep):
            return [], "unrepresentable"
        lp, hid = run_rec(x)
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            return [], "viterbi_fail"
        recs = []
        for k, (i, seg) in enumerate(nosep):
            # 'd' of Grantha d+ZH affricate (dZ as two segments) is not a twin.
            if base_of(seg) == "d" and i + 1 < len(segs) and base_of(segs[i + 1]) == "ʒ":
                continue
            cc = classify(seg, source)
            if cc is None:
                continue
            family, cls, place = cc
            ctx, prev_tok, next_tok = ctx_of(segs, i)
            fr = frames_of(vit, k)
            if not fr:
                continue
            f0, f1 = fr[0], fr[-1]
            feats = acoustic_feats(x, int(f0 * 320), min(int((f1 + 1) * 320), len(x)))
            if feats is None:
                continue
            r = dict(meta)
            r.update({
                "source": source, "cls": cls, "tok": seg, "segment": seg,
                "family": family, "place": place, "ctx": ctx,
                "prev": prev_tok, "next": next_tok,
                "geminate": bool(is_geminate(seg)),
                "prov": bool(base_of(seg) in PROV_TOKENS and source == "ta"),
                "frame0": int(f0), "frame1": int(f1), **feats,
            })
            for L in layers:
                r[f"h{L}"] = span_mean(hid[L], f0, f1).tolist()
            recs.append(r)
        return recs, "ok"

    out, stats = [], Counter()
    ta_rows = []
    for mp in (args.donor, args.dev):
        with open(mp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    ta_rows.append(json.loads(line))
    rec["inputs"]["ta_n_rows"] = len(ta_rows)
    done = 0
    for r in ta_rows:
        if args.max_rows and done >= args.max_rows:
            break
        segs, _mode = load_word_segments(r, to_ipa_fn, seg_tok)
        if not any(classify(s, "ta") for s in segs if s != "|"):
            continue
        wav_path = r.get("audio") or ""
        if not Path(wav_path).exists():
            stats["missing_wav"] += 1
            continue
        meta = {"filename": r.get("filename"), "speaker": str(r.get("speaker")),
                "gender": r.get("gender"), "split": r.get("split")}
        try:
            recs, why = process(read16(wav_path), segs, meta, "ta")
        except Exception as e:
            stats[f"err_{type(e).__name__}"] += 1
            continue
        stats[why] += len(recs) if recs else 1
        out.extend(recs)
        done += 1
        if done % 100 == 0:
            print(f"ta done {done} tokens {len(out)}", flush=True)
    rec["word_mode"] = _mode if ta_rows else None
    # --- Hull negatives (it/es/cs intervocalic plain stops; ka parity) ---
    hull_done = 0
    with open(args.hull, encoding="utf-8") as fh:
        for line in fh:
            if hull_done >= args.max_hull:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("language") not in ("it", "es", "cs"):
                continue
            segs = []
            for w in (r.get("ipa") or "").split():
                segs.extend(expected_phones(w))
            if not any(classify(s, "hull") for s in segs):
                continue
            meta = {"filename": r.get("filename"), "speaker": str(r.get("speaker")),
                    "gender": "?", "split": "hull"}
            try:
                recs, why = process(read16(r["audio"]), segs, meta, "hull")
            except Exception as e:
                stats[f"hull_err_{type(e).__name__}"] += 1
                continue
            keep = [x for x in recs if x["cls"] == "HULLPLAIN"]
            stats["hull_" + why] += len(keep) if keep else 1
            out.extend(keep)
            hull_done += 1
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rec["stats"] = dict(stats)
    rec["tokens"] = {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in
                     Counter((r["source"], r["family"], r["cls"]) for r in out).items()}
    rec["contexts"] = dict(Counter(r["ctx"] for r in out))
    rec["limitations"] = [
        "stop_voiced (retroflex voiced vs d) has no letter-route source; tokens appear only if a future manifest emits them (plan S4-B2).",
        "speaker = gender+split tag from ta_donor_prep (PROVISIONAL pseudo-speaker; FLEURS ta_in has no speaker_id).",
        "IPA = letter_route_tamil_v1_NOT_MIT (ta_donor_prep); diphthong tokens segment into their two vowel halves under phonetics_v2 (no diphthong BASE).",
        "prov=true tokens (n/r twins from colliding letters) are kept and flagged; the probe handles their cells per plan S1.",
        "geminate tokens carry ctx=geminate and their collapsed twin span; they never enter intervocalic/initial/final cells.",
    ]
    if not out:
        rec["reason"] = "zero tokens extracted"
        write_receipt(receipt_p, rec)
        print("FAIL", rec["reason"], dict(stats), file=sys.stderr)
        return 2
    rec["status"] = "COMPLETE"
    rec["n_tokens"] = len(out)
    rec["out_sha256"] = sha256_file(args.out)
    write_receipt(receipt_p, rec)
    print("stats:", dict(stats))
    print("tokens:", rec["tokens"])
    print("WROTE", args.out, len(out), "receipt", receipt_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())




