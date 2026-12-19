#!/usr/bin/env python3
"""Neutral-alignment posterior exporter for the PT nasal-vowel cells (CPU, worker via cpu.sh).

Adaptation of reviews/20261217_contrasts/contrast_export.py (itself an adaptation of the French
nasal pipeline, reviews/20261216_measurers_panels/REPORT.md section 4) to Portuguese nasal
vowels. Pairs are passed with --pairs, e.g. (codepoints in the driver):

  ɐ̃|ɐ   (U+0250 U+0303 | U+0250),  ũ|u   (U+0169 NFC | u)

Timing is label-blind: for every pair both members align as ONE recogniser token (the plain
vowel) in a CTC Viterbi alignment against the expected phones (stit.ctc_tail.expected_phones /
viterbi_states at the pin), so token position cannot depend on the nasalization label under
test. The true segment (vowel + combining tilde U+0303 where the frontend writes it that way;
NFC precomposed ũ for the u-cell) is kept per token in sym/seg for identity_calib.py.

PT-SPECIFIC DEVIATION from the DE/ES exporter, recorded: ANY segment carrying combining tilde
(e.g. ʊ̃, õ, which are frequent in the PT pool but have no single recogniser symbol, and
therefore are NOT calibrated cells here) is also timed by its plain base vowel (NFD first
codepoint). Without this, a file containing ʊ̃ would abstain whole (unmappable phone) and
lose its ɐ̃ tokens too -- measured on dgx2: 143/196 R1 files contain >=1 tilde segment with
no NFC vocab symbol. Timing only; unselected tilde segments are never emitted as tokens.

Posterior reading is the identity_extract reading, in the SAME recogniser pass (the DE/ES
deviation from the two-pass nasal chain): inter-spike window of identity.py `window`
(centre +-6 frames, clamped at midpoints), per-symbol max posterior in the window, 0.001
floor. Output rows are directly consumable by identity_calib.py calibrate/apply, plus
pair/context fields it ignores (prev/next segment strings and nasal-adjacency flags added
for post-hoc diagnostics; identity_calib ignores them).

A token is read iff the neutral Viterbi path assigns its phone >=1 frame; unlocated tokens
are emitted with max_post=None and counted, never scored from panel ground truth. Files with
a genuinely unmappable (non-tilde) phone abstain whole (counted) -- fail-closed, as before.

usage: pt_nasal_export.py PANEL.jsonl OUT.jsonl --pairs SPEC [--condition original]
       [--role reference] [--model-name NAME] [--model-dir SNAPSHOT] [--threads 3]
       [--max-items N] [--summary-out SUMMARY.json] [--audio-override ROOT] [--stit-src DIR]
Refuses to overwrite OUT or SUMMARY. Panel rows: filename, audio, ipa, language (, speaker).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

HOME = Path.home()

VOWELS = set("aeiouyɑɐɒæɛɜəɘɚɨɪɔøœɵʉʊʌɯɤʏ")
FRONT_VOWELS = set("eiyøœɛɪʏæ")
BACK_VOWELS = set("aouɑɒɔʊʌɯ")
NASAL_CONS = {"m", "n", "ɲ", "ŋ"}
# Affricate spellings expand to two recogniser tokens but stay one phone index j
# (same equivalences as fr_nasal_export.ALIGN_EQUIV; timing only, never a class).
ALIGN_EQUIV = {"t͡s": ["t", "s"], "t͡ʃ": ["t", "ʃ"],
               "d͡ʒ": ["d", "ʒ"], "d͡z": ["d", "z"]}


def norm_seg(seg):
    return unicodedata.normalize("NFC", str(seg))


def strip_length(seg):
    return norm_seg(seg).replace("ː", "").replace("ˑ", "")


def base(seg):
    b = strip_length(seg)
    return unicodedata.normalize("NFD", b)[0] if b else ""


def has_tilde(seg):
    if seg is None:
        return False
    return "̃" in unicodedata.normalize("NFD", strip_length(seg))


def is_nasal_seg(seg):
    """Nasal consonant or nasalized vowel (tilde) -- context/diagnostic use only."""
    if seg is None:
        return False
    return has_tilde(seg) or base(seg) in NASAL_CONS


def is_vowel(seg):
    if seg is None:
        return False
    if has_tilde(seg):
        return False
    return base(seg) in VOWELS


def seg_class(seg):
    if seg is None:
        return "start"
    b = base(seg)
    if b in NASAL_CONS:
        return "nasal"
    if is_vowel(seg):
        if b in FRONT_VOWELS:
            return "vowel_front"
        if b in BACK_VOWELS:
            return "vowel_back"
        return "vowel_other"
    return "other_cons"


def position(k, n):
    return "initial" if k == 0 else "final" if k == n - 1 else "medial"


def parse_pairs(spec, language):
    """'ç:x,ɾ:r' -> (pairs list [(marked, plain)], neutral dict {marked: plain}, member dict seg->(pair,kind))."""
    pairs, neutral, member = [], {}, {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        marked, plain = (norm_seg(x) for x in item.split(":"))
        pairs.append((marked, plain))
        neutral[marked] = plain
        member[marked] = (f"{marked}|{plain}", "marked")
        member[plain] = (f"{marked}|{plain}", "plain")
    return pairs, neutral, member


def neutral_phones(phones, neutral):
    out = []
    for p in phones:
        b = strip_length(p)
        out.append(neutral.get(b, norm_seg(p)))
    return out


def to_ids_neutral(phones, vocab, neutral):
    """Phone list -> (ids, owner, rules) mirroring fr_nasal_export.to_ids_neutral.
    Returns (None, None, {unmapped...}) fail-closed on the first unmappable phone."""
    ids, owner, rules = [], [], collections.Counter()
    for j, p in enumerate(phones):
        p = norm_seg(p)
        b = strip_length(p)
        cand, rule = None, None
        if has_tilde(p):
            # PT deviation: any tilde segment times by its plain base vowel (see docstring).
            bv = unicodedata.normalize("NFD", b)[0] if b else ""
            if bv not in vocab:
                return None, None, {"unmapped_nasal_base": p, "neutral": bv}
            cand, rule = [vocab[bv]], "nasal_tilde_neutral_base"
        elif b in neutral:
            tgt = neutral[b]
            if tgt not in vocab:
                return None, None, {"unmapped_neutral": p, "neutral": tgt}
            cand, rule = [vocab[tgt]], "neutral_group_token"
        else:
            for q, rname in ((p, "exact"), (b, "unlength")):
                if q in vocab:
                    cand, rule = [vocab[q]], rname
                    break
                e = ALIGN_EQUIV.get(q)
                if e is not None and all(x in vocab for x in e):
                    cand, rule = [vocab[x] for x in e], "equiv_position_only"
                    break
        if cand is None:
            return None, None, {"unmapped": p}
        rules[rule] += 1
        ids += cand
        owner += [j] * len(cand)
    return ids, owner, dict(rules)


def frames_from_path(path, owner):
    frames = {}
    for t, s in enumerate(path):
        if s is not None and s >= 0:
            frames.setdefault(owner[s], []).append(t)
    return frames


def window(centres, j, n_frames, half=6):
    """Verbatim port of experiments/r9/next/identity.py:window (inter-spike window)."""
    c = centres[j]
    if c is None or not 0 <= c < n_frames:
        return None
    prev = next((centres[k] for k in range(j - 1, -1, -1) if centres[k] is not None), None)
    nxt = next((centres[k] for k in range(j + 1, len(centres)) if centres[k] is not None), None)
    lo = c - half if prev is None else max(c - half, (prev + c) // 2 + 1)
    hi = c + half if nxt is None else min(c + half, (c + nxt - 1) // 2)
    lo, hi = max(0, min(lo, c)), min(n_frames - 1, max(hi, c))
    return lo, hi


def token_plans(row, phones_by_word, member):
    """Selected tokens for one row (pure; phones_by_word injected). Member seg -> (pair, kind)."""
    plans = []
    flat = []
    for wi, ph in enumerate(phones_by_word):
        for k, p in enumerate(ph):
            flat.append((norm_seg(p), wi, k))
    for idx, (seg, wi, k) in enumerate(flat):
        hit = member.get(seg)
        if hit is None:
            continue
        pair, kind = hit
        word_phones = phones_by_word[wi]
        prev_word = norm_seg(word_phones[k - 1]) if k > 0 else None
        next_word = norm_seg(word_phones[k + 1]) if k + 1 < len(word_phones) else None
        prev_utt = flat[idx - 1][0] if idx > 0 else None
        plans.append({
            "j": idx, "seg": seg, "sym": seg, "pair": pair, "kind": kind,
            "word_index": wi, "k": k, "position": position(k, len(word_phones)),
            "prev_word_seg": prev_word, "next_word_seg": next_word, "prev_utt_seg": prev_utt,
            "prev_word_class": seg_class(prev_word), "prev_utt_class": seg_class(prev_utt),
            "next_word_class": seg_class(next_word),
            "intervocalic_within_word": bool(is_vowel(prev_word) and is_vowel(next_word)),
            "postvocalic_within_word": bool(is_vowel(prev_word)),
            "postvocalic_utt": bool(is_vowel(prev_utt)),
            "postnasal_utt": bool(prev_utt is not None and base(prev_utt) in NASAL_CONS),
            "utt_initial": prev_utt is None, "word_initial": prev_word is None,
            "word_final": next_word is None,
            "prev_is_nasal_cons": bool(prev_word is not None and base(prev_word) in NASAL_CONS),
            "next_is_nasal_cons": bool(next_word is not None and base(next_word) in NASAL_CONS),
            "prev_is_nasal_vowel": bool(has_tilde(prev_word)),
            "next_is_nasal_vowel": bool(has_tilde(next_word)),
            "nasal_adjacent_word": bool(is_nasal_seg(prev_word) or is_nasal_seg(next_word)),
        })
    return plans


def _import_stit(stit_src):
    cands = [stit_src, os.environ.get("UPB_STIT_PIN_SRC"),
             str(HOME / "upb-runtime/stit/8b9631f/src"), str(HOME / "upb-runtime/stit/current/src")]
    for cand in cands:
        if cand and Path(cand, "stit", "ctc_tail.py").exists():
            sys.path.insert(0, cand)
            try:
                from stit.ctc_tail import expected_phones, viterbi_states
                import stit
                return expected_phones, viterbi_states, str(Path(stit.__file__).resolve())
            except Exception:
                continue
    raise SystemExit("stit.ctc_tail not importable: set --stit-src / UPB_STIT_PIN_SRC; refusing a fallback")


def _resolve_snapshot(model_dir):
    if model_dir:
        return Path(model_dir)
    pattern = str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
                        "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")
    for d in sorted(glob.glob(pattern)):
        if (Path(d) / "vocab.json").exists():
            return Path(d)
    raise SystemExit(f"no xlsr-53 snapshot under {pattern}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panel")
    ap.add_argument("out", type=Path)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--condition", default="original")
    ap.add_argument("--role", default="reference")
    ap.add_argument("--model-name", default="contrast_panel")
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-items", type=int)
    ap.add_argument("--summary-out", type=Path)
    ap.add_argument("--audio-override", type=Path)
    ap.add_argument("--stit-src")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    if a.summary_out is not None and a.summary_out.exists():
        print(f"{a.summary_out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    pairs, neutral, member = parse_pairs(a.pairs, None)
    expected_phones, viterbi_states, stit_path = _import_stit(a.stit_src)

    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    ctc = _resolve_snapshot(a.model_dir)
    vocab_raw = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab_raw.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab_raw.get("<pad>", 0))
    vocab_sha = hashlib.sha256((ctc / "vocab.json").read_bytes()).hexdigest()
    sym_of = {v: k for k, v in voc.items()}
    needed = sorted({s for pr in pairs for s in pr} | set(neutral.values()))
    missing = [s for s in needed if s not in voc]
    if missing:
        print(f"pair symbols missing from recogniser vocab: {missing}", file=sys.stderr)
        return 5

    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
    floor = 0.001

    rows = [json.loads(x) for x in open(a.panel, encoding="utf-8") if x.strip()]
    if a.max_items:
        rows = rows[: a.max_items]
    stats = collections.Counter()
    by_pair_seg = collections.Counter()
    by_pair_seg_read = collections.Counter()

    with open(a.out, "w", encoding="utf-8") as fo:
        def emit(d):
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
        for n, row in enumerate(rows):
            stats["items"] += 1
            filename = str(row.get("filename", ""))
            audio = Path(str(row.get("audio", "")))
            if a.audio_override is not None:
                audio = a.audio_override / audio.name
            words = str(row.get("ipa", "")).split()
            phones_by_word = [expected_phones(w) for w in words]
            flat_phones = [norm_seg(p) for ph in phones_by_word for p in ph]
            plans = token_plans(row, phones_by_word, member)
            stats["tokens_selected"] += len(plans)
            for t in plans:
                by_pair_seg[(t["pair"], t["seg"])] += 1
            base = {"model": a.model_name, "role": a.role, "condition": a.condition,
                    "filename": filename, "speaker": str(row.get("speaker", "")),
                    "language": str(row.get("language", ""))}

            def unread(status, plan, **extra):
                rec = {**base, "j": plan["j"], "sym": plan["sym"], "seg": plan["seg"],
                       "pair": plan["pair"], "kind": plan["kind"], "position": plan["position"],
                       "word_index": plan["word_index"], "status": status,
                       "max_post": None, "max_post_floor": floor,
                       "prev_word_class": plan["prev_word_class"], "prev_utt_class": plan["prev_utt_class"],
                       "next_word_class": plan["next_word_class"],
                       "intervocalic_within_word": plan["intervocalic_within_word"],
                       "postvocalic_within_word": plan["postvocalic_within_word"],
                       "postvocalic_utt": plan["postvocalic_utt"],
                       "postnasal_utt": plan["postnasal_utt"], "utt_initial": plan["utt_initial"],
                       "prev_word_seg": plan["prev_word_seg"], "next_word_seg": plan["next_word_seg"],
                       "prev_utt_seg": plan["prev_utt_seg"],
                       "prev_is_nasal_cons": plan["prev_is_nasal_cons"],
                       "next_is_nasal_cons": plan["next_is_nasal_cons"],
                       "prev_is_nasal_vowel": plan["prev_is_nasal_vowel"],
                       "next_is_nasal_vowel": plan["next_is_nasal_vowel"],
                       "nasal_adjacent_word": plan["nasal_adjacent_word"]}
                rec.update(extra)
                return rec

            if not plans:
                stats["files_no_token"] += 1
                continue
            ids, owner, rules = to_ids_neutral(flat_phones, voc, neutral)
            if ids is None:
                stats["files_abstained_unmapped"] += 1
                stats[f"unmapped_{rules.get('unmapped', rules.get('unmapped_neutral'))}"] += 1
                for t in plans:
                    stats["tokens_unread"] += 1
                    emit(unread("abstained_unmapped", t))
                continue
            if not audio.exists():
                stats["files_audio_missing"] += 1
                for t in plans:
                    stats["tokens_unread"] += 1
                    emit(unread("audio_missing", t))
                continue
            try:
                x, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            except Exception as e:
                stats["files_audio_error"] += 1
                for t in plans:
                    stats["tokens_unread"] += 1
                    emit(unread("audio_error", t))
                continue
            x = x.mean(1)
            if len(x) < 0.2 * sr:
                stats["files_too_short"] += 1
                for t in plans:
                    stats["tokens_unread"] += 1
                    emit(unread("too_short", t))
                continue
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype("float32")
            logits = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float()
            lp = torch.log_softmax(logits, -1).numpy()
            path = viterbi_states(lp, ids, blank)
            if path is None:
                stats["files_abstained_alignment"] += 1
                for t in plans:
                    stats["tokens_unread"] += 1
                    emit(unread("abstained_alignment", t))
                continue
            stats["files_ok"] += 1
            post = torch.softmax(logits, -1).numpy()
            frames = frames_from_path([int(s) for s in path], owner)
            centres = [None] * len(flat_phones)
            for j, fr in frames.items():
                centres[j] = (min(fr) + max(fr)) // 2
            for t in plans:
                j = t["j"]
                if centres[j] is None:
                    stats["tokens_unlocated"] += 1
                    emit(unread("unlocated", t))
                    continue
                w = window(centres, j, post.shape[0])
                rec = unread("ok", t)
                if w is not None:
                    segpost = post[w[0]:w[1] + 1]
                    mx = segpost.max(0)
                    order = [int(i) for i in mx.argsort()[::-1]
                             if int(i) != blank and int(i) in sym_of and float(mx[int(i)]) >= floor]
                    rec["max_post"] = {sym_of[i]: round(float(mx[i]), 5) for i in order}
                    rec["nonblank_max"] = round(float((1.0 - segpost[:, blank]).max()), 5)
                    rec["window"] = [int(w[0]), int(w[1])]
                    rec["centre_frame"] = int(centres[j])
                stats["tokens_read"] += 1
                by_pair_seg_read[(t["pair"], t["seg"])] += 1
                emit(rec)
            if n % 50 == 0:
                print(n, len(rows), dict(stats), flush=True)

    summary = {
        "schema": "upb-pt-nasal-export/1",
        "panel": str(a.panel), "out": str(a.out),
        "pairs": [f"{m}|{p}" for m, p in pairs], "neutral": neutral,
        "alignment": "neutral (pair members share the plain vowel recogniser token for timing only; "
                     "true segment kept in sym/seg); PT deviation: ANY tilde segment times by its "
                     "plain base vowel (nasal_tilde_neutral_base); one recogniser pass computes "
                     "Viterbi timing and window posteriors (see docstring)",
        "recogniser_snapshot": str(ctc), "vocab_sha256": vocab_sha, "stit_module": stit_path,
        "condition": a.condition, "role": a.role,
        "stats": dict(sorted(stats.items())),
        "tokens_selected_by_pair_seg": {f"{k[0]} :: {k[1]}": v for k, v in sorted(by_pair_seg.items())},
        "tokens_read_by_pair_seg": {f"{k[0]} :: {k[1]}": v for k, v in sorted(by_pair_seg_read.items())},
    }
    if a.summary_out is not None:
        a.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if stats.get("tokens_read") else 4


if __name__ == "__main__":
    raise SystemExit(main())
