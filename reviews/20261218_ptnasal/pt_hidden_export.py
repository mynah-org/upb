#!/usr/bin/env python3
"""PT nasal token exporter v2: window posteriors (identical reading to
reviews/20261217_ptnasal/pt_nasal_export.py) PLUS pooled wav2vec2 hidden
states per token, in ONE recogniser pass (CPU, worker via cpu.sh).

Why: the 2026-12-17 attempt rejected both PT nasal cells on the CTC-posterior
feature (AUC CI entirely below the 0.90 gate). The documented fallback for a
trait whose posterior recipe fails is a hidden-state marking probe (Kabyle/
Tamil mould; STIT examples/runners/hidden_state_probe_runner.py). This
exporter keeps the validated neutral-alignment timing of pt_nasal_export
(pair members share the plain vowel recogniser token; any tilde segment
times by its plain base) and additionally stores, per located token:

  span pool : mean hidden vector over the frames the neutral Viterbi path
              assigns to that phone;
  win pool  : mean hidden vector over the identity.py inter-spike window
              (centre +-6, midpoint-clamped) -- the same frames the posterior
              reading uses, so the probe cannot see the following coda phone
              beyond its midpoint.

Both pools are stored for LAYERS (indices into output_hidden_states; 0 is the
embedding output, 1..24 encoder layers) as float16 [n_tokens, n_layers, 1024].
Correctness gate: the max_post JSONL written here must reproduce the prior
R1 extract token-for-token (checked by compare_extract.py before any probe
number is trusted).

usage: pt_hidden_export.py PANEL OUT_PREFIX [--pairs SPEC] [--model-dir SNAP]
       [--threads 3] [--max-items N] [--stit-src DIR]
Refuses to overwrite any output. Pair spec default: atilde:plain,utilde:plain
by codepoint in the driver below (no shell combining characters).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HOME = Path.home()

ATILDE = "ɐ̃"          # U+0250 U+0303
A = "ɐ"               # U+0250
UTILDE = "ũ"          # U+0169 NFC segment
U = "u"
PAIR_SPEC = f"{ATILDE}:{A},{UTILDE}:{U}"
LAYERS = [6, 8, 10, 12, 14, 16, 18, 20, 22, 24]


def pool_hidden(hidden_states, layers, frames):
    """Mean-pool hidden states over `frames` for each layer index in `layers`.

    hidden_states: tuple of [1, T, D] arrays (torch); frames: list of int.
    Returns float32 numpy [len(layers), D]. Pure given arrays (unit-tested
    with numpy stand-ins)."""
    import numpy as np
    out = []
    for L in layers:
        h = hidden_states[L][0]
        arr = h.detach().cpu().numpy() if hasattr(h, "detach") else np.asarray(h)
        out.append(arr[list(frames)].mean(0))
    return np.stack(out).astype("float32")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panel")
    ap.add_argument("out_prefix", type=Path)
    ap.add_argument("--pairs", default=PAIR_SPEC)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-items", type=int)
    ap.add_argument("--stit-src")
    ap.add_argument("--exporter-dir", help="dir containing pt_nasal_export.py (default: alongside this file)")
    a = ap.parse_args(argv)

    outs = {"jsonl": Path(str(a.out_prefix) + ".jsonl"),
            "meta": Path(str(a.out_prefix) + "_meta.jsonl"),
            "npz": Path(str(a.out_prefix) + "_pools.npz"),
            "summary": Path(str(a.out_prefix) + "_summary.json")}
    for p in outs.values():
        if p.exists():
            print(f"{p} exists: refusing to overwrite", file=sys.stderr)
            return 6

    exp_dir = Path(a.exporter_dir) if a.exporter_dir else Path(__file__).resolve().parent
    sys.path.insert(0, str(exp_dir))
    import pt_nasal_export as E  # timing/window/posterior primitives (validated prior attempt)

    pairs, neutral, member = E.parse_pairs(a.pairs, None)
    expected_phones, viterbi_states, stit_path = E._import_stit(a.stit_src)

    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    ctc = E._resolve_snapshot(a.model_dir)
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
    meta, span_pools, win_pools = [], [], []

    with open(outs["jsonl"], "w", encoding="utf-8") as fo, \
            open(outs["meta"], "w", encoding="utf-8") as fm:
        def emit(d):
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")

        def emit_meta(d):
            fm.write(json.dumps(d, ensure_ascii=False) + "\n")

        for n, row in enumerate(rows):
            stats["items"] += 1
            filename = str(row.get("filename", ""))
            audio = Path(str(row.get("audio", "")))
            words = str(row.get("ipa", "")).split()
            phones_by_word = [expected_phones(w) for w in words]
            flat_phones = [E.norm_seg(p) for ph in phones_by_word for p in ph]
            plans = E.token_plans(row, phones_by_word, member)
            stats["tokens_selected"] += len(plans)
            base = {"model": "contrast_panel", "role": "reference", "condition": "original",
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
            ids, owner, rules = E.to_ids_neutral(flat_phones, voc, neutral)
            if ids is None:
                stats["files_abstained_unmapped"] += 1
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
            except Exception:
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
            out = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values,
                        output_hidden_states=True)
            logits = out.logits[0].float()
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
            frames = E.frames_from_path([int(s) for s in path], owner)
            centres = [None] * len(flat_phones)
            for j, fr in frames.items():
                centres[j] = (min(fr) + max(fr)) // 2
            hs = out.hidden_states
            for t in plans:
                j = t["j"]
                if centres[j] is None:
                    stats["tokens_unlocated"] += 1
                    emit(unread("unlocated", t))
                    continue
                w = E.window(centres, j, post.shape[0])
                rec = unread("ok", t)
                if w is not None:
                    segpost = post[w[0]:w[1] + 1]
                    mx = segpost.max(0)
                    order = [int(i) for i in mx.argsort()[::-1]
                             if int(i) != blank and int(i) in sym_of and float(mx[i]) >= floor]
                    rec["max_post"] = {sym_of[i]: round(float(mx[i]), 5) for i in order}
                    rec["nonblank_max"] = round(float((1.0 - segpost[:, blank]).max()), 5)
                    rec["window"] = [int(w[0]), int(w[1])]
                    rec["centre_frame"] = int(centres[j])
                stats["tokens_read"] += 1
                emit(rec)
                # pooled hidden states (meta row index aligns with pool rows)
                idx = len(meta)
                m = {"idx": idx, "filename": filename, "speaker": str(row.get("speaker", "")),
                     "j": t["j"], "sym": t["sym"], "seg": t["seg"], "pair": t["pair"],
                     "kind": t["kind"], "position": t["position"], "word_index": t["word_index"],
                     "prev_word_seg": t["prev_word_seg"], "next_word_seg": t["next_word_seg"],
                     "prev_is_nasal_cons": t["prev_is_nasal_cons"],
                     "next_is_nasal_cons": t["next_is_nasal_cons"],
                     "prev_is_nasal_vowel": t["prev_is_nasal_vowel"],
                     "next_is_nasal_vowel": t["next_is_nasal_vowel"],
                     "nasal_adjacent_word": t["nasal_adjacent_word"],
                     "word_final": t["word_final"],
                     "span_frames": [int(fr) for fr in frames[j]],
                     "window": rec.get("window")}
                emit_meta(m)
                meta.append(m)
                span_pools.append(pool_hidden(hs, LAYERS, frames[j]) if frames[j] else
                                  np.zeros((len(LAYERS), hs[0].shape[-1]), dtype="float32"))
                win_frames = list(range(w[0], w[1] + 1)) if w is not None else frames[j]
                win_pools.append(pool_hidden(hs, LAYERS, win_frames))
            if n % 50 == 0:
                print(n, len(rows), dict(stats), flush=True)

    span_arr = (np.stack(span_pools).astype("float16") if span_pools else
                np.zeros((0, len(LAYERS), 1024), dtype="float16"))
    win_arr = (np.stack(win_pools).astype("float16") if win_pools else
               np.zeros((0, len(LAYERS), 1024), dtype="float16"))
    np.savez_compressed(outs["npz"], span=span_arr, win=win_arr,
                        layers=np.array(LAYERS), meta_idx=np.array([m["idx"] for m in meta]))
    summary = {
        "schema": "upb-pt-hidden-export/1", "panel": str(a.panel),
        "pairs": [f"{m}|{p}" for m, p in pairs], "layers": LAYERS,
        "pooling": "span=mean over neutral-Viterbi frames assigned to the phone; "
                   "win=mean over identity.py inter-spike window (centre +-6, midpoint-clamped)",
        "recogniser_snapshot": str(ctc), "vocab_sha256": vocab_sha, "stit_module": stit_path,
        "stats": dict(sorted(stats.items())),
        "n_pooled_tokens": len(meta),
        "pools_shape": list(span_arr.shape),
    }
    outs["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if stats.get("tokens_read") else 4


if __name__ == "__main__":
    raise SystemExit(main())
