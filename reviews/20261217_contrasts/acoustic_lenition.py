#!/usr/bin/env python3
"""Acoustic closure features for the ES lenition cells, on neutral-alignment windows (CPU, worker).

Secondary instrument, attempted because the posterior route rejected β|b, ð|d, ɣ|ɡ on real speech
(AUC 0.57-0.63, postvocalic-utterance stratum): a stop has a closure (energy dip) where its lenited
counterpart is a voiced continuant. Intervals are the exporter windows (inter-spike, recogniser
frames x 0.02 s) -- timing from the same label-blind neutral alignment, never from the label.
Frame features port experiments/prosody/gem_interval.py:frame_features (20 ms window, 5 ms hop,
dB relative to the utterance 95th-percentile frame, 3-frame smoothing, >4 kHz share, ZCR).

PRIMARY feature (fixed here, before any calibration number): neg_closure_share =
-(fraction of window frames with smoothed dB below (window peak - 13 dB)); lenited (marked)
tokens are continuant, so they should score HIGHER (less closure). Secondary scalars
(neg_dip_db, hf_share, zcr_mean, neg_low_share20) are written for diagnosis only and are not gated.

Output rows are identity_calib --feature-ready: filename, j, sym, pair, stratum fields copied
from the exporter row, plus the scalar features. Calibration: identity_calib calibrate
--feature -closure_share (or the presigned neg_closure_share field via bootstrap_ci --feature).

usage: acoustic_lenition.py EXTRACT.jsonl PANEL.jsonl OUT.jsonl [--summary-out SUMMARY.json]
Refuses to overwrite OUT or SUMMARY. Tokens without a window are emitted with features None.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

WIN_S, HOP_S = 0.020, 0.005
CLOSURE_DROP_DB = 13.0
FRAME_S = 0.02  # recogniser frame period (wav2vec2 stride 320 @16k)


def frame_features(x, sr):
    """Port of gem_interval.frame_features: per-frame db (rel p95), db_smooth, zcr, hf_ratio."""
    x = np.asarray(x, dtype=np.float64).ravel()
    win = max(8, int(round(WIN_S * sr)))
    hop = max(1, int(round(HOP_S * sr)))
    if len(x) < win:
        return {"db": np.zeros(0), "db_smooth": np.zeros(0), "zcr": np.zeros(0),
                "hf_ratio": np.zeros(0), "hop_s": hop / sr}
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db_abs = 20.0 * np.log10(rms + 1e-12)
    ref = float(np.percentile(db_abs, 95)) if len(db_abs) else 0.0
    db = db_abs - ref
    db_smooth = np.convolve(db, np.ones(3) / 3.0, mode="same")
    if len(db_smooth) >= 2:
        db_smooth[0] = 0.5 * (db[0] + db[1])
        db_smooth[-1] = 0.5 * (db[-1] + db[-2])
    zcr = np.mean((frames[:, :-1] * frames[:, 1:]) < 0, axis=1)
    power = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    total = power.sum(axis=1) + 1e-12
    hf_ratio = power[:, freqs > 4000.0].sum(axis=1) / total if power.shape[1] else np.zeros(len(frames))
    return {"db": db, "db_smooth": db_smooth, "zcr": zcr, "hf_ratio": hf_ratio, "hop_s": hop / sr}


def window_features(feat, lo_s, hi_s):
    """Scalar features over [lo_s, hi_s) seconds of frame features. None if the window is empty."""
    hop = float(feat["hop_s"])
    i0 = max(0, int(round(lo_s / hop)))
    i1 = min(len(feat["db_smooth"]), int(round(hi_s / hop)))
    if i1 <= i0:
        return None
    db = feat["db_smooth"][i0:i1]
    peak = float(db.max())
    closure_share = float(np.mean(db < peak - CLOSURE_DROP_DB))
    low20 = float(np.mean(db < peak - 20.0))
    return {
        "closure_share": round(closure_share, 4),
        "neg_closure_share": round(-closure_share, 4),
        "dip_db": round(float(peak - db.min()), 3),
        "neg_dip_db": round(float(-(peak - db.min())), 3),
        "low_share20": round(low20, 4),
        "neg_low_share20": round(-low20, 4),
        "hf_share": round(float(feat["hf_ratio"][i0:i1].mean()), 4),
        "zcr_mean": round(float(feat["zcr"][i0:i1].mean()), 4),
        "win_frames": int(i1 - i0),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract")
    ap.add_argument("panel")
    ap.add_argument("out", type=Path)
    ap.add_argument("--summary-out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    if a.summary_out is not None and a.summary_out.exists():
        print(f"{a.summary_out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    import soundfile as sf

    audio_of = {}
    for line in open(a.panel, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            audio_of[str(r["filename"])] = str(r.get("audio", ""))

    rows = [json.loads(x) for x in open(a.extract, encoding="utf-8") if x.strip()]
    by_file = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_file[str(r.get("filename", ""))].append(idx)

    stats = collections.Counter()
    out_rows = [None] * len(rows)
    for fn, idxs in by_file.items():
        path = audio_of.get(fn, "")
        try:
            x, sr = sf.read(path, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            feat = frame_features(x, sr)
        except Exception:
            stats["files_audio_error"] += 1
            feat = None
        for idx in idxs:
            r = dict(rows[idx])
            w = r.get("window")
            feats = None
            if feat is not None and w is not None:
                feats = window_features(feat, w[0] * FRAME_S, (w[1] + 1) * FRAME_S)
            if feats is None:
                r.update({"closure_share": None, "neg_closure_share": None, "dip_db": None,
                          "neg_dip_db": None, "low_share20": None, "neg_low_share20": None,
                          "hf_share": None, "zcr_mean": None})
                stats["tokens_no_feature"] += 1
            else:
                r.update(feats)
                stats["tokens_with_feature"] += 1
            out_rows[idx] = r
        stats["files"] += 1

    with open(a.out, "w", encoding="utf-8") as fo:
        for r in out_rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"schema": "upb-acoustic-lenition/1", "extract": str(a.extract), "panel": str(a.panel),
               "primary_feature": "neg_closure_share (identity_calib --feature -closure_share)",
               "secondary_features_diagnostic_only": ["neg_dip_db", "neg_low_share20", "hf_share", "zcr_mean"],
               "closure_drop_db": CLOSURE_DROP_DB, "frame_s_recogniser": FRAME_S,
               "stats": dict(sorted(stats.items()))}
    if a.summary_out is not None:
        a.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
