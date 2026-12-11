#!/usr/bin/env python3
"""Acoustic voicing of a probed consonant, independent of the phone recogniser's label (numpy only; CPU).

Why: the recogniser decodes some generated zˤ tokens as s. That may be devoicing, or the recogniser on
pharyngealised audio. Voicing has a direct acoustic correlate that needs no symbol inventory: vocal-fold periodicity.

Per token, on the audio between the token's neighbours' centres (the probe export's spans give 20 ms frame positions;
the window is clamped to +-0.12 s around the token's own centre), in 30 ms frames every 10 ms:
  periodicity   the largest normalised autocorrelation at lags of 75-400 Hz (median over the frames)
  low_ratio_db  energy below 500 Hz against energy at 3-8 kHz, in dB (median over the frames): the voice bar
A token whose window is shorter than two frames, or silent, has no reading (counted, never guessed).

  extract   TOKENS.jsonl AUDIO_ROOT OUT.jsonl --model NAME      one record per token of NAME with a reading
  calibrate OUT.json VOICED VOICELESS PANEL.jsonl[,PANEL...] REAL.jsonl [REAL.jsonl ...]
            VOICED / VOICELESS: comma-separated symbols (e.g. z,zˤ and s,sˤ), REAL records of real recordings.
            Speakers are split in two halves by a fixed hash: the threshold (Youden) is chosen on one half and the
            rates are read on the other. Gate: at least 20 tokens of each class in each half, AUC >= 0.90 and
            balanced accuracy >= 0.85 on the report half, FOR EACH symbol pair given (so that a rule that only
            separates plain z from s is not applied to the emphatics). Status validated | rejected | not_tested.
  apply     CAL.json OUT.json SYMBOL NAME=TOKENS_VOICING.jsonl [...]   share of SYMBOL's tokens judged voiced, per
            system; INCONCLUSIVE when the calibration is not validated.
Generated audio is codec output: the calibration on real recordings does not cover a codec effect on periodicity;
the rule is also read on the generated PLAIN twins (z must stay voiced, s voiceless) before any statement."""
from __future__ import annotations

import hashlib
import json
import os
import sys

FRAME_S, HOP_S = 0.03, 0.01
HALF_S = float(os.environ.get("UPB_VOICING_HALF_S", "0.12"))        # half width of the window around the token's centre (recorded by the caller)


def frame_features(x, sr: int):
    """[(periodicity, low_ratio_db)] over the frames of x (numpy array, mono)."""
    import numpy as np
    n, hop = int(sr * FRAME_S), int(sr * HOP_S)
    lo, hi = int(sr / 400), int(sr / 75)
    out = []
    for i in range(0, len(x) - n + 1, hop):
        f = x[i:i + n].astype("float64")
        f = f - f.mean()
        e = float(f @ f)
        if e <= 1e-9:
            continue
        ac = np.correlate(f, f, "full")[n - 1:]
        norm = np.sqrt(np.cumsum(f[::-1] ** 2)[::-1][:hi + 1] * e)          # energy of the shifted part times the whole: a normalised correlation
        r = ac[lo:hi + 1] / np.maximum(norm[lo:hi + 1], 1e-12)
        spec = np.abs(np.fft.rfft(f * np.hanning(n))) ** 2
        fr = np.fft.rfftfreq(n, 1 / sr)
        low, high = spec[(fr >= 50) & (fr < 500)].sum(), spec[(fr >= 3000) & (fr < 8000)].sum()
        out.append((float(r.max()), float(10 * np.log10((low + 1e-12) / (high + 1e-12)))))
    return out


def token_reading(x, sr: int, centres: list, j: int, frame_s: float = 0.02) -> dict | None:
    """Reading of token j from its window; None when the window has fewer than two frames with energy."""
    import numpy as np
    c = centres[j]
    if c is None:
        return None
    prev = next((centres[k] for k in range(j - 1, -1, -1) if centres[k] is not None), None)
    nxt = next((centres[k] for k in range(j + 1, len(centres)) if centres[k] is not None), None)
    t = c * frame_s
    a = max(t - HALF_S, (prev * frame_s + t) / 2 if prev is not None else t - HALF_S, 0.0)
    b = min(t + HALF_S, (nxt * frame_s + t) / 2 if nxt is not None else t + HALF_S, len(x) / sr)
    ff = frame_features(x[int(a * sr):int(b * sr)], sr)
    if len(ff) < 2:
        return None
    return {"periodicity": round(float(np.median([p for p, _ in ff])), 4), "low_ratio_db": round(float(np.median([q for _, q in ff])), 2), "frames": len(ff), "window_s": [round(a, 3), round(b, 3)]}


def half(speaker: str) -> str:
    return "fit" if int(hashlib.sha256(f"upb-voicing-split/1|{speaker}".encode()).hexdigest(), 16) % 2 == 0 else "report"


def auc(pos: list, neg: list):
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def youden(pos: list, neg: list) -> float:
    best, thr = -1.0, 0.0
    for t in sorted(set(pos) | set(neg)):
        j = sum(a >= t for a in pos) / len(pos) - sum(b >= t for b in neg) / len(neg)
        if j > best:
            best, thr = j, t
    return thr


def add_combined(rows: list[dict], voiced: list[str], voiceless: list[str], speaker: dict) -> dict | None:
    """A two-feature linear score ("combined": Fisher discriminant of periodicity and low_ratio_db), fitted on the FIT
    half of the speakers only and written into every row. -> the weights, or None when it cannot be fitted."""
    import numpy as np
    base = lambda s: str(s).replace("ː", "")       # noqa: E731
    ok = [r for r in rows if r.get("periodicity") is not None and r.get("low_ratio_db") is not None]
    fit = [r for r in ok if r.get("filename") in speaker and half(speaker[r["filename"]]) == "fit"]
    P = np.array([[r["periodicity"], r["low_ratio_db"]] for r in fit if base(r["sym"]) in voiced])
    N = np.array([[r["periodicity"], r["low_ratio_db"]] for r in fit if base(r["sym"]) in voiceless])
    if len(P) < 10 or len(N) < 10:
        return None
    sw = np.cov(P.T) * (len(P) - 1) + np.cov(N.T) * (len(N) - 1)
    w = np.linalg.solve(sw + 1e-9 * np.eye(2), P.mean(0) - N.mean(0))
    w = w / np.abs(w).sum()
    for r in rows:
        r["combined"] = None if r.get("periodicity") is None or r.get("low_ratio_db") is None else round(float(w[0] * r["periodicity"] + w[1] * r["low_ratio_db"]), 5)
    return {"periodicity": float(w[0]), "low_ratio_db": float(w[1])}


def calibrate(real: list[dict], voiced: list[str], voiceless: list[str], speaker: dict, min_tokens: int = 20, min_auc: float = 0.90, min_bacc: float = 0.85, feature: str = "periodicity") -> dict:
    """`real`: token records with "sym", "filename", `feature`. The symbols are paired in order (voiced[i] against
    voiceless[i]); the threshold is fitted on ALL pairs' fit halves together and every pair must pass on its report half."""
    base = lambda s: str(s).replace("ː", "")       # noqa: E731
    rows = [{**r, "half": half(speaker[r["filename"]])} for r in real if r.get(feature) is not None and r.get("filename") in speaker and base(r.get("sym")) in voiced + voiceless]
    fit_p = [r[feature] for r in rows if r["half"] == "fit" and base(r["sym"]) in voiced]
    fit_n = [r[feature] for r in rows if r["half"] == "fit" and base(r["sym"]) in voiceless]
    if len(fit_p) < min_tokens or len(fit_n) < min_tokens:
        return {"status": "not_tested", "reasons": [f"fit half: {len(fit_p)} voiced, {len(fit_n)} voiceless tokens"], "threshold": None, "feature": feature}
    thr = youden(fit_p, fit_n)
    pairs, reasons = {}, []
    for v, u in zip(voiced, voiceless):
        p = [r[feature] for r in rows if r["half"] == "report" and base(r["sym"]) == v]
        n = [r[feature] for r in rows if r["half"] == "report" and base(r["sym"]) == u]
        if len(p) < min_tokens or len(n) < min_tokens:
            pairs[f"{v}|{u}"] = {"n_voiced": len(p), "n_voiceless": len(n)}
            reasons.append(f"{v}|{u}: {len(p)} and {len(n)} report tokens (< {min_tokens})")
            continue
        a = auc(p, n)
        rec, rej = sum(x >= thr for x in p) / len(p), sum(x < thr for x in n) / len(n)
        pairs[f"{v}|{u}"] = {"n_voiced": len(p), "n_voiceless": len(n), "auc": round(a, 4), "voiced_judged_voiced": round(rec, 4), "voiceless_judged_voiceless": round(rej, 4), "balanced_accuracy": round((rec + rej) / 2, 4)}
        if a < min_auc or (rec + rej) / 2 < min_bacc:
            reasons.append(f"{v}|{u}: AUC {a:.3f}, balanced accuracy {(rec + rej) / 2:.3f}")
    return {"schema": "upb-voicing-calibration/1", "status": "rejected" if reasons else "validated", "feature": feature, "threshold": thr, "pairs": pairs, "reasons": reasons,
            "fit_tokens": {"voiced": len(fit_p), "voiceless": len(fit_n)}, "limits": "real recordings only: no codec condition; threshold fitted on one half of the speakers, rates read on the other"}


def apply(cal: dict, rows: list[dict], symbol: str) -> dict:
    w = cal.get("combined_weights")
    if w and cal.get("feature") == "combined":
        rows = [{**r, "combined": None if r.get("periodicity") is None or r.get("low_ratio_db") is None else w["periodicity"] * r["periodicity"] + w["low_ratio_db"] * r["low_ratio_db"]} for r in rows]
    toks = [r for r in rows if str(r.get("sym", "")).replace("ː", "") == symbol]
    if cal.get("status") != "validated":
        return {"status": "INCONCLUSIVE", "reason": f"voicing rule {cal.get('status')}: {cal.get('reasons')}", "tokens": len(toks)}
    f = cal["feature"]
    read = [r for r in toks if r.get(f) is not None]
    v = sum(r[f] >= cal["threshold"] for r in read)
    return {"status": "MEASURED", "tokens": len(toks), "read": len(read), "judged_voiced": v, "share_voiced": None if not read else round(v / len(read), 4)}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("extract", "calibrate", "apply"):
        print(__doc__, file=sys.stderr); return 2
    cmd, a = argv[0], argv[1:]
    if cmd == "extract":
        import soundfile as sf
        tokens_p, root, out_p, model = a[0], a[1], a[2], a[a.index("--model") + 1]
        if os.path.exists(out_p):
            print(f"{out_p} exists", file=sys.stderr); return 6
        files, spans, toks = {}, {}, {}
        for line in open(tokens_p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("model") != model:
                continue
            key = (r.get("filename"), r.get("file"))
            if r["rec"] == "file":
                files[key] = r
            elif r["rec"] == "spans":
                spans[key] = r
            elif r["rec"] == "token":
                toks.setdefault(key, []).append(r)
        if not files:
            print(f"no file record of model {model}", file=sys.stderr); return 4
        n = unread = missing = 0
        with open(out_p + ".tmp", "w", encoding="utf-8") as f:
            for key, frec in files.items():
                path = os.path.join(root, key[1])
                sp = spans.get(key)
                x = sr = None
                if sp is not None and os.path.isfile(path):
                    x, sr = sf.read(path, dtype="float32", always_2d=True)
                    x = x.mean(1)
                    centres = [None] * len(frec["phones"])
                    for j, (lo, hi) in sp["spans"].items():
                        centres[int(j)] = (lo + hi) / 2
                elif sp is not None:
                    missing += 1
                for t in toks.get(key, []):
                    rd = token_reading(x, sr, centres, t["j"]) if x is not None and t.get("status") == "ok" else None
                    f.write(json.dumps({"model": model, "filename": key[0], "j": t["j"], "sym": t["sym"], "scores": t.get("scores"), **(rd or {"periodicity": None, "low_ratio_db": None})}, ensure_ascii=False) + "\n")
                    n += 1; unread += rd is None
        bad = n == 0 or missing > 0
        os.replace(out_p + ".tmp", out_p + ".incomplete" if bad else out_p)
        print(json.dumps({"tokens": n, "without_reading": unread, "files_without_audio": missing, "out": out_p + (".incomplete" if bad else "")}))
        return 4 if bad else 0
    if cmd == "calibrate":
        out_p, voiced, voiceless, panels, reals = a[0], a[1].split(","), a[2].split(","), a[3].split(","), a[4:]
        if os.path.exists(out_p) or len(voiced) != len(voiceless) or not reals:
            print("output exists, or the symbol lists differ in length, or no real file", file=sys.stderr); return 2
        speaker = {}
        for p in panels:
            for x in open(p, encoding="utf-8"):
                if x.strip():
                    r = json.loads(x); speaker[r["filename"]] = r["speaker"]
        rows, seen = [], set()
        for p in reals:
            for x in open(p, encoding="utf-8"):
                r = json.loads(x)
                if (r["filename"], r["j"]) not in seen:               # a recording may be in two panels: one token once
                    seen.add((r["filename"], r["j"])); rows.append(r)
        weights = add_combined(rows, voiced, voiceless, speaker)
        names = ("periodicity", "low_ratio_db") + (("combined",) if weights else ())
        res = {name: calibrate(rows, voiced, voiceless, speaker, feature=name) for name in names}
        best = next((res[k] for k in names if res[k]["status"] == "validated"), res["periodicity"])
        json.dump({**best, "all_features": res, "combined_weights": weights, "half_window_s": HALF_S, "real_tokens": len(rows)}, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps({k: {"status": v["status"], "pairs": v.get("pairs"), "reasons": v.get("reasons")} for k, v in res.items()}, ensure_ascii=False))
        return 0
    cal, out_p, symbol = json.load(open(a[0])), a[1], a[2]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    res = {"schema": "upb-voicing-apply/1", "symbol": symbol, "calibration_status": cal.get("status"), "systems": {}}
    for spec in a[3:]:
        name, p = spec.split("=", 1)
        res["systems"][name] = apply(cal, [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()], symbol)
        print(name, res["systems"][name])
    json.dump(res, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
