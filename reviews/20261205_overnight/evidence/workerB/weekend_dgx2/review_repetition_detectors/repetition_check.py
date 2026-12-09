#!/usr/bin/env python3
"""Candidate capability (EXPERIMENTAL, UNCALIBRATED): repetition / loop detection in generated speech.

Not part of the stit package (kept under examples/experimental so the deployed src/stit fingerprint is unchanged).
Three independent cues, each a pure function; none is validated as a harm threshold:

1. ``phone_repeats(hyp, ref)``: from a phone recogniser's token sequence (stit.recognition/0) and the requested phones
   (stit.recognition.ref_segments): the longest run of one n-gram (n = 1..3) repeated back to back, the longest run of
   consecutive vowel tokens, and the excess of each over the requested sequence. A vowel string the text does not ask
   for (the "o o o o" kind of failure) shows as ``vowel_run_excess``.
2. ``word_repeats(hyp_text, ref_text)``: back-to-back repetitions of word n-grams (n = 1..3) in an ORTHOGRAPHIC ASR
   transcript beyond those in the requested text. Complements stit.content.tail_repeat, which needs n >= 2 words
   at the very end and so cannot see a repeated one-syllable word.
3. ``acoustic_loops(x, sr)``: local acoustic self-similarity. Log-mel frames (25 ms / 10 ms, 40 bands, utterance
   mean / variance normalised over active frames); for a lag L of 100..350 ms, c_L(t) = cos(f_t, f_{t+L}); a loop of
   period L played k >= 3 times keeps c_L high over 2L consecutive frames. ``loop_score`` = max over L and t of the
   mean of c_L over [t, t+2L) where >= 80 % of [t, t+3L) is active. Spans above ``theta`` are reported in seconds.
   A sustained stationary sound (a held vowel, a drone) also scores high: the cue says "the same spectrum for >= 3
   periods", which is itself a defect in read speech but is not proof of a repeated syllable.
   ``stationary_share``: the largest share, over a sliding 1.5 s window, of frames whose spectrum is still similar
   (cos > 0.75) 100 ms later. Read speech changes spectrum every few tens of ms; a run of held / repeated vowels
   ("o o o o") keeps the share high for seconds without being strictly periodic.
4. ``duration_ratio``: effective speech seconds / (requested phones x the language's real-speech seconds per phone).

Calibration status: UNCALIBRATED. The threshold ``theta`` is a development value; a cue is reported as a flag only
with its calibration cell (hit rate on positives, false-alarm rate on real and codec negatives, per language).
"""
from __future__ import annotations

import unicodedata

import numpy as np

NAME, VERSION = "repetition_check", "0-candidate"
VOWELS = set("aeiouyɑɐɒæɛɜɞəɘɵɤɯɪʊʏøœɶɔʌɨʉɚɝ")
CFG = {"sr": 16000, "win_s": 0.025, "hop_s": 0.01, "n_mels": 40, "lag_s": (0.15, 0.35), "act_rel_db": 35.0,
       "act_noise_db": 10.0, "min_active": 0.8, "theta": 0.80, "stat_lag_s": 0.10, "stat_sim": 0.75, "stat_win_s": 1.5,
       "stat_theta": 0.6}


def _base(tok: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", tok) if not unicodedata.combining(c) and c not in "ːˑˈˌ")


def is_vowel(tok: str) -> bool:
    b = _base(tok)
    return bool(b) and all(c in VOWELS for c in b)


def max_ngram_run(seq: list, nmax: int = 3) -> tuple:
    """(longest back-to-back repetition count, n, start index) over n-grams n = 1..nmax (pure)."""
    best = (1, 1, 0)
    for n in range(1, nmax + 1):
        for s in range(0, max(0, len(seq) - n + 1)):
            g, k, j = seq[s:s + n], 1, s + n
            while seq[j:j + n] == g and len(g) == n:
                k += 1
                j += n
            if k > best[0]:
                best = (k, n, s)
    return best


def vowel_run(seq: list) -> tuple:
    """(longest run of consecutive vowel tokens, start index) (pure)."""
    best, cur, st, bst = 0, 0, 0, 0
    for i, t in enumerate(seq):
        if is_vowel(t):
            if cur == 0:
                st = i
            cur += 1
            if cur > best:
                best, bst = cur, st
        else:
            cur = 0
    return best, bst


def phone_repeats(hyp: list, ref: list, times: list | None = None) -> dict:
    h = [_base(t) for t in hyp]
    r = [_base(t) for t in ref]
    hk, hn, hs = max_ngram_run(h)
    rk, _, _ = max_ngram_run(r)
    hv, hvs = vowel_run(hyp)
    rv, _ = vowel_run(ref)
    out = {"ngram_run": hk, "ngram_n": hn, "ngram_run_excess": hk - rk, "vowel_run": hv, "vowel_run_ref": rv,
           "vowel_run_excess": hv - rv, "vowel_run_tokens": "".join(hyp[hvs:hvs + hv]) if hv else "",
           "vowel_run_span_s": None, "ngram_run_span_s": None}
    if times and hv:
        out["vowel_run_span_s"] = [times[hvs][0], times[hvs + hv - 1][1]]
    if times and hk > 1:
        out["ngram_run_span_s"] = [times[hs][0], times[hs + hk * hn - 1][1]]
    return out


def gram_repeat_excess(hyp: list, ref: list, n: int = 4, times: list | None = None) -> dict:
    """Phrase-level re-reading: occurrences of phone (or word) n-grams in the hypothesis beyond max(1, their count in
    the request), not necessarily back to back (pure). Recognition noise rarely reproduces the same n-gram twice; a
    re-read phrase reproduces several. ``span_s`` covers the repeated occurrences when times are given."""
    h = [_base(t) for t in hyp]
    r = [_base(t) for t in ref]
    from collections import Counter
    cr = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
    seen, extra, pos = Counter(), 0, []
    for i in range(len(h) - n + 1):
        g = tuple(h[i:i + n])
        seen[g] += 1
        if seen[g] > max(1, cr.get(g, 0)):
            extra += 1
            pos.append(i)
    span = None
    if times and pos:
        span = [times[pos[0]][0], times[min(len(times) - 1, pos[-1] + n - 1)][1]]
    return {"gram_n": n, "gram_repeat_excess": extra, "gram_repeat_span_s": span}


def tail_insertions(ops: list) -> dict:
    """Recognised phones after the last requested phone in a stit.recognition.compare alignment (pure): material
    the output adds after the text should have ended (continuation, re-reading, babble, loops)."""
    last = max((k for k, o in enumerate(ops) if o["op"] != "ins"), default=-1)
    tail = [o for o in ops[last + 1:] if o["op"] == "ins"]
    t = [o.get("time") for o in tail if o.get("time")]
    return {"tail_ins": len(tail), "tail_ins_span_s": [t[0][0], t[-1][1]] if t else None,
            "tail_ins_phones": "".join(o["observed_recognition"] or "" for o in tail)}


def word_repeats(hyp_text: str, ref_text: str, norm=None) -> dict:
    norm = norm or (lambda s: " ".join("".join(c for c in s.lower() if c.isalnum() or c.isspace()).split()))
    h, r = norm(hyp_text).split(), norm(ref_text).split()
    hk, hn, hs = max_ngram_run(h) if h else (0, 0, 0)
    rk, _, _ = max_ngram_run(r) if r else (0, 0, 0)
    return {"word_run": hk, "word_n": hn, "word_run_excess": hk - rk,
            "word_run_text": " ".join(h[hs:hs + hk * hn]) if hk > 1 else ""}


def _mel_fb(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(60), hz2mel(sr / 2 - 200), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        for k in range(a, b):
            fb[m - 1, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[m - 1, k] = (c - k) / max(1, c - b)
    return fb


def features(x: np.ndarray, sr: int, cfg: dict | None = None) -> tuple:
    """(normalised log-mel frames [T, n_mels], active mask [T], hop seconds) (pure numpy)."""
    c = dict(CFG, **(cfg or {}))
    if sr != c["sr"]:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(c["sr"], sr)
        x = resample_poly(x, c["sr"] // g, sr // g)
        sr = c["sr"]
    w, h = int(c["win_s"] * sr), int(c["hop_s"] * sr)
    n_fft = 1 << (w - 1).bit_length()
    if len(x) < w + h:
        return np.zeros((0, c["n_mels"])), np.zeros(0, bool), c["hop_s"]
    idx = np.arange(0, len(x) - w, h)
    fr = np.stack([x[i:i + w] for i in idx]) * np.hanning(w)
    lvl = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    act = lvl > max(np.percentile(lvl, 99) - c["act_rel_db"], np.percentile(lvl, 10) + c["act_noise_db"])
    spec = np.abs(np.fft.rfft(fr, n_fft)) ** 2
    mel = np.log(spec @ _mel_fb(sr, n_fft, c["n_mels"]).T + 1e-8)
    if act.sum() >= 2:
        mu, sd = mel[act].mean(0), mel[act].std(0) + 1e-6
    else:
        mu, sd = mel.mean(0), mel.std(0) + 1e-6
    return (mel - mu) / sd, act, c["hop_s"]


def _merge(spans: list) -> list:
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [[round(s, 2), round(e, 2)] for s, e in merged]


def acoustic_loops(x: np.ndarray, sr: int, cfg: dict | None = None) -> dict:
    """Loop score and spans (pure numpy). See the module docstring."""
    c = dict(CFG, **(cfg or {}))
    f, act, hop = features(np.asarray(x, dtype=np.float64), sr, c)
    T = len(f)
    out = {"loop_score": None, "loop_lag_s": None, "loop_span_s": None, "loop_spans_s": [], "frames": T,
           "stationary_share": None, "stationary_span_s": None, "stationary_active_share": None,
           "stationary_spans_s": []}
    if T < 3 * int(c["lag_s"][0] / hop) + 2:
        return out
    nf = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    best, spans = (-1.0, None, None), []
    for L in range(int(round(c["lag_s"][0] / hop)), int(round(c["lag_s"][1] / hop)) + 1):
        if T < 3 * L + 1:
            break
        cl = np.sum(nf[:-L] * nf[L:], 1)                          # c_L(t), t < T - L
        cs = np.concatenate([[0.0], np.cumsum(cl)])
        ca = np.concatenate([[0], np.cumsum(act.astype(int))])
        n = T - 3 * L                                             # windows [t, t+2L) on c_L need t + 3L <= T
        if n <= 0:
            continue
        t = np.arange(n)
        m = (cs[t + 2 * L] - cs[t]) / (2 * L)
        ok = (ca[t + 3 * L] - ca[t]) >= c["min_active"] * 3 * L
        m = np.where(ok, m, -1.0)
        k = int(np.argmax(m))
        if m[k] > best[0]:
            best = (float(m[k]), L, k)
        above = np.where(m > c["theta"])[0]
        for a in above:
            spans.append((a * hop, (a + 3 * L) * hop))
    # stationarity: share of active frames whose spectrum is still similar 100 ms later, max over a sliding window
    Ls, W = int(round(c["stat_lag_s"] / hop)), int(round(c["stat_win_s"] / hop))
    if T > Ls + 1:
        cs_ = np.sum(nf[:-Ls] * nf[Ls:], 1)
        ok_ = act[:-Ls] & act[Ls:]
        hi = (cs_ > c["stat_sim"]) & ok_
        n_ = len(hi)
        if n_ >= W:
            a1 = np.concatenate([[0], np.cumsum(hi)]); a2 = np.concatenate([[0], np.cumsum(ok_)])
            t = np.arange(n_ - W + 1)
            share = (a1[t + W] - a1[t]) / W
            k = int(np.argmax(share))
            out.update(stationary_share=round(float(share[k]), 4), stationary_span_s=[round(k * hop, 2), round((k + W) * hop, 2)],
                       stationary_active_share=round(float((a2[k + W] - a2[k]) / W), 3),
                       stationary_spans_s=_merge([(a * hop, (a + W) * hop) for a in np.where(share > c["stat_theta"])[0]]))
        else:
            out.update(stationary_share=round(float(hi.mean()) * n_ / W, 4), stationary_span_s=[0.0, round(n_ * hop, 2)],
                       stationary_active_share=None, stationary_spans_s=[])
    if best[1] is None:
        return out
    merged = _merge(spans)
    out.update(loop_score=round(best[0], 4), loop_lag_s=round(best[1] * hop, 3),
               loop_span_s=[round(best[2] * hop, 2), round((best[2] + 3 * best[1]) * hop, 2)],
               loop_spans_s=merged)
    return out


def evaluator(cfg: dict | None = None) -> dict:
    import hashlib
    import json
    c = dict(CFG, **(cfg or {}))
    return {"name": NAME, "version": VERSION, "weights_sha256": None, "calibration": "UNCALIBRATED",
            "config_sha256": hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()}
