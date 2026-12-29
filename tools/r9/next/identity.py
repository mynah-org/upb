#!/usr/bin/env python3
"""Base-consonant identity of a probed token, next to the modifier probe. Pure Python (the recogniser runs in
identity_extract.py; this file decides and counts).

Why: the modifier probe answers "is the token at this position pharyngealised?". The token is located by a forced
alignment in which both members of a pair are ONE recogniser symbol, so nothing says that the consonant realised
there is the expected one (a held-out zˤ realised as the trained ðˤ or sˤ would be judged "marked").

Two independent readings per token, both from the recogniser's label-free output:
  window   the recogniser's posteriors inside the INTER-SPIKE window of the token: from the midpoint between the
           previous phone's centre and this one's to the midpoint to the next one's, clamped to +-`half` frames. (The
           frames the alignment assigned to the token are 1-2 emission spikes chosen to maximise the expected symbol:
           reading only those would be circular.) Feature: for each recogniser symbol the maximum posterior in the
           window, and the maximum non-blank mass.
  decode   the unconstrained greedy decoding of the whole utterance, aligned to the expected phone sequence by edit
           distance: is the expected phone matched at this position, substituted (by what) or deleted; plus the phone
           error of the word that holds it (a locally correct token inside a garbled word is reported as such).

Decision "identity consistent" (both must hold):
  the summed window score of the expected symbol's class is at least `tau` AND exceeds every rival class's, and
  the decode op at the position is a match within the class.
`tau` and the classes are CALIBRATED on real recordings, original and copy-synthesised through the codec (generated
audio is codec output): `calibrate` returns the threshold, the recall on real targets, the rejection of real
distractors scored AS IF they were the target, and a gate. A gate that does not pass makes every identity statement
INCONCLUSIVE; nothing is judged with an unvalidated rule.

Two limits of the calibration as it stands (final review, 2026-12-11), to be removed before any identity number is
quoted: (1) the threshold is fitted and read on the same real tokens (one parameter; the per-condition gates are
in-sample, so a held-out split of the real tokens is needed for the quoted rates); (2) a real distractor token must be
scored AS IF it were the target, i.e. from an export in which the scorer aligned the recording against a transcript
with the distractor replaced by the target at that position, because that is what happens to a generated token whose
consonant is wrong. An export aligned with the true transcript overestimates rejection. `calibrate` cannot see which
export it was given: the caller records it (`as_if_target_alignment`) and `cells` refuses a calibration without it.

Reported for generated tokens: the four cells marked x identity, recall under the probe alone and under probe AND
identity, never one number only."""
from __future__ import annotations

import math
from collections import Counter


def window(centres: list, j: int, n_frames: int, half: int = 6) -> tuple[int, int] | None:
    """Inclusive frame window of token j. `centres[k]` = centre frame of phone k, or None when it was not located."""
    c = centres[j]
    if c is None or not 0 <= c < n_frames:
        return None
    prev = next((centres[k] for k in range(j - 1, -1, -1) if centres[k] is not None), None)
    nxt = next((centres[k] for k in range(j + 1, len(centres)) if centres[k] is not None), None)
    lo = c - half if prev is None else max(c - half, (prev + c) // 2 + 1)
    hi = c + half if nxt is None else min(c + half, (c + nxt - 1) // 2)
    lo, hi = max(0, min(lo, c)), min(n_frames - 1, max(hi, c))
    return lo, hi


def align(ref: list[str], hyp: list[str], same=lambda a, b: a == b) -> list[tuple[str, str | None]]:
    """Edit-distance alignment. -> per reference symbol (op, hypothesis symbol): ("match", h) / ("sub", h) / ("del", None).
    Ties prefer match, then substitution, then deletion, then insertion (deterministic)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for k in range(1, m + 1):
        d[0][k] = k
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            d[i][k] = min(d[i - 1][k - 1] + (0 if same(ref[i - 1], hyp[k - 1]) else 1), d[i - 1][k] + 1, d[i][k - 1] + 1)
    out, i, k = [], n, m
    while i > 0:
        if k > 0 and same(ref[i - 1], hyp[k - 1]) and d[i][k] == d[i - 1][k - 1]:
            out.append(("match", hyp[k - 1])); i, k = i - 1, k - 1
        elif k > 0 and d[i][k] == d[i - 1][k - 1] + 1:
            out.append(("sub", hyp[k - 1])); i, k = i - 1, k - 1
        elif d[i][k] == d[i - 1][k] + 1:
            out.append(("del", None)); i -= 1
        else:
            k -= 1                                                        # insertion in the hypothesis
    return out[::-1]


def word_error(ops: list[tuple[str, str | None]], word_index: list[int], j: int) -> float:
    """Share of the reference phones of token j's word that are not matched."""
    idx = [i for i, w in enumerate(word_index) if w == word_index[j]]
    return sum(ops[i][0] != "match" for i in idx) / len(idx)


def local_error(ops: list[tuple[str, str | None]], j: int, radius: int = 3) -> float:
    """Share of unmatched reference phones among the phones within `radius` of token j (j included)."""
    idx = range(max(0, j - radius), min(len(ops), j + radius + 1))
    return sum(ops[i][0] != "match" for i in idx) / len(idx)


def class_scores(max_post: dict, classes: dict) -> dict:
    """Window score of each class = the LARGEST of its recogniser symbols' maximum posteriors in the window (in [0, 1]
    whatever the size of the class; a sum of per-symbol maxima taken at different frames could exceed 1 and favour
    classes with more symbols)."""
    return {name: max((float(max_post.get(s, 0.0)) for s in syms), default=0.0) for name, syms in classes.items()}


def decide(token: dict, target: str, classes: dict, tau: float, max_word_error: float = 0.5) -> dict:
    """`token`: {"max_post": {symbol: p}, "decode_op": op, "decode_symbol": s, "word_error": e} (e = word_error or local_error); `target`: a key of
    `classes`. -> {"window_ok", "decode_ok", "identity", "rival", "word_garbled"}; identity None when a reading is missing."""
    if token.get("max_post") is None or token.get("decode_op") is None:
        return {"window_ok": None, "decode_ok": None, "identity": None, "rival": None, "word_garbled": None}
    sc = class_scores(token["max_post"], classes)
    rival = max((k for k in sc if k != target), key=lambda k: sc[k], default=None)
    w_ok = sc[target] >= tau and (rival is None or sc[target] > sc[rival])
    d_ok = token["decode_op"] in ("match", "sub") and token.get("decode_symbol") in classes[target]      # a "match" on a symbol outside the class is not accepted either
    heard = None if (w_ok and d_ok) else (rival if not w_ok else ("deleted" if token["decode_op"] == "del" else f"decoded:{token.get('decode_symbol')}"))
    return {"window_ok": w_ok, "decode_ok": d_ok, "identity": bool(w_ok and d_ok), "rival": heard,
            "word_garbled": None if token.get("word_error") is None else token["word_error"] > max_word_error}


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    order = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(order):
        k = i
        while k < len(order) and order[k][0] == order[i][0]:
            k += 1
        rank_sum += sum(lab for _, lab in order[i:k]) * (i + k + 1) / 2.0
        i = k
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def calibrate(real: list[dict], target: str, classes: dict, *, required_distractors: list[str], min_recall: float = 0.85,
              min_rejection: float = 0.85, min_auc: float = 0.85, min_tokens: int = 20, max_unread_share: float = 0.15,
              decode_recall_tolerance: float = 0.05, conditions: tuple = ("original", "copy_synthesis")) -> dict:
    """`real`: tokens of REAL recordings: the token fields of `decide` plus "truth" (the class the speaker produced:
    a key of `classes`) and "condition". The threshold is the largest value that keeps `min_recall` of the real
    target tokens (window score), chosen on the POOLED conditions; recall, rejection of each distractor class and the
    AUC are then read per condition, and the gate needs every one of them in every required condition.
    `required_distractors`: the classes the rule MUST be shown to reject (for zˤ: at least the trained emphatics'
    classes and the voiceless twin); each needs `min_tokens` READ tokens per condition. A token without a reading is
    neither a recall nor a rejection: it is counted apart, and too few read tokens fail the gate.
    -> {"status": "validated" | "rejected" | "not_tested", "tau", "per_condition", "reasons"}."""
    tgt = [t for t in real if t["truth"] == target and t.get("condition") in conditions and t.get("max_post") is not None and t.get("decode_op") is not None]
    if len(tgt) < min_tokens:
        return {"status": "not_tested", "tau": None, "per_condition": {}, "reasons": [f"{len(tgt)} real target tokens < {min_tokens}"]}
    scores = sorted((class_scores(t["max_post"], classes)[target] for t in tgt), reverse=True)
    tau = scores[math.ceil(min_recall * len(scores)) - 1]                  # the largest threshold that keeps ceil(min_recall * n) targets (ties keep more)
    per, reasons = {}, []
    for cond in conditions:
        allc = [t for t in real if t.get("condition") == cond]
        sub = [t for t in allc if t.get("max_post") is not None and t.get("decode_op") is not None]      # read tokens only
        pos = [t for t in sub if t["truth"] == target]
        neg = [t for t in sub if t["truth"] != target]
        short = [c for c in required_distractors if sum(t["truth"] == c for t in neg) < min_tokens]
        unread_share = (len(allc) - len(sub)) / len(allc) if allc else 1.0
        if len(pos) < min_tokens or short or unread_share > max_unread_share:
            reasons.append(f"{cond}: {len(pos)} read target tokens, required distractor classes with fewer than {min_tokens} read tokens: {short}, unread share {unread_share:.3f} (limit {max_unread_share})")
            per[cond] = {"n_target": len(pos), "n_distractor": len(neg), "unread": len(allc) - len(sub)}
            continue
        dec = lambda t: decide(t, target, classes, tau)["identity"]        # noqa: E731
        rec = sum(dec(t) is True for t in pos) / len(pos)
        by = {}
        for cls in sorted({t["truth"] for t in neg}):
            rows = [t for t in neg if t["truth"] == cls]
            by[cls] = {"n": len(rows), "rejected": round(sum(dec(t) is False for t in rows) / len(rows), 4)}
        a = auc([class_scores(t["max_post"], classes)[target] for t in pos if t.get("max_post") is not None],
                [class_scores(t["max_post"], classes)[target] for t in neg if t.get("max_post") is not None])
        per[cond] = {"n_target": len(pos), "n_distractor": len(neg), "unread": len(allc) - len(sub), "recall": round(rec, 4),
                     "auc_window_score": None if a is None else round(a, 4), "rejection": by}
        if rec < min_recall - decode_recall_tolerance:                      # the threshold keeps min_recall on the WINDOW score; the decode reading may cost up to the stated tolerance more
            reasons.append(f"{cond}: recall {rec:.3f}")
        if a is None or a < min_auc:
            reasons.append(f"{cond}: AUC {a}")
        weak = [c for c in required_distractors if by[c]["rejected"] < min_rejection]
        if weak:
            reasons.append(f"{cond}: distractors not rejected: {weak}")
    if not required_distractors or target in required_distractors or any(c not in classes for c in required_distractors):
        reasons.append(f"required_distractors must name classes other than the target: {required_distractors}")
    return {"status": "rejected" if reasons else "validated", "tau": tau, "per_condition": per, "reasons": reasons, "target": target,
            "required_distractors": list(required_distractors), "threshold_fitted_in_sample": True,
            "thresholds": {"min_recall": min_recall, "min_rejection": min_rejection, "min_auc": min_auc, "min_tokens": min_tokens}}


def cells(tokens: list[dict], calibration: dict, target: str, classes: dict) -> dict:
    """`tokens`: generated tokens of the MARKED member: the token fields plus "marked" (probe verdict, bool or None
    when the probe did not score it). -> counts of the four cells, of the tokens without a reading, the two recalls
    (over all expected tokens: an unscored token is not a realised one) and the rivals of the marked-but-other cell."""
    if calibration.get("status") != "validated":
        return {"status": "INCONCLUSIVE", "reason": f"identity rule {calibration.get('status')}: {calibration.get('reasons')}", "n": len(tokens)}
    if calibration.get("as_if_target_alignment") is not True:
        return {"status": "INCONCLUSIVE", "reason": "the calibration does not record that distractors were aligned as the target", "n": len(tokens)}
    out = Counter()
    rivals = Counter()
    garbled = 0
    for t in tokens:
        d = decide(t, target, classes, calibration["tau"])
        if t.get("marked") is None or d["identity"] is None:
            out["unread"] += 1
            continue
        out[("marked" if t["marked"] else "plain") + "_" + ("identity" if d["identity"] else "other")] += 1
        if t["marked"] and not d["identity"]:
            rivals[str(d["rival"])] += 1
        garbled += bool(d["word_garbled"])
    n = len(tokens)
    marked = out["marked_identity"] + out["marked_other"]
    return {"status": "COMPLETE", "n": n, "cells": {k: out[k] for k in ("marked_identity", "marked_other", "plain_identity", "plain_other", "unread")},
            "recall_probe_only": round(marked / n, 4) if n else None, "recall_probe_and_identity": round(out["marked_identity"] / n, 4) if n else None,
            "identity_given_marked": round(out["marked_identity"] / marked, 4) if marked else None,
            "rivals_of_marked_other": dict(rivals), "tokens_in_garbled_words": garbled}
