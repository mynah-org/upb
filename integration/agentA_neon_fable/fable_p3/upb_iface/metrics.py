"""Pure-Python scoring helpers: edit distance, alignment, bootstrap, locality."""
from __future__ import annotations

import random


def align(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """Levenshtein alignment as (ref symbol | None, hyp symbol | None) pairs."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    out = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    return out[::-1]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    return sum(1 for r, h in align(ref, hyp) if r != h)


def error_rate(pairs: list[tuple[list[str], list[str]]]) -> float:
    """Corpus-level rate: total edits / total reference symbols."""
    edits = sum(edit_distance(r, h) for r, h in pairs)
    total = sum(len(r) for r, _ in pairs)
    return edits / total if total else float("nan")


def realised_at(ref: list[str], hyp: list[str], ref_index: int) -> str | None:
    """The hypothesis symbol aligned to ``ref[ref_index]`` (None if deleted)."""
    k = -1
    for r, h in align(ref, hyp):
        if r is not None:
            k += 1
            if k == ref_index:
                return h
    raise IndexError(ref_index)


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return means[int(n * alpha / 2)], means[min(n - 1, int(n * (1 - alpha / 2)))]


def paired_bootstrap_delta(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over paired units with a 95 % interval."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    deltas = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(deltas, n, seed)
    return {"mean_delta": sum(deltas) / len(deltas) if deltas else float("nan"), "ci95": [lo, hi], "n": len(deltas)}


def window_concentration(profile: list[float], width: int) -> dict:
    """Share of the total mass inside the best contiguous window of ``width`` frames, the
    window start, and what a flat profile would give (the chance level)."""
    total = sum(profile)
    n = len(profile)
    if n == 0 or total <= 0:
        return {"share": float("nan"), "start": None, "chance": float("nan"), "frames": n}
    width = min(width, n)
    best, start = -1.0, 0
    run = sum(profile[:width])
    best, start = run, 0
    for i in range(1, n - width + 1):
        run += profile[i + width - 1] - profile[i - 1]
        if run > best:
            best, start = run, i
    return {"share": best / total, "start": start, "chance": width / n, "frames": n}


def sign_test_p(positives: int, n: int) -> float:
    """Two-sided exact binomial p-value against 0.5."""
    if n == 0:
        return float("nan")
    from math import comb
    k = min(positives, n - positives)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
