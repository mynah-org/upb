"""Manifest handling, prompt selection and holdout planning. Pure Python.

Manifest rows are JSON lines with at least: ``filename`` (unique id), ``audio`` (path),
``ipa``, ``language``, ``speaker``. Optional: ``duration`` (seconds).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .ipa import SegmentationConfig, active_features, flat_segments

REQUIRED = ("filename", "audio", "ipa", "language", "speaker")


class DataError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: Path, limit: int = 0, path_map: list[tuple[str, str]] | None = None) -> list[dict]:
    """Read a JSONL manifest. ``path_map`` is an explicit list of (old prefix, new prefix)
    rewrites for the audio paths; no path is guessed."""
    rows = []
    seen = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in REQUIRED if k not in row or row[k] in (None, "")]
        if missing:
            raise DataError(f"{path}:{n} lacks {missing}")
        if row["filename"] in seen:
            raise DataError(f"{path}:{n} duplicate filename {row['filename']!r}")
        seen.add(row["filename"])
        for old, new in path_map or []:
            if str(row["audio"]).startswith(old):
                row["audio"] = new + str(row["audio"])[len(old):]
                break
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise DataError(f"{path} is empty")
    return rows


def assign_prompts(rows: list[dict], pool: list[dict], seed: int) -> tuple[list[dict], list[str]]:
    """Give each row a prompt from another utterance of the same speaker.
    Returns (rows with ``prompt_audio``/``prompt_filename``, filenames dropped for lack of one).
    The choice is deterministic in (seed, filename) and independent of row order."""
    by_speaker: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in pool:
        by_speaker[(r["language"], str(r["speaker"]))].append(r)
    kept, dropped = [], []
    for r in rows:
        mates = sorted((m for m in by_speaker[(r["language"], str(r["speaker"]))] if m["filename"] != r["filename"]),
                       key=lambda m: m["filename"])
        if not mates:
            dropped.append(r["filename"])
            continue
        pick = mates[random.Random(f"{seed}:{r['filename']}").randrange(len(mates))]
        kept.append({**r, "prompt_audio": pick["audio"], "prompt_filename": pick["filename"]})
    return kept, dropped


def segment_counts(rows: list[dict], cfg: SegmentationConfig) -> Counter:
    c: Counter = Counter()
    for r in rows:
        c.update(flat_segments(r["ipa"], cfg))
    return c


def rows_containing(rows: list[dict], segments: set[str], cfg: SegmentationConfig) -> list[dict]:
    return [r for r in rows if segments & set(flat_segments(r["ipa"], cfg))]


def holdout_candidates(rows: list[dict], cfg: SegmentationConfig, min_count: int = 20,
                       min_support: int = 2) -> list[dict]:
    """Segments that could be held out for a compositional test.

    A candidate has (a) at least ``min_count`` tokens, (b) every one of its active features
    present in at least ``min_support`` *other* segment types, and (c) a feature vector that no
    other segment type shares. (b) makes composition possible in principle; (c) makes the
    test non-trivial.
    """
    counts = segment_counts(rows, cfg)
    feats = {}
    for seg in counts:
        try:
            feats[seg] = active_features(seg)
        except ValueError:
            continue
    out = []
    for seg, fs in feats.items():
        if counts[seg] < min_count or not fs or "is_punctuation" in fs or "is_stress" in fs:
            continue
        others = {s: f for s, f in feats.items() if s != seg}
        support = {f: sum(1 for o in others.values() if f in o) for f in fs}
        unique = all(o != fs for o in others.values())
        if min(support.values()) >= min_support and unique:
            n_rows = len(rows_containing(rows, {seg}, cfg))
            out.append({"segment": seg, "tokens": counts[seg], "rows": n_rows,
                        "row_share": n_rows / len(rows), "min_feature_support": min(support.values()),
                        "features": sorted(fs)})
    return sorted(out, key=lambda d: (d["row_share"], -d["tokens"]))


def apply_holdout(train: list[dict], evalset: list[dict], segments: set[str], cfg: SegmentationConfig) -> dict:
    """Split by presence of the held-out segments. Training keeps only rows without them."""
    train_keep = [r for r in train if not (segments & set(flat_segments(r["ipa"], cfg)))]
    held = rows_containing(evalset, segments, cfg)
    held_ids = {r["filename"] for r in held}
    seen = [r for r in evalset if r["filename"] not in held_ids]
    if not held:
        raise DataError(f"no evaluation row contains {sorted(segments)}")
    if not train_keep:
        raise DataError("holdout removes every training row")
    return {"train": train_keep, "eval_heldout": held, "eval_seen": seen,
            "removed_train_rows": len(train) - len(train_keep)}
