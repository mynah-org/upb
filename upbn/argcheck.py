"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

LENGTH_MARKS = "ːˑ\u0306"          # long, half-long, extra-short: a segment's quantity
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")


def strip_length(key: str) -> str:
    return "".join(c for c in key if c not in LENGTH_MARKS)


def non_finite(namespace) -> list:
    """Names of float arguments that are NaN or infinite. `x < 0` and `x > 0` are both false for NaN, so a NaN
    weight passed every range check and silently switched its term off."""
    return sorted(k for k, v in vars(namespace).items() if isinstance(v, float) and not math.isfinite(v))


def exclusion_sets(spec: str, keys_of) -> tuple:
    """--exclude-donor-segments as two sets. Every item says WHICH quantities it excludes — nothing is implied:
      X*    the segment X at every length (X, Xː, Xˑ, ...): what a holdout of a segment together with its geminates
            needs, and what every holdout before revision 7 did with a bare X;
      Xː    exactly the long segment (likewise Xˑ, X̆): the others stay — a quantity holdout;
      X!    exactly the short segment: Xː stays.
    A BARE item (X) is refused: up to revision 6 it meant "every length", and reading it as "exactly X" now would
    silently let the geminates of an old holdout back into the training rows. `keys_of(text)` = the trainer's own
    segmentation of an item into base keys (length kept): an item must be exactly one segment, so "tt" (two
    segments), "a:" (an ASCII colon is not a length mark) and anything the segmenter does not read as one segment
    are refused. -> (any_length, exact): keys with length stripped / full keys."""
    any_length, exact = set(), set()
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        mode, body = ("any", item[:-1]) if item.endswith("*") else ("short", item[:-1]) if item.endswith("!") else ("as_written", item)
        keys = list(keys_of(body)) if body else []
        if len(keys) != 1 or not strip_length(keys[0]):
            raise ValueError(f"--exclude-donor-segments: {item!r} is not exactly one segment (the segmenter reads {keys})")
        k = keys[0]
        has_length = k != strip_length(k)
        if mode == "any":
            if has_length:
                raise ValueError(f"--exclude-donor-segments: {item!r}: every length of a segment is written without a length mark (X*)")
            any_length.add(k)
        elif mode == "short":
            if has_length:
                raise ValueError(f"--exclude-donor-segments: {item!r}: the short segment is written without a length mark (X!)")
            exact.add(k)
        elif has_length:
            exact.add(k)
        else:
            raise ValueError(f"--exclude-donor-segments: {item!r} does not say which lengths it excludes: write {item}* (every length, "
                             f"as a bare item meant up to revision 6) or {item}! (the short segment only)")
    return any_length, exact


def is_excluded(token_keys, sets) -> bool:
    """Does a row with these segment keys (length marks kept) contain an excluded segment?"""
    any_length, exact = sets
    return any(k in exact or strip_length(k) in any_length for k in token_keys)


def manifest_problem(stored, current: dict) -> str | None:
    """Why a resume must be refused, or None. `current` = {role: (path, sha256)} of the four manifests given now;
    `stored` = what the run being continued recorded: {"by_role": {role: sha256}} since revision 7, or the record of
    revision 6 and before, {path: sha256} written in the order of MANIFEST_ROLES (JSON keeps it) — its roles are read
    from that order. An old record with fewer than four paths (two roles shared one file) names no roles: refused."""
    if not isinstance(stored, dict) or not stored:
        return "--resume: the run being continued recorded no manifest hashes; it cannot be shown to use the same data"
    if isinstance(stored.get("by_role"), dict):
        by_role = stored["by_role"]
    else:
        old = [(k, v) for k, v in stored.items() if k != "by_role"]
        if len(old) != len(MANIFEST_ROLES) or not all(isinstance(v, str) for _, v in old):
            return ("--resume: the run being continued recorded its manifests without their roles and two of them shared a "
                    "path: the same data in the same roles cannot be shown")
        by_role = {r: v for r, (_, v) in zip(MANIFEST_ROLES, old)}
    diff = [r for r in MANIFEST_ROLES if by_role.get(r) != current[r][1]]
    return f"--resume: manifests differ from the run being continued: {diff}" if diff else None
