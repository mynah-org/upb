"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

LENGTH = "ː"
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")


def non_finite(namespace) -> list:
    """Names of float arguments that are NaN or infinite. `x < 0` and `x > 0` are both false for NaN, so a NaN
    weight passed every range check and silently switched its term off."""
    return sorted(k for k, v in vars(namespace).items() if isinstance(v, float) and not math.isfinite(v))


def exclusion_sets(spec: str, key) -> tuple:
    """--exclude-donor-segments as two sets of base keys (`key` = the trainer's normalisation of one item):
    an item WITHOUT a length mark excludes the segment at every length (z excludes z and zː: an emphatic or any
    other segment is held out together with its geminate, as every holdout so far relied on); an item WITH the
    length mark excludes exactly the long segment and leaves the short one (a quantity holdout).
    -> (any_length, exact_long). Length is never stripped from an item that carries it."""
    any_length, exact_long = set(), set()
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        k = key(item)
        if not k or not k.replace(LENGTH, ""):
            raise ValueError(f"--exclude-donor-segments: {item!r} is not a segment")
        (exact_long if LENGTH in k else any_length).add(k)
    return any_length, exact_long


def is_excluded(token_keys, sets) -> bool:
    """Does a row with these segment keys (length marks kept) contain an excluded segment?"""
    any_length, exact_long = sets
    return any(k in exact_long or k.replace(LENGTH, "") in any_length for k in token_keys)


def manifest_problem(stored: dict | None, current: dict) -> str | None:
    """Why a resume must be refused, or None. `current` = {role: (path, sha256)} of the four manifests given now;
    `stored` = what the run being continued recorded: {"by_role": {role: sha256}} since revision 7, or the older
    {path: sha256} record (compared as the multiset of hashes: the paths of an old record carry no role)."""
    if not stored:
        return "--resume: the run being continued recorded no manifest hashes; it cannot be shown to use the same data"
    if isinstance(stored.get("by_role"), dict):
        diff = [r for r in MANIFEST_ROLES if stored["by_role"].get(r) != current[r][1]]
        return f"--resume: manifests differ from the run being continued: {diff}" if diff else None
    old = sorted(v for v in stored.values() if isinstance(v, str))
    new = sorted(sha for _, sha in current.values())
    return None if old == new else "--resume: the manifests' contents differ from the run being continued"
