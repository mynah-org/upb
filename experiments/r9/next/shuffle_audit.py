#!/usr/bin/env python3
"""What phonetic information survives in the shuffled control, and a corrected map. Pure Python (ledger NDR-01).

The shuffled arm replaces a segment's text by `shuffle_map.get(key, key)` before featurising. The map is built from
the PARENTS' training corpus, so a segment that first appears in the acquisition language is not in it and keeps
its TRUE feature vector. This file measures, for a target-language inventory (segment key -> token count):

  coverage        types / tokens that are deranged and that keep their true vector
  feature table   for every feature that occurs: among the tokens that truly have it, the share whose EFFECTIVE
                  vector has it (retained), and among those that do not, the share that gets it (spurious);
                  separately for the modifier lane and the core lane
  pairs           for each marked | plain pair: is the effective difference between the two vectors still exactly the
                  true difference (the minimal pair survives), and what the plain member became
  core donors     for a target segment: which segments' effective CORE equals the target's true core (the sound the
                  model learned for that core in the shuffled world), i.e. what "composition" would predict there
`interaction input` is the whole effective vector, so everything above applies to the interaction term as well.

Corrected maps (`extend`), for segments the map does not cover; existing entries are never changed, so the parent's
own behaviour is untouched:
  consistent   image(core + modifiers) = image(core) + modifiers: the new segments relate to their plain cores in
               the deranged space exactly as in the true one (a control for "composition needs systematic structure,
               not phonetic truth"); cores without an image are deranged among themselves
  scrambled    the uncovered segments are deranged among themselves as wholes: no systematic relation survives
               (the control the original design intended for them)
Both are deterministic in the seed and report collisions (two segments with one effective vector); the command
refuses to write a map with collisions unless told to (a geminate whose image already carries length has the vector
of its own singleton), and reports for every added segment whether its image keeps each of the segment's modifiers.

LIMITS of both corrected maps, stated by the final review and accepted (2026-12-11): they are extensions of a parent
that was PRETRAINED with a map in which no segment relates systematically to its plain base, so a CONSISTENT arm
starts from an encoder that never learned modifier mechanics on its own languages, and its images can be of another
class (an emphatic stop mapped to a modified vowel). A low CONSISTENT result therefore does NOT show that phonetic
truth is needed. In SCRAMBLED the held-out segment's image may or may not carry the modifier, by the luck of the
seed: the report says which, and a floor result with an image that lacks the modifier is true by construction.
The control that separates "systematic structure" from "phonetic truth" is a parent pretrained from the start with
a structure-preserving derangement (deranged cores, true modifier relations): a new parent, not an extension.
usage: shuffle_audit.py audit MAP.json INVENTORY.json[,INVENTORY.json...] OUT.json [PAIR ...]       (PAIR = marked|plain)
       shuffle_audit.py extend MAP.json INVENTORY.json[,...] MODE SEED OUT_MAP.json [--allow-collisions]   (refuses to overwrite)
MAP.json: {segment: segment}; INVENTORY.json: {segment key: tokens}; several inventories are summed (an extension must
cover every corpus the arm will see: training, evaluation and panels). `python3 shuffle_audit.py` needs the repository's
`upbn` package (pure Python) importable: run from research/upb or set PYTHONPATH."""
from __future__ import annotations

import json
import os
import random
import sys


def effective(key: str, mapping: dict) -> str:
    return mapping.get(key, key)


def split_core(key: str, modifier_chars: set) -> tuple[str, str]:
    """(core, modifiers): the modifier characters of a segment key, in their order, and the rest."""
    return "".join(c for c in key if c not in modifier_chars), "".join(c for c in key if c in modifier_chars)


def merge(inventories: list[dict]) -> dict:
    out: dict = {}
    for inv in inventories:
        for k, n in inv.items():
            out[k] = out.get(k, 0) + int(n)
    return out


def coverage(mapping: dict, inventory: dict) -> dict:
    kept = {k: n for k, n in inventory.items() if k not in mapping}
    tot = sum(inventory.values())
    return {"types": len(inventory), "tokens": tot, "types_true_vector": len(kept), "tokens_true_vector": sum(kept.values()),
            "token_share_true_vector": round(sum(kept.values()) / tot, 4) if tot else None,
            "true_vector_segments": dict(sorted(kept.items(), key=lambda x: (-x[1], x[0]))),
            "identity_entries": sorted(k for k in inventory if k in mapping and mapping[k] == k)}


def feature_table(mapping: dict, inventory: dict, features, lane_of) -> dict:
    """`features(segment)` -> set of feature names; `lane_of(name)` -> lane label. Per feature that occurs truly or
    effectively: tokens_true, retained (share of them whose effective vector has it), tokens_spurious."""
    out: dict = {}
    for key, n in inventory.items():
        t, e = features(key), features(effective(key, mapping))
        for f in t | e:
            row = out.setdefault(f, {"lane": lane_of(f), "tokens_true": 0, "tokens_retained": 0, "tokens_spurious": 0})
            row["tokens_true"] += n * (f in t)
            row["tokens_retained"] += n * (f in t and f in e)
            row["tokens_spurious"] += n * (f not in t and f in e)
    tot = sum(inventory.values())
    for row in out.values():
        row["retained"] = round(row["tokens_retained"] / row["tokens_true"], 4) if row["tokens_true"] else None
        absent = tot - row["tokens_true"]
        row["spurious"] = round(row["tokens_spurious"] / absent, 4) if absent else None
    return dict(sorted(out.items()))


def pair_status(mapping: dict, marked: str, plain: str, features) -> dict:
    tm, tp = features(marked), features(plain)
    em, ep = features(effective(marked, mapping)), features(effective(plain, mapping))
    return {"pair": f"{marked}|{plain}", "marked_effective": effective(marked, mapping), "plain_effective": effective(plain, mapping),
            "true_difference": sorted(tm ^ tp), "effective_difference": sorted(em ^ ep), "minimal_pair_survives": (em ^ ep) == (tm ^ tp),
            "marked_keeps_true_vector": em == tm, "plain_keeps_true_vector": ep == tp}


def core_donors(mapping: dict, target: str, inventory: dict, features, lane_of, core_lanes=("core",)) -> dict:
    """Segments (of the inventory and of the map's keys) whose effective core-lane features equal the target's TRUE
    core-lane features, the target itself aside."""
    core = lambda fs: {f for f in fs if lane_of(f) in core_lanes}            # noqa: E731
    want = core(features(target))
    cand = sorted((set(inventory) | set(mapping)) - {target})
    return {"target": target, "true_core": sorted(want), "segments_with_that_effective_core": [k for k in cand if core(features(effective(k, mapping))) == want]}


def extend(mapping: dict, inventory: dict, mode: str, seed: int, modifier_chars: set, features) -> tuple[dict, dict]:
    """-> (new map = old entries + one entry per uncovered inventory segment, report). Old entries are unchanged."""
    if mode not in ("consistent", "scrambled"):
        raise ValueError("mode must be consistent or scrambled")
    new = sorted(k for k in inventory if k not in mapping)
    rng = random.Random(seed)

    def derange(items: list[str]) -> dict:
        if len(items) < 2:
            raise ValueError(f"cannot derange {items}")
        order = list(range(len(items)))
        for _ in range(1000):
            rng.shuffle(order)
            if all(i != j for i, j in enumerate(order)):
                return {items[i]: items[order[i]] for i in range(len(items))}
        return {items[i]: items[(i + 1) % len(items)] for i in range(len(items))}

    add: dict = {}
    if mode == "scrambled":
        add = derange(new)
    else:
        cores = {k: split_core(k, modifier_chars) for k in new}
        free = sorted({c for c, _ in cores.values() if c not in mapping})      # cores that have no image yet
        core_map = derange(free) if len(free) >= 2 else {}
        if len(free) == 1:
            raise ValueError(f"one uncovered core only ({free}): no derangement exists; add it by hand")
        for k, (c, mods) in cores.items():
            add[k] = (mapping[c] if c in mapping else core_map[c]) + mods
    out = {**mapping, **add}
    vec = {}
    for k in sorted(set(inventory) | set(mapping)):
        vec.setdefault(frozenset(features(effective(k, out))), []).append(k)
    collisions = [v for v in vec.values() if len(v) > 1 and any(k in add for k in v)]
    fixed = sorted(k for k in add if features(add[k]) == features(k))
    lost = {k: sorted(f for f in features(k) if f.startswith("mod_") and f not in features(add[k])) for k in add}
    report = {"schema": "upb-shuffle-map-extension/2", "mode": mode, "seed": seed, "entries_before": len(mapping), "entries_added": len(add), "added": add,
              "modifiers_lost_by_the_image": {k: v for k, v in lost.items() if v},
              "old_entries_unchanged": all(out[k] == v for k, v in mapping.items()), "collisions_involving_new_segments": collisions,
              "new_segments_with_their_true_vector": fixed}
    return out, report


def _schema():
    from upbn import phonetics_v2 as v2
    from upbn import schema_v3 as v3
    lanes = {i: name for name, (a, b) in v3.LANES.items() for i in range(a, b)}
    prosody = {"word_initial", "word_final"}
    feats = lambda s: {v3.FEATURE_NAMES[i] for i, x in enumerate(v3.segment_feature_vector(s)) if x and v3.FEATURE_NAMES[i] not in prosody}   # noqa: E731
    lane_of = lambda f: lanes[v3.FEATURE_INDEX[f]]                               # noqa: E731
    chars = set(v2.SPACING_MODIFIERS) | set(v2.COMBINING)
    return feats, lane_of, chars


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] not in ("audit", "extend"):
        print(__doc__, file=sys.stderr)
        return 2
    allow = "--allow-collisions" in argv
    argv = [a for a in argv if a != "--allow-collisions"]
    mapping, inventory = json.load(open(argv[1], encoding="utf-8")), merge([json.load(open(p, encoding="utf-8")) for p in argv[2].split(",")])
    feats, lane_of, chars = _schema()
    out_p = argv[3] if argv[0] == "audit" else argv[5]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr)
        return 6
    if argv[0] == "audit":
        pairs = [p.split("|") for p in argv[4:]]
        table = feature_table(mapping, inventory, feats, lane_of)
        body = {"schema": "upb-shuffle-audit/1", "map_entries": len(mapping), "coverage": coverage(mapping, inventory),
                "features": {lane: {f: r for f, r in table.items() if r["lane"] == lane} for lane in sorted({r["lane"] for r in table.values()})},
                "pairs": [pair_status(mapping, m, p, feats) for m, p in pairs],
                "core_donors": [core_donors(mapping, m, inventory, feats, lane_of) for m, _ in pairs]}
    else:
        body, rep = extend(mapping, inventory, argv[3], int(argv[4]), chars, feats)
        rep["status"] = "COMPLETE" if not rep["collisions_involving_new_segments"] and not rep["new_segments_with_their_true_vector"] else ("WRITTEN_WITH_COLLISIONS" if allow else "REFUSED")
        json.dump(rep, open(out_p + ".report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if rep["status"] == "REFUSED":
            print(json.dumps({k: rep[k] for k in ("status", "mode", "collisions_involving_new_segments", "new_segments_with_their_true_vector")}, ensure_ascii=False))
            return 3
        print(json.dumps({k: rep[k] for k in ("mode", "entries_added", "old_entries_unchanged", "collisions_involving_new_segments", "new_segments_with_their_true_vector")}, ensure_ascii=False))
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(out_p + ".tmp", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
