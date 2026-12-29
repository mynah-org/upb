#!/usr/bin/env python3
"""Partial segment map for the UNSHARED-MODIFIER control of a compositional holdout, on the EXISTING hybrid parent
(no new pretraining). Each marked segment of the acquisition language keeps its true core and its other modifiers,
but the shared modifier (e.g. pharyngealised) is replaced by a modifier that NO OTHER core uses and that no corpus
ever trained: sˤ -> s + m1, tˤ -> t + m2, zˤ -> z + m3 ... (a geminate follows its singleton). Everything else is
the hybrid arm unchanged: same parent weights, same true vectors for every other segment, every marked segment
still distinct from its plain twin by one modifier bit.

What it decides. In the hybrid held-out arm the held-out segment is realised although it was never trained; the
hypothesis is that the modifier trained on the OTHER marked segments is what transfers. Here nothing is shared:
  held-out arm at the floor, seen arm acquires   -> the transfer needs the shared modifier (composition supported);
  held-out arm clearly above the floor           -> the held-out result does not come through the shared modifier
                                                    (context, base generalisation, probe artefact): composition NOT
                                                    supported, stop before spending on new parents;
  seen arm does not acquire                      -> the control is not informative (an untrained modifier row cannot
                                                    be learnt in the budget): INCONCLUSIVE.
What it does not decide: whether the base features must be phonetically true (that is the relational parent).
Pure Python. usage:
  unshared_modifier.py FEATURE INVENTORY.json[,INVENTORY.json...] OUT_MAP.json [--seed N]
  FEATURE: the shared modifier feature, e.g. mod_pharyngealized. Refuses (exit 3) when it cannot build the control."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from shuffle_audit import merge  # noqa: E402


def lane(fs, lane_of, name):
    return frozenset(f for f in fs if lane_of(f) == name)


def candidates(feature: str, inventory: dict, modifier_chars: set, features, lane_of, probe_core: str) -> dict:
    """Modifier characters that add exactly ONE modifier-lane feature to a plain core, that feature being active on
    no segment of the inventory (never trained by any corpus) and not the shared feature. -> {char: feature}."""
    used = set().union(*(lane(features(k), lane_of, "modifier") for k in inventory)) if inventory else set()
    base = features(probe_core)
    out = {}
    for c in sorted(modifier_chars):
        added = features(probe_core + c) - base
        if len(added) == 1 and lane(added, lane_of, "modifier") == added:
            f = next(iter(added))
            if f != feature and f not in used and f not in out.values() and lane(features(probe_core + c), lane_of, "core") == lane(base, lane_of, "core"):
                out[c] = f
    return out


def shared_position(key: str, feature: str, features) -> int | None:
    """Index of the ONE character of `key` whose removal removes exactly `feature` (None when there is none or several)."""
    fk = features(key)
    hits = [i for i in range(len(key)) if key[:i] + key[i + 1:] and features(key[:i] + key[i + 1:]) == fk - {feature}]
    return hits[0] if len(hits) == 1 else None


def build(feature: str, inventory: dict, modifier_chars: set, features, lane_of, seed: int = 0) -> tuple[dict | None, dict]:
    marked = sorted(k for k in inventory if feature in features(k))
    rep = {"schema": "upb-unshared-modifier-map/1", "feature": feature, "seed": seed, "marked_segments": marked, "status": "REFUSED", "problems": []}
    if lane_of(feature) != "modifier" if feature in {f for k in inventory for f in features(k)} else True:
        rep["problems"].append(f"{feature} is not a modifier-lane feature of this inventory")
        return None, rep
    if len(marked) < 2:
        rep["problems"].append(f"{len(marked)} segments carry {feature}: nothing is shared")
        return None, rep
    plain_probe = next((k for k in sorted(inventory) if "is_consonant" in features(k) and not lane(features(k), lane_of, "modifier")), None)
    if plain_probe is None:
        rep["problems"].append("no plain consonant in the inventory")
        return None, rep
    cores: dict[str, list[str]] = {}
    pos = {}
    for k in marked:
        pos[k] = shared_position(k, feature, features)
        if pos[k] is None:
            rep["problems"].append(f"{k!r} does not spell {feature} with exactly one removable character")
            continue
        cores.setdefault(frozenset(lane(features(k), lane_of, "core")), []).append(k)     # a geminate goes with its singleton
    cand = candidates(feature, inventory, modifier_chars, features, lane_of, plain_probe)
    rep["unused_modifiers_available"] = dict(sorted(cand.items()))
    if len(cores) < 2:
        rep["problems"].append("the marked segments share one core: nothing is shared between cores")
    if len(cand) < len(cores):
        rep["problems"].append(f"{len(cores)} marked cores need {len(cores)} unused modifiers, {len(cand)} exist")
    if rep["problems"]:
        return None, rep
    chars = sorted(cand)
    random.Random(seed).shuffle(chars)
    mapping, assigned = {}, {}
    for (core, keys), c in zip(sorted(cores.items(), key=lambda kv: sorted(kv[1])), chars):
        for k in keys:
            mapping[k] = k[:pos[k]] + c + k[pos[k] + 1:]
            assigned[k] = cand[c]
    for k, img in mapping.items():
        fk, fi = features(k), features(img)
        if lane(fi, lane_of, "core") != lane(fk, lane_of, "core"):
            rep["problems"].append(f"{k!r} -> {img!r}: the core changed")
        if lane(fi, lane_of, "modifier") != (lane(fk, lane_of, "modifier") - {feature}) | {assigned[k]}:
            rep["problems"].append(f"{k!r} -> {img!r}: modifier lane is not (true - {feature} + {assigned[k]})")
        if fi != (fk - {feature}) | {assigned[k]}:
            rep["problems"].append(f"{k!r} -> {img!r}: the vector is not the true one with {feature} replaced by {assigned[k]}")
        if any(fi == features(o) for o in inventory if o != k):
            rep["problems"].append(f"{k!r} -> {img!r}: the image is the vector of another inventory segment")
    by_feature: dict[str, set] = {}
    for k, f in assigned.items():
        by_feature.setdefault(f, set()).add(frozenset(lane(features(k), lane_of, "core")))
    if any(len(v) > 1 for v in by_feature.values()):
        rep["problems"].append("one replacement modifier is used by two cores: it would be shared")
    rep.update({"map": mapping, "replacement_feature": assigned, "cores": len(cores),
                "status": "REFUSED" if rep["problems"] else "COMPLETE"})
    return (None if rep["problems"] else mapping), rep


def main(argv: list[str]) -> int:
    seed = 0
    if "--seed" in argv:
        i = argv.index("--seed"); seed = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    feature, inv_p, out = argv
    if os.path.exists(out) or os.path.exists(out + ".report.json"):
        print(f"{out} exists", file=sys.stderr)
        return 6
    from shuffle_audit import _schema
    feats, lane_of, chars = _schema()
    mapping, rep = build(feature, merge([json.load(open(p, encoding="utf-8")) for p in inv_p.split(",")]), chars, feats, lane_of, seed)
    rep["inventories"] = inv_p.split(",")
    json.dump(rep, open(out + ".report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)
    if mapping is None:
        print(json.dumps({"status": "REFUSED", "problems": rep["problems"][:5]}, ensure_ascii=False))
        return 3
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(out + ".tmp", out)
    print(json.dumps({"status": "COMPLETE", "map": mapping, "replacement_feature": rep["replacement_feature"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
