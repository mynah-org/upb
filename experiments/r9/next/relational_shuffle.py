#!/usr/bin/env python3
"""Segment maps for the two shuffled-parent controls that the historical control was meant to be (ledger NDR-01,
NFR-04). A map sends a segment key to the segment whose TRUE feature vector the encoder uses instead; here it is
built over the FULL declared inventory (parents' languages and every acquisition language, held-out segments
included) BEFORE any parent is trained, so no segment keeps its true vector by being absent from the map.

  full        whole segments deranged: the modifier bits no longer sit on the marked tokens and a marked segment is
              not its plain twin plus an offset. The control the historical one was presented as.
  relational  CORES deranged, modifiers carried: image(core + mods) = image(core) + mods. The modifier lane is exactly
              the true one on every token and every marked / plain pair keeps its relation, but no core is
              phonetically true. Separates "the encoder needs phonetically true features" from "it needs a
              consistent base + modifier code".

Readings (held-out marked segment, hybrid H against parents R = relational and F = full, same recipe and seeds):
  R near H, F at the floor   -> composition needs the relational code, not phonetic truth of the base;
  R and F at the floor       -> phonetic truth of the base (or what the base model knows about it) is needed;
  F near H                   -> the held-out result does not depend on the feature code at all: not composition;
  R near F, both in between  -> inconclusive (report, no claim).
Derangements are within major class (consonant / vowel) by default so that an image such as "vowel + pharyngealised"
is not created by the control itself; keys of neither class (pauses, punctuation) keep their vector and are listed.
Pure Python. usage:
  relational_shuffle.py MODE SEED INVENTORY.json[,INVENTORY.json...] OUT_MAP.json [--pair MARKED|PLAIN ...] [--across-classes] [--tries N]
INVENTORY: {"segment key": count}. Writes OUT_MAP.json and OUT_MAP.json.report.json; exit 3 = REFUSED (nothing usable written)."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from shuffle_audit import merge, split_core  # noqa: E402

MODES = ("full", "relational")


def lane(fs, lane_of, name):
    return frozenset(f for f in fs if lane_of(f) == name)


def stratum(fs) -> str:
    return "consonant" if "is_consonant" in fs else "vowel" if "is_vowel" in fs else "other"


def decompose(key: str, modifier_chars: set, features, lane_of) -> tuple[str, str]:
    """(core, mods) when the key really is "core + modifiers" in feature space: the core alone has the key's core
    lane and no modifier, and the key's other lanes are unchanged. Otherwise the whole key is its own core."""
    core, mods = split_core(key, modifier_chars)
    if not mods or not core:
        return key, ""
    fk, fc = features(key), features(core)
    if lane(fk, lane_of, "core") != lane(fc, lane_of, "core") or lane(fc, lane_of, "modifier") or not lane(fk, lane_of, "modifier"):
        return key, ""
    return core, mods


def precomposed(parts: dict, modifier_chars: set, features, lane_of) -> dict:
    """A symbol that carries a modifier feature without a modifier character (ɫ = l + velarised) is re-expressed as
    a plain core of the inventory plus the modifier characters that give exactly its vector; a key built on such a
    symbol (ɫː) follows. One that cannot be re-expressed stays whole and is refused by the check (its modifier lane
    would move with it): add its plain core to the declared inventory."""
    plain = sorted({c for c, _ in parts.values() if not lane(features(c), lane_of, "modifier")})
    chars = sorted(modifier_chars)
    found: dict[str, tuple[str, str]] = {}

    def resolve(sym: str):
        if sym not in found:
            found[sym] = next(((c, m) for c in plain for m in chars if features(c + m) == features(sym)), None)
        return found[sym]
    out = {}
    for k, (c, m) in parts.items():
        if m or not lane(features(k), lane_of, "modifier"):
            out[k] = (c, m)
            continue
        core, mods = split_core(k, modifier_chars)
        r = resolve(core) if core else None
        out[k] = (r[0], r[1] + mods) if r and features(r[0] + r[1] + mods) == features(k) else (k, "")
    return out


def derange(items: list[str], rng, differ) -> dict:
    """A permutation of `items` in which no item's image is `same` as the item (differ(a, b) is True)."""
    if len(items) < 2:
        raise ValueError(f"cannot derange {items}")
    order = list(range(len(items)))
    for _ in range(2000):
        rng.shuffle(order)
        if all(differ(items[i], items[j]) for i, j in enumerate(order)):
            return {items[i]: items[order[i]] for i in range(len(items))}
    raise ValueError("no derangement found (too many segments share one vector)")


def build_once(inventory: list[str], mode: str, seed: int, modifier_chars: set, features, lane_of, stratified: bool = True) -> tuple[dict, dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    rng = random.Random(seed)
    keys = sorted(set(inventory))
    core_l = lambda s: lane(features(s), lane_of, "core")                       # noqa: E731
    parts = {k: decompose(k, modifier_chars, features, lane_of) if mode == "relational" else (k, "") for k in keys}
    if mode == "relational":
        parts = precomposed(parts, modifier_chars, features, lane_of)
    units = sorted({c for c, _ in parts.values()})                               # what is deranged: cores, or whole keys
    same: dict[frozenset, list[str]] = {}                                        # units that truth does not distinguish move together:
    for u in units:                                                              # otherwise their two preimages would be merged
        same.setdefault(frozenset(features(u)), []).append(u)
    groups: dict[str, list[str]] = {}
    for members in same.values():
        st = stratum(features(members[0]))
        groups.setdefault(st if stratified or st == "other" else "all", []).append(members[0])
    differ = (lambda a, b: core_l(a) != core_l(b)) if mode == "relational" else (lambda a, b: features(a) != features(b))
    image, identity = {}, sorted(groups.pop("other", []))
    for st, items in sorted(groups.items()):
        if len(items) < 2:
            raise ValueError(f"class {st!r} holds one unit only ({items}): it cannot be deranged and would keep its true vector")
        image.update(derange(items, rng, differ))
    for members in same.values():
        for u in members[1:]:
            if members[0] in image:
                image[u] = image[members[0]]
    mapping = {k: image.get(c, c) + m for k, (c, m) in parts.items()}
    return mapping, {"deranged_units": len(image), "identity_units": identity, "decomposed_keys": sum(1 for c, m in parts.values() if m),
                     "units_truth_does_not_distinguish": sorted(sorted(v) for v in same.values() if len(v) > 1),
                     "identity_keys": sorted(k for k, (c, m) in parts.items() if c in identity)}


def check(mapping: dict, inventory: dict, mode: str, pairs: list[tuple[str, str]], features, lane_of, identity_keys=()) -> dict:
    """What the map really does, measured on the feature vectors. `problems` empty = the map is the declared control."""
    eff = {k: features(mapping.get(k, k)) for k in inventory}
    true = {k: features(k) for k in inventory}
    L = lambda fs, n: lane(fs, lane_of, n)                                      # noqa: E731
    tot = sum(inventory.values()) or 1
    excused = set(identity_keys)                 # keys of neither major class (pauses, punctuation): listed in the report
    true_vector = sorted(k for k in inventory if eff[k] == true[k] and stratum(true[k]) != "other")
    true_core = sorted(k for k in inventory if L(eff[k], "core") == L(true[k], "core") and stratum(true[k]) != "other")
    mod_changed = sorted(k for k in inventory if L(eff[k], "modifier") != L(true[k], "modifier"))
    vec = {}
    for k in inventory:
        vec.setdefault(frozenset(eff[k]), []).append(k)
    tvec = {}
    for k in inventory:
        tvec.setdefault(frozenset(true[k]), []).append(k)
    new_collisions = [v for v in vec.values() if len(v) > 1 and sorted(v) not in [sorted(t) for t in tvec.values()]]
    pr = []
    for m, p in pairs:
        if m not in inventory or p not in inventory:
            pr.append({"marked": m, "plain": p, "problem": "not in the inventory"})
            continue
        diff_true = L(true[m], "modifier") - L(true[p], "modifier")
        pr.append({"marked": m, "plain": p, "image_marked": mapping.get(m, m), "image_plain": mapping.get(p, p),
                   "same_core_after": L(eff[m], "core") == L(eff[p], "core"),
                   "marked_keeps_its_modifier": bool(diff_true) and diff_true <= L(eff[m], "modifier"),
                   "plain_free_of_it": not (diff_true & L(eff[p], "modifier")),
                   "relation_kept": L(eff[m], "core") == L(eff[p], "core") and L(eff[m], "modifier") - L(eff[p], "modifier") == diff_true and bool(diff_true),
                   "core_true_after": L(eff[p], "core") == L(true[p], "core")})
    problems = []
    if any("problem" in x for x in pr):
        problems.append("a declared pair is not in the inventory")
    if [k for k in true_vector if k not in excused]:
        problems.append(f"segments keeping their true vector: {[k for k in true_vector if k not in excused][:8]}")
    if new_collisions:
        problems.append(f"the map merges segments that truth distinguishes: {new_collisions[:4]}")
    if mode == "relational":
        if mod_changed:
            problems.append(f"modifier lane changed on {mod_changed[:8]}")
        if [k for k in true_core if k not in excused]:
            problems.append(f"cores keeping their true features: {[k for k in true_core if k not in excused][:8]}")
        problems += [f"pair {x['marked']}|{x['plain']}: relation not kept" for x in pr if "problem" not in x and not x["relation_kept"]]
    else:
        problems += [f"pair {x['marked']}|{x['plain']}: relation survives the derangement" for x in pr if "problem" not in x and x["relation_kept"]]
        problems += [f"pair {x['marked']}|{x['plain']}: the marked member keeps its modifier" for x in pr if "problem" not in x and x["marked_keeps_its_modifier"]]
    share = lambda ks: round(sum(inventory[k] for k in ks) / tot, 4)            # noqa: E731
    return {"segments": len(inventory), "token_share_true_vector": share(true_vector), "token_share_true_core": share(true_core),
            "token_share_modifier_lane_true": round(1 - share(mod_changed), 4), "segments_true_vector": true_vector,
            "new_collisions": new_collisions, "pairs": pr, "problems": problems}


def build(inventory: dict, mode: str, seed: int, modifier_chars: set, features, lane_of, pairs=(), stratified: bool = True, tries: int = 50) -> tuple[dict | None, dict]:
    """First seed in seed, seed + 1, ... whose map has no problem. The seeds tried and why each was refused are
    recorded: the search is part of the declaration, not a selection on any model output."""
    refused = []
    for s in range(seed, seed + max(1, tries)):
        try:
            mapping, info = build_once(list(inventory), mode, s, modifier_chars, features, lane_of, stratified)
        except ValueError as e:
            refused.append({"seed": s, "problems": [str(e)]})
            continue
        rep = check(mapping, inventory, mode, list(pairs), features, lane_of, info["identity_keys"])
        if not rep["problems"]:
            return mapping, {"schema": "upb-shuffle-map/3", "mode": mode, "stratified": stratified, "seed_requested": seed, "seed_used": s,
                             "seeds_refused": refused, "status": "COMPLETE", **info, **rep}
        refused.append({"seed": s, "problems": rep["problems"]})
    return None, {"schema": "upb-shuffle-map/3", "mode": mode, "stratified": stratified, "seed_requested": seed, "seed_used": None, "seeds_refused": refused, "status": "REFUSED"}


def main(argv: list[str]) -> int:
    a, pairs, stratified, tries = list(argv), [], True, 50
    pos = []
    while a:
        x = a.pop(0)
        if x == "--pair":
            m, _, p = a.pop(0).partition("|")
            pairs.append((m, p))
        elif x == "--across-classes":
            stratified = False
        elif x == "--tries":
            tries = int(a.pop(0))
        else:
            pos.append(x)
    if len(pos) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    mode, seed, inv_p, out = pos[0], int(pos[1]), pos[2], pos[3]
    if os.path.exists(out) or os.path.exists(out + ".report.json"):
        print(f"{out} exists", file=sys.stderr)
        return 6
    from shuffle_audit import _schema
    feats, lane_of, chars = _schema()
    inventory = merge([json.load(open(p, encoding="utf-8")) for p in inv_p.split(",")])
    mapping, rep = build(inventory, mode, seed, chars, feats, lane_of, pairs, stratified, tries)
    rep["inventories"] = inv_p.split(",")

    def write(path, body):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=1, sort_keys=True); f.flush(); os.fsync(f.fileno())
        os.replace(path + ".tmp", path)
    write(out + ".report.json", rep)
    if mapping is None:
        print(json.dumps({"status": "REFUSED", "last": rep["seeds_refused"][-1]}, ensure_ascii=False))
        return 3
    write(out, mapping)
    print(json.dumps({k: rep[k] for k in ("status", "mode", "seed_used", "segments", "token_share_true_vector", "token_share_true_core", "token_share_modifier_lane_true", "identity_units")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
