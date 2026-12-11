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
  relational_shuffle.py MODE SEED PRETRAINING.json[,ACQUISITION.json...] OUT_MAP.json [--pair MARKED|PLAIN ...] [--across-classes] [--tries N] [--max-base-stretch X]
INVENTORY files: {"segment key": count}; the FIRST is the pretraining corpus (its modifier lane, truly and under the
map, is reported). Declare EVERY marked | plain pair of the modifier under test with --pair, not only the held-out
one: the checks apply to declared pairs. --max-base-stretch 0 (relational) keeps the images of the pairs' plain
bases no farther apart, on average, than the bases are: without it a floor in the relational arm can be a failure
to generalise across distant cores. Two maps (two seeds) are needed before a relational result is read: one map is one draw. Writes OUT_MAP.json and OUT_MAP.json.report.json; exit 3 = REFUSED (nothing usable written)."""
import hashlib
import json
import os
import random
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from shuffle_audit import merge, split_core  # noqa: E402

MODES = ("full", "relational")


def lane(fs, lane_of, name):
    return frozenset(f for f in fs if lane_of(f) == name)


def stratum(fs) -> str:
    return "consonant" if "is_consonant" in fs else "vowel" if "is_vowel" in fs else "other"


CARRIED = ("modifier", "tone")          # lanes that stay on the token in the relational control; only the core is deranged


def carried(fs, lane_of):
    return frozenset(f for f in fs if lane_of(f) in CARRIED)


def decompose(key: str, modifier_chars: set, features, lane_of) -> tuple[str, str, str]:
    """(prefix, core, suffix) with key = prefix + core + suffix (in NFD): the LONGEST contiguous part whose vector has
    the key's core lane and nothing in the carried lanes (modifiers, tone). Found on the feature vectors, not on a
    list of characters: a prenasalised stop or a nasal click carries its mark in FRONT, a toned long vowel carries
    two marks, a precomposed letter splits only in NFD. A key that carries nothing, or that cannot be split, is its
    own core. `modifier_chars` is unused here (kept for the callers' signature)."""
    k = unicodedata.normalize("NFD", key)
    fk = features(key)
    if not carried(fk, lane_of):
        return "", key, ""
    core_l = lane(fk, lane_of, "core")
    for size in range(len(k) - 1, 0, -1):
        for i in range(0, len(k) - size + 1):
            part = k[i:i + size]
            if unicodedata.combining(part[0]):
                continue                                     # a core never starts with a combining mark
            part = unicodedata.normalize("NFC", part)
            fp = features(part)
            if lane(fp, lane_of, "core") == core_l and not carried(fp, lane_of) and stratum(fp) == stratum(fk) and \
                    features(unicodedata.normalize("NFC", k[:i] + part + k[i + size:])) == fk:
                return k[:i], part, k[i + size:]
    return "", key, ""


def precomposed(parts: dict, modifier_chars: set, features, lane_of) -> dict:
    """A symbol that carries a modifier feature without any separable mark (ɫ = l + velarised) is re-expressed as a
    plain core of the inventory plus the one modifier character that gives exactly its vector; a key built on such
    a symbol (ɫː) follows. One that cannot be re-expressed stays whole and is refused by the check (its modifier
    would move with it): add its plain core to the declared inventory."""
    plain = sorted({c for _, c, _ in parts.values() if not carried(features(c), lane_of)})
    chars = sorted(modifier_chars)
    found: dict[str, tuple[str, str] | None] = {}

    def resolve(sym: str):
        if sym not in found:
            found[sym] = next(((c, m) for c in plain for m in chars if features(c + m) == features(sym)), None)
        return found[sym]
    out = {}
    for k, (pre, c, suf) in parts.items():
        if not carried(features(c), lane_of):
            out[k] = (pre, c, suf)
            continue
        r = resolve(c)                                                        # the core itself still carries something
        if r is None and not pre and not suf:                                 # ɫː: strip the separable marks by characters first
            bare, mods = split_core(k, modifier_chars)
            r2 = resolve(bare) if bare and mods else None
            out[k] = ("", r2[0], r2[1] + mods) if r2 and features(r2[0] + r2[1] + mods) == features(k) else (pre, c, suf)
        else:
            out[k] = (pre, r[0], r[1] + suf) if r and features(pre + r[0] + r[1] + suf) == features(k) else (pre, c, suf)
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


def match(items: list[str], rng, admissible) -> dict:
    """A permutation of `items` in which every image is admissible for its item (admissible(item, image)), by
    randomised bipartite matching: used where the admissible images of an item are few (a click that occurs with a
    nasal-click mark must go to a click, or the mark would mean something else on its image)."""
    adj = {u: [v for v in items if admissible(u, v)] for u in items}
    stuck = [u for u in items if not adj[u]]
    if stuck:
        raise ValueError(f"no admissible image for {stuck[:6]}")
    for u in items:
        rng.shuffle(adj[u])
    order = list(items)
    rng.shuffle(order)
    owner: dict[str, str] = {}

    def place(u, seen):
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in owner or place(owner[v], seen):
                owner[v] = u
                return True
        return False
    for u in order:
        if not place(u, set()):
            raise ValueError(f"no permutation gives {u!r} an admissible image")
    return {u: v for v, u in owner.items()}


def build_once(inventory: list[str], mode: str, seed: int, modifier_chars: set, features, lane_of, stratified: bool = True) -> tuple[dict, dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    rng = random.Random(seed)
    keys = sorted(set(inventory))
    core_l = lambda s: lane(features(s), lane_of, "core")                       # noqa: E731
    parts = {k: decompose(k, modifier_chars, features, lane_of) if mode == "relational" else ("", k, "") for k in keys}
    if mode == "relational":
        parts = precomposed(parts, modifier_chars, features, lane_of)
    units = sorted({c for _, c, _ in parts.values()})                               # what is deranged: cores, or whole keys
    same: dict[frozenset, list[str]] = {}                                        # units that truth does not distinguish move together:
    for u in units:                                                              # otherwise their two preimages would be merged
        same.setdefault(frozenset(features(u)), []).append(u)
    groups: dict[str, list[str]] = {}
    for members in same.values():
        st = stratum(features(members[0]))
        groups.setdefault(st if stratified or st == "other" else "all", []).append(members[0])
    differ = (lambda a, b: core_l(a) != core_l(b)) if mode == "relational" else (lambda a, b: features(a) != features(b))
    image, identity = {}, sorted(u for members in same.values() for u in members if stratum(features(members[0])) == "other")
    groups.pop("other", None)
    patterns: dict[str, set] = {}                                                # the marks each core occurs with, and what they mean on it
    for k, (pre, c, suf) in parts.items():
        if pre or suf:
            patterns.setdefault(c, set()).add((pre, suf, carried(features(k), lane_of)))

    def fits(u, v):
        """`v` can stand for `u`: another core vector, and every mark `u` (or a unit truth does not distinguish from
        it) occurs with means the same on `v` and leaves `v`'s core as it is."""
        if not differ(u, v):
            return False
        for m in same[frozenset(features(u))]:
            for pre, suf, car in patterns.get(m, ()):
                fi = features(unicodedata.normalize("NFC", pre + v + suf))
                if carried(fi, lane_of) != car or lane(fi, lane_of, "core") != core_l(v):
                    return False
        return True
    for st, items in sorted(groups.items()):
        if len(items) < 2:
            raise ValueError(f"class {st!r} holds one unit only ({items}): it cannot be deranged and would keep its true vector")
        image.update(match(items, rng, fits) if mode == "relational" else derange(items, rng, differ))
    for members in same.values():
        for u in members[1:]:
            if members[0] in image:
                image[u] = image[members[0]]
    mapping = {k: unicodedata.normalize("NFC", pre + image.get(c, c) + suf) for k, (pre, c, suf) in parts.items()}
    return mapping, {"deranged_units": len(image), "identity_units": identity, "decomposed_keys": sum(1 for pre, c, suf in parts.values() if pre or suf),
                     "units_truth_does_not_distinguish": sorted(sorted(v) for v in same.values() if len(v) > 1),
                     "identity_keys": sorted(k for k, (pre, c, suf) in parts.items() if c in identity)}


def pretraining_modifiers(mapping: dict, pretraining: dict, features, lane_of) -> dict:
    """Modifier features by tokens of the PRETRAINING corpus, truly and under the map. A full derangement moves
    modifier bits onto pretraining segments that truth never marks (and trains those modifier rows for 8,000 steps),
    which the hybrid and the relational parents never do: the parents then differ in the modifier lane's history as
    well as in the map. Reported so that the full control is read with it."""
    out: dict = {}
    for k, n in pretraining.items():
        for which, fs in (("true_tokens", features(k)), ("mapped_tokens", features(mapping.get(k, k)))):
            for f in carried(fs, lane_of):               # modifiers and tone: every lane that stays on the token
                out.setdefault(f, {"true_tokens": 0, "mapped_tokens": 0})[which] += n
    return dict(sorted(out.items()))


def base_spread(mapping: dict, pairs, inventory: dict, features, lane_of) -> dict | None:
    """Mean core-lane distance (features that differ) between the plain bases of the declared pairs, truly and
    between their images. In truth the bases of one modifier's pairs are usually neighbours (the emphatics are
    coronals): if their images are far apart, a failure of the relational control can be a failure to generalise the
    modifier across DISTANT cores, not a need for phonetically true cores."""
    bases = sorted({p for m, p in pairs if m in inventory and p in inventory})
    if len(bases) < 2:
        return None
    core = lambda s: lane(features(s), lane_of, "core")                         # noqa: E731
    pr = [(a, b) for i, a in enumerate(bases) for b in bases[i + 1:]]
    true = sum(len(core(a) ^ core(b)) for a, b in pr) / len(pr)
    mapped = sum(len(core(mapping.get(a, a)) ^ core(mapping.get(b, b))) for a, b in pr) / len(pr)
    return {"bases": bases, "true": round(true, 3), "mapped": round(mapped, 3), "stretch": round(mapped / true - 1.0, 3) if true else None}


def check(mapping: dict, inventory: dict, mode: str, pairs: list[tuple[str, str]], features, lane_of, identity_keys=(), max_base_stretch: float | None = None) -> dict:
    """What the map really does, measured on the feature vectors. `problems` empty = the map is the declared control."""
    eff = {k: features(mapping.get(k, k)) for k in inventory}
    true = {k: features(k) for k in inventory}
    L = lambda fs, n: lane(fs, lane_of, n)                                      # noqa: E731
    tot = sum(inventory.values()) or 1
    excused = set(identity_keys)                 # keys of neither major class (pauses, punctuation): listed in the report
    true_vector = sorted(k for k in inventory if eff[k] == true[k] and stratum(true[k]) != "other")
    true_core = sorted(k for k in inventory if L(eff[k], "core") == L(true[k], "core") and stratum(true[k]) != "other")
    mod_changed = sorted(k for k in inventory if carried(eff[k], lane_of) != carried(true[k], lane_of))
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
    unknown = sorted(k for k in inventory if "unknown_symbol" in eff[k] and "unknown_symbol" not in true[k])
    if unknown:
        problems.append(f"images the schema does not know: {unknown[:8]}")
    if new_collisions:
        problems.append(f"the map merges segments that truth distinguishes: {new_collisions[:4]}")
    if mode == "relational":
        if mod_changed:
            problems.append(f"modifier lane changed on {mod_changed[:8]} (modifier or tone features of the token)")
        if [k for k in true_core if k not in excused]:
            problems.append(f"cores keeping their true features: {[k for k in true_core if k not in excused][:8]}")
        problems += [f"pair {x['marked']}|{x['plain']}: relation not kept" for x in pr if "problem" not in x and not x["relation_kept"]]
    else:
        problems += [f"pair {x['marked']}|{x['plain']}: the plain member received the pair's modifier" for x in pr if "problem" not in x and not x["plain_free_of_it"]]
        watched = set().union(*(L(true[m], "modifier") - L(true[p], "modifier") for m, p in pairs if m in inventory and p in inventory)) if pairs else set()
        kept = sorted(k for k in inventory if (L(true[k], "modifier") & watched) & L(eff[k], "modifier"))
        if kept:                                # every segment that truly carries a declared pair's modifier, declared or not (geminates)
            problems.append(f"segments that keep a declared pair's modifier under the full derangement: {kept[:8]}")
        problems += [f"pair {x['marked']}|{x['plain']}: relation survives the derangement" for x in pr if "problem" not in x and x["relation_kept"]]
    spread = base_spread(mapping, pairs, inventory, features, lane_of)
    if mode == "relational" and max_base_stretch is not None:
        if spread is None or spread["stretch"] is None:
            problems.append("a limit on the spread of the pair bases needs at least two declared pairs")
        elif spread["stretch"] > max_base_stretch:
            problems.append(f"the images of the pair bases are {spread['stretch']:+.2f} farther apart than the bases (limit {max_base_stretch:+.2f})")
    share = lambda ks: round(sum(inventory[k] for k in ks) / tot, 4)            # noqa: E731
    return {"segments": len(inventory), "token_share_true_vector": share(true_vector), "token_share_true_core": share(true_core),
            "token_share_modifier_lane_true": round(1 - share(mod_changed), 4), "segments_true_vector": true_vector,
            "new_collisions": new_collisions, "pairs": pr, "pair_bases_core_distance": spread, "problems": problems}


def build(inventory: dict, mode: str, seed: int, modifier_chars: set, features, lane_of, pairs=(), stratified: bool = True, tries: int = 500,
          max_base_stretch: float | None = None, pretraining: dict | None = None) -> tuple[dict | None, dict]:
    """First seed in seed, seed + 1, ... whose map has no problem. The seeds tried and why each was refused are
    recorded: the search is part of the declaration, not a selection on any model output."""
    raw_features, cache = features, {}

    def features(s):                                         # the same strings are asked for very many times in the search
        if s not in cache:
            cache[s] = frozenset(raw_features(s))
        return cache[s]
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))            # the matching recurses once per unit of a class
    odd = sorted(k for k in inventory if unicodedata.normalize("NFC", k) != k)
    if odd:                                                  # the encoder looks keys up in NFC: another form would never be found
        return None, {"schema": "upb-shuffle-map/3", "mode": mode, "stratified": stratified, "seed_requested": seed, "seed_used": None, "status": "REFUSED",
                      "seeds_refused": [{"seed": None, "problems": [f"inventory keys that are not NFC: {odd[:8]}"]}]}
    bad = [f"{m}|{p}" for m, p in pairs if m in inventory and p in inventory
           and not (lane(features(m), lane_of, "modifier") - lane(features(p), lane_of, "modifier"))]
    if bad:                                                  # e.g. q|k: a core contrast has no modifier relation to keep or to break
        return None, {"schema": "upb-shuffle-map/3", "mode": mode, "stratified": stratified, "seed_requested": seed, "seed_used": None, "status": "REFUSED",
                      "seeds_refused": [{"seed": None, "problems": [f"declared pairs that do not differ by a modifier: {bad}"]}]}
    refused = []
    for s in range(seed, seed + max(1, tries)):
        try:
            mapping, info = build_once(list(inventory), mode, s, modifier_chars, features, lane_of, stratified)
        except ValueError as e:
            refused.append({"seed": s, "problems": [str(e)]})
            continue
        rep = check(mapping, inventory, mode, list(pairs), features, lane_of, info["identity_keys"], max_base_stretch)
        if not rep["problems"]:
            if pretraining is not None:
                rep["modifier_features_in_pretraining"] = pretraining_modifiers(mapping, pretraining, features, lane_of)
            return mapping, {"schema": "upb-shuffle-map/3", "mode": mode, "stratified": stratified, "seed_requested": seed, "seed_used": s,
                             "seeds_refused": refused, "status": "COMPLETE", **info, **rep}
        refused.append({"seed": s, "problems": rep["problems"]})
    return None, {"schema": "upb-shuffle-map/3", "mode": mode, "stratified": stratified, "seed_requested": seed, "seed_used": None, "seeds_refused": refused, "status": "REFUSED"}


def main(argv: list[str]) -> int:
    a, pairs, stratified, tries, stretch = list(argv), [], True, 500, None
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
        elif x == "--max-base-stretch":
            stretch = float(a.pop(0))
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
    invs = [json.load(open(p, encoding="utf-8")) for p in inv_p.split(",")]
    inventory = merge(invs)
    mapping, rep = build(inventory, mode, seed, chars, feats, lane_of, pairs, stratified, tries, stretch, pretraining=invs[0])
    rep["inventories"] = inv_p.split(",")

    def write(path, body):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=1, sort_keys=True); f.flush(); os.fsync(f.fileno())
        os.replace(path + ".tmp", path)
    if mapping is None:
        write(out + ".report.json", rep)
        print(json.dumps({"status": "REFUSED", "last": rep["seeds_refused"][-1]}, ensure_ascii=False))
        return 3
    write(out, mapping)
    rep["map_sha256"] = hashlib.sha256(open(out, "rb").read()).hexdigest()
    write(out + ".report.json", rep)
    print(json.dumps({k: rep[k] for k in ("status", "mode", "seed_used", "segments", "token_share_true_vector", "token_share_true_core", "token_share_modifier_lane_true", "identity_units")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
