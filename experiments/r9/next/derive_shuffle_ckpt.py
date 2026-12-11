#!/usr/bin/env python3
"""DERIVED copy of a shuffled-arm checkpoint whose segment map is extended to the acquisition language's segments
(shuffle_audit.py extend). Only `cpe_config.shuffle_map` changes, by ADDED keys: every tensor is proved equal, every
old map entry is proved unchanged, the source file is only read (sha256 before and after) and the output directory
must not exist. Also with `export`: write a checkpoint's map and nothing else (input of shuffle_audit.py).
A derived parent changes what the acquisition arm trained from it sees for the new segments; it does not change the
parent's output for any text made of covered segments. CPU. NOT YET RUN: written off the worker on 2026-12-11.
With `from-hybrid`: a hybrid_v3 (true-feature) parent gets the arm label hybrid_v3_shuffled and a PARTIAL map
(unshared_modifier.py): the two arms have the same modules and weights, the label only switches on the map lookup,
and a segment absent from the map keeps its true vector. Every tensor is proved equal.
usage: derive_shuffle_ckpt.py export CHECKPOINT.pt OUT_MAP.json
       derive_shuffle_ckpt.py from-hybrid SRC_TRAIN_DIR STEP OUT_TRAIN_DIR PARTIAL_MAP.json
       derive_shuffle_ckpt.py derive SRC_TRAIN_DIR STEP OUT_TRAIN_DIR NEW_MAP.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive_eos_ckpt import publish, sha, tree_diff  # noqa: E402


def check_extension(old: dict, new: dict) -> list[str]:
    """Problems of `new` as an extension of `old` ([] = acceptable)."""
    out = [f"entry {k!r} changed" for k, v in old.items() if new.get(k) != v]
    out += [f"entry {k!r} is not a string pair" for k, v in new.items() if not isinstance(k, str) or not isinstance(v, str) or not k or not v]
    if len(new) <= len(old):
        out.append("nothing added")
    return out


def check_partial(arm, old: dict, new: dict) -> list[str]:
    """Problems of giving a hybrid (true-feature) parent a PARTIAL map: every segment absent from the map keeps its
    true vector, so the derived parent is the hybrid parent for every text without a mapped segment."""
    out = [] if arm == "hybrid_v3" else [f"arm {arm!r}: a partial map is put on a hybrid_v3 parent only"]
    if old:
        out.append("the parent already has a segment map")
    if not isinstance(new, dict) or not new:
        out.append("empty map")
    else:
        out += [f"entry {k!r} is not a string pair" for k, v in new.items() if not isinstance(k, str) or not isinstance(v, str) or not k or not v]
        out += [f"entry {k!r} maps to itself" for k, v in new.items() if k == v]
    return out


def check_report(new: dict, report_path: str) -> list[str]:
    """A partial map is accepted only as the product of unshared_modifier.py: its report must be COMPLETE and hold
    exactly this map (an arbitrary or edited map could strip a modifier or name a segment that does not exist)."""
    try:
        rep = json.load(open(report_path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"no readable report next to the map ({e})"]
    if rep.get("schema") != "upb-unshared-modifier-map/1" or rep.get("status") != "COMPLETE":
        return ["the map's report is not a COMPLETE upb-unshared-modifier-map/1"]
    return [] if rep.get("map") == new else ["the map is not the one its report describes"]


def main(argv):
    import torch
    if len(argv) >= 3 and argv[0] == "export":
        if os.path.exists(argv[2]):
            print(f"{argv[2]} exists", file=sys.stderr); return 6
        ck = torch.load(argv[1], map_location="cpu", weights_only=False)
        cfg = ck["cpe_config"]
        if cfg.get("arm") != "hybrid_v3_shuffled":
            print(f"arm {cfg.get('arm')!r} has no segment map", file=sys.stderr); return 4
        json.dump(cfg["shuffle_map"], open(argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)
        print(json.dumps({"entries": len(cfg["shuffle_map"]), "checkpoint_sha256": sha(argv[1])}))
        return 0
    if len(argv) < 5 or argv[0] not in ("derive", "from-hybrid"):
        print(__doc__, file=sys.stderr); return 2
    from_hybrid = argv[0] == "from-hybrid"
    src, step, out, map_p = argv[1], int(argv[2]), argv[3], argv[4]
    name = f"checkpoint_{step:06d}"
    sp = os.path.join(src, name + ".pt")
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    before = sha(sp)
    ck = torch.load(sp, map_location="cpu", weights_only=False)
    new = json.load(open(map_p, encoding="utf-8"))
    old = dict(ck["cpe_config"].get("shuffle_map") or {})
    if from_hybrid:
        bad = check_partial(ck["cpe_config"].get("arm"), old, new) + check_report(new, map_p + ".report.json")
    else:
        bad = (["not a shuffled-arm checkpoint"] if ck["cpe_config"].get("arm") != "hybrid_v3_shuffled" else []) + check_extension(old, new)
    if bad:
        print("; ".join(bad[:5]), file=sys.stderr); return 4
    ck["cpe_config"] = {**ck["cpe_config"], "shuffle_map": dict(new), **({"arm": "hybrid_v3_shuffled"} if from_hybrid else {})}
    os.makedirs(out)
    op = os.path.join(out, name + ".pt")
    torch.save(ck, op + ".unverified")
    a, b = torch.load(sp, map_location="cpu", weights_only=False), torch.load(op + ".unverified", map_location="cpu", weights_only=False)
    allowed = {("cpe_config", "shuffle_map")} | ({("cpe_config", "arm")} if from_hybrid else set())
    diff = tree_diff(a, b, allowed)                                          # the whole checkpoint, the map (and, from a hybrid parent, the arm label) aside
    cfg_rest = meta = not diff
    after = sha(sp)
    proven = not diff and after == before and b["cpe_config"]["shuffle_map"] == new and b["cpe_config"]["arm"] == "hybrid_v3_shuffled" and \
        (not check_partial(a["cpe_config"].get("arm"), old, new) if from_hybrid else not check_extension(old, b["cpe_config"]["shuffle_map"]))
    op = publish(op + ".unverified", op, proven)
    new_sha = sha(op)
    report = {"schema": "upb-shuffle-map-derivation/1", "source": sp, "source_sha256": before, "source_sha256_after": after, "derived": op, "derived_sha256": new_sha,
              "map": map_p, "map_sha256": sha(map_p), "entries_before": len(old), "entries_after": len(new), "added": sorted(set(new) - set(old)),
              "differing_tensors": diff, "encoder_config_otherwise_equal": cfg_rest, "metadata_equal": meta,
              "status": "COMPLETE" if proven else "FAILED"}
    if not proven:
        json.dump(report, open(os.path.join(out, "derivation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(report, ensure_ascii=False, indent=1)); return 4
    for fn in ("config.json", name + ".json"):
        d = json.load(open(os.path.join(src, fn), encoding="utf-8"))
        d["derived_from"] = {"checkpoint": sp, "sha256": before, "tool": "derive_shuffle_ckpt.py", "mode": "partial_map_on_a_hybrid_parent" if from_hybrid else "shuffle_map_extension"}
        if fn != "config.json":
            d.update({"full": op, "full_sha256": new_sha})
        elif from_hybrid and "arm" in d:
            d["arm_of_the_source_run"], d["arm"] = d["arm"], "hybrid_v3_shuffled"      # the file must not contradict the checkpoint
        json.dump(d, open(os.path.join(out, fn), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(report, open(os.path.join(out, "derivation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
