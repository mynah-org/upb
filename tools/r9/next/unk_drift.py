#!/usr/bin/env python3
"""Drift of the atomic encoder's <unk> row during acquisition (ledger NR5-04, NR5-07). In the atomic control a
held-out segment IS the <unk> row, and that row is trained on donor rows through unk_dropout, also inside the margin
pass: the "floor" of the atomic held-out arm is not frozen. This reads, from the checkpoints only (CPU, worker):

  the <unk> row of PARENT and of ARM: norm, cosine between the two, size of the move relative to the median move of
  the rows both checkpoints share;
  where the row moved: for each declared marked | plain pair that is in the ARM's vocabulary, the projection of the
  <unk> move on the direction row(marked) - row(plain) (positive = towards the marked member), and the cosine of
  the <unk> row with each member before and after;
  the rows of the held-out segments themselves (they must be absent from the ARM's vocabulary, otherwise the arm is
  not a holdout: FAILED).
Reading rule (OVERNIGHT_PLAN, third addendum): an atomic held-out result is read WITH this file. A <unk> row that
moved towards the emphatics more than the typical row moved means the atomic "floor" learned the marked class from
the other emphatics' dropout; a held-out recall above the parent's is then not evidence about composition either way.
usage: unk_drift.py PARENT.pt ARM.pt OUT.json HELD[,HELD...] MARKED|PLAIN [...] [--weights raw|ema]"""
import json
import os
import sys

UNK = 1


def rows(ck: dict, weights: str):
    """(vocabulary -> row index, table) of the atomic encoder in one weight set."""
    cfg = ck["cpe_config"]
    if cfg.get("arm") != "atomic_fixed":
        raise ValueError(f"arm {cfg.get('arm')}: the <unk> row exists in the atomic arm only")
    if weights == "ema":
        ema = ck.get("ema") or {}
        key = next((k for k in ema if k.endswith("atomic.weight")), None)
        if key is None:
            raise ValueError("no EMA copy of the atomic table")
        table = ema[key]
    else:
        table = ck["cpe"]["atomic.weight"]
    vocab = {s: i + 2 for i, s in enumerate(cfg["atomic_vocab"])}
    if table.shape[0] != len(vocab) + 2:
        raise ValueError(f"table of {table.shape[0]} rows for a vocabulary of {len(vocab)}")
    return vocab, table.double()


def report(pv: dict, pt, av: dict, at, held: list[str], pairs: list[tuple[str, str]], cos, norm, min_shared: int = 2) -> dict:
    """Pure given the two tables (any objects indexable by row with `-`), a cosine and a norm function."""
    bare = lambda k: k.replace("ˈ", "").replace("ˌ", "").replace("ː", "")       # noqa: E731  a geminate or stressed row of the segment is a row of it
    problems = [f"{h} is in the arm's vocabulary (as {k!r}): not held out" for h in held for k in sorted(av) if bare(k) == bare(h)]
    shared = sorted(set(pv) & set(av))
    moves = sorted(norm(at[av[s]] - pt[pv[s]]) for s in shared)
    med = moves[len(moves) // 2] if moves else None
    d = at[UNK] - pt[UNK]
    out = {"unk": {"norm_parent": norm(pt[UNK]), "norm_arm": norm(at[UNK]), "cosine_parent_arm": cos(pt[UNK], at[UNK]), "move": norm(d),
                   "median_move_of_shared_rows": med, "move_relative_to_median": (norm(d) / med) if med else None, "shared_rows": len(shared)},
           "pairs": [], "held_out": held, "new_rows_in_arm": sorted(set(av) - set(pv))}
    for m, p in pairs:
        if m not in av or p not in av:
            out["pairs"].append({"marked": m, "plain": p, "status": "not in the arm's vocabulary"})
            continue
        direction = at[av[m]] - at[av[p]]
        dn = norm(direction)
        out["pairs"].append({"marked": m, "plain": p, "status": "ok", "separation": dn,
                             "unk_move_along_marked_minus_plain": (float((d * direction).sum()) / dn) if dn else None,
                             "unk_cosine_marked_before": cos(pt[UNK], at[av[m]]), "unk_cosine_marked_after": cos(at[UNK], at[av[m]]),
                             "unk_cosine_plain_before": cos(pt[UNK], at[av[p]]), "unk_cosine_plain_after": cos(at[UNK], at[av[p]])})
    if len(shared) < min_shared or not med:
        problems.append(f"{len(shared)} rows shared by the two vocabularies (median move {med}): no typical row to read the <unk> move against")
    ok = [x for x in out["pairs"] if x["status"] == "ok"]
    if not ok:
        problems.append("no declared pair is in the arm's vocabulary")
    ok = [x for x in ok if x["unk_move_along_marked_minus_plain"] is not None]
    out["mean_move_towards_marked"] = (sum(x["unk_move_along_marked_minus_plain"] for x in ok) / len(ok)) if ok else None
    out["problems"] = problems
    out["status"] = "FAILED" if problems else "COMPLETE"
    return out


def main(argv):
    weights = "raw"
    if "--weights" in argv:
        i = argv.index("--weights"); weights = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 5 or weights not in ("raw", "ema"):
        print(__doc__, file=sys.stderr); return 2
    parent, arm, out_p, held, pairs = argv[0], argv[1], argv[2], [h for h in argv[3].split(",") if h], [tuple(x.split("|")) for x in argv[4:]]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    import torch
    pk, ak = (torch.load(p, map_location="cpu", weights_only=False) for p in (parent, arm))
    try:
        (pv, pt), (av, at) = rows(pk, weights), rows(ak, weights)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr); return 4
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a[None], b[None])[0])      # noqa: E731
    body = {"schema": "upb-unk-drift/1", "parent": parent, "arm": arm, "weights": weights, **report(pv, pt, av, at, held, pairs, cos, lambda v: float(v.norm()), min_shared=20)}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    os.replace(out_p + ".tmp", out_p)
    print(json.dumps({k: body[k] for k in ("status", "unk", "mean_move_towards_marked", "problems")}, ensure_ascii=False))
    return 0 if body["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
