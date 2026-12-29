#!/usr/bin/env python3
"""Diagnostic weight merge of two acquisition arms of the SAME parent (owner's GO of 2026-12-12 for one isolated
experiment; NOT a consolidation method): merged = P + lam * ((A - P) + (B - P)), for the raw weights and for the EMA
weights, where P is the parent in the weights the arms started from (`--parent-weights ema`: the parent's EMA where
it has one, its raw tensor otherwise). The three sources are only read; the output is a new file marked `chimera`
(diagnostic only: never continued, never released) without optimizer state.

Beside the file it writes the measurements the merge is read with: per tensor and per group (encoder, each
transformer layer, flow net, other) the norm of each arm's delta, of the parent, the cosine between the two deltas
and the norm of the merged delta. A cosine near 1 means the two arms moved the same way (the sum then doubles a
shared shift); near 0, independent directions; negative, opposed.

usage: derive_merge.py PARENT_CKPT A_CKPT B_CKPT OUT.pt LAMBDA      (CPU; refuses to overwrite)"""
import hashlib
import json
import os
import re
import sys

import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def flat(ck, which):
    """One name space for the two state dicts: model.<k> and cpe.<k>. which = raw | ema (EMA where present, else raw)."""
    out = {f"model.{k}": v for k, v in ck["model"].items()} | {f"cpe.{k}": v for k, v in ck["cpe"].items()}
    if which == "ema":
        out |= {k: v for k, v in ck["ema"].items() if k in out}
    return out


def group(name):
    if name.startswith("cpe."):
        return "encoder"
    m = re.search(r"\.layers\.(\d+)\.", name)
    if m and "flow_lm" in name:
        return f"transformer.layer{int(m.group(1)):02d}"
    if name.startswith("model.flow.") or ".flow_net." in name:
        return "flow_net"
    return "other"


def main(a):
    p_path, a_path, b_path, out, lam = a[0], a[1], a[2], a[3], float(a[4])
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    P, A, B = (torch.load(x, map_location="cpu", weights_only=False) for x in (p_path, a_path, b_path))
    cfg = lambda c, drop=(): json.dumps({k: v for k, v in c["cpe_config"].items() if k not in drop}, sort_keys=True, default=str)
    if cfg(A) != cfg(B):
        print("refused: the two arms have different encoder configurations", file=sys.stderr); return 3
    pl, al = list(P["cpe_config"].get("languages") or []), list(A["cpe_config"].get("languages") or [])
    pp, ap = P["cpe_config"].get("profiles") or {}, A["cpe_config"].get("profiles") or {}
    if cfg(P, ("languages", "profiles")) != cfg(A, ("languages", "profiles")) or al[:len(pl)] != pl or any(ap.get(k) != v for k, v in pp.items()):
        print("refused: the arms' encoder is not the parent's with languages appended", file=sys.stderr); return 3
    added_languages = al[len(pl):]            # an acquisition appends its language: its FiLM row starts at zero (= null) by construction
    psha = sha256(p_path)
    for name, arm in (("A", A), ("B", B)):
        par = arm.get("parent") or {}
        if par.get("sha256") != psha or par.get("weights") != "ema":
            print(f"refused: arm {name} does not record this parent with EMA weights ({par.get('sha256', '')[:12]}, {par.get('weights')})", file=sys.stderr); return 3
    if set(A.get("ema") or {}) != set(B.get("ema") or {}):      # an EMA tensor of one arm only would stay unmerged in the output
        print("refused: the two arms hold different sets of EMA tensors", file=sys.stderr); return 3
    p = flat(P, "ema")
    ref = flat(A, "raw")
    grown = []
    for k in list(p):                         # rows appended for the added languages: the parent's tensor is extended by zero rows
        if k in ref and p[k].shape != ref[k].shape:
            if not added_languages or p[k].shape[1:] != ref[k].shape[1:] or ref[k].shape[0] - p[k].shape[0] != len(added_languages):
                print(f"refused: {k} has another shape in the arms ({tuple(p[k].shape)} / {tuple(ref[k].shape)})", file=sys.stderr); return 3
            p[k] = torch.cat([p[k], torch.zeros(len(added_languages), *p[k].shape[1:], dtype=p[k].dtype)], dim=0)
            grown.append(k)
    stats, groups, kept = [], {}, []
    for which in ("raw", "ema"):
        fa, fb = flat(A, which), flat(B, which)
        if set(fa) != set(fb) or set(fa) != set(p):
            print("refused: state keys differ", file=sys.stderr); return 3
        for k in fa:
            if which == "ema" and not (k in A["ema"] and k in B["ema"]):
                continue                                  # no EMA for this tensor in the arms: the raw merge stands
            if not torch.is_floating_point(fa[k]):
                if not (torch.equal(fa[k], fb[k]) and torch.equal(fa[k], p[k])):
                    print(f"refused: non-float tensor {k} differs between the sources", file=sys.stderr); return 3
                continue
            da, db = fa[k].double() - p[k].double(), fb[k].double() - p[k].double()
            merged = (p[k].double() + lam * (da + db)).to(fa[k].dtype)
            if which == "raw":
                (A["model"] if k.startswith("model.") else A["cpe"])[k.split(".", 1)[1]] = merged
            else:
                A["ema"][k] = merged
            na, nb, dot = float(da.norm()), float(db.norm()), float((da * db).sum())
            pn, mn = float(p[k].double().norm()), float((lam * (da + db)).norm())
            g = groups.setdefault((which, group(k)), {"a2": 0.0, "b2": 0.0, "dot": 0.0, "p2": 0.0, "m2": 0.0, "tensors": 0, "unchanged": 0})
            g["p2"] += pn * pn                                 # the group's parent norm counts EVERY tensor of the group, changed or not
            if na == 0.0 and nb == 0.0:
                g["unchanged"] += 1
                kept.append(k) if which == "raw" else None
                continue
            row = {"weights": which, "tensor": k, "group": group(k), "parent_norm": pn, "delta_a": na, "delta_b": nb,
                   "cosine": dot / (na * nb) if na > 0 and nb > 0 else None, "merged_delta": mn}
            stats.append(row)
            g["a2"] += na * na; g["b2"] += nb * nb; g["dot"] += dot; g["m2"] += mn * mn; g["tensors"] += 1
    table = []
    for (which, name), g in sorted(groups.items()):
        na, nb = g["a2"] ** 0.5, g["b2"] ** 0.5
        table.append({"weights": which, "group": name, "tensors": g["tensors"], "unchanged_tensors": g["unchanged"], "parent_norm": g["p2"] ** 0.5, "delta_a": na, "delta_b": nb, "merged_delta": g["m2"] ** 0.5,
                      "rel_a": na / g["p2"] ** 0.5 if g["p2"] else None, "rel_b": nb / g["p2"] ** 0.5 if g["p2"] else None,
                      "cosine": g["dot"] / (na * nb) if na > 0 and nb > 0 else None})
    for which in ("raw", "ema"):
        rows = [g for (w, _), g in groups.items() if w == which]
        a2, b2, dot = sum(g["a2"] for g in rows), sum(g["b2"] for g in rows), sum(g["dot"] for g in rows)
        table.append({"weights": which, "group": "ALL", "tensors": sum(g["tensors"] for g in rows), "delta_a": a2 ** 0.5, "delta_b": b2 ** 0.5, "merged_delta": sum(g["m2"] for g in rows) ** 0.5,
                      "cosine": dot / (a2 * b2) ** 0.5 if a2 > 0 and b2 > 0 else None})
    A["optimizer"] = None
    A["chimera"] = {"purpose": "diagnostic weight merge: never continue or release", "formula": "P + lam * ((A - P) + (B - P)), P = parent EMA", "lambda": lam,
                    "parent": {"path": p_path, "sha256": psha}, "a": {"path": a_path, "sha256": sha256(a_path)}, "b": {"path": b_path, "sha256": sha256(b_path)}}
    tmp = out + ".tmp"
    torch.save(A, tmp); os.replace(tmp, out)
    rep = {"schema": "upb-merge/1", "file": out, "sha256": sha256(out), **A["chimera"], "unchanged_in_both_arms": len(kept), "languages_added_by_the_arms": added_languages,
           "parent_tensors_extended_by_zero_rows": grown, "groups": table, "tensors": stats}
    json.dump(rep, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    for r in table:
        if r["group"] in ("ALL", "encoder", "flow_net", "other") or r["group"].endswith(("00", "11", "23")):
            c = "n/a" if r["cosine"] is None else f"{r['cosine']:+.3f}"
            print(f"{r['weights']:3} {r['group']:22} tensors {r['tensors']:3}  |dA| {r['delta_a']:.4f}  |dB| {r['delta_b']:.4f}  cos {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
