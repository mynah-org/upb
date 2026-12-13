#!/usr/bin/env python3
"""Diagnostic mix of the RAW and the EMA weights of ONE checkpoint: which part of the model carries a difference
between the two? Writes a checkpoint whose raw tensors are replaced by their EMA counterparts for the tensors whose
EMA name starts with one of the given prefixes (`cpe.` = the phonetic encoder, `model.` = the trainable backbone,
`model.flow_lm.out_eos` = the stop head, ...); everything else stays raw. It is NEVER a model to continue or
release: the file says so (`chimera`), holds no optimizer state and NO EMA (the mix is its raw weights; asking
the evaluator for EMA weights then fails instead of silently giving the pure EMA) and is written under a new name. With --report nothing is written: the relative distance between raw and EMA is printed per group
of tensors (CPU, a few seconds).

usage: derive_weights_mix.py CKPT OUT.pt PREFIX[,PREFIX...]        (CPU; refuses to overwrite)
       derive_weights_mix.py CKPT --report [DEPTH=3]
The EMA holds the trainable tensors only (names `model.<state key>` / `cpe.<state key>`): a prefix that selects no
EMA tensor is an error, and so is an EMA tensor without a raw counterpart of the same shape."""
import hashlib
import json
import os
import sys

import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def target(ck: dict, ema_key: str):
    """(state dict, key) of the raw tensor an EMA entry belongs to."""
    part, _, key = ema_key.partition(".")
    if part not in ("model", "cpe") or key not in ck[part]:
        raise SystemExit(f"EMA tensor {ema_key} has no raw counterpart")
    if tuple(ck[part][key].shape) != tuple(ck["ema"][ema_key].shape):
        raise SystemExit(f"EMA tensor {ema_key} has another shape than its raw counterpart")
    return ck[part], key


def mix(ck: dict, prefixes: list) -> dict:
    """Replace in place the raw tensors selected by `prefixes` with their EMA values. -> {prefix: tensors replaced}."""
    if not ck.get("ema"):
        raise SystemExit("the checkpoint has no EMA")
    if not prefixes:
        raise SystemExit("no prefix given: the file would be the raw weights under a diagnostic name")
    counts = {}
    for p in prefixes:
        keys = [k for k in ck["ema"] if k == p or k.startswith(p if p.endswith(".") else p + ".")]      # whole name parts: `cpe.mod` is not `cpe.modifier`
        if not keys:
            raise SystemExit(f"prefix {p!r} selects no EMA tensor")
        for k in keys:
            sd, key = target(ck, k)
            sd[key] = ck["ema"][k].to(sd[key].dtype).clone()
        counts[p] = len(keys)
    return counts


def report(ck: dict, depth: int = 3) -> dict:
    """Relative distance ||ema - raw|| / ||raw|| per group of tensors (the first `depth` name parts)."""
    acc = {}
    for k, e in ck["ema"].items():
        sd, key = target(ck, k)
        r = sd[key].float(); d = e.float() - r
        g = ".".join(k.split(".")[:depth])
        a = acc.setdefault(g, [0.0, 0.0, 0, 0])
        a[0] += float(d.square().sum()); a[1] += float(r.square().sum()); a[2] += 1; a[3] += r.numel()
    return {g: {"relative_distance": (a[0] / a[1]) ** 0.5 if a[1] else None, "tensors": a[2], "values": a[3]} for g, a in sorted(acc.items())}


def main(a):
    if len(a) >= 2 and a[1] == "--report":
        ck = torch.load(a[0], map_location="cpu", weights_only=False)
        rep = report(ck, int(a[2]) if len(a) > 2 else 3)
        for g, v in rep.items():
            rd = "all zero" if v["relative_distance"] is None else f"{v['relative_distance']:.5f}"
            print(f"{g:44} {rd}  ({v['tensors']} tensors, {v['values']} values)")
        return 0
    if len(a) != 3:
        print(__doc__, file=sys.stderr); return 2
    src, out, prefixes = a[0], a[1], [p for p in a[2].split(",") if p]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    ck = torch.load(src, map_location="cpu", weights_only=False)
    counts = mix(ck, prefixes)
    ck["optimizer"] = None
    ck["ema"] = None            # the mix is the file's RAW weights: with the source's EMA left in, an evaluation on EMA weights would silently be the pure EMA
    ck["chimera"] = {"purpose": "diagnostic only: never continue or release", "kind": "raw weights with EMA values for the selected tensors",
                     "source": {"path": src, "sha256": sha256(src)}, "ema_for_prefixes": counts}
    tmp = out + ".tmp"
    torch.save(ck, tmp); os.replace(tmp, out)
    json.dump({"schema": "upb-weights-mix/1", "file": out, "sha256": sha256(out), **ck["chimera"]}, open(out[:-3] + ".json", "w"), indent=1)
    print(json.dumps({"out": out, "ema_for_prefixes": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
