#!/usr/bin/env python3
"""Diagnostic mix of the RAW and the EMA weights of ONE checkpoint: which part of the model carries a difference
between the two? Writes a checkpoint whose raw tensors are replaced by their EMA counterparts for the tensors whose
EMA name starts with one of the given prefixes (`cpe.` = the phonetic encoder, `model.` = the trainable backbone,
`model.flow_lm.out_eos` = the stop head, ...); everything else stays raw. It is NEVER a model to continue or
release: the file says so (`chimera`), holds no optimizer state and NO EMA (the mix is its raw weights; asking
the evaluator for EMA weights then fails instead of silently giving the pure EMA) and is written under a new name. With --report nothing is written: the relative distance between raw and EMA is printed per group
of tensors (CPU, a few seconds).

usage: derive_weights_mix.py CKPT OUT.pt PREFIX[,PREFIX...] [--alpha A]     (CPU; refuses to overwrite)
       derive_weights_mix.py CKPT --report [DEPTH=3]
       derive_weights_mix.py --average OUT.pt CKPT CKPT [CKPT ...]
--alpha A (default 1): the selected tensors become raw + A * (EMA - raw): a point on the line from the raw weights
(0) to the EMA (1). --average: a diagnostic file whose RAW weights are the plain mean of the raw weights of the
given checkpoints (same tensors, same parent; e.g. three saves of one run): what does averaging raw weights do,
without any EMA schedule.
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


def mix(ck: dict, prefixes: list, alpha: float = 1.0) -> dict:
    """Move in place the raw tensors selected by `prefixes` towards their EMA values: raw + alpha * (EMA - raw)
    (alpha 1 = the EMA value itself). -> {prefix: tensors changed}."""
    if not 0.0 < alpha <= 1.0:
        raise SystemExit("alpha must be in (0, 1]: 0 is the raw file itself")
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
            e = ck["ema"][k]
            sd[key] = e.to(sd[key].dtype).clone() if alpha == 1.0 else (sd[key].float() + alpha * (e.float() - sd[key].float())).to(sd[key].dtype)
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


def average(cks: list) -> dict:
    """A checkpoint (the first, changed in place) whose raw tensors are the mean of the raw tensors of all `cks`.
    Floating tensors are averaged; any other tensor must be equal in all of them."""
    first = cks[0]
    for part in ("model", "cpe"):
        for other in cks[1:]:
            if set(other[part]) != set(first[part]):
                raise SystemExit(f"the checkpoints do not hold the same {part} tensors")
        for k, t in first[part].items():
            if t.is_floating_point():
                first[part][k] = (sum(c[part][k].float() for c in cks) / len(cks)).to(t.dtype)
            elif any(not torch.equal(c[part][k], t) for c in cks[1:]):
                raise SystemExit(f"{part}.{k} is not a floating tensor and differs between the checkpoints")
    return first


def main(a):
    if a and a[0] == "--average":
        out, srcs = a[1], a[2:]
        if len(srcs) < 2:
            print(__doc__, file=sys.stderr); return 2
        if os.path.exists(out):
            print(f"{out} exists", file=sys.stderr); return 6
        cks = [torch.load(s, map_location="cpu", weights_only=False) for s in srcs]
        parents = {(c.get("parent") or {}).get("sha256") for c in cks}
        if len(parents) != 1 or len({json.dumps(c["cpe_config"], sort_keys=True, default=str) for c in cks}) != 1:
            raise SystemExit("the checkpoints do not share their parent and encoder configuration")
        ck = average(cks)
        ck["optimizer"], ck["ema"] = None, None
        ck["chimera"] = {"purpose": "diagnostic only: never continue or release", "kind": "plain mean of the raw weights of several checkpoints",
                         "sources": [{"path": s, "sha256": sha256(s), "step": c.get("step")} for s, c in zip(srcs, cks)]}
        tmp = out + ".tmp"
        torch.save(ck, tmp); os.replace(tmp, out)
        json.dump({"schema": "upb-weights-mix/1", "file": out, "sha256": sha256(out), **ck["chimera"]}, open(out[:-3] + ".json", "w"), indent=1)
        print(json.dumps({"out": out, "averaged": len(srcs)}))
        return 0
    alpha = 1.0
    if "--alpha" in a:
        i = a.index("--alpha"); alpha = float(a[i + 1]); a = a[:i] + a[i + 2:]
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
    counts = mix(ck, prefixes, alpha)
    ck["optimizer"] = None
    ck["ema"] = None            # the mix is the file's RAW weights: with the source's EMA left in, an evaluation on EMA weights would silently be the pure EMA
    ck["chimera"] = {"purpose": "diagnostic only: never continue or release", "kind": "raw weights with EMA values for the selected tensors",
                     "source": {"path": src, "sha256": sha256(src)}, "ema_for_prefixes": counts, "alpha": alpha}
    tmp = out + ".tmp"
    torch.save(ck, tmp); os.replace(tmp, out)
    json.dump({"schema": "upb-weights-mix/1", "file": out, "sha256": sha256(out), **ck["chimera"]}, open(out[:-3] + ".json", "w"), indent=1)
    print(json.dumps({"out": out, "ema_for_prefixes": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
