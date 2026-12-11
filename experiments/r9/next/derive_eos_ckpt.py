#!/usr/bin/env python3
"""DERIVED copy of a checkpoint with a refitted EOS head, for ONE weight set. The head (two tensors) is replaced only
in the weight set it was fitted on: `raw` -> the model state, `ema` -> the EMA state; the other set keeps its head,
and the derived directory records which `--weights` the head is valid for (evaluating the other set with it would
pair a head with a backbone it was not fitted on). Every other tensor is proved equal; the source file is only read
(sha256 before and after); the output directory must not exist. A refitted checkpoint is never a training parent.
CPU. NOT YET RUN: written off the worker on 2026-12-11.
usage: derive_eos_ckpt.py SRC_TRAIN_DIR STEP OUT_TRAIN_DIR HEAD.pt raw|ema
  HEAD.pt: {"weight": tensor of 1024 values, "bias": tensor of 1 value} (the format of the existing fit tool)."""
import hashlib
import json
import os
import sys

KEYS = {"raw": ("model", "flow_lm.out_eos.weight", "flow_lm.out_eos.bias"), "ema": ("ema", "model.flow_lm.out_eos.weight", "model.flow_lm.out_eos.bias")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def replace_head(ck: dict, head: dict, weights: str) -> dict:
    """In place. -> report of the replaced tensors. ValueError when the set has no head or the shapes do not fit."""
    import torch
    group, kw, kb = KEYS[weights]
    state = ck.get(group) or {}
    if kw not in state or kb not in state:
        raise ValueError(f"the {weights} weight set of the checkpoint holds no EOS head ({kw})")
    w0, b0 = state[kw], state[kb]
    w1 = head["weight"].detach().reshape(w0.shape).to(w0.dtype)
    b1 = head["bias"].detach().reshape(b0.shape).to(b0.dtype)
    if head["weight"].numel() != w0.numel() or head["bias"].numel() != b0.numel():
        raise ValueError("head size differs from the checkpoint's")
    if not (torch.isfinite(w1).all() and torch.isfinite(b1).all()):
        raise ValueError("non-finite head")
    state[kw], state[kb] = w1.clone(), b1.clone()
    cos = torch.nn.functional.cosine_similarity(w0.flatten().float(), w1.flatten().float(), dim=0)
    return {"group": group, "keys": [kw, kb], "cosine_old_new": float(cos), "bias_old": float(b0.flatten()[0]), "bias_new": float(b1.flatten()[0]),
            "weight_norm_old": float(w0.float().norm()), "weight_norm_new": float(w1.float().norm())}


def differing(a: dict, b: dict, allowed: set) -> list[str]:
    """Names of tensors that differ between two loaded checkpoints, the allowed (group, key) pairs aside; a tensor
    missing on one side is a difference."""
    import torch
    out = []
    for group in ("model", "cpe", "ema"):
        ga, gb = a.get(group) or {}, b.get(group) or {}
        for k in sorted(set(ga) | set(gb)):
            if (group, k) in allowed:
                continue
            if k not in ga or k not in gb or ga[k].dtype != gb[k].dtype or ga[k].shape != gb[k].shape or not torch.equal(ga[k], gb[k]):
                out.append(f"{group}.{k}")
    return out


def main(argv):
    import torch
    src, step, out, head_p, weights = argv[0], int(argv[1]), argv[2], argv[3], argv[4]
    if weights not in KEYS:
        print("weights must be raw or ema", file=sys.stderr); return 2
    name = f"checkpoint_{step:06d}"
    sp = os.path.join(src, name + ".pt")
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    before = sha(sp)
    ck = torch.load(sp, map_location="cpu", weights_only=False)
    head = torch.load(head_p, map_location="cpu", weights_only=False)
    try:
        rep = replace_head(ck, head, weights)
    except ValueError as e:
        print(str(e), file=sys.stderr); return 4
    os.makedirs(out)
    op = os.path.join(out, name + ".pt")
    torch.save(ck, op + ".tmp"); os.replace(op + ".tmp", op)
    a, b = torch.load(sp, map_location="cpu", weights_only=False), torch.load(op, map_location="cpu", weights_only=False)
    group, kw, kb = KEYS[weights]
    diff = differing(a, b, {(group, kw), (group, kb)})
    same_meta = all(a.get(k) == b.get(k) for k in ("schema", "step", "config", "cpe_config", "parent"))
    after, new = sha(sp), sha(op)
    report = {"schema": "upb-eos-head-derivation/1", "source": sp, "source_sha256": before, "source_sha256_after": after, "derived": op, "derived_sha256": new,
              "head": head_p, "head_sha256": sha(head_p), "head_valid_for_weights": weights, "replaced": rep, "differing_tensors": diff, "metadata_equal": same_meta,
              "status": "COMPLETE" if not diff and same_meta and after == before else "FAILED"}
    cfg_train = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    cfg_train["derived_from"] = {"checkpoint": sp, "sha256": before, "tool": "derive_eos_ckpt.py", "head_valid_for_weights": weights, "never_a_training_parent": True}
    json.dump(cfg_train, open(os.path.join(out, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    index = json.load(open(os.path.join(src, name + ".json"), encoding="utf-8"))
    index.update({"full": op, "full_sha256": new, "derived_from": {"path": sp, "sha256": before, "mode": "eos_head", "head_valid_for_weights": weights}})
    json.dump(index, open(os.path.join(out, name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(report, open(os.path.join(out, "derivation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
