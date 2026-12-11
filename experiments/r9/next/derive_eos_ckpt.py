#!/usr/bin/env python3
"""DERIVED copy of a checkpoint with a refitted EOS head, for ONE weight set. The head (two tensors) is replaced only
in the weight set it was fitted on: `raw` -> the model state, `ema` -> the EMA state; the other set keeps its head,
and the derived directory records which `--weights` the head is valid for (evaluating the other set with it would
pair a head with a backbone it was not fitted on). Every other tensor is proved equal; the source file is only read
(sha256 before and after); the output directory must not exist. A refitted checkpoint is never a training parent.
The proof covers the WHOLE checkpoint (every top-level key, optimiser state included), and the derived file gets its
name, index and configuration only after the proof passed. What this tool cannot enforce: the pinned evaluator does
not read `head_valid_for_weights`, so a wrapper that evaluates a derived directory must call `check_weights` first
(a raw-derived directory evaluated with --weights ema would use the UNREFITTED EMA head).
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
    if not isinstance(head, dict) or any(k not in head or not hasattr(head[k], "numel") for k in ("weight", "bias")):
        raise ValueError("the head file must hold tensors `weight` and `bias`")
    if head["weight"].numel() != w0.numel() or head["bias"].numel() != b0.numel():
        raise ValueError(f"head size ({head['weight'].numel()}, {head['bias'].numel()}) differs from the checkpoint's ({w0.numel()}, {b0.numel()})")
    w1 = head["weight"].detach().reshape(w0.shape).to(w0.dtype)
    b1 = head["bias"].detach().reshape(b0.shape).to(b0.dtype)
    if not (torch.isfinite(w1).all() and torch.isfinite(b1).all()):
        raise ValueError("non-finite head")
    state[kw], state[kb] = w1.clone(), b1.clone()
    cos = torch.nn.functional.cosine_similarity(w0.flatten().float(), w1.flatten().float(), dim=0)
    return {"group": group, "keys": [kw, kb], "cosine_old_new": float(cos), "bias_old": float(b0.flatten()[0]), "bias_new": float(b1.flatten()[0]),
            "weight_norm_old": float(w0.float().norm()), "weight_norm_new": float(w1.float().norm())}


def tree_diff(a, b, allowed: set, path: tuple = (), tensor_equal=None) -> list[str]:
    """Paths at which two loaded checkpoints differ, the `allowed` paths (tuples of keys) aside. EVERYTHING is
    compared: every top-level key (model, encoder, EMA, optimiser and scheduler states, sampler state, configuration,
    counters), recursively through dictionaries, lists and tuples; tensors by dtype, shape and exact values; anything
    else by type and equality. A key present on one side only is a difference."""
    if path in allowed:
        return []
    name = ".".join(str(p) for p in path) or "<root>"
    if tensor_equal is None:
        import torch
        tensor_equal = lambda x, y: x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x, y))      # noqa: E731
    is_tensor = lambda x: hasattr(x, "shape") and hasattr(x, "dtype")       # noqa: E731  torch tensors AND numpy arrays (random-generator states)
    if is_tensor(a) or is_tensor(b):
        if not (is_tensor(a) and is_tensor(b)) or type(a) is not type(b):
            return [name]
        if type(a).__module__.split(".")[0] == "numpy":                     # not a torch tensor: compared by numpy, never handed to torch.equal
            import numpy as np
            return [] if a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b)) else [name]
        return [] if tensor_equal(a, b) else [name]
    if type(a) is not type(b):
        return [name + " (type)"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                if path + (k,) not in allowed:
                    out.append(".".join(str(p) for p in path + (k,)) + " (missing on one side)")
                continue
            out += tree_diff(a[k], b[k], allowed, path + (k,), tensor_equal)
        return out
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [name + " (length)"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in tree_diff(x, y, allowed, path + (i,), tensor_equal)]
    try:
        same = bool(a == b)
    except Exception:                                                       # an object without a usable equality is reported, not assumed equal
        same = False
    return [] if same else [name]


def publish(tmp_path: str, final_path: str, ok: bool) -> str:
    """The derived file gets its final name only after the proof; a failed proof keeps the bytes under a name no
    evaluator is given (evidence, never deleted). -> the path that exists."""
    target = final_path if ok else final_path + ".FAILED_PROOF"
    os.replace(tmp_path, target)
    return target


def check_weights(train_dir: str, weights: str) -> None:
    """For readout wrappers: raise unless the derived directory's head is valid for the weight set to be evaluated."""
    d = json.load(open(os.path.join(train_dir, "derivation.json"), encoding="utf-8"))
    if d.get("status") != "COMPLETE" or d.get("head_valid_for_weights") != weights:
        raise RuntimeError(f"{train_dir}: head valid for {d.get('head_valid_for_weights')!r} (derivation {d.get('status')}), not for --weights {weights}")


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
    except (ValueError, RuntimeError) as e:
        print(str(e), file=sys.stderr); return 4
    os.makedirs(out)
    op = os.path.join(out, name + ".pt")
    torch.save(ck, op + ".unverified")
    a, b = torch.load(sp, map_location="cpu", weights_only=False), torch.load(op + ".unverified", map_location="cpu", weights_only=False)
    group, kw, kb = KEYS[weights]
    diff = tree_diff(a, b, {(group, kw), (group, kb)})                       # the whole checkpoint, the two head tensors aside
    replaced_ok = torch.equal(b[group][kw], ck[group][kw]) and torch.equal(b[group][kb], ck[group][kb]) and b[group][kw].dtype == a[group][kw].dtype
    after = sha(sp)
    ok = not diff and replaced_ok and after == before
    op = publish(op + ".unverified", op, ok)
    new = sha(op)
    report = {"schema": "upb-eos-head-derivation/2", "source": sp, "source_sha256": before, "source_sha256_after": after, "derived": op, "derived_sha256": new,
              "head": head_p, "head_sha256": sha(head_p), "head_valid_for_weights": weights, "replaced": rep, "differences_outside_the_head": diff[:50],
              "n_differences": len(diff), "head_written_as_given": bool(replaced_ok), "top_level_keys": sorted(str(k) for k in a),
              "status": "COMPLETE" if ok else "FAILED"}
    if not ok:                                                               # no index and no configuration: nothing a wrapper could pick up
        json.dump(report, open(os.path.join(out, "derivation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(report, ensure_ascii=False, indent=1)); return 4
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
