#!/usr/bin/env python3
"""Linear interpolation between two checkpoints of one acquisition run (evaluation only, CPU, no training).

theta(alpha) = (1 - alpha) * theta_A + alpha * theta_B, for every floating-point tensor of the backbone and of the
encoder. A is normally the step-0 state of the run (the parent's weights with the donor language row added, which
is zero = identical to the null language) and B a later step of the SAME run, so that both have the same tensors.

Compatibility is checked before anything is written, and the tool refuses to continue on any mismatch:
  * same checkpoint schema, same base-model sha256, same encoder configuration (arm, languages, sizes);
  * identical key sets and shapes for the backbone and the encoder;
  * non-floating tensors must be equal (they are copied, never interpolated).
The output is a new file in a new directory with no optimiser and no EMA; the inputs are opened read-only.
The learned loss weight of the flow objective is interpolated like every other tensor but is not used at inference.

usage: interp_ckpt.py A.pt B.pt OUT_DIR --alpha 0.25 [--alpha 0.5 ...] [--weights-a raw|ema] [--weights-b raw|ema]"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def states(ck: dict, weights: str) -> tuple[dict, dict]:
    model, cpe = dict(ck["model"]), dict(ck["cpe"])
    if weights == "ema":
        if not ck.get("ema"):
            raise SystemExit("EMA weights requested but the checkpoint has none")
        for k, t in ck["ema"].items():
            group, name = k.split(".", 1)
            tgt = model if group == "model" else cpe
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    return model, cpe


def check(a: dict, b: dict, what: str) -> list[str]:
    problems = []
    if set(a) != set(b):
        problems.append(f"{what}: key sets differ ({sorted(set(a) ^ set(b))[:5]} ...)")
        return problems
    for k in a:
        if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
            problems.append(f"{what}.{k}: {tuple(a[k].shape)} {a[k].dtype} vs {tuple(b[k].shape)} {b[k].dtype}")
        elif not a[k].is_floating_point() and not torch.equal(a[k], b[k]):
            problems.append(f"{what}.{k}: non-floating tensors differ")
    return problems


def mix(a: dict, b: dict, alpha: float) -> dict:
    return {k: (torch.lerp(a[k].double(), b[k].double(), alpha).to(a[k].dtype) if a[k].is_floating_point() else b[k].clone())
            for k in a}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("a", type=Path); p.add_argument("b", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--alpha", type=float, action="append", required=True)
    p.add_argument("--weights-a", choices=("raw", "ema"), default="raw")
    p.add_argument("--weights-b", choices=("raw", "ema"), default="raw")
    p.add_argument("--check-only", action="store_true")
    x = p.parse_args()
    # the request is validated before ANYTHING is read or written (ledger NQ-F32 / LU-P32: the compatibility report
    # used to be written first, so a refused request still left a file in the output directory)
    targets = [x.out / f"interp_{int(round(alpha * 1000)):04d}.pt" for alpha in x.alpha]
    if any(not (alpha == alpha and 0.0 <= alpha <= 1.0) for alpha in x.alpha):
        raise SystemExit("alpha must be in [0, 1]")
    if len(set(targets)) != len(targets):
        raise SystemExit("two alphas map to the same file name")
    if not x.check_only and any(t.exists() for t in targets):
        raise SystemExit(f"refusing to overwrite {[str(t) for t in targets if t.exists()]}")
    ca = torch.load(x.a, map_location="cpu", weights_only=False)
    cb = torch.load(x.b, map_location="cpu", weights_only=False)
    problems = []
    if ca.get("schema") != cb.get("schema"):
        problems.append(f"schema {ca.get('schema')} vs {cb.get('schema')}")
    if ca["config"].get("model_sha256") != cb["config"].get("model_sha256"):
        problems.append("base model sha256 differs")
    if ca["cpe_config"] != cb["cpe_config"]:
        problems.append("encoder configuration differs")
    ma, ea = states(ca, x.weights_a)
    mb, eb = states(cb, x.weights_b)
    problems += check(ma, mb, "model") + check(ea, eb, "cpe")
    dist = None if problems else sum(float((ma[k].double() - mb[k].double()).square().sum()) for k in ma if ma[k].is_floating_point()) ** 0.5
    report = {"a": {"path": str(x.a), "sha256": sha256(x.a), "step": int(ca["step"]), "weights": x.weights_a},
              "b": {"path": str(x.b), "sha256": sha256(x.b), "step": int(cb["step"]), "weights": x.weights_b},
              "schema": ca.get("schema"), "arm": ca["cpe_config"].get("arm"), "languages": ca["cpe_config"].get("languages"),
              "model_tensors": len(ma), "cpe_tensors": len(ea), "backbone_l2_distance": dist, "problems": problems,
              "status": "COMPATIBLE" if not problems else "INCOMPATIBLE"}
    x.out.mkdir(parents=True, exist_ok=True)
    (x.out / "compatibility.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if problems:
        return 3
    if x.check_only:
        return 0
    for alpha, path in zip(x.alpha, targets):
        payload = {"schema": cb["schema"], "step": int(cb["step"]), "model": mix(ma, mb, alpha), "cpe": mix(ea, eb, alpha),
                   "cpe_config": cb["cpe_config"], "ema": None, "config": cb["config"], "parent": cb.get("parent"),
                   "interpolation": {"alpha": alpha, "a": report["a"], "b": report["b"]}}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        print("wrote", path, sha256(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
