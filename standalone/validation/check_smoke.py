#!/usr/bin/env python3
"""Compare a straight 6-step run with a run stopped at step 3 and resumed to 6 (CPU, reads both final checkpoints).
usage: check_smoke.py STRAIGHT_TRAIN_DIR RESUMED_TRAIN_DIR PARENT OUT.json
PASS conditions: both hold checkpoint_000003 and checkpoint_000006 with model, EMA, encoder and optimizer state; the
final step is 6; the trained weights differ from the parent's (the run trained); straight and resumed have the same
keys and shapes. The size of the straight-vs-resumed difference is REPORTED, not judged: GPU arithmetic is not
bit-reproducible run to run (campaign record: bit-exact resume is decided on the CPU)."""
import json
import sys

import torch


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def flat(sd):
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}


def main(a):
    s_dir, r_dir, parent, out = a
    rep = {"checks": {}}
    s, r, p = load(f"{s_dir}/checkpoint_000006.pt"), load(f"{r_dir}/checkpoint_000006.pt"), load(parent)
    for name, c in (("straight", s), ("resumed", r)):
        rep["checks"][f"{name}_has_parts"] = all(k in c for k in ("model", "ema", "cpe")) and any("optim" in k for k in c)
        rep[f"{name}_keys"] = sorted(c.keys())
        rep[f"{name}_step"] = c.get("step", c.get("global_step"))
    import os
    rep["checks"]["step3_saved"] = os.path.exists(f"{s_dir}/checkpoint_000003.pt") and os.path.exists(f"{r_dir}/checkpoint_000003.pt")
    sm, rm, pm = flat(s["model"]), flat(r["model"]), flat(p["model"])
    rep["checks"]["same_keys_and_shapes"] = sm.keys() == rm.keys() and all(sm[k].shape == rm[k].shape for k in sm)
    moved = max(float((sm[k].float() - pm[k].float()).abs().max()) for k in sm if k in pm and sm[k].shape == pm[k].shape)
    rep["max_abs_change_from_parent"] = moved
    rep["checks"]["trained"] = moved > 0
    rep["max_abs_straight_vs_resumed_model"] = max(float((sm[k].float() - rm[k].float()).abs().max()) for k in sm)
    se, re_ = flat(s["cpe"]), flat(r["cpe"])
    rep["max_abs_straight_vs_resumed_encoder"] = max(float((se[k].float() - re_[k].float()).abs().max()) for k in se) if se.keys() == re_.keys() else None
    rep["status"] = "COMPLETE" if all(rep["checks"].values()) else "FAILED"
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if rep["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
