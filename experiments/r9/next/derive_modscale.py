#!/usr/bin/env python3
"""Diagnostic copy of a hybrid arm with ONE modifier vector scaled (raw and EMA encoder weights): the inference-time
strength of that modifier for every segment that carries it. Never a model to continue or release: the file says so
(`diagnostic`), holds no optimizer state and is written under a new name; the source is only read.
usage: derive_modscale.py CKPT OUT.pt MODIFIER_ROW SCALE      (CPU; refuses to overwrite; row 22 = pharyngealised
in schema v3 — the caller checks the row against upbn/schema_v3.py MODIFIER_NAMES)"""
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


def main(a):
    src, out, row, scale = a[0], a[1], int(a[2]), float(a[3])
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if "modifier" not in ck["cpe"] or not 0 <= row < ck["cpe"]["modifier"].shape[0]:
        print("refused: not a hybrid encoder or no such modifier row", file=sys.stderr); return 3
    before = float(ck["cpe"]["modifier"][row].norm())
    ck["cpe"]["modifier"] = ck["cpe"]["modifier"].clone(); ck["cpe"]["modifier"][row] *= scale
    ema = [k for k in ck["ema"] if k.startswith("cpe.") and k.endswith("modifier")]
    if len(ema) != 1:
        print(f"refused: cannot identify the modifier's EMA entry ({ema})", file=sys.stderr); return 3
    ck["ema"][ema[0]] = ck["ema"][ema[0]].clone(); ck["ema"][ema[0]][row] *= scale
    ck["optimizer"] = None
    ck["diagnostic"] = {"purpose": "diagnostic only: never continue or release", "source": {"path": src, "sha256": sha256(src)}, "modifier_row": row, "scale": scale,
                        "row_norm_before": before, "row_norm_after": float(ck["cpe"]["modifier"][row].norm())}
    torch.save(ck, out + ".tmp"); os.replace(out + ".tmp", out)
    json.dump({"schema": "upb-modscale/1", "file": out, "sha256": sha256(out), **ck["diagnostic"]}, open(out[:-3] + ".json", "w"), indent=1)
    print(json.dumps(ck["diagnostic"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
