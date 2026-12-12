#!/usr/bin/env python3
"""Diagnostic chimera of two acquisition arms of the SAME parent and encoder configuration: the backbone of one, the
phonetic encoder of the other (raw and EMA weights). It answers one question — is a difference between two arms
carried by the encoder or by the backbone — and is NEVER a model to continue or release: the file says so
(`chimera`), holds no optimizer state and is written under a new name; the two sources are only read.
usage: derive_chimera.py BACKBONE_CKPT ENCODER_CKPT OUT.pt       (CPU; refuses to overwrite)"""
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
    bb_path, enc_path, out = a
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    bb = torch.load(bb_path, map_location="cpu", weights_only=False)
    enc = torch.load(enc_path, map_location="cpu", weights_only=False)
    if json.dumps(bb["cpe_config"], sort_keys=True, default=str) != json.dumps(enc["cpe_config"], sort_keys=True, default=str):
        print("refused: the two arms have different encoder configurations", file=sys.stderr); return 3
    if (bb.get("parent") or {}).get("sha256") != (enc.get("parent") or {}).get("sha256"):
        print("refused: the two arms do not share their parent", file=sys.stderr); return 3
    if set(bb["cpe"]) != set(enc["cpe"]):
        print("refused: encoder state keys differ", file=sys.stderr); return 3
    cpe_ema = [k for k in bb["ema"] if k.startswith("cpe.")]
    if len(cpe_ema) != len(bb["cpe"]) or any(k not in enc["ema"] for k in cpe_ema):
        print(f"refused: cannot identify the encoder's EMA entries ({len(cpe_ema)} of {len(bb['cpe'])})", file=sys.stderr); return 3
    bb["cpe"] = enc["cpe"]
    for k in cpe_ema:
        bb["ema"][k] = enc["ema"][k]
    bb["optimizer"] = None
    bb["chimera"] = {"purpose": "diagnostic only: never continue or release", "backbone": {"path": bb_path, "sha256": sha256(bb_path)},
                     "encoder": {"path": enc_path, "sha256": sha256(enc_path)}, "encoder_tensors_replaced": len(enc["cpe"]), "encoder_ema_tensors_replaced": len(cpe_ema)}
    tmp = out + ".tmp"
    torch.save(bb, tmp); os.replace(tmp, out)
    json.dump({"schema": "upb-chimera/1", "file": out, "sha256": sha256(out), **bb["chimera"]}, open(out[:-3] + ".json", "w"), indent=1)
    print(json.dumps({"out": out, "encoder_tensors_replaced": len(enc["cpe"]), "encoder_ema_tensors_replaced": len(cpe_ema)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
