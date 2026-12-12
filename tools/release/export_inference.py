#!/usr/bin/env python3
"""Inference export of a UPB-native research anchor (CPU; the anchor is only read, never modified).

Writes into OUT_DIR (must not exist):
  model.safetensors      the EMA weights of the backbone ("model.<name>") and of the phonetic encoder ("cpe.<name>")
  cpe_config.json        the encoder's configuration as stored in the checkpoint
  inference.pt           the same weights in the layout the reference evaluator loads (raw = EMA, no optimizer,
                         `export` block naming the source) — used to prove that the export generates what the
                         anchor's EMA weights generate
  EXPORT.json            source path and sha256, step, arm, languages, tensor counts, sha256 of every written file
Every tensor of model.safetensors is read back and compared with the anchor's EMA entry (exact equality).
usage: export_inference.py ANCHOR_CKPT OUT_DIR"""
import hashlib
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(a):
    src, out = a
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    ck = torch.load(src, map_location="cpu", weights_only=False)
    ema = ck.get("ema") or {}
    model = {k[len("model."):]: v for k, v in ema.items() if k.startswith("model.")}
    cpe = {k[len("cpe."):]: v for k, v in ema.items() if k.startswith("cpe.")}
    # the EMA holds the trained tensors; what it does not hold (fixed buffers) is taken from the raw state, as the
    # reference evaluator does with --weights ema, and is named in EXPORT.json
    not_in_ema = sorted(set(ck["model"]) - set(model))
    if set(model) - set(ck["model"]) or set(cpe) != set(ck["cpe"]) or len(model) + len(cpe) != len(ema) or len(not_in_ema) > 16:
        print(f"refused: unexpected EMA layout ({len(model)}/{len(ck['model'])}, {len(cpe)}/{len(ck['cpe'])}, {len(ema)})", file=sys.stderr); return 3
    model = {k: (model[k] if k in model else ck["model"][k]) for k in ck["model"]}
    os.makedirs(out)
    flat = {f"model.{k}": v.contiguous() for k, v in model.items()} | {f"cpe.{k}": v.contiguous() for k, v in cpe.items()}
    save_file(flat, os.path.join(out, "model.safetensors"), metadata={"format": "upb-native-inference/1", "weights": "ema"})
    back = load_file(os.path.join(out, "model.safetensors"))
    bad = [k for k in flat if not torch.equal(back[k], ema[k] if k in ema else ck["model"][k[len("model."):]])]
    if bad or set(back) != set(flat):
        print(f"export differs from the anchor's EMA: {bad[:5]}", file=sys.stderr); return 4
    json.dump(ck["cpe_config"], open(os.path.join(out, "cpe_config.json"), "w"), indent=1, ensure_ascii=False, default=str)
    src_sha = sha256(src)
    inf = {k: v for k, v in ck.items() if k not in ("optimizer", "rng_python", "rng_cpu", "rng_cuda", "rng_flow", "acq_sampler", "sampler_order", "sampler_pos")}
    inf["model"], inf["cpe"], inf["optimizer"] = model, cpe, None
    inf["export"] = {"purpose": "inference only: raw = EMA of the source; not resumable", "source_sha256": src_sha, "source_step": int(ck["step"])}
    torch.save(inf, os.path.join(out, "inference.pt"))
    cfg = ck.get("config") or {}
    rep = {"schema": "upb-inference-export/1", "source": {"path": src, "sha256": src_sha, "step": int(ck["step"])}, "arm": ck["cpe_config"].get("arm"),
           "languages": ck["cpe_config"].get("languages"), "weights": "ema", "tensors": {"backbone": len(model), "encoder": len(cpe)},
           "parameters": {"backbone": sum(v.numel() for v in model.values()), "encoder": sum(v.numel() for v in cpe.values())},
           "verified_equal_to_anchor_ema": True, "tensors_without_ema_taken_from_raw": not_in_ema, "training": {k: cfg.get(k) for k in ("steps", "batch_size", "seed", "train_rows", "rows_by_language", "model_sha256", "tokenizer_sha256", "train_manifest_sha256", "feature_version", "contract_revision", "recipe")},
           "sources": cfg.get("sources"),
           "files": {f: {"bytes": os.path.getsize(os.path.join(out, f)), "sha256": sha256(os.path.join(out, f))} for f in ("model.safetensors", "cpe_config.json", "inference.pt")}}
    json.dump(rep, open(os.path.join(out, "EXPORT.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "sources"}, ensure_ascii=False, default=str)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
