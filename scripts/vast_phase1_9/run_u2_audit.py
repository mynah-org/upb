#!/usr/bin/env python3
"""Tokenizer and text-conditioning audit for the immutable Mixed23 snapshot."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402

MODEL_DIR = Path("/root/upb-remote/hf_v3")
OUT = Path("/root/upb-remote/artifacts/u2_audit.json")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


SYMBOLS = ["r", "ɾ", "r̝", "ʁ", "rː", "ˈ", "ˌ", "ː", "ʷ", "ǁ", "ɡ", "a", "e", "i", "o", "u"]


def main() -> None:
    os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").eval()
    cond = model.flow_lm.conditioner
    emb = cond.embed.weight.detach().float()
    tok = cond.tokenizer
    rows = []
    for s in SYMBOLS:
        ids = tok.encode(s)
        toks = []
        for i in ids:
            raw = tok.tokenizer.id_to_token(i) if hasattr(tok, "tokenizer") else None
            toks.append({"id": i, "token": raw, "norm": float(emb[i].norm())})
        rows.append({"text": s, "ids": ids, "decoded": tok.decode(ids), "pieces": toks})

    def vector(s: str) -> torch.Tensor:
        ids = tok.encode(s)
        # Keep the actual token-span representation; this is not claimed to be
        # a phone embedding because byte-fallback pieces and context matter.
        return emb[ids].mean(dim=0)

    pair_names = [("r", "ɾ"), ("r", "ʁ"), ("r", "rː"), ("r̝", "r"), ("ɾ", "rː"), ("a", "e"), ("a", "o"), ("ʷ", "ǁ")]
    pairs = []
    for a, b in pair_names:
        va, vb = vector(a), vector(b)
        pairs.append({"a": a, "b": b, "cosine": float(torch.nn.functional.cosine_similarity(va[None], vb[None]).item()), "l2": float((va-vb).norm().item())})
    result = {
        "status": "EXPLORATORY",
        "model_sha256": sha256(MODEL_DIR / "model.safetensors"),
        "tokenizer_sha256": sha256(MODEL_DIR / "tokenizer.json"),
        "embedding_shape": list(emb.shape),
        "embedding_norm_mean": float(emb.norm(dim=1).mean()),
        "embedding_norm_std": float(emb.norm(dim=1).std()),
        "symbols": rows,
        "pairs": pairs,
        "conditioner": str(cond),
        "notes": [
            "Tokenizer representability is not acoustic competence.",
            "Mean token vectors are only a geometry diagnostic; runtime conditioning is contextual and transformer-mediated.",
            "No training-frequency claim is made from this audit.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"embedding_shape": result["embedding_shape"], "pairs": pairs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
