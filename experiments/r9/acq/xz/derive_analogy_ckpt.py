#!/usr/bin/env python3
"""Analogical atomic control: a DERIVED copy of an atomic checkpoint in which a segment that has no vocabulary row
gets one, initialised from trained rows:  row(target) = row(base) + mean over pairs (X_marked, X_plain) of
[row(X_marked) - row(X_plain)].  Raw and EMA encoder weights are both extended; every other tensor is copied
unchanged and proved equal; the source file is only read (its sha256 before and after is recorded) and the output
directory must not exist. No training. CPU. usage:
  derive_analogy_ckpt.py SRC_TRAIN_DIR STEP OUT_TRAIN_DIR TARGET BASE MARKED:PLAIN[,MARKED:PLAIN...]
e.g. ... runs/R10-ATOM-XZ/train 1000 runs/R10-ATOM-XZ-ANALOGY/train zˤ z sˤ:s,tˤ:t,ðˤ:ð,rˤ:r"""
import hashlib
import json
import os
import shutil
import sys

import torch


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(argv):
    src, step, out, target, base, pairs = argv[0], int(argv[1]), argv[2], argv[3], argv[4], [x.split(":") for x in argv[5].split(",")]
    name = f"checkpoint_{step:06d}"
    sp = os.path.join(src, name + ".pt")
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    before = sha(sp)
    ck = torch.load(sp, map_location="cpu", weights_only=False)
    cfg = ck["cpe_config"]
    vocab = list(cfg["atomic_vocab"])
    if cfg.get("arm") != "atomic_fixed" or target in vocab:
        print("not an atomic checkpoint, or the target already has a row", file=sys.stderr); return 4
    idx = lambda s: vocab.index(s) + 2                                   # noqa: E731  rows 0 / 1 are padding / unknown
    missing = [s for s in [base] + [x for p in pairs for x in p] if s not in vocab]
    if missing:
        print(f"no row for {missing}", file=sys.stderr); return 4
    report = {"schema": "upb-analogy-derivation/1", "source": sp, "source_sha256": before, "target": target, "base": base, "pairs": pairs, "weights": {}}
    keys = [("cpe", "atomic.weight"), ("ema", "cpe.atomic.weight")]
    orig = {}
    for group, key in keys:
        if key not in (ck.get(group) or {}):
            if group == "cpe":
                print("no atomic.weight in the encoder state", file=sys.stderr); return 4
            continue
        w = ck[group][key]
        orig[(group, key)] = w.clone()
        off = torch.stack([w[idx(a)] - w[idx(b)] for a, b in pairs]).mean(0)
        row = (w[idx(base)] + off).to(w.dtype)
        ck[group][key] = torch.cat([w, row.unsqueeze(0)], 0)
        cos = torch.nn.functional.cosine_similarity
        report["weights"][f"{group}.{key}"] = {"rows_before": int(w.shape[0]), "rows_after": int(w.shape[0]) + 1, "offset_norm": float(off.norm()), "base_norm": float(w[idx(base)].norm()),
                                              "pair_offset_cosines_to_mean": [float(cos(w[idx(a)] - w[idx(b)], off, dim=0)) for a, b in pairs],
                                              "cosine_new_row_to_unknown": float(cos(row, w[1], dim=0)), "cosine_new_row_to_base": float(cos(row, w[idx(base)], dim=0))}
    cfg["atomic_vocab"] = vocab + [target]
    os.makedirs(out)
    op = os.path.join(out, name + ".pt")
    torch.save(ck, op + ".tmp"); os.replace(op + ".tmp", op)
    # proof: reload both, every tensor equal except the two extended tables, whose old rows are equal
    a, b = torch.load(sp, map_location="cpu", weights_only=False), torch.load(op, map_location="cpu", weights_only=False)
    diff = []
    for group in ("model", "cpe", "ema"):
        for k, v in (a.get(group) or {}).items():
            w = b[group][k]
            if (group, k) in orig:
                if not torch.equal(w[:-1], v) or w.shape[0] != v.shape[0] + 1:
                    diff.append(f"{group}.{k}: old rows changed")
            elif not torch.equal(v, w):
                diff.append(f"{group}.{k}")
    after, new = sha(sp), sha(op)
    report.update({"differing_tensors": diff, "source_sha256_after": after, "derived": op, "derived_sha256": new, "vocabulary_size": len(cfg["atomic_vocab"]),
                   "status": "COMPLETE" if not diff and after == before else "FAILED"})
    cfg_train = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    cfg_train.update({"atomic_vocab_size": len(cfg["atomic_vocab"]), "derived_from": {"checkpoint": sp, "sha256": before, "tool": "derive_analogy_ckpt.py", "target": target}})
    cfg_train["atomic_segments_added"] = list(cfg_train.get("atomic_segments_added") or []) + [target]
    cfg_train["excluded_segments"] = []                                    # the derived checkpoint HAS a row for the segment (never trained)
    json.dump(cfg_train, open(os.path.join(out, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    index = json.load(open(os.path.join(src, name + ".json"), encoding="utf-8"))
    index.update({"full": op, "full_sha256": new, "derived_from": {"path": sp, "sha256": before, "mode": "analogy_row", "target": target}})
    json.dump(index, open(os.path.join(out, name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(report, open(os.path.join(out, "derivation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
