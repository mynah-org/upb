#!/usr/bin/env python3
"""Completeness and identity check of ONE held-out-panel readout directory (pure reading; added 2026-12-11 after
the independent review of the wrapper: a row count alone could call a stale, foreign or empty generation complete).

Generation (always): the evaluator finished (status COMPLETE, every contract check PASS), it read THIS panel
(manifest sha256) and THIS checkpoint (sha256), its recordings are exactly the panel's rows, one each, every one
with frames and a non-trivial audio file.
Scoring (unless --generation-only): the probe summary is valid JSON with cells, and the token export holds a file
record of the system for every panel row (exports without file records, i.e. the older exporter, fail here).
usage: xz_run_check.py [--generation-only] OUT_DIR PANEL.jsonl CHECKPOINT_SHA256   -> exit 0 complete, 4 not"""
import hashlib
import json
import os
import sys

CHECKS = ("parent_identity", "training_source_identity", "encoder_identity", "prompt_contract", "backbone_identity", "generation_parity")


def problems(out, panel_path, ckpt_sha, generation_only=False, size=os.path.getsize, exists=os.path.isfile):
    p = []
    panel_bytes = open(panel_path, "rb").read()
    names = [json.loads(x)["filename"] for x in panel_bytes.decode("utf-8").splitlines() if x.strip()]
    try:
        gen = json.load(open(os.path.join(out, "kab", "results.json"), encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"generation result unreadable: {e}"]
    c = gen.get("contract") or {}
    if gen.get("status") != "COMPLETE":
        p.append(f"evaluator status {gen.get('status')}")
    ch = c.get("checks") or {}
    bad = [k for k in CHECKS if ch.get(k) != "PASS"]
    if bad:
        p.append(f"contract checks not PASS: {bad}")
    if (c.get("rows") or {}).get("manifest_sha256") != hashlib.sha256(panel_bytes).hexdigest():
        p.append("the generation read another manifest than this panel")
    if (c.get("checkpoint") or {}).get("sha256") != ckpt_sha:
        p.append("the generation read another checkpoint")
    recs = gen.get("records") or []
    got = [r.get("filename") for r in recs]
    if sorted(got) != sorted(names):
        p.append(f"recordings {len(got)} ({len(set(got))} distinct) are not exactly the panel's {len(names)} rows")
    empty = [r.get("filename") for r in recs if not (r.get("frames", 0) > 0 and exists(os.path.join(out, "kab", str(r.get("wav_file")))) and size(os.path.join(out, "kab", r["wav_file"])) > 1000)]
    if empty:
        p.append(f"{len(empty)} recordings without frames or audio, e.g. {empty[:3]}")
    if generation_only:
        return p
    try:
        cells = json.load(open(os.path.join(out, "kab_probe.json"), encoding="utf-8")).get("cells")
        if not cells:
            p.append("probe summary holds no cells")
    except (OSError, ValueError) as e:
        p.append(f"probe summary unreadable: {e}")
    seen = set()
    try:
        for line in open(os.path.join(out, "kab_tokens.jsonl"), encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d.get("rec") == "file" and d.get("role") != "reference":
                    seen.add(d.get("filename"))
    except (OSError, ValueError) as e:
        p.append(f"token export unreadable: {e}")
    missing = sorted(set(names) - seen)
    if missing:
        p.append(f"token export holds no file record of the system for {len(missing)} panel rows, e.g. {missing[:3]}")
    return p


def main(argv):
    go = "--generation-only" in argv
    out, panel, sha = [a for a in argv if a != "--generation-only"][:3]
    p = problems(out, panel, sha, go)
    print(json.dumps({"status": "FAILED" if p else "COMPLETE", "problems": p}, ensure_ascii=False))
    return 4 if p else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
