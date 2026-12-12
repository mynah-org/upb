#!/usr/bin/env python3
"""Reduce ONE finished experimental arm to its retained artifact: a lightweight snapshot (raw + EMA + encoder; the
optimizer state dropped) with a recorded, verified relationship to the original full checkpoint.

usage: retain.py RUN_TRAIN_DIR QUEUE.json [QUEUE.json ...] [--remove-full]

Steps: the final checkpoint is the highest-step `checkpoint_N.pt` that has its index file; `make_snapshot.py make`
writes `snapshot_N.pt` beside it and `verify` recomputes the identity proof from the two files. `retention.json`
records BOTH identities and their relationship — the original's sha256 (never replaced by the snapshot's), the
snapshot's sha256, the proof — before anything is removed. With --remove-full, and only if the proof says equal,
the full checkpoints of the directory (the final one and earlier steps) are removed, each only if it is an ordinary
single-name file that no pending, running or held entry of the given queues names.
Refused: a directory that is not under the standalone runtime root (campaign trees, parents and anchors are not
reduced by this tool); a run without a result file (not finished); a final checkpoint without its index.
This is a per-arm operation run on purpose after the arm's evaluations; it is not an automatic sweeper."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main(a):
    remove = "--remove-full" in a
    a = [x for x in a if x != "--remove-full"]
    d, queues = os.path.realpath(a[0]), a[1:]
    rt = os.path.realpath(os.environ["UPB_RUNTIME"])
    if not d.startswith(rt + os.sep):
        raise SystemExit("refused: only run directories under the standalone runtime root are reduced by this tool")
    if not queues:
        raise SystemExit("refused: name the queue files (what is still to run decides what may go)")
    if not os.path.exists(os.path.join(d, "results.json")):
        raise SystemExit("refused: the run has no result file (not finished)")
    cks = sorted((int(m.group(1)), f) for f in os.listdir(d) if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", f)))
    if not cks:
        raise SystemExit("refused: no checkpoint in the directory")
    step, final = cks[-1]
    fp, idx = os.path.join(d, final), os.path.join(d, final[:-3] + ".json")
    if not os.path.exists(idx):
        raise SystemExit("refused: the final checkpoint has no index file (its save is not confirmed)")
    snap = os.path.join(d, f"snapshot_{step:06d}.pt")
    tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "storage", "make_snapshot.py")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if not os.path.exists(snap):
        subprocess.run([sys.executable, tool, "make", fp, snap], check=True, env=env, stdout=subprocess.DEVNULL)
    v = subprocess.run([sys.executable, tool, "verify", fp, snap], env=env, capture_output=True, text=True)
    proof = json.loads(v.stdout[v.stdout.index("{"):]) if "{" in v.stdout else {}
    equal = v.returncode == 0 and proof.get("equal") is True
    index = json.load(open(idx))
    original_sha = sha256(fp)
    rec = {"schema": "upb-retention/1", "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": d, "step": step,
           "original": {"path": fp, "bytes": os.path.getsize(fp), "sha256": original_sha, "index_sha256": index.get("full_sha256"), "index_matches": index.get("full_sha256") in (None, original_sha)},
           "snapshot": {"path": snap, "bytes": os.path.getsize(snap), "sha256": sha256(snap)},
           "relationship": "the snapshot holds the original's raw, EMA and encoder tensors unchanged and no optimizer state; it is a DERIVED artifact with its own hash, never a replacement of the original's identity",
           "proof": proof, "equal": equal, "removed": [], "kept": []}
    if remove and equal and rec["original"]["index_matches"]:
        waiting = "\n".join(json.dumps(e) for q in queues for e in json.load(open(q)) if isinstance(e, dict) and e.get("status") in ("PENDING", "RUNNING", "HELD"))
        for _, f in cks:
            p = os.path.join(d, f); st = os.lstat(p)
            if os.path.islink(p) or st.st_nlink != 1 or p in waiting or "/".join(p.split("/")[-3:]) in waiting:
                rec["kept"].append({"path": p, "why": "a link, another name, or named by a waiting queue entry"}); continue
            rec["removed"].append({"path": p, "bytes": st.st_size, "sha256": original_sha if p == fp else None})
    out = os.path.join(d, "retention.json")
    json.dump(rec, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)        # the record is on disk before any removal
    for r in rec["removed"]:
        os.unlink(r["path"])
    print(json.dumps({"equal": equal, "snapshot_gib": round(rec["snapshot"]["bytes"] / 2**30, 2), "original_gib": round(rec["original"]["bytes"] / 2**30, 2), "removed": len(rec["removed"]), "kept": len(rec["kept"])}))
    return 0 if equal else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
