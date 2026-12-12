#!/usr/bin/env python3
"""Scientific snapshot of a resumable checkpoint: the same payload WITHOUT the optimizer state (half of the file),
with the proof that every weight is unchanged. Worker only (loads the checkpoint with torch on the CPU).

  make      SOURCE.pt OUT.pt      write the snapshot and its index (OUT.json); never touches SOURCE
  verify    SOURCE.pt SNAPSHOT.pt recompute the proof from the two files; exit 0 only if every tensor is equal
  check     SNAPSHOT.pt           the snapshot against its own index (file hash and per-group tensor digests), for
                                  the time when the source no longer exists

Kept, tensor for tensor: `model` (raw weights), `ema`, `cpe` (encoder) and every non-tensor field (schema, step,
configuration, sampler and RNG state). Dropped: `optimizer` only (set to None, named in `snapshot.dropped`).
A snapshot can be evaluated and can be the PARENT of a new run (both read model / ema / cpe); it cannot RESUME its
own run, by design. This tool removes nothing: deleting a source is a separate, authorised step of the lifecycle
tool, and only after `verify` passed and the snapshot's index is stored.
Refused: a source that is already a snapshot, a source without raw weights or encoder, an existing output, a source
whose sha256 differs from its index file when one is beside it, a source that changes while it is read.
exit: 0 ok · 2 usage · 3 refused · 4 proof failed"""
from __future__ import annotations

import hashlib
import json
import os
import sys

SCHEMA = "upb-snapshot-index/1"
GROUPS = ("model", "ema", "cpe")
DROPPED = ("optimizer",)


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def group_digest(state) -> dict:
    """{"tensors": n, "sha256": digest over (name, dtype, shape, bytes) in sorted name order}; None for a missing group."""
    if state is None:
        return None
    h, n = hashlib.sha256(), 0
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes() if t.dtype.is_floating_point or not t.dtype.is_complex else t.view_as_real().numpy().tobytes())
        n += 1
    return {"tensors": n, "sha256": h.hexdigest()}


def digests(ck: dict) -> dict:
    return {g: group_digest(ck.get(g)) for g in GROUPS}


def load(path: str) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def make(src: str, out: str) -> tuple[int, dict]:
    import torch
    if os.path.exists(out) or os.path.exists(out + ".tmp") or os.path.exists(os.path.splitext(out)[0] + ".json"):
        return 3, {"refused": "the output, its temporary file or its index exists"}
    before = os.stat(src)
    src_sha = sha256_file(src)
    idx = os.path.splitext(src)[0] + ".json"
    if os.path.exists(idx):
        recorded = (json.load(open(idx, encoding="utf-8")) or {}).get("full_sha256")
        if recorded and recorded != src_sha:
            return 3, {"refused": f"the source's sha256 differs from its index file ({idx})"}
    ck = load(src)
    if not isinstance(ck, dict) or ck.get("snapshot"):
        return 3, {"refused": "the source is not a checkpoint payload, or is already a snapshot"}
    if not ck.get("model") or not ck.get("cpe"):
        return 3, {"refused": "the source has no raw weights or no encoder"}
    d = digests(ck)
    snap = {k: v for k, v in ck.items() if k not in DROPPED}
    for k in DROPPED:
        snap[k] = None
    snap["snapshot"] = {"schema": SCHEMA, "of_sha256": src_sha, "dropped": list(DROPPED), "digests": d}
    torch.save(snap, out + ".tmp")
    after = os.stat(src)
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        os.remove(out + ".tmp")
        return 3, {"refused": "the source changed while it was read"}
    back = load(out + ".tmp")
    d2 = digests(back)
    other_ok = all(_same(ck.get(k), back.get(k)) for k in ck if k not in GROUPS + DROPPED)
    if d2 != d or not other_ok or any(back.get(k) is not None for k in DROPPED):
        os.remove(out + ".tmp")
        return 4, {"failed": "the written snapshot does not read back equal to the source", "groups": {g: d[g] == d2[g] for g in GROUPS}, "other_fields_equal": other_ok}
    os.replace(out + ".tmp", out)
    index = {"schema": SCHEMA, "snapshot": os.path.abspath(out), "snapshot_sha256": sha256_file(out), "snapshot_bytes": os.path.getsize(out), "source": os.path.abspath(src),
             "source_sha256": src_sha, "source_bytes": before.st_size, "step": ck.get("step"), "payload_schema": ck.get("schema"), "dropped": list(DROPPED), "digests": d,
             "has_ema": bool(ck.get("ema")), "resume": "refused by design: no optimizer state"}
    with open(os.path.splitext(out)[0] + ".json.tmp", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.splitext(out)[0] + ".json.tmp", os.path.splitext(out)[0] + ".json")
    return 0, index


def _same(a, b) -> bool:
    import torch
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def verify(src: str, snap: str) -> tuple[int, dict]:
    a, b = load(src), load(snap)
    da, db = digests(a), digests(b)
    meta = b.get("snapshot") or {}
    other = all(_same(a.get(k), b.get(k)) for k in a if k not in GROUPS + DROPPED)
    ok = (da == db and other and meta.get("of_sha256") == sha256_file(src) and meta.get("digests") == da and all(b.get(k) is None for k in DROPPED)
          and set(b) == set(a) | {"snapshot"})
    return (0 if ok else 4), {"equal": ok, "groups": {g: da[g] == db[g] for g in GROUPS}, "other_fields_equal": other, "names_the_source": meta.get("of_sha256") == sha256_file(src)}


def check(snap: str) -> tuple[int, dict]:
    idx = os.path.splitext(snap)[0] + ".json"
    if not os.path.exists(idx):
        return 3, {"refused": "no index beside the snapshot"}
    index = json.load(open(idx, encoding="utf-8"))
    b = load(snap)
    ok = index.get("schema") == SCHEMA and sha256_file(snap) == index.get("snapshot_sha256") and digests(b) == index.get("digests") == (b.get("snapshot") or {}).get("digests")
    return (0 if ok else 4), {"intact": ok, "source_sha256": index.get("source_sha256")}


def main(argv: list[str]) -> int:
    cmds = {"make": (make, 2), "verify": (verify, 2), "check": (check, 1)}
    if not argv or argv[0] not in cmds or len(argv) != cmds[argv[0]][1] + 1:
        print(__doc__, file=sys.stderr); return 2
    rc, body = cmds[argv[0]][0](*argv[1:])
    print(json.dumps(body, indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
