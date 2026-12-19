#!/usr/bin/env python3
"""Read-only stats for the fresh dgx queue snapshot vs the TRIM25P draft ids.
Run on dgx via $STAGE/cpu.sh. Prints JSON."""
import collections, hashlib, json, sys
from pathlib import Path

snap_path = Path(sys.argv[1])
draft_path = Path(sys.argv[2])
snap = json.loads(snap_path.read_text(encoding="utf-8"))
draft = json.loads(draft_path.read_text(encoding="utf-8"))
snap_ids = [e.get("id") for e in snap]
draft_ids = [e.get("id") for e in draft]
out = {
    "snapshot_path": str(snap_path),
    "snapshot_sha256": hashlib.sha256(snap_path.read_bytes()).hexdigest(),
    "snapshot_entries": len(snap),
    "snapshot_status_counts": dict(sorted(collections.Counter(
        str(e.get("status")) for e in snap).items())),
    "active_ids": [e.get("id") for e in snap
                   if str(e.get("status")) in ("PENDING", "RUNNING")],
    "draft_ids": draft_ids,
    "draft_ids_in_snapshot": [i for i in draft_ids if i in set(snap_ids)],
    "trim25p_ids_in_snapshot": [i for i in snap_ids if i and "SEQSTEP3TRIM25P" in i],
    "trim17p_ids_pass_in_snapshot": [i for i in snap_ids
                                    if i and "SEQSTEP3TRIM17P" in i],
}
print(json.dumps(out, indent=1, sort_keys=True))
