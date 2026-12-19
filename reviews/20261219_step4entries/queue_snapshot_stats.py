#!/usr/bin/env python3
"""Queue snapshot stats for the step-4 entry draft preflight (dgx2, cpu.sh).

Prints: snapshot entry count + status counter, whether any draft id
collides with the snapshot, and whether any PENDING/RUNNING entry exists.
Read-only.
"""
import collections
import json
import sys
from pathlib import Path

q = json.load(open(sys.argv[1], encoding="utf-8"))
entries = q.get("entries", []) if isinstance(q, dict) else q
draft = json.load(open(sys.argv[2], encoding="utf-8"))
draft_ids = {e["id"] for e in draft if isinstance(e, dict)}
q_ids = {str(e.get("id")) for e in entries if isinstance(e, dict)}
print(json.dumps({
    "queue_entries": len(entries),
    "status_counts": dict(collections.Counter(e.get("status") for e in entries
                                               if isinstance(e, dict))),
    "draft_ids": sorted(draft_ids),
    "id_collisions_with_snapshot": sorted(draft_ids & q_ids),
    "pending_or_running_in_snapshot": sum(
        1 for e in entries if isinstance(e, dict) and e.get("status") in ("PENDING", "RUNNING")),
}, ensure_ascii=False, indent=2))
