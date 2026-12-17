#!/usr/bin/env python3
"""Queue snapshot summary + Rule-0 id collision check (CPU, read-only)."""
import hashlib
import json
import sys
from collections import Counter

path = sys.argv[1]
raw = open(path, "rb").read()
q = json.loads(raw)
ids = [str(e.get("id")) for e in q if isinstance(e, dict)]
want = [i for i in ids if "RULE0" in i or "rule0" in i.lower()]
out = {
    "snapshot_path": path,
    "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
    "entries": len(q),
    "status_counts": dict(sorted(Counter(str(e.get("status")) for e in q if isinstance(e, dict)).items())),
    "rule0_like_ids_present": want,
    "gen_rule0de100_output_refs": sum(1 for e in q if isinstance(e, dict) and "gen_rule0de100" in json.dumps(e)),
    "rule0_sample_manifest_refs": sum(1 for e in q if isinstance(e, dict) and "rule0_de100" in json.dumps(e)),
}
print(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
