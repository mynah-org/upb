#!/usr/bin/env python3
"""Count PV-panel items with annotated INTERNAL boundary events (worker CPU).
Usage: python3 panel_boundary_count.py SIDECAR.jsonl EVAL_MANIFEST.jsonl OUT.json
Sidecar boundary_events are target-word aligned (prompt words excluded by the
builder). Internal = event on a non-final target word."""
import json
import sys
from collections import Counter
from pathlib import Path

sidecar = {}
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        sidecar[r["filename"]] = r
out_rows = []
for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    m = json.loads(line)
    fn = m["filename"]
    sc = sidecar.get(fn)
    if sc is None:
        out_rows.append({"filename": fn, "language": m.get("language"), "in_sidecar": False})
        continue
    ev = sc.get("boundary_events") or []
    internal = [e for e in ev[:-1] if e] if ev else []
    out_rows.append({
        "filename": fn, "language": m.get("language"), "in_sidecar": True,
        "boundary_state": sc.get("boundary_state"),
        "n_target_words": sc.get("target_ipa_word_count"),
        "n_events_nonnull": sum(1 for e in ev if e),
        "n_internal_events": len(internal),
        "internal_event_types": dict(Counter(internal)),
        "event_types": dict(Counter(e for e in ev if e)),
    })
res = {
    "n_panel": len(out_rows),
    "n_in_sidecar": sum(r["in_sidecar"] for r in out_rows),
    "n_with_internal_event": sum(1 for r in out_rows if r.get("n_internal_events", 0) > 0),
    "n_with_any_event": sum(1 for r in out_rows if r.get("n_events_nonnull", 0) > 0),
    "boundary_states": dict(Counter(str(r.get("boundary_state")) for r in out_rows)),
    "rows": out_rows,
}
Path(sys.argv[3]).write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False)[:2000])
