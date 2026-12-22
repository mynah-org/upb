"""Build sec.66 GT-anchored items files (items_gt_*.jsonl) on a worker.

For every row of a panel manifest, measure the GT target audio with the
pinned STIT speech_bounds and emit one items row:
  {"id": "x|<filename>|0", "end_min": speech_end, "end_max": speech_end,
   "speech_found": bool, "gt_total_s": float, "tend_frames": float}
speech_end is None when STIT finds no speech (row then unjudged).
Also verifies, for filenames present in the Phase-0 audit
(tend_audit.json), that speech_end reproduces the audited values.

Usage (worker, via cpu.sh):
  cpu.sh build_items_gt.py <manifest> <audit.json> <out.jsonl> <report.json>
Paths in manifest rows are used as-is (worker-local).
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.expanduser("~/upb-runtime/stit/8b9631f/src"))
from stit.speech_bounds import measure_file  # noqa: E402

FPS = 12.5


def main(argv):
    manifest_path, audit_path, out_path, report_path = argv[1:5]
    rows = [json.loads(l) for l in open(manifest_path) if l.strip()]
    audit = {}
    if audit_path and audit_path != "-":
        for r in json.load(open(audit_path)):
            audit[r["filename"]] = r
    out, errs, checked = [], [], 0
    for row in rows:
        fn = row["filename"]
        audio = str(row["audio"])
        m = measure_file(audio)
        se = m.get("speech_end_s_est")
        rec = {"id": f"x|{fn}|0",
               "end_min": se, "end_max": se,
               "speech_found": bool(m.get("speech_found")),
               "gt_total_s": m.get("total_s"),
               "tend_frames": (se * FPS if se is not None else None)}
        out.append(rec)
        if fn in audit:
            checked += 1
            want = audit[fn].get("gt_speech_end_s")
            got = se
            if (want is None) != (got is None) or (want is not None and abs(float(want) - float(got)) > 0.001):
                errs.append({"filename": fn, "audit": want, "built": got})
    with open(out_path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    tends = [r["tend_frames"] for r in out if r["tend_frames"] is not None]
    report = {
        "manifest": manifest_path, "n_rows": len(rows), "n_written": len(out),
        "n_speech_found": sum(1 for r in out if r["speech_found"]),
        "n_tend_ge35": sum(1 for t in tends if t >= 35),
        "tend_frames_median": statistics.median(tends) if tends else None,
        "tend_frames_min": min(tends) if tends else None,
        "tend_frames_max": max(tends) if tends else None,
        "audit_checked": checked, "audit_mismatches": errs,
        "stit_pin": "8b9631f",
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report))
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
