#!/usr/bin/env python3
"""Join preserve-score recognition.json (PER=edits/ref_len) with quantify_gen
output classes. Usage: recog_join.py RECOGNITION.json QUANTIFY.json OUT.json
Worker CPU only (pure json)."""
import json
import statistics
import sys
from pathlib import Path


def main():
    rec_p, q_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rd = json.loads(rec_p.read_text(encoding="utf-8"))
    items = rd if isinstance(rd, list) else rd.get("items") or rd.get("records") or []
    if isinstance(items, dict):
        items = list(items.values())
    recog = {(it["filename"], it["seed"]): it for it in items}
    q = json.loads(q_p.read_text(encoding="utf-8"))
    rows = []
    for r in q["rows"]:
        it = recog.get((r["filename"], r["seed"]))
        if not it:
            continue
        per = (it.get("edits") / it["ref_len"]) if it.get("ref_len") else None
        b = r.get("sb") or {}
        trail = b.get("trail_s_est") or 0
        cls = "cap" if r.get("hit_max_frames") else ("late_stop_trail_gt5" if trail > 5 else
              ("trail_2_5" if trail > 2 else "normal"))
        hyp = it.get("hyp") or []
        rows.append({"filename": r["filename"], "language": r["language"], "seed": r["seed"],
                     "class": cls, "per_edits_over_reflen": round(per, 4) if per is not None else None,
                     "hyp_phones": len(hyp), "ref_phones": it.get("ref_len"),
                     "trail_s_est": trail, "effective_s_est": b.get("effective_speech_s_est")})
    by = {}
    for cls in sorted({r["class"] for r in rows}):
        sel = [r for r in rows if r["class"] == cls]
        pers = [r["per_edits_over_reflen"] for r in sel if r["per_edits_over_reflen"] is not None]
        by[cls] = {"n": len(sel), "per_median": round(statistics.median(pers), 4) if pers else None,
                   "per_max": round(max(pers), 4) if pers else None}
    out = {"classes": by, "rows": rows}
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(by))


if __name__ == "__main__":
    main()
