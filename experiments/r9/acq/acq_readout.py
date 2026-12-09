#!/usr/bin/env python3
"""Host-reuse readout of one admitted checkpoint from the existing H1 scores (probe judged marked = score > 0).

Per contrast, pooled over the host languages whose (language, contrast, medial) cell passed the real-speech
false-alarm calibration (`realcal.json`, usable): rate judged marked on the edited phone, on the plain twin of
the matched control sentence (false alarm), their paired difference d with a bootstrap over recordings, for the
host voice and for the Kabyle voice. Non-usable cells are listed as exploratory and never pooled.
EVALUATOR LIMIT (unchanged): probes are validated on Kabyle speech; host-language use is exploratory outside
the usable cells; generated audio is a domain the calibration did not cover.

usage: acq_readout.py PAIRS.json REALCAL.json OUT.json LABEL COND=SCORES.json [COND=SCORES.json ...]"""
import json
import random
import sys

pairs = json.load(open(sys.argv[1], encoding="utf-8"))
cal = json.load(open(sys.argv[2], encoding="utf-8"))["cells"]
out_path, label = sys.argv[3], sys.argv[4]
result = {"schema": "r9-acq-host-readout/1", "label": label, "conditions": {}}


def marked(rec, pair):
    t = (rec or {}).get("targets", {}).get(str(pair["phone_index"]))
    if not t or t.get("status") != "ok" or pair["contrast"] not in t.get("scores", {}):
        return None
    return float(t["scores"][pair["contrast"]] > 0)


def boot(units, n=2000, seed=0):
    rng, keys = random.Random(seed), list(units)
    if len(keys) < 5:
        return [None, None]
    vals = sorted(sum(units[k] for k in (rng.choice(keys) for _ in keys)) / len(keys) for _ in range(n))
    return [round(vals[int(.025 * n)], 3), round(vals[int(.975 * n) - 1], 3)]


for spec in sys.argv[5:]:
    cond, path = spec.split("=", 1)
    recs = {r["text_id"]: r for r in json.load(open(path, encoding="utf-8"))["records"]}
    table = {}
    for contrast in sorted({p["contrast"] for p in pairs}):
        for scope in ("usable", "exploratory"):
            units, ed, ct, vc, attempted = {}, [], [], [], 0
            for p in pairs:
                if p["contrast"] != contrast:
                    continue
                usable = bool(cal.get(f"{p['language']}|{contrast}|medial", {}).get("usable"))
                if usable != (scope == "usable"):
                    continue
                attempted += 1
                e, c = marked(recs.get(p["edited"]), p), marked(recs.get(p["control"]), p)
                if e is None or c is None:
                    continue
                ed.append(e); ct.append(c)
                vc.extend(x["voice_cos"] for x in (recs.get(p["edited"]), recs.get(p["control"])) if x and x.get("voice_cos") is not None)
                units.setdefault(p["unit"], []).append(e - c)
            if not attempted:
                continue
            per_unit = {k: sum(v) / len(v) for k, v in units.items()}
            table[f"{contrast}|{scope}"] = {
                "pairs_attempted": attempted, "pairs_scored": len(ed), "recordings": len(units),
                "edited_marked": round(sum(ed) / len(ed), 3) if ed else None,
                "control_marked": round(sum(ct) / len(ct), 3) if ct else None,
                "d": round(sum(per_unit.values()) / len(per_unit), 3) if per_unit else None,
                "ci95": boot(per_unit), "voice_cos_to_row_reference": round(sum(vc) / len(vc), 3) if vc else None,
                "decides": scope == "usable" and len(units) >= 15}
    result["conditions"][cond] = table
json.dump(result, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for cond, table in result["conditions"].items():
    for k, v in table.items():
        print(label, cond, k, v)
