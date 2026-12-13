#!/usr/bin/env python3
"""Where does the generated time go? A table from STIT's own audio observations (`stit regress --obs-out` or
`stit observe-audio`) for several systems of ONE panel: per system the mean active speech, seconds per phone, leading
and trailing non-speech, total duration and the generations at the frame cap; and, against a baseline system, the
paired change of each measure over the matched items (stit.paired.compare: sign test over items, t interval of the
mean change). Nothing is measured here: the measures and the pairing statistic are STIT's.

usage: stit_stop_summary.py OUT.json MANIFEST.jsonl OBSERVATIONS.jsonl BASELINE SYSTEM [SYSTEM ...]
MANIFEST: the stit.generation/0 manifest the observations were made from (experiments/nc1/stit_manifest.py): it
gives the matched key (item + seed) and the generator's own cap record. Items are compared only where the measure
exists for both systems; the counts are given. An item that stopped at the cap has a trailing time that is the
cap's, not the model's: the table also gives every mean over the items where NEITHER system stopped at the cap.
STIT must be importable (PYTHONPATH=<stit>/src)."""
import json
import os
import sys

MEASURES = ("duration_s", "active_s_est", "sec_per_phone", "lead_s_est", "trail_s_est", "max_internal_pause_s_est")


def load(manifest: str, observations: str):
    cap, systems = {}, set()
    for line in open(manifest, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            cap[(r["system"], f"{r['item']}#s{r['seed']}")] = bool(r["hit_cap"]); systems.add(r["system"])
    val = {}
    for line in open(observations, encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            v = o.get("value")
            if o.get("measure") in MEASURES and isinstance(v, (int, float)) and not isinstance(v, bool):
                val.setdefault(o["measure"], {}).setdefault(o["system"], {})[o["item"]] = float(v)
    return cap, val, systems


def mean(v):
    return round(sum(v) / len(v), 4) if v else None


def summarise(cap, val, base, systems, compare):
    keys = {s: {k for (sy, k) in cap if sy == s} for s in [base] + systems}
    out = {"baseline": base, "systems": {}}
    for s in [base] + systems:
        row = {"items": len(keys[s]), "at_cap": sum(cap[(s, k)] for k in keys[s]), "mean": {m: mean(list((val.get(m, {}).get(s) or {}).values())) for m in MEASURES}}
        if s != base:
            both = sorted(keys[s] & keys[base])
            free = [k for k in both if not cap[(s, k)] and not cap[(base, k)]]
            row["matched_items"], row["neither_at_cap"] = len(both), len(free)
            row["at_cap_change"] = compare([(k, cap[(s, k)], cap[(base, k)]) for k in both], kind="binary")
            row["paired"], row["paired_neither_at_cap"] = {}, {}
            for m in MEASURES:
                a, b = val.get(m, {}).get(s) or {}, val.get(m, {}).get(base) or {}
                for name, ks in (("paired", both), ("paired_neither_at_cap", free)):
                    ks2 = [k for k in ks if k in a and k in b]
                    c = compare([(k, a[k], b[k]) for k in ks2], kind="numeric") if ks2 else {"units": 0}
                    row[name][m] = {"items": len(ks2), "system": mean([a[k] for k in ks2]), "baseline": mean([b[k] for k in ks2]), "mean_change": c.get("mean_change"),
                                    "interval95": c.get("interval95"), "items_higher": c.get("units_worse"), "items_lower": c.get("units_better"), "p_sign": c.get("p_sign")}
        out["systems"][s] = row
    return out


def main(argv):
    if len(argv) < 5:
        print(__doc__, file=sys.stderr); return 2
    out, manifest, observations, base, systems = argv[0], argv[1], argv[2], argv[3], argv[4:]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    try:
        from stit.paired import compare
    except Exception as e:
        print(f"STIT is not importable ({e}): set PYTHONPATH to its src directory", file=sys.stderr); return 3
    cap, val, known = load(manifest, observations)
    missing = [s for s in [base] + systems if s not in known]
    if missing or len(set([base] + systems)) != len(systems) + 1:
        raise SystemExit(f"systems not in the manifest, or given twice: {missing or systems}")
    res = {"schema": "upb-stit-stop-summary/1", "measures": "stit.genaudio / stit.acoustic (energy estimates)", "statistic": "stit.paired.compare (sign test over items; t interval of the mean change)",
           **summarise(cap, val, base, systems, compare)}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for s, r in res["systems"].items():
        m = r["mean"]
        line = f"{s:14} items {r['items']:4} at cap {r['at_cap']:3}  duration {m['duration_s']}  active {m['active_s_est']}  s/phone {m['sec_per_phone']}  lead {m['lead_s_est']}  trail {m['trail_s_est']}"
        if s != base:
            t, tf = r["paired"]["trail_s_est"], r["paired_neither_at_cap"]["trail_s_est"]
            line += f" | trail vs {base}: {t['mean_change']:+.3f} {t['interval95']} p {t['p_sign']} (higher in {t['items_higher']}, lower in {t['items_lower']}); neither at cap ({tf['items']}): {tf['mean_change'] if tf['mean_change'] is None else format(tf['mean_change'], '+.3f')} p {tf['p_sign']}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
