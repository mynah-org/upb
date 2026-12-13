#!/usr/bin/env python3
"""Paired comparison of two recognition readouts of the SAME panel (the campaign's score_recognition.py output,
`recognition.json`): phone error rate per item and generations at the frame cap, per language, with STIT's paired
core (stit.paired.compare: units = sentences, the seeds of one sentence are one unit).

usage: paired_recognition.py OUT.json NAME=CANDIDATE.json:BASELINE.json [...] [--boot N=10000]
Per pair and language: items, units, mean change of the per-sentence error (candidate - baseline) with a percentile
bootstrap interval over sentences, the sign test over sentences; the same for the binary "stopped at the frame
cap" with its counts on both sides. Items present on one side only are counted. No margin is declared: the output
is evidence, the verdicts are the pre-registration's (docs/SUPERVISED_TRACK.md sections 11 and 14.1).
STIT must be importable (PYTHONPATH=<stit>/src): there is no local copy of the statistic."""
import json
import os
import sys


def items_of(path):
    d = json.load(open(path, encoding="utf-8"))
    if d.get("status") != "COMPLETE":
        raise SystemExit(f"{path}: status {d.get('status')!r}")
    out = {}
    for i in d["items"]:
        key = (str(i["language"]), str(i["filename"]), i.get("seed"), str(i.get("condition")))
        if key in out:
            raise SystemExit(f"{path}: item {key} twice")
        out[key] = (i["edits"] / i["ref_len"] if i.get("ref_len") else None, bool(i.get("hit_max_frames")))
    return out


def pair(cand, base, compare, boot):
    res = {}
    for lang in sorted({k[0] for k in cand} | {k[0] for k in base}):
        keys = sorted(k for k in set(cand) | set(base) if k[0] == lang)
        both = [k for k in keys if k in cand and k in base]
        per = compare([(k[1], cand[k][0], base[k][0]) for k in both], kind="numeric", interval="boot", boot=boot)
        cap = compare([(k[1], cand[k][1], base[k][1]) for k in both], kind="binary")
        res[lang] = {"items_paired": len(both), "only_candidate": sum(k not in base for k in keys), "only_baseline": sum(k not in cand for k in keys),
                     "per_candidate": _mean([cand[k][0] for k in both]), "per_baseline": _mean([base[k][0] for k in both]), "per": per,
                     "at_cap_candidate": sum(cand[k][1] for k in both), "at_cap_baseline": sum(base[k][1] for k in both), "at_cap": cap}
    return res


def _mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 6) if v else None


def main(argv):
    boot = 10000
    if "--boot" in argv:
        i = argv.index("--boot"); boot = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    try:
        from stit.paired import compare
    except Exception as e:
        print(f"STIT is not importable ({e}): set PYTHONPATH to its src directory", file=sys.stderr); return 3
    out = argv[0]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    res = {"schema": "upb-paired-recognition/1", "statistic": "stit.paired.compare (numeric: percentile bootstrap over sentences; binary: sign test)", "bootstrap": boot,
           "note": "per-item error = edits / reference length, averaged per sentence over its seeds; the corpus-level rate of the readout tables weights by length and can differ", "pairs": {}}
    for spec in argv[1:]:
        name, files = spec.split("=", 1)
        c, b = files.split(":", 1)
        r = res["pairs"][name] = pair(items_of(c), items_of(b), compare, boot)
        for lang, v in r.items():
            p, k = v["per"], v["at_cap"]
            print(f"{name:26} {lang:3} items {v['items_paired']:4} units {p['units']:4}  error {v['per_candidate']:.4f} vs {v['per_baseline']:.4f}  change {p['mean_change']:+.4f} {p.get('interval95')} sign p {p['p_sign']}"
                  f"  | at cap {v['at_cap_candidate']} vs {v['at_cap_baseline']} (sentences worse {k['units_worse']}, better {k['units_better']}, p {k['p_sign']})"
                  + (f"  unpaired {v['only_candidate']} / {v['only_baseline']}" if v["only_candidate"] or v["only_baseline"] else ""))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
