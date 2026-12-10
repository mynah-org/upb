#!/usr/bin/env python3
"""Held-out-segment readout of the composition stages, from run_xz_eval.sh directories (per-token probe export).

Per system and probed pair: recall on the marked phone AND false alarm on the plain twin (rate judged marked), token
and sentence counts, 95 % interval by bootstrap over sentences. A pair whose pooled probe cell is not `validated` in
the system's kab_probe.json is printed INCONCLUSIVE without a rate (an unvalidated cell is never a model verdict).
`--against REF`: paired differences (system minus REF) of recall and of false alarm over the sentences both systems
hold, bootstrap over those sentences. An interval that contains 0 is not equivalence.

usage: xz_table.py [--pairs 'zˤ|z,sˤ|s'] [--against LABEL] [--json OUT.json] LABEL=DIR [LABEL=DIR ...]"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

B = 2000


def load(d: str) -> tuple[dict, dict]:
    """({pair: {member: {filename: [judged, ...]}}}, {pair: calibration status of the pooled cell})."""
    toks: dict = defaultdict(lambda: {"marked": defaultdict(list), "plain": defaultdict(list)})
    for line in open(f"{d}/kab_tokens.jsonl", encoding="utf-8"):
        if line.strip():
            t = json.loads(line)
            toks[t["pair"]][t["member"]][t["filename"]].append(1.0 if t["judged_marked"] else 0.0)
    cal = {}
    for c in json.load(open(f"{d}/kab_probe.json", encoding="utf-8"))["cells"].values():
        if c["position"] == "*" and c["novelty"] == "all":
            cal.setdefault(c["pair"], set()).add(c["calibration"])
    return toks, {p: ("validated" if s == {"validated"} else "/".join(sorted(s))) for p, s in cal.items()}


def rate(by_item: dict, items: list[str]) -> float | None:
    vals = [v for f in items for v in by_item.get(f, [])]
    return sum(vals) / len(vals) if vals else None


def interval(fn, items: list[str], seed: int = 20261210) -> tuple[float, float] | None:
    rng, out = random.Random(seed), []
    for _ in range(B):
        v = fn([items[rng.randrange(len(items))] for _ in items])
        if v is not None:
            out.append(v)
    if len(out) < B // 2:
        return None
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def cell(by_item: dict) -> dict:
    items = sorted(by_item)
    r = rate(by_item, items)
    return {"rate": r, "ci95": interval(lambda s: rate(by_item, s), items) if items else None, "tokens": sum(len(v) for v in by_item.values()), "items": len(items)}


def paired(a: dict, b: dict) -> dict | None:
    items = sorted(set(a) & set(b))
    if not items:
        return None
    diff = lambda s: None if rate(a, s) is None or rate(b, s) is None else rate(a, s) - rate(b, s)  # noqa: E731
    return {"diff": diff(items), "ci95": interval(diff, items), "items": len(items)}


def fmt(c: dict | None) -> str:
    if not c or c.get("rate", c.get("diff")) is None:
        return "n/a"
    v = c.get("rate", c.get("diff"))
    ci = c.get("ci95")
    sign = "+" if "diff" in c else ""
    return f"{v:{sign}.3f}" + (f" [{ci[0]:{sign}.3f}, {ci[1]:{sign}.3f}]" if ci else "") + (f" n={c['tokens']}/{c['items']}" if "tokens" in c else f" items={c['items']}")


def main(argv: list[str]) -> int:
    pairs, against, out_json, systems = ["zˤ|z", "sˤ|s", "tˤ|t", "q|k", "ðˤ|ð"], None, None, []
    it = iter(argv)
    for a in it:
        if a == "--pairs":
            pairs = next(it).split(",")
        elif a == "--against":
            against = next(it)
        elif a == "--json":
            out_json = next(it)
        else:
            systems.append(a.split("=", 1))
    data = {lab: load(d) for lab, d in systems}
    if against and against not in data:
        print(f"reference {against} is not among the systems", file=sys.stderr)
        return 2
    res: dict = {"schema": "upb-xz-table/1", "pairs": pairs, "against": against, "systems": {}}
    for lab, (toks, cal) in data.items():
        res["systems"][lab] = {}
        for p in pairs:
            status = cal.get(p, "absent")
            if status != "validated":
                res["systems"][lab][p] = {"verdict": "INCONCLUSIVE", "calibration": status}
                print(f"{lab:22s} {p:6s} INCONCLUSIVE (probe cell {status})")
                continue
            row = {"calibration": status, "recall": cell(toks[p]["marked"]), "false_alarm": cell(toks[p]["plain"])}
            line = f"{lab:22s} {p:6s} recall {fmt(row['recall'])}   twin FA {fmt(row['false_alarm'])}"
            if against and lab != against and data[against][1].get(p) == "validated":
                ref = data[against][0]
                row["recall_minus_ref"], row["fa_minus_ref"] = paired(toks[p]["marked"], ref[p]["marked"]), paired(toks[p]["plain"], ref[p]["plain"])
                line += f"   vs {against}: recall {fmt(row['recall_minus_ref'])}  FA {fmt(row['fa_minus_ref'])}"
            res["systems"][lab][p] = row
            print(line)
    if out_json:
        json.dump(res, open(out_json, "w"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
