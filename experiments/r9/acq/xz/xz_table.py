#!/usr/bin/env python3
"""Held-out-segment readout of the composition stages, from run_xz_eval.sh directories (per-token probe export).

Per system and probed pair: recall on the marked phone AND false alarm on the plain twin (rate judged marked), token
and sentence counts, 95 % interval by bootstrap over sentences. A pair whose pooled probe cell is not `validated` in
the system's kab_probe.json is printed INCONCLUSIVE without a rate (an unvalidated cell is never a model verdict).
When the export holds the real recordings of the panel sentences, the probe's rates on them are printed beside each
system (ceiling of recall and floor of false alarm of this probe on these sentences).
`--against REF`: paired differences (system minus REF) of recall and of false alarm over the sentences both systems
hold, bootstrap over those sentences. An interval that contains 0 is not equivalence.
Generated files the scorer could not align or map carry no token: they are counted per system (`files_not_scored`)
and printed, because every rate is then a rate over the surviving sentences.

Coverage and missing-sample sensitivity (owner instruction 2026-12-10, for every phonetic readout). The export
holds the real recordings of the same sentences: the token positions the probe scored on REAL speech are the expected
inventory of each pair. Per system and member: `coverage` = scored / expected tokens (a token is missing when its
generated file could not be aligned or mapped, or the token could not be located); the rate on the scored tokens;
and two conservative bounds that count every missing token against the system (recall: missing = miss; false alarm:
missing = false alarm) and for it. With `--against REF` the paired difference on common scored sentences is printed
with two bounds over ONE shared inventory (every position scored on the real recordings or on either system, so
that both rates have the same denominator): first every missing token counted AGAINST the system (recall: system
misses, reference hits; false alarm: system false alarms, reference does not), then every missing token counted FOR
it. For recall the first number is therefore the lower one, for false alarm the HIGHER one (lower is better). A
conclusion that changes sign between the bounds is not robust to the unscored samples. Not available, and printed as
such: earlier-schema exports (no token positions), an export without scored real recordings (the expected inventory
is then unknown: coverage is never computed against the model's own tokens), a scored token without a position or a
position scored twice. Limit, stated: a token the probe could not score on the real recording either (text the scorer
cannot map, a flagged token) is in no inventory; the reference recordings' unscored files and tokens are counted and
printed (`reference_not_scored`).

usage: xz_table.py [--pairs 'zˤ|z,sˤ|s'] [--against LABEL] [--json OUT.json] LABEL=DIR [LABEL=DIR ...]"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

B = 2000


def load(d: str) -> tuple[dict, dict, dict]:
    """(generated tokens {pair: {member: {filename: [judged, ...]}}}, the same for the REAL reference recordings of
    the panel when the export holds them, {pair: calibration status of the pooled cell}). Both token-export schemas
    of the scorer are read, as in v3/split_table.py: only scored tokens count (status ok / flags present)."""
    new = lambda: defaultdict(lambda: {"marked": defaultdict(list), "plain": defaultdict(list)})  # noqa: E731
    toks, real = new(), new()
    not_scored: dict = {}
    ref_not_scored: dict = {}
    pos: dict = defaultdict(lambda: {"marked": {"model": {}, "real": {}, "bad": 0}, "plain": {"model": {}, "real": {}, "bad": 0}})   # pair -> member -> {(file, position): judged}
    for line in open(f"{d}/kab_tokens.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        t = json.loads(line)
        dst = real if t.get("role") == "reference" else toks
        if "rec" not in t and "member" in t:                # schema before 2026-12-10: one record per (token, pair)
            if t.get("judged_marked") is not None and t.get("flags", "present") == "present":
                dst[t["pair"]][t["member"]][t["filename"]].append(1.0 if t["judged_marked"] else 0.0)
            continue
        if t.get("rec") in ("file", "token") and t.get("status") != "ok":
            where = ref_not_scored if t.get("role") == "reference" else not_scored
            key = str(t.get("status")) if t["rec"] == "file" else f"token:{t.get('status')}"
            if t["rec"] == "file" or t.get("role") == "reference":      # generated tokens without a score are the `missing` of the coverage
                where[key] = where.get(key, 0) + 1
        if t.get("rec") != "token" or t.get("status") != "ok":
            continue
        sym = t["sym"].replace("ː", "")
        for pair, score in (t.get("scores") or {}).items():
            marked, plain = pair.split("|")
            if sym in (marked, plain):
                member = "marked" if sym == marked else "plain"
                dst[pair][member][t["filename"]].append(1.0 if score > 0 else 0.0)
                side = pos[pair][member]["real" if dst is real else "model"]
                if "j" not in t or (t["filename"], t["j"]) in side:     # no position / the same position twice: no inventory can be built
                    pos[pair][member]["bad"] += 1
                else:
                    side[(t["filename"], t["j"])] = 1.0 if score > 0 else 0.0
    cal = {}
    for c in json.load(open(f"{d}/kab_probe.json", encoding="utf-8"))["cells"].values():
        if c["position"] == "*" and c["novelty"] == "all":
            cal.setdefault(c["pair"], set()).add(c["calibration"])
    load.not_scored[d] = not_scored
    load.ref_not_scored[d] = ref_not_scored
    load.positions[d] = pos
    return toks, real, {p: ("validated" if s == {"validated"} else "/".join(sorted(s))) for p, s in cal.items()}


load.not_scored, load.ref_not_scored, load.positions = {}, {}, {}


def coverage(pos_member: dict, universe: set | None = None) -> dict | None:
    """Scored / expected tokens of one member and the conservative bounds of its rate. Expected = positions the probe
    scored on the real recordings (plus any position scored only on the model), or `universe` when given (the shared
    inventory of a paired comparison). None when no inventory can be built: no scored real recording (the model's own
    tokens are never their own expectation), or a scored token without a usable position."""
    model, real = pos_member["model"], pos_member["real"]
    if not real or pos_member.get("bad"):
        return None
    expected_set = set(universe) if universe is not None else set(real) | set(model)
    if not set(model) <= expected_set:
        return None
    expected = len(expected_set)
    missing = expected - len(model)
    hits = sum(model.values())
    return {"scored": len(model), "expected": expected, "missing": missing, "coverage": len(model) / expected if expected else None,
            "rate_if_missing_judged_plain": hits / expected if expected else None, "rate_if_missing_judged_marked": (hits + missing) / expected if expected else None}


def bounds(row: dict) -> str:
    cr, cf = row.get("recall_coverage"), row.get("fa_coverage")
    if not cr or not cf:
        return "   coverage: not available (no token positions, or no scored real recordings, in this export)"
    return (f"   coverage marked {cr['scored']}/{cr['expected']} plain {cf['scored']}/{cf['expected']}; "
            f"recall if missing = miss {cr['rate_if_missing_judged_plain']:.3f}, FA if missing = false alarm {cf['rate_if_missing_judged_marked']:.3f}")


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
    res: dict = {"schema": "upb-xz-table/2", "pairs": pairs, "against": against, "systems": {}}
    order = ([against] if against else []) + [k for k in data if k != against]      # the reference first: its bounds are needed by the others
    for lab in order:
        toks, real, cal = data[lab]
        ns = load.not_scored.get(dict(systems)[lab]) or {}
        rns = load.ref_not_scored.get(dict(systems)[lab]) or {}
        res["systems"][lab] = {"files_not_scored": ns, "reference_not_scored": rns}
        if rns:                                                 # not in the expected inventory: neither a miss nor a hit of any system
            print(f"{lab:22s} real recordings the probe could not score (in NO expected inventory): {rns}")
        if ns:                                                  # their tokens are in no rate below: the model's worst sentences are missing from it
            print(f"{lab:22s} files the scorer could not score (their tokens are in NO rate): {ns}")
        for p in pairs:
            status = cal.get(p, "absent")
            if status != "validated":
                res["systems"][lab][p] = {"verdict": "INCONCLUSIVE", "calibration": status}
                print(f"{lab:22s} {p:6s} INCONCLUSIVE (probe cell {status})")
                continue
            row = {"calibration": status, "recall": cell(toks[p]["marked"]), "false_alarm": cell(toks[p]["plain"])}
            P = load.positions.get(dict(systems)[lab]) or {}
            row["recall_coverage"] = coverage(P[p]["marked"]) if p in P else None
            row["fa_coverage"] = coverage(P[p]["plain"]) if p in P else None
            line = f"{lab:22s} {p:6s} recall {fmt(row['recall'])}   twin FA {fmt(row['false_alarm'])}" + bounds(row)
            if real[p]["marked"] or real[p]["plain"]:           # the probe on the real recordings of the same sentences: its ceiling and floor here
                row["real_recall"], row["real_false_alarm"] = cell(real[p]["marked"]), cell(real[p]["plain"])
                line += f"   [real speech: recall {fmt(row['real_recall'])}, FA {fmt(row['real_false_alarm'])}]"
            if against and lab != against and data[against][2].get(p) == "validated":
                ref = data[against][0]
                row["recall_minus_ref"], row["fa_minus_ref"] = paired(toks[p]["marked"], ref[p]["marked"]), paired(toks[p]["plain"], ref[p]["plain"])
                line += f"   vs {against} (common scored sentences): recall {fmt(row['recall_minus_ref'])}  FA {fmt(row['fa_minus_ref'])}"
                PR = load.positions.get(dict(systems)[against]) or {}
                if p in P and p in PR:
                    shared = {m: set(P[p][m]["real"]) | set(P[p][m]["model"]) | set(PR[p][m]["real"]) | set(PR[p][m]["model"]) for m in ("marked", "plain")}
                    a, b = coverage(P[p]["marked"], shared["marked"]), coverage(PR[p]["marked"], shared["marked"])
                    fa, fb = coverage(P[p]["plain"], shared["plain"]), coverage(PR[p]["plain"], shared["plain"])
                    if a and b and fa and fb:
                        # [missing against the system, missing for the system]; one inventory, so one denominator
                        row["recall_minus_ref_sensitivity"] = [a["rate_if_missing_judged_plain"] - b["rate_if_missing_judged_marked"], a["rate_if_missing_judged_marked"] - b["rate_if_missing_judged_plain"]]
                        row["fa_minus_ref_sensitivity"] = [fa["rate_if_missing_judged_marked"] - fb["rate_if_missing_judged_plain"], fa["rate_if_missing_judged_plain"] - fb["rate_if_missing_judged_marked"]]
                        row["sensitivity_order"] = ["missing_against_system", "missing_for_system"]
                        row["sensitivity_inventory"] = {"marked": len(shared["marked"]), "plain": len(shared["plain"])}
                        lo, hi = row["recall_minus_ref_sensitivity"]; fagainst, ffor = row["fa_minus_ref_sensitivity"]
                        line += (f"; shared inventory ({len(shared['marked'])} marked / {len(shared['plain'])} plain), missing counted against .. for the system: "
                                 f"recall {lo:+.3f} .. {hi:+.3f}, FA {fagainst:+.3f} .. {ffor:+.3f} (FA: lower is better)")
                    else:
                        line += "; missing-sample sensitivity: not available"
            res["systems"][lab][p] = row
            print(line)
    if out_json:
        json.dump(res, open(out_json, "w"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
