#!/usr/bin/env python3
"""Table of intervened panel readouts against one reference system (pure reading of token exports; CPU).

Every system was generated on the SAME panel rows, prompts, seed and guidance and scored by one scorer, so systems are
compared token by token. Inventory: the tokens of the pair that the probe scored on the REAL recordings in the
reference system's export, restricted to those every other export also holds as a reference token with the same
member. Unit of resampling: the SPEAKER (cluster bootstrap, same draws for every statistic of a member).

Per system and member (marked, plain), all on the inventory:
  rate          share judged marked among the tokens the probe scored for the system
  scored        scored / inventory; `unread` = inventory tokens with no system score (a destroyed token is unread or
                "not marked": the rate alone cannot tell them from a plain twin, so both are printed)
  bounds        the rate with every unread token counted as not marked, and as marked
  vs reference  paired difference of the rate on the tokens both systems scored, with its interval, the bounds of
                the difference when every unread token of either system counts against it and for it, and the
                unread counts on each side

The rate is "judged marked at the expected position" under the intervention: modifier detection, not consonant
identity (ledger NDR-02, NFR-14). An interval containing zero is not evidence of equivalence.

An export whose reference inventory differs from the first one's (an unfinished or partly failed scoring) would
silently shrink the inventory of EVERY system: it is refused (exit 5) unless --common-inventory is given, and then the
sizes per export and the number of tokens dropped are written in the table.
usage: iv_table.py PANEL.jsonl OUT.json PAIR REFERENCE=TOKENS.jsonl NAME=TOKENS.jsonl [...] [--common-inventory]"""
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location("xz2_contrasts", Path(__file__).resolve().parents[1] / "acq" / "xz" / "xz2_contrasts.py")
X = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(X)


def load(path, pair):
    """-> (reference inventory {(filename, j): member}, system scores {(filename, j): float}); as xz2_contrasts.load,
    for a named export file."""
    marked, plain = pair.split("|")
    msyms, psyms = {marked, marked + "ː"}, {plain, plain + "ː"}
    inv, got = {}, {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("rec") != "token" or t.get("status") != "ok" or pair not in (t.get("scores") or {}):
            continue
        key, sym = (t["filename"], t["j"]), str(t["sym"])
        if sym not in msyms | psyms:
            continue
        sc = float(t["scores"][pair])
        if sc != sc:
            raise ValueError(f"{path}: NaN score for {key}")
        if t.get("role") == "reference":
            if key in inv:
                raise ValueError(f"{path}: two reference records for token {key}")
            inv[key] = "marked" if sym in msyms else "plain"
        elif key in got:
            raise ValueError(f"{path}: two system records for token {key}")
        else:
            got[key] = sc
    return inv, got


def table(systems, inv, speaker, reference):
    """systems: {name: {key: score}}; inv: {key: member}; speaker: {filename: speaker}."""
    out = {"reference": reference, "members": {}}
    for member in ("marked", "plain"):
        keys = [k for k, v in inv.items() if v == member and k[0] in speaker]
        by_spk = defaultdict(list)
        for k in keys:
            by_spk[speaker[k[0]]].append(k)
        block = {"inventory": len(keys), "speakers": len(by_spk), "systems": {}}
        out["members"][member] = block
        if not keys:
            continue
        draws = X.resamples(by_spk, f"iv|{member}")
        ref = systems[reference]
        for name, got in systems.items():
            scored = [k for k in keys if k in got]
            r = X.rate(keys, got)
            row = {"rate": None if r is None else round(r, 4), "ci95": X.ci(X.boot(draws, lambda ks, g=got: X.rate(ks, g))),
                   "scored": len(scored), "unread": len(keys) - len(scored),
                   "rate_if_unread_not_marked": round(X.rate(keys, got, False), 4), "rate_if_unread_marked": round(X.rate(keys, got, True), 4)}
            if name != reference:
                common = [k for k in keys if k in got and k in ref]
                cset = set(common)

                def d(ks, g=got, c=cset):
                    ks = [k for k in ks if k in c]
                    return None if not ks else X.rate(ks, g) - X.rate(ks, ref)
                bs = X.boot(draws, d)
                lo = X.rate(keys, got, False) - X.rate(keys, ref, True)      # every unread token against the difference, and for it
                hi = X.rate(keys, got, True) - X.rate(keys, ref, False)
                row["vs_reference"] = {"common_tokens": len(common), "diff": None if not common else round(d(common), 4), "ci95": X.ci(bs),
                                       "undefined_draws": sum(v is None for v in bs), "diff_bounds_with_unread": [round(lo, 4), round(hi, 4)],
                                       "unread_here_only": sum(k in ref and k not in got for k in keys), "unread_in_reference_only": sum(k in got and k not in ref for k in keys),
                                       "unread_change": row["unread"] - (len(keys) - sum(k in ref for k in keys))}
            block["systems"][name] = row
    return out


def main(argv):
    if len(argv) < 5:
        print(__doc__, file=sys.stderr); return 2
    common = "--common-inventory" in argv
    argv = [a for a in argv if a != "--common-inventory"]
    panel, out_p, pair = argv[:3]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    speaker = {r["filename"]: r["speaker"] for r in (json.loads(x) for x in open(panel, encoding="utf-8") if x.strip())}
    systems, inv, order, sizes, union = {}, None, [], {}, {}
    for spec in argv[3:]:
        name, path = spec.split("=", 1)
        if name in systems:
            print(f"system {name} given twice", file=sys.stderr); return 2
        i, got = load(path, pair)
        sizes[name] = len(i); union.update(i)
        if inv is not None and i != first:
            print(f"{'NOTE' if common else 'REFUSED'}: the reference inventory of {name} ({len(i)} tokens) differs from the first export's ({len(first)})", file=sys.stderr)
            if not common:
                return 5
        if inv is None:
            first = i
        inv = i if inv is None else {k: v for k, v in inv.items() if i.get(k) == v}
        systems[name] = got; order.append(name)
    if not any(k[0] in speaker for k in inv):
        print("no token of the pair is common to every export and the panel", file=sys.stderr); return 4
    outside = sorted({k[0] for k in inv if k[0] not in speaker})
    if outside:
        print(f"NOTE: {len(outside)} recordings of the exports are not rows of the panel and are in no rate, e.g. {outside[:3]}", file=sys.stderr)
    res = {"schema": "upb-iv-table/1", "pair": pair, "panel": panel, "draws": X.DRAWS, "unit": "speaker", "recordings_outside_the_panel": len(outside),
           "reference_inventory_per_export": sizes, "tokens_dropped_from_the_inventory": len(union) - len(inv),
           "reading": "judged marked at the expected position under the intervention; not consonant identity", **table(systems, inv, speaker, order[0])}
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for member, b in res["members"].items():
        print(f"\n== {pair} {member}: {b['inventory']} tokens, {b['speakers']} speakers")
        for name, r in b["systems"].items():
            v = r.get("vs_reference")
            print(f"  {name:34} rate {X.fmt(r['rate'])} {r['ci95']}  scored {r['scored']}/{b['inventory']} unread {r['unread']}  bounds [{r['rate_if_unread_not_marked']:.3f}, {r['rate_if_unread_marked']:.3f}]"
                  + (f"  vs {res['reference']}: {X.fmt(v['diff'])} {v['ci95']} (n {v['common_tokens']}, unread {v['unread_change']:+d}, bounds {v['diff_bounds_with_unread']})" if v else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
