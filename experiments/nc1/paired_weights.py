#!/usr/bin/env python3
"""Paired reading of two generations of the SAME items (raw against EMA weights of one checkpoint), from the
per-token identity exports (experiments/r9/next/identity_extract.py). docs/SUPERVISED_TRACK.md section 14.1.

usage: paired_weights.py OUT.json CONTRAST[,CONTRAST...] ARM=RAW.jsonl:EMA.jsonl [...] [--only-files LIST.txt]
  CONTRAST  target|twin[|identity]   as experiments/r9/next/joint_table.py (the outcomes are that tool's).
Tokens are paired by (filename, position j, symbol). Per arm and contrast, five binary outcomes:
  joint         target token judged marked by the probe AND decoded as the identity symbol
  marked        target token judged marked by the probe (the probe alone: "judged as the marked segment")
  identity      target token decoded as the identity symbol (the decode alone; read on every decoded target token)
  twin_marked   twin token judged marked (the false alarm)
  twin_kept     twin token decoded as the twin
For each: the count on both sides over the PAIRED tokens, the discordant counts (first only / second only), the
exact two-sided McNemar p; tokens present on one side only are counted, not tested (a token that one side failed
to decode or score is therefore NOT counted as a failure of that side: the unpaired counts are part of the
reading). Across arms, per contrast and outcome: pooled discordant counts with their p, and the sign pattern of
the arms (tokens of one utterance, and the arms of one panel, are not independent: the pooled p is as the
pre-registration defines it, not a corrected one). Nothing is decided here: the rules are in the pre-registration.
Exit status: 0; 4 when an arm has NO paired token for a contrast (the pair is unusable: wrong files or an empty
side) — the output is still written; 6 when the output exists; a duplicated token or arm name is an error."""
import json
import os
import sys
from math import comb

OUTCOMES = ("joint", "marked", "identity", "twin_marked", "twin_kept")


def _mcnemar_local(b, c):
    """Two-sided exact McNemar p for discordant counts b, c (binomial, p = 1/2). 1.0 when there is no discordance."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


try:        # the statistic is STIT's (stit.recurrence.mcnemar_exact); the local copy only serves a machine without STIT on the path
    from stit.recurrence import mcnemar_exact
    MCNEMAR = "stit.recurrence.mcnemar_exact"
except Exception:
    mcnemar_exact, MCNEMAR = _mcnemar_local, "local copy of stit.recurrence.mcnemar_exact"


def sign_p(pos, neg):
    """Two-sided sign test over arms that moved (ties dropped)."""
    return mcnemar_exact(pos, neg)


def dec(r):
    return "deleted" if r.get("decode_op") == "del" else str(r.get("decode_symbol"))


def outcomes(rows, target, twin, ident):
    """{(filename, j, role): {outcome: bool}} for the tokens the joint table reads (decode present)."""
    pair = f"{target}|{twin}"
    out = {}
    for r in rows:
        if r.get("decode_op") is None:
            continue
        s = str(r.get("sym", "")).replace("ː", "")
        if s not in (target, twin):
            continue
        if r.get("filename") is None or r.get("j") is None:
            raise SystemExit(f"a token of {s!r} has no filename or position: {r}")
        key = (str(r["filename"]), r["j"], s)
        if key in out:
            raise SystemExit(f"token {key} occurs twice in one export (several seeds or conditions in one file?)")
        score = (r.get("scores") or {}).get(pair)
        if s == target:
            o = {"identity": dec(r) == ident}
            if score is not None:
                o.update(marked=score > 0, joint=score > 0 and dec(r) == ident)
        else:
            o = {"twin_kept": dec(r) == twin}
            if score is not None:
                o["twin_marked"] = score > 0
        out[key] = o
    return out


def compare(a, b):
    """Paired counts of two outcome maps -> {outcome: {...}}."""
    res = {}
    for o in OUTCOMES:
        ka = {k for k, v in a.items() if o in v}
        kb = {k for k, v in b.items() if o in v}
        both = ka & kb
        only_a = sum(a[k][o] and not b[k][o] for k in both)
        only_b = sum(b[k][o] and not a[k][o] for k in both)
        res[o] = {"paired": len(both), "first": sum(a[k][o] for k in both), "second": sum(b[k][o] for k in both), "first_only": only_a, "second_only": only_b,
                  "p": mcnemar_exact(only_a, only_b), "unpaired_first": len(ka - kb), "unpaired_second": len(kb - ka)}
    return res


def load(path, only):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    return rows if only is None else [r for r in rows if str(r.get("filename")) in only]


def main(argv):
    only = None
    if "--only-files" in argv:
        i = argv.index("--only-files"); only = {x.strip() for x in open(argv[i + 1], encoding="utf-8") if x.strip()}; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    out, contrasts = argv[0], [c.split("|") for c in argv[1].split(",")]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    res = {"schema": "upb-paired-weights/2", "mcnemar": MCNEMAR, "only_files": None if only is None else len(only), "arms": {}, "across_arms": {}}
    unusable = []
    for spec in argv[2:]:
        name, files = spec.split("=", 1)
        first, second = files.split(":", 1)
        if name in res["arms"]:
            raise SystemExit(f"arm {name} given twice")
        ra, rb = load(first, only), load(second, only)
        res["arms"][name] = {}
        for c in contrasts:
            target, twin, ident = c[0], c[1], (c[2] if len(c) > 2 else c[1])
            r = res["arms"][name]["|".join(c)] = compare(outcomes(ra, target, twin, ident), outcomes(rb, target, twin, ident))
            for o in OUTCOMES:
                v = r[o]
                if o in ("joint", "twin_kept") and not v["paired"]:
                    unusable.append(f"{name} {target}|{twin} {o}")
                    print(f"{name:12} {target}|{twin:3} {o:12} NO PAIRED TOKEN (first side {v['unpaired_first']}, second side {v['unpaired_second']})")
                if v["paired"]:
                    print(f"{name:12} {target}|{twin:3} {o:12} paired {v['paired']:4}  first {v['first']:4}  second {v['second']:4}  discordant {v['first_only']:3} / {v['second_only']:3}  p {v['p']:.4f}"
                          + (f"  unpaired {v['unpaired_first']} / {v['unpaired_second']}" if v["unpaired_first"] or v["unpaired_second"] else ""))
    for c in contrasts:
        cn = "|".join(c); res["across_arms"][cn] = {}
        for o in OUTCOMES:
            vs = [a[cn][o] for a in res["arms"].values() if a[cn][o]["paired"]]
            if not vs:
                continue
            b, cc = sum(v["first_only"] for v in vs), sum(v["second_only"] for v in vs)
            up, down = sum(v["second"] > v["first"] for v in vs), sum(v["second"] < v["first"] for v in vs)
            res["across_arms"][cn][o] = {"arms": len(vs), "all_arms_second_higher": up == len(vs), "all_arms_second_lower": down == len(vs), "pooled_first_only": b, "pooled_second_only": cc, "pooled_p": mcnemar_exact(b, cc), "arms_second_higher": up, "arms_second_lower": down, "sign_p": sign_p(up, down)}
            print(f"ACROSS {len(vs)} arms {cn:8} {o:12} pooled discordant {b} / {cc}  p {mcnemar_exact(b, cc):.4f}  second higher in {up}, lower in {down}  sign p {sign_p(up, down):.4f}")
    res["unusable_pairs"] = unusable
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return 4 if unusable else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
