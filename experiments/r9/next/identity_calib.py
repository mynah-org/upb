#!/usr/bin/env python3
"""A calibrated two-class identity rule on the phone recogniser's posteriors (pure reading of identity_extract.py
outputs; no model). It replaces "the greedy decode says X" by a rule with a measured error on REAL speech.

Feature of a token: log(max posterior over the POSITIVE symbols) - log(max posterior over the NEGATIVE symbols) in
the token's window (a symbol missing from the file is below the extraction floor and is given the floor).
Speakers are split in two halves by a fixed hash of the speaker id: the threshold (maximum of sensitivity +
specificity) is chosen on one half, AUC and balanced accuracy are read on the other. Gate (same as voicing.py):
at least 20 tokens of each class in each half, AUC >= 0.90 and balanced accuracy >= 0.85 on the report half.
Status validated | rejected | not_tested. A rejected rule is never applied.

  calibrate OUT.json NAME POS_SYMBOLS NEG_SYMBOLS POS_TOKENS NEG_TOKENS PANEL.jsonl[,PANEL...] REAL.jsonl[+REAL...]
      POS_SYMBOLS / NEG_SYMBOLS  recogniser symbols, comma-separated (e.g. q and k; z and s)
      POS_TOKENS / NEG_TOKENS    expected segments whose real tokens are the two classes (e.g. q and k; z,zˤ and s,sˤ);
                                 with several, the gate is also read per listed pair position-wise (z|s, zˤ|sˤ)
      PANEL                      panel manifests giving filename -> speaker
  apply OUT.json CAL.json SEGMENT[,SEGMENT...] NAME=FILE[+FILE] [...] [--only-files LIST]
      share of each SEGMENT's tokens judged POSITIVE, per system (and the real rows if given as a system).
  --one-vs-rest    (both commands) the positive symbol's posterior against the best of every other symbol in the window
                   (a two-class rule cannot see a third sound: a q realised as p passed "q rather than k").
  --feature NAME   (both commands) use the scalar field NAME of the rows (e.g. hf_share_db written by acoustic_audit.py;
                   -NAME for the opposite sign) instead of the posterior ratio; POS / NEG symbols are then only labels.
A token present in several REAL files (the same recording in two panels) is used once."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

MIN_PER_HALF, AUC_GATE, BA_GATE = 20, 0.90, 0.85


def sym(r):
    return str(r.get("sym", "")).replace("ː", "")


NO_EVIDENCE = -1e9      # feature of a token whose positive symbol is below the extraction floor (corrected 2026-12-12:
                        # such a token used to get 0.0 and passed any threshold below zero)
ONE_VS_REST = False     # --one-vs-rest: the positive symbol against every other symbol of the window
FEATURE = None          # --feature NAME (or -NAME for the opposite sign): a scalar field of the rows instead of the posterior ratio


def feature(r, pos, neg):
    if FEATURE:
        v = r.get(FEATURE.lstrip("-"))
        return None if v is None else (-float(v) if FEATURE.startswith("-") else float(v))
    mp = r.get("max_post")
    if not isinstance(mp, dict):
        return None
    floor = float(r.get("max_post_floor") or 0.001)
    p = max([float(mp.get(s, 0.0)) for s in pos] + [0.0])
    if p < floor:
        return NO_EVIDENCE                 # the positive symbol is absent from the window (deleted, or another sound): never positive
    if ONE_VS_REST:                        # against the best of EVERY other symbol in the window, not only the named twin
        n = max([float(v) for k, v in mp.items() if k not in pos] + [floor])
    else:
        n = max([float(mp.get(s, 0.0)) for s in neg] + [floor])
    return math.log(p) - math.log(n)


def half(speaker: str) -> int:
    return int(hashlib.sha256(("identity-calib:" + speaker).encode()).hexdigest(), 16) % 2


def auc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def best_threshold(pos, neg):
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def load(spec):
    seen, rows = set(), []
    for f in spec.split("+"):
        for x in open(f, encoding="utf-8"):
            if x.strip():
                r = json.loads(x); k = (r.get("filename"), r.get("j"))
                if k not in seen:
                    seen.add(k); rows.append(r)
    return rows


def calibrate(a):
    out, name, pos, neg, ptok, ntok, panels, real = a[0], a[1], a[2].split(","), a[3].split(","), a[4].split(","), a[5].split(","), a[6].split(","), a[7]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    spk = {}
    for p in panels:
        for x in open(p, encoding="utf-8"):
            if x.strip():
                r = json.loads(x); spk[str(r["filename"])] = str(r.get("speaker"))
    rows = [r for r in load(real) if r.get("condition") == "original" or r.get("role") == "reference"]
    data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
    per = {}
    unknown = 0
    for r in rows:
        s = sym(r)
        cls = "pos" if s in ptok else "neg" if s in ntok else None
        v = feature(r, pos, neg)
        if cls is None or v is None:
            continue
        sp = spk.get(str(r.get("filename")))
        if sp is None or sp == "None":
            unknown += 1; continue
        h = half(sp)
        data[h][cls].append(v); per.setdefault(s, {0: [], 1: []})[h].append(v)
    fit, rep = data[0], data[1]
    res = {"schema": "upb-identity-calibration/2", "name": name, "feature": FEATURE or ("log posterior, one against the rest" if ONE_VS_REST else "log posterior ratio"), "positive_symbols": pos, "negative_symbols": neg, "positive_tokens": ptok, "negative_tokens": ntok,
           "tokens": {"fit": {k: len(v) for k, v in fit.items()}, "report": {k: len(v) for k, v in rep.items()}}, "tokens_without_speaker": unknown,
           "limits": "real recordings only (no codec condition); greedy posteriors of one recogniser; threshold fitted on one half of the speakers, rates read on the other"}
    reasons = []
    if min(len(fit["pos"]), len(fit["neg"]), len(rep["pos"]), len(rep["neg"])) < MIN_PER_HALF:
        res.update({"status": "not_tested", "reasons": ["fewer than 20 tokens of a class in a half"]})
    else:
        t = best_threshold(fit["pos"], fit["neg"])
        sens = sum(v >= t for v in rep["pos"]) / len(rep["pos"]); spec = sum(v < t for v in rep["neg"]) / len(rep["neg"])
        A = auc(rep["pos"], rep["neg"])
        res.update({"threshold": t, "auc": round(A, 4), "positive_judged_positive": round(sens, 4), "negative_judged_negative": round(spec, 4), "balanced_accuracy": round((sens + spec) / 2, 4)})
        if A < AUC_GATE or (sens + spec) / 2 < BA_GATE:
            reasons.append(f"AUC {A:.3f}, balanced accuracy {(sens + spec) / 2:.3f}")
        res["per_token_report_half"] = {s: {"n": len(v[1]), "judged_positive": round(sum(x >= t for x in v[1]) / len(v[1]), 4) if v[1] else None} for s, v in sorted(per.items())}
        for i in range(min(len(ptok), len(ntok))):                  # position-wise pairs (z|s, zˤ|sˤ): each must pass with enough tokens
            pp, nn = per.get(ptok[i], {1: []})[1], per.get(ntok[i], {1: []})[1]
            if len(pp) >= MIN_PER_HALF and len(nn) >= MIN_PER_HALF:
                ba = (sum(x >= t for x in pp) / len(pp) + sum(x < t for x in nn) / len(nn)) / 2
                res.setdefault("pairs", {})[f"{ptok[i]}|{ntok[i]}"] = {"auc": round(auc(pp, nn), 4), "balanced_accuracy": round(ba, 4), "n": [len(pp), len(nn)]}
                if auc(pp, nn) < AUC_GATE or ba < BA_GATE:
                    reasons.append(f"{ptok[i]}|{ntok[i]}: AUC {auc(pp, nn):.3f}, balanced accuracy {ba:.3f}")
            else:
                res.setdefault("pairs", {})[f"{ptok[i]}|{ntok[i]}"] = {"status": "not_tested", "n": [len(pp), len(nn)]}
        res.update({"status": "rejected" if reasons else "validated", "reasons": reasons})
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def apply(a):
    only = None
    if "--only-files" in a:
        i = a.index("--only-files"); only = {x.strip() for x in open(a[i + 1], encoding="utf-8") if x.strip()}; a = a[:i] + a[i + 2:]
    out, cal, segs = a[0], json.load(open(a[1], encoding="utf-8")), a[2].split(",")
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    res = {"schema": "upb-identity-apply/1", "calibration": cal["name"], "calibration_status": cal["status"], "systems": {}}
    if (cal.get("feature") or "log posterior ratio") != (FEATURE or ("log posterior, one against the rest" if ONE_VS_REST else "log posterior ratio")) or cal.get("schema") != "upb-identity-calibration/2":
        print("the calibration was made with another feature", file=sys.stderr); return 3
    if cal["status"] != "validated":
        res["status"] = "INCONCLUSIVE"; json.dump(res, open(out, "w"), indent=1); print("calibration not validated: INCONCLUSIVE"); return 4
    t, pos, neg = cal["threshold"], cal["positive_symbols"], cal["negative_symbols"]
    for spec in a[3:]:
        name, files = spec.split("=", 1)
        rows = load(files)
        if only is not None:
            rows = [r for r in rows if str(r.get("filename")) in only]
        res["systems"][name] = {}
        for s in segs:
            toks = [(feature(r, pos, neg), [v for k, v in (r.get("scores") or {}).items() if k.startswith(s + "|")]) for r in rows if sym(r) == s]
            n_all = len(toks); toks = [x for x in toks if x[0] is not None]
            j = sum(x[0] >= t for x in toks)
            scored = [x for x in toks if x[1]]                       # tokens the pair probe of this segment scored (its first pair)
            marked = sum(x[1][0] > 0 for x in scored); both = sum(x[1][0] > 0 and x[0] >= t for x in scored)
            res["systems"][name][s] = {"tokens": n_all, "read": len(toks), "judged_positive": j, "share": round(j / len(toks), 4) if toks else None,
                                       "probe_scored": len(scored), "probe_marked": marked, "marked_and_judged_positive": both}
            print(f"{name:22} {s:3} read {len(toks):4}/{n_all:4} judged {'/'.join(pos)}: {j:4} ({(j / len(toks) if toks else float('nan')):.2f})  probe marked {marked}/{len(scored)}  both {both}")
    res["status"] = "COMPLETE"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


def main(argv):
    global FEATURE
    global ONE_VS_REST
    if "--one-vs-rest" in argv:
        ONE_VS_REST = True; argv = [x for x in argv if x != "--one-vs-rest"]
    if "--feature" in argv:
        i = argv.index("--feature"); FEATURE = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 2 or argv[0] not in ("calibrate", "apply"):
        print(__doc__, file=sys.stderr); return 2
    return calibrate(argv[1:]) if argv[0] == "calibrate" else apply(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
