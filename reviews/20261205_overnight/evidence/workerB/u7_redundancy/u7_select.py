"""U7 arm row selection v1 (CPU, deterministic) — shared-core design (co-review 2026-12-04 §4 / V6).
Every arm = the SAME 1.5 h Kabyle core + a 1.5 h replacement half. Only the replacement half differs:
  core  20 Kabyle speakers drawn (salted hash, --core-salt; rotate for a replicate) from P40 = the 40 Kabyle speakers
        with most pool audio; each core speaker contributes ~270 s (rows in salted-hash order)
  R_a   A1 kab-40:    the other 20 speakers of P40                       (A1 = 40 Kabyle speakers)
  R_b   A2 kab+ar-40: the 20 vowelled-Arabic speakers with most audio     (A2 = 20 Kabyle + 20 Arabic)
  R_c   A3 kab-120:   the 100 next Kabyle speakers by pool audio (ranks 41-140) (A3 = 120 Kabyle speakers)
  R_d   A2q0 (optional control): Arabic rows of R_b's speakers with NO q + Kabyle q-carrier rows of R_a's speakers, so the
        q dose stays matched while Arabic contributes no q evidence (60 speakers: report, do not hide)
Matching between the replacement halves (simulated annealing over add / remove / swap): unique hours ±1 %, row count ±2 %
(the trainer samples rows uniformly, so fed exposure per feature = pool tokens / rows: equal rows + equal tokens = equal
expected fed tokens), deciding feature q ±5 % (also q by word position), secondary ħ ʕ ðˤ sˤ tˤ, zˤ driven to 0 in every
half (Arabic has none: zˤ exposure then comes only from the shared core), plain twins k h reported with soft weight.
Per-speaker seconds within [0.5, 1.5] x the half's equal share.
usage: u7_select.py OUT.json [--half-hours 1.5] [--core-salt core1] [--seed N] [--iters N]"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import u7_common as U  # noqa: E402

W = {"q": 4.0, "q@init": .5, "q@med": .5, "q@fin": .5, "ħ": 1.0, "ʕ": 1.0, "ðˤ": 1.0, "sˤ": .5, "tˤ": .5, "zˤ": 2.0,
     "k": .15, "h": .05, "χ": .2}
GATE = {"q": .05, "ħ": .05, "ʕ": .05, "ðˤ": .10}  # max relative deviation from the cross-half mean for status PASS
FLOOR = 20.0


def arg(n, d):
    return type(d)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d


def hh(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def main():
    out = Path(sys.argv[1])
    HH = arg("--half-hours", 1.5)
    salt = arg("--core-salt", "core1")
    seed = arg("--seed", 20261204)
    iters = arg("--iters", 300000)
    with_d = "--no-control" not in sys.argv
    rng = random.Random(seed)
    kab, kdrop = U.kab_pool()
    ar, adrop = U.ar_pool()
    kb, ab = U.by_speaker(kab), U.by_speaker(ar)
    ksec = sorted(kb, key=lambda s: (-sum(r["duration"] for r in kb[s]), s))
    asec = sorted(ab, key=lambda s: (-sum(r["duration"] for r in ab[s]), s))
    P40 = ksec[:40]
    core_spk = sorted(P40, key=lambda s: hh(f"{salt}|{s}"))[:20]
    ra_spk = [s for s in P40 if s not in core_spk]
    rb_spk = asec[:20]
    rc_spk = ksec[40:140]
    T = HH * 3600
    # ---- core (fixed, no matching: shared by every arm)
    core, share = [], T / 20
    for s in core_spk:
        acc = 0.0
        for r in sorted(kb[s], key=lambda r: hh(f"{salt}|{r['filename']}")):
            if acc + r["duration"] <= share:
                core.append(r); acc += r["duration"]
    core_names = {r["filename"] for r in core}
    halves = {"a": {"spk": ra_spk, "cand": [r for s in ra_spk for r in kb[s]]},
              "b": {"spk": rb_spk, "cand": [r for s in rb_spk for r in ab[s]]},
              "c": {"spk": rc_spk, "cand": [r for s in rc_spk for r in kb[s]]}}
    if with_d:
        halves["d"] = {"spk": rb_spk + ra_spk, "cand": [r for s in rb_spk for r in ab[s] if r["_c"]["q"] == 0] +
                       [r for s in ra_spk for r in kb[s] if r["_c"]["q"] > 0]}
    feats = list(W)
    for k, g in halves.items():
        g["cand"] = [r for r in g["cand"] if r["filename"] not in core_names]
        g["pos"] = {r["filename"]: i for i, r in enumerate(g["cand"])}
        g["idx"] = {}
        for i, r in enumerate(g["cand"]):
            g["idx"].setdefault(r["speaker"], []).append(i)
        n = len(g["spk"]) if k != "d" else 20  # d: Arabic speakers carry the half; Kabyle carriers are free-sized
        g["lo"], g["hi"] = .5 * T / n, 1.5 * T / n
        if k == "d":
            g["lo"] = 0.0
        g["sel"], g["c"], g["sec"] = set(), {f: 0 for f in feats}, 0.0
        g["spk_s"] = {s: 0.0 for s in g["spk"]}
        for s in g["spk"]:
            rows = [g["cand"][i] for i in g["idx"].get(s, [])]
            rng.shuffle(rows)
            for r in rows:
                if g["spk_s"][s] + r["duration"] <= T / n and (k != "d" or r["language"] == "ar"):
                    add(g, r, feats)
    nrows_target = None

    def loss():
        L = 0.0
        for f in feats:
            vals = [g["c"][f] for g in halves.values()]
            m = sum(vals) / len(vals) if f != "zˤ" else 0.0
            L += W[f] * sum(((v - m) / max(m, FLOOR)) ** 2 for v in vals)
        nr = [len(g["sel"]) for g in halves.values()]
        mr = sum(nr) / len(nr)
        L += 20 * sum(((x - mr) / mr) ** 2 for x in nr)
        L += 50 * sum(((g["sec"] - T) / T) ** 2 for g in halves.values())
        if "d" in halves:
            ar_s = sum(halves["d"]["cand"][i]["duration"] for i in halves["d"]["sel"] if halves["d"]["cand"][i]["language"] == "ar")
            L += 5 * ((ar_s - halves["b"]["sec"]) / T) ** 2 * 0  # descriptive only: Arabic share of d is reported
        return L

    cur, keys = loss(), list(halves)
    for it in range(iters):
        temp = 1e-3 * (1 - it / iters) + 1e-7
        g = halves[rng.choice(keys)]
        mv, undo = rng.random(), []
        if mv < .3 and g["sel"]:
            r = g["cand"][rng.choice(tuple(g["sel"]))]
            if g["spk_s"][r["speaker"]] - r["duration"] < g["lo"]:
                continue
            rem(g, r, feats); undo.append(("add", r))
        elif mv < .6:
            i = rng.randrange(len(g["cand"]))
            if i in g["sel"]:
                continue
            r = g["cand"][i]
            if g["spk_s"][r["speaker"]] + r["duration"] > g["hi"]:
                continue
            add(g, r, feats); undo.append(("rem", r))
        else:
            if not g["sel"]:
                continue
            r = g["cand"][rng.choice(tuple(g["sel"]))]
            j = rng.choice(g["idx"][r["speaker"]])
            if j in g["sel"]:
                continue
            r2 = g["cand"][j]
            ns = g["spk_s"][r["speaker"]] - r["duration"] + r2["duration"]
            if not (g["lo"] <= ns <= g["hi"]):
                continue
            rem(g, r, feats); add(g, r2, feats); undo += [("rem", r2), ("add", r)]
        new = loss()
        if new <= cur or rng.random() < math.exp(-(new - cur) / temp):
            cur = new
        else:
            for op, r in undo:
                (add if op == "add" else rem)(g, r, feats)
    # ---- report
    rep = {"schema": "u7-selection/2", "design": "shared 1.5 h Kabyle core + matched 1.5 h replacement halves", "half_hours": HH,
           "core_salt": salt, "seed": seed, "iters": iters, "loss": cur, "weights": W, "gate": GATE,
           "segmentation": U.contract_header(U.EQUIV), "pool_drop": {"kab": kdrop, "ar": adrop},
           "speakers": {"P40": P40, "core": core_spk, "a": ra_spk, "b": rb_spk, "c": rc_spk}}
    core_sm = U.summarise(core)
    rep["core"] = {**core_sm, "filenames": [r["filename"] for r in core]}
    ok, dev = True, {}
    for f in U.FEATS:
        vals = {k: g["c"].get(f, sum(g["cand"][i]["_c"][f] for i in g["sel"])) for k, g in halves.items()}
        m = sum(vals.values()) / len(vals)
        dev[f] = {"values": vals, "max_rel_dev": round(max(abs(v - m) for v in vals.values()) / m, 4) if m else 0.0}
    for f, t in GATE.items():
        ok &= dev[f]["max_rel_dev"] <= t
    ok &= all(g["c"]["zˤ"] == 0 for g in halves.values())
    nr = [len(g["sel"]) for g in halves.values()]
    ok &= (max(nr) - min(nr)) / (sum(nr) / len(nr)) <= .04
    rep["half_feature_match"] = dev
    rep["arms"] = {}
    for k, g in halves.items():
        rows = [g["cand"][i] for i in sorted(g["sel"])]
        sm = U.summarise(rows)
        ok &= abs(sm["hours"] - HH) / HH <= .01
        sm["hours_by_language"] = {lg: round(sum(r["duration"] for r in rows if r["language"] == lg) / 3600, 3) for lg in ("kab", "ar")}
        sm["speakers_by_language"] = {lg: len({r["speaker"] for r in rows if r["language"] == lg}) for lg in ("kab", "ar")}
        rep["arms"][k] = {"half": {**sm, "filenames": [r["filename"] for r in rows]}}
    rep["status"] = "PASS" if ok else "FAIL"
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print("status", rep["status"], "loss", round(cur, 5), "rows", nr)
    print("core", core_sm["rows"], core_sm["hours"], core_sm["speakers"], {f: core_sm["tokens"][f] for f in ("q", "ħ", "ʕ", "zˤ", "ðˤ", "k", "h")})
    for f in U.FEATS:
        print(f"  {f:7s} {dev[f]['values']}  dev {dev[f]['max_rel_dev']}")
    for k, v in rep["arms"].items():
        h = v["half"]
        print(k, h["rows"], h["hours"], h["speakers"], h["hours_by_language"], h["speakers_by_language"])


def add(g, r, feats):
    i = g["pos"][r["filename"]]
    g["sel"].add(i)
    g["spk_s"][r["speaker"]] = g["spk_s"].get(r["speaker"], 0.0) + r["duration"]
    g["sec"] += r["duration"]
    for f in feats:
        g["c"][f] += r["_c"][f]


def rem(g, r, feats):
    g["sel"].discard(g["pos"][r["filename"]])
    g["spk_s"][r["speaker"]] -= r["duration"]
    g["sec"] -= r["duration"]
    for f in feats:
        g["c"][f] -= r["_c"][f]


if __name__ == "__main__":
    main()
