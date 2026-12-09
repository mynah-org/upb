"""H1 evaluator check (CPU, real speech, no generated audio): false-alarm rate of the Kabyle probes on REAL host-language
recordings of the PLAIN phones (k, z, ð, h, ʁ) -> which contrast x host language cells are usable for H1.
Sources: data/eval_clean/clean/test.jsonl targets (condition clean) and data/mls23clean/dev.jsonl targets, languages given.
A token is 'judged marked' when the probe score > 0 (LDA midpoint), as in kab_probe_score.py.
Usability rule (pre-registered in PREREG): a contrast is USABLE in a host language if its medial-cell false alarm on real
plain tokens is <= .15 with >= 20 tokens (from >= 5 recordings); otherwise NOT_USABLE (INCONCLUSIVE there).
usage: h1_realcal.py OUT.json LANG[,LANG...] [--max-rows N]"""
import collections
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_core as C  # noqa: E402


def main():
    out, langs = Path(sys.argv[1]), sys.argv[2].split(",")
    maxrows = int(sys.argv[sys.argv.index("--max-rows") + 1]) if "--max-rows" in sys.argv else 10 ** 9
    rows = []
    for src in (C.S / "data/eval_clean/clean/test.jsonl", C.S / "data/mls23clean/dev.jsonl"):
        for line in open(src, encoding="utf-8"):
            r = json.loads(line)
            if r["language"] in langs and (src.name != "test.jsonl" or r.get("recovery", {}).get("condition") == "clean"):
                rows.append({"src": src.parent.name + "/" + src.name, "filename": r["filename"], "language": r["language"], "ipa": r["ipa"], "audio": r["audio"]})
    per_lang = collections.Counter()
    sel = []
    for r in rows:
        per_lang[r["language"]] += 1
        if per_lang[r["language"]] <= maxrows:
            sel.append(r)
    sc = C.Scorer(threads=6)
    toks, stats, t0 = [], collections.Counter(), time.time()
    for n, r in enumerate(sel):
        words = r["ipa"].split()
        phones, meta = C.phones_of(words)
        targets = [(j, [C.PLAIN_TO_PAIR[p]]) for j, p in enumerate(phones) if p in C.PLAIN_TO_PAIR]
        if not targets or not Path(r["audio"]).exists():
            stats["no_target_or_missing"] += 1
            continue
        res = sc.run(r["audio"], words, targets)
        for j, d in res["targets"].items():
            stats[d["status"]] += 1
            if d["status"] == "ok":
                key, s = next(iter(d["scores"].items()))
                toks.append({"language": r["language"], "pair": key, "position": d["position"], "item": r["filename"], "score": s, "marked": s > 0})
        if n % 25 == 0:
            print(n, len(sel), dict(stats), round(time.time() - t0), flush=True)
    rng = random.Random(0)

    def cell(ts):
        by = collections.defaultdict(list)
        for t in ts:
            by[t["item"]].append(t["marked"])
        keys = list(by)
        rate = sum(sum(v) for v in by.values()) / max(1, sum(len(v) for v in by.values()))
        vals = []
        for _ in range(1000):
            s = [rng.choice(keys) for _ in keys]
            vals.append(sum(sum(by[k]) for k in s) / max(1, sum(len(by[k]) for k in s)))
        vals.sort()
        return {"n_tokens": len(ts), "n_items": len(keys), "fa": round(rate, 3), "ci95": [round(vals[25], 3), round(vals[974], 3)]}

    cells = {}
    for lg in langs:
        for key in C.PAIRS:
            for pos in ("medial", "*"):
                ts = [t for t in toks if t["language"] == lg and t["pair"] == key and (pos == "*" or t["position"] == pos)]
                if not ts:
                    continue
                c = cell(ts)
                if pos == "medial":
                    c["usable"] = bool(c["n_tokens"] >= 20 and c["n_items"] >= 5 and c["fa"] <= 0.15)
                cells[f"{lg}|{key}|{pos}"] = c
    rep = {"schema": "h1-realcal/1", "languages": langs, "rows": len(sel), "stats": dict(stats), "rule": "usable: medial FA <= .15, >= 20 tokens, >= 5 recordings",
           "probes": {k: v["sha256"] for k, v in sc.probes.items()}, "cells": cells, "seconds": round(time.time() - t0)}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{'lang':<5}{'pair':<7}{'pos':<8}{'n':>5}{'items':>6}  fa [95% CI]  usable")
    for k, c in cells.items():
        lg, key, pos = k.split("|", 2)[0], "|".join(k.split("|")[1:3]), k.split("|")[-1]
        print(f"{lg:<5}{key:<7}{pos:<8}{c['n_tokens']:>5}{c['n_items']:>6}  {c['fa']:.3f} {c['ci95']}  {c.get('usable', '')}")
    print("H1_REALCAL_DONE")


if __name__ == "__main__":
    main()
