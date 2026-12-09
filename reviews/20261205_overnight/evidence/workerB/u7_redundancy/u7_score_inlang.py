"""U7 in-language probe scoring (CPU) of generated kab_q / ar_q records: the unchanged calibrated Kabyle L12 neutral probes
through h1_core.Scorer (the H1 scorer: neutral CTC Viterbi timing with stit expected_phones, centre +-1 frame, score > 0
= judged marked). Every unflagged token of a probed member is scored (kab_g2p / ar_g2p flags: OK_FLAGS, spirant twins as
kab_probe_score.py). Pairs: q|k (deciding), ħ|χ, ʕ|ħ (secondary), zˤ|z (Kabyle retention), ðˤ|ð (secondary; Kabyle
validated positions medial / final). Output: per-token JSONL + summary per (system, role, pair, member).
Every token line carries "tok" (flat phone index in the item, from h1_core.phones_of) and "speaker", so tokens are
paired across systems by (item, seed, tok, pair) (U7S2 amendment; existing fields unchanged).
usage: u7_score_inlang.py EVAL_ITEMS.json GEN_RESULTS.json OUT_PREFIX [--max-records N] [--roles kab_q,ar_q]"""
import collections
import json
import sys
import time
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path[:0] = [str(S / "regression/reuse_h1"), str(S / "regression/kab_acq")]
import h1_core as C  # noqa: E402
from kab_probe import OK_FLAGS, RULE_TWINS  # noqa: E402

PAIRS = ["q|k", "ħ|χ", "ʕ|ħ", "zˤ|z", "ðˤ|ð"]
VALID_POS = {"q|k": None, "ħ|χ": None, "ʕ|ħ": None, "zˤ|z": None, "ðˤ|ð": {"medial", "final"}}
OF = collections.defaultdict(list)
for k in PAIRS:
    a, b = k.split("|")
    OF[a].append(k); OF[b].append(k)


def main():
    items_p, res_p, outp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    maxr = int(sys.argv[sys.argv.index("--max-records") + 1]) if "--max-records" in sys.argv else None
    its = {i["id"]: i for i in json.load(open(items_p, encoding="utf-8"))["items"]}
    res = json.load(open(res_p, encoding="utf-8"))
    roles = set(sys.argv[sys.argv.index("--roles") + 1].split(",")) if "--roles" in sys.argv else {"kab_q", "ar_q"}
    recs = [r for r in res["records"] if r["role"] in roles][:maxr]
    sc = C.Scorer(threads=6)
    sc.probes = C.load_probes(tuple(PAIRS))
    toks, stats, t0 = [], collections.Counter(), time.time()
    tf = open(outp + "_tokens.jsonl", "w", encoding="utf-8")
    for n, r in enumerate(recs):
        it = its[r["text_id"]]
        words = it["ipa"].split()
        phones, meta = C.phones_of(words)
        targets, info = [], {}
        for gj, (wi, j, pos) in enumerate(meta):
            sym = phones[gj].replace("ː", "")
            if sym not in OF:
                continue
            ph = C.expected_phones(words[wi])
            fl = it["ipa_flags"][wi] if it.get("ipa_flags") and len(it["ipa_flags"][wi]) == len(ph) else None
            if fl is None or not (fl[j] in OK_FLAGS or (fl[j] == "spirant_rule" and sym in RULE_TWINS)):
                stats["flagged_or_no_flags"] += 1
                continue
            keys = [k for k in OF[sym] if VALID_POS[k] is None or pos in VALID_POS[k]]
            if keys:
                targets.append((gj, keys)); info[str(gj)] = (sym, pos)
        d = sc.run(res_p.parent / r["file"], words, targets)
        stats[d.get("status", "?")] += 1
        for gj, tv in d.get("targets", {}).items():
            if tv.get("status") != "ok":
                stats[tv.get("status", "?")] += 1
                continue
            sym, pos = info[gj]
            for k, s in tv["scores"].items():
                t = {"model": r["model"], "role": r["role"], "item": r["text_id"], "seed": r["seed"], "pair": k, "phone": sym,
                     "member": "marked" if sym == k.split("|")[0] else "plain", "position": pos, "score": round(float(s), 4), "judged_marked": float(s) > 0,
                     "tok": int(gj), "speaker": it.get("speaker", "")}
                toks.append(t); tf.write(json.dumps(t, ensure_ascii=False) + "\n")
        if n % 100 == 0:
            print(n, len(recs), dict(stats), round(time.time() - t0), flush=True)
    tf.close()
    cells = collections.defaultdict(lambda: [0, 0])
    for t in toks:
        c = cells[(t["model"], t["role"], t["pair"], t["member"])]
        c[0] += t["judged_marked"]; c[1] += 1
    summ = {"|".join(k): {"rate": round(v[0] / v[1], 3), "n": v[1]} for k, v in sorted(cells.items())}
    json.dump({"schema": "u7-inlang-score/1", "stats": dict(stats), "probes": {k: v["sha256"] for k, v in sc.probes.items()}, "cells": summ,
               "seconds": round(time.time() - t0)}, open(outp + "_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(stats)))
    print("U7_INLANG_SCORE_DONE")


if __name__ == "__main__":
    main()
