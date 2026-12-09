"""A31 pooled-over-training-seeds readout (CPU). PREREG_A31.md amendment 1: the seed-20261203 replication is reported per
seed (a31_readout.py, A31R.{txt,json}) and pooled here; the seed-20261202 verdict (A31.{txt,json}) stands as recorded.
Pooling: both runs' merged outputs (base re-used from A10-eval in each) are concatenated with the replication's generation
seeds relabelled +100 (tokens) and its host text ids suffixed "@t2" (pairs duplicated, same unit): the unit (speaker / host
sentence) keeps both training seeds, so the bootstrap stays over independent items. Same rule as a31_readout.py.
usage: a31_pooled.py EVAL_RUN_SEED1 EVAL_RUN_SEED2 OUT_PREFIX"""
import json
import sys
from pathlib import Path

W = Path.home() / "fable-upb-staging/regression/weekend_dgx1"
CODE = W / "a10/u7code_from_B"
sys.path[:0] = [str(CODE), str(W / "a31")]
import u7_readout as R  # noqa: E402
import a31_readout as A31  # noqa: E402

ITEMS_U7 = A31.ITEMS_U7
SYS = ["base", "a", "b"]


def main():
    r1, r2, outp = Path(sys.argv[1]) / "merged", Path(sys.argv[2]) / "merged", sys.argv[3]
    m = Path(outp + "_merged")
    m.mkdir(exist_ok=True)
    with open(m / "s2_tokens.jsonl", "w", encoding="utf-8") as f:
        f.write(open(r1 / "s2_tokens.jsonl", encoding="utf-8").read())
        for l in open(r2 / "s2_tokens.jsonl", encoding="utf-8"):
            t = json.loads(l)
            if t.get("model") == "base":
                continue  # base appears once (identical A10-eval outputs in both runs)
            t["seed"] = int(t["seed"]) + 100
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    g1, g2 = json.load(open(r1 / "gen_s2.json")), json.load(open(r2 / "gen_s2.json"))
    json.dump({**g1, "records": g1["records"] + [x for x in g2["records"] if x["model"] != "base"]}, open(m / "gen_s2.json", "w"))
    it = json.load(open(ITEMS_U7, encoding="utf-8"))
    pairs, recs = [], []
    for t, rr in (("t1", r1), ("t2", r2)):
        for sd in (11, 12):
            for p in it["pairs"]:
                pairs.append({**p, "edited": f"{p['edited']}@{t}s{sd}", "control": f"{p['control']}@{t}s{sd}"})
            for r in json.load(open(rr / f"panel_s{sd}.json"))["records"]:
                recs.append({**r, "text_id": f"{r['text_id']}@{t}s{sd}"})
    json.dump({**it, "pairs": pairs}, open(m / "pooled_items.json", "w"), ensure_ascii=False)
    json.dump({"records": recs}, open(m / "pooled_scores.json", "w"), ensure_ascii=False)
    R.s2(str(CODE / "u7s2_items.json"), str(m / "s2_tokens.jsonl"), str(m / "gen_s2.json"), outp + "_s2")
    s2 = json.load(open(outp + "_s2.json"))["q|k"]["complete_case"]
    held = lambda p: p["x_source"] == "heldout"  # noqa: E731
    host_all, _ = R.panel(str(m / "pooled_items.json"), str(m / "pooled_scores.json"), SYS, ["host"], "q|k", held)
    c = host_all.get("contrasts", {}).get("host|b-a")
    di, dp = s2["systems"].get("a", {}).get("d"), s2["systems"].get("b", {}).get("d")
    res = {"schema": "a31-pooled/1", "runs": [str(r1.parent), str(r2.parent)], "donor_s2_pooled": s2, "host_pooled_both_training_seeds": host_all,
           "host_pool_minus_identity": c, "donor_d": {"identity": di, "pool": dp},
           "note": "descriptive pooled reading; the per-seed verdicts (A31, A31R) are the decision records"}
    json.dump(res, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    L = ["# A31 pooled over training seeds 20261202 + 20261203 (descriptive; per-seed verdicts stand)",
         f"donor (U7S2) d pooled: identity {di}  pool {dp}", f"host pool - identity (pooled): {c}",
         "host systems: " + json.dumps({s: host_all.get("systems", {}).get(s, {}).get("host") for s in SYS}, ensure_ascii=False)]
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("A31_POOLED_DONE")


if __name__ == "__main__":
    main()
