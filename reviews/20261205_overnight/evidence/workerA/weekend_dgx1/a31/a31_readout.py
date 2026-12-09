"""A31 readout (CPU). Rule: regression/weekend_dgx1/a31/PREREG_A31.md (A31 rule of the weekend plan).
Systems: base (re-used from the A10-eval run: same items / seeds / code), a = matched identity projection arm, b = 4-slot
speaker-summary (pool) arm. u7_readout.py (worker B version) unchanged: s2() and panel(); b-a = pool - identity.
usage: a31_readout.py A31_EVAL_RUNDIR OUT_PREFIX"""
import glob
import json
import sys
from pathlib import Path

W = Path.home() / "fable-upb-staging/regression/weekend_dgx1"
CODE = W / "a10/u7code_from_B"
sys.path[:0] = [str(CODE), str(W / "a10")]
import u7_readout as R  # noqa: E402
import a10_readout as A  # noqa: E402

ITEMS_U7 = str(Path.home() / "fable-upb-staging/regression/u7_redundancy/items_u7.json")
RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx1/runs"
SYS = ["base", "a", "b"]


def main():
    rd, outp = Path(sys.argv[1]), sys.argv[2]
    a10 = Path(sorted(glob.glob(str(RUNS / "A10-eval-2*")))[-1])
    m = rd / "merged"
    m.mkdir(exist_ok=True)
    with open(m / "s2_tokens.jsonl", "w", encoding="utf-8") as f:
        for l in open(a10 / "s2_tokens.jsonl", encoding="utf-8"):
            if json.loads(l).get("model") == "base":
                f.write(l)
        f.write(open(rd / "s2_tokens.jsonl", encoding="utf-8").read())
    g1, g2 = json.load(open(a10 / "gen_s2/results.json")), json.load(open(rd / "gen_s2/results.json"))
    json.dump({**g1, "records": [x for x in g1["records"] if x["model"] == "base"] + g2["records"],
               "status": "COMPLETE" if g1["status"] == g2["status"] == "COMPLETE" else "INCOMPLETE"}, open(m / "gen_s2.json", "w"))
    for sd in (11, 12):
        recs = [x for x in json.load(open(a10 / f"panel_s{sd}.json"))["records"] if x["system"].replace("+table", "") == "base"]
        recs += json.load(open(rd / f"panel_s{sd}.json"))["records"]
        json.dump({"records": recs}, open(m / f"panel_s{sd}.json", "w"))
    R.s2(str(CODE / "u7s2_items.json"), str(m / "s2_tokens.jsonl"), str(m / "gen_s2.json"), outp + "_s2")
    s2 = json.load(open(outp + "_s2.json"))["q|k"]["complete_case"]
    held = lambda p: p["x_source"] == "heldout"  # noqa: E731
    res = {"schema": "a31-readout/1", "prereg": "regression/weekend_dgx1/a31/PREREG_A31.md", "a10_eval_run": str(a10), "donor_s2": s2}
    for sd in (11, 12):
        res[f"host_s{sd}"], _ = R.panel(ITEMS_U7, str(m / f"panel_s{sd}.json"), SYS, ["host"], "q|k", held)
    ip, sp = A.pooled(m)
    res["host_pooled"], _ = R.panel(ip, sp, SYS, ["host"], "q|k", held)
    gates = {}
    for s in ("a", "b"):
        try:
            gates[s] = json.load(open(rd / f"gate_{s}.json"))["status"]
        except Exception as e:  # noqa: BLE001
            gates[s] = f"NOT_MEASURED ({type(e).__name__})"
    host = res["host_pooled"].get("contrasts", {}).get("host|b-a")
    di, dp = s2["systems"].get("a", {}).get("d"), s2["systems"].get("b", {}).get("d")
    why = []
    donor_ok = di is not None and dp is not None and dp >= .30 and dp >= .9 * di
    if host is None or host["ci95"][0] is None or dp is None:
        verdict = "INCONCLUSIVE"; why.append("missing host contrast or donor cell")
    elif gates.get("b") == "FAIL" or (di is not None and di >= .30 and dp < .9 * di):
        verdict = "FAIL"; why.append(f"donor or preservation degrades: pool donor d {dp} vs identity {di}, gate {gates.get('b')}")
    elif host["delta_d"] >= .10 and host["ci95"][0] > 0 and donor_ok and host["delta_fa_ci95"][1] is not None and host["delta_fa_ci95"][1] <= .05 and gates.get("b") == "PASS":
        verdict = "PASS"; why.append("pool beats the matched identity arm on host voices by >= .10 with lower > 0; donor / FA / preservation clear")
    elif donor_ok and host["ci95"][1] < .10:
        verdict = "FAIL"; why.append(f"powered competent host result excludes +.10: pool-identity {host}")
    else:
        verdict = "INCONCLUSIVE"; why.append(f"pool-identity {host}; donor pool {dp} identity {di}; gates {gates}")
    res.update({"verdict": verdict, "why": why, "host_pool_minus_identity": host, "donor_d": {"identity": di, "pool": dp, "base": s2["systems"].get("base", {}).get("d")},
                "preserve_gates": gates,
                "limits": "third A31 arm (pool + shared-noise twin margin) not implemented (BLOCKED); host cells calibrated for false alarm only; "
                          "one seed; serving uses ONE prompt (pool of a single prompt at inference), training pools two; VD control compared "
                          "descriptively only (A10 b / A31F d on the same panels)."})
    json.dump(res, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    L = [f"# A31 readout - verdict {verdict}", f"donor (U7S2) d: {res['donor_d']}", f"host pooled pool - identity: {host}", f"preservation gates: {gates}"]
    for k in ("host_s11", "host_s12", "host_pooled"):
        h = res[k]
        L.append(f"{k}: n_pairs {h.get('n_pairs')} " + json.dumps({s: h.get("systems", {}).get(s, {}).get("host") for s in SYS}, ensure_ascii=False))
    L += why + [res["limits"]]
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("A10_READOUT_DONE")


if __name__ == "__main__":
    main()
