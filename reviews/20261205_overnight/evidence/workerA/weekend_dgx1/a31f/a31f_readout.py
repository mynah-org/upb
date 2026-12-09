"""A31F readout (CPU). Rule: regression/weekend_dgx1/a31f/PREREG_A31F.md (A31 absolute rule from the weekend plan).
Merges the A31F run (system d = A10b manifest + --target-voice-drop .5, train_vi.py) with the A10-eval outputs (base, a, b, c;
same items / seeds / code) and reuses u7_readout.py (worker B version) unchanged: s2() and panel() both report b-d.
usage: a31f_readout.py A31F_EVAL_RUNDIR OUT_PREFIX"""
import glob
import json
import sys
from pathlib import Path

W = Path.home() / "fable-upb-staging/regression/weekend_dgx1"
CODE = W / "a10/u7code_from_B"
sys.path.insert(0, str(CODE))
import u7_readout as R  # noqa: E402

ITEMS_U7 = str(Path.home() / "fable-upb-staging/regression/u7_redundancy/items_u7.json")
RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx1/runs"
SYS = ["base", "a", "b", "c", "d"]


def neg(ci):
    return None if ci is None or ci[0] is None else [round(-ci[1], 3), round(-ci[0], 3)]


def main():
    rd, outp = Path(sys.argv[1]), sys.argv[2]
    a10 = Path(sorted(glob.glob(str(RUNS / "A10-eval-2*")))[-1])
    m = rd / "merged"
    m.mkdir(exist_ok=True)
    with open(m / "s2_tokens.jsonl", "w", encoding="utf-8") as f:
        for p in (a10 / "s2_tokens.jsonl", rd / "s2_tokens.jsonl"):
            f.write(open(p, encoding="utf-8").read())
    g1, g2 = json.load(open(a10 / "gen_s2/results.json")), json.load(open(rd / "gen_s2/results.json"))
    json.dump({**g1, "records": g1["records"] + g2["records"], "models": {**g1.get("models", {}), **g2.get("models", {})},
               "status": "COMPLETE" if g1["status"] == g2["status"] == "COMPLETE" else "INCOMPLETE"}, open(m / "gen_s2.json", "w"))
    for sd in (11, 12):
        recs = json.load(open(a10 / f"panel_s{sd}.json"))["records"] + json.load(open(rd / f"panel_s{sd}.json"))["records"]
        json.dump({"records": recs}, open(m / f"panel_s{sd}.json", "w"))
    R.s2(str(CODE / "u7s2_items.json"), str(m / "s2_tokens.jsonl"), str(m / "gen_s2.json"), outp + "_s2")
    s2 = json.load(open(outp + "_s2.json"))["q|k"]["complete_case"]
    sys.path.insert(0, str(W / "a10"))
    import a10_readout as A  # noqa: E402
    held = lambda p: p["x_source"] == "heldout"  # noqa: E731
    res = {"schema": "a31f-readout/1", "prereg": "regression/weekend_dgx1/a31f/PREREG_A31F.md", "a10_eval_run": str(a10), "donor_s2": s2}
    for sd in (11, 12):
        res[f"host_s{sd}"], _ = R.panel(ITEMS_U7, str(m / f"panel_s{sd}.json"), SYS, ["host"], "q|k", held)
    ip, sp = A.pooled(m)
    res["host_pooled"], _ = R.panel(ip, sp, SYS, ["host"], "q|k", held)
    try:
        gate = json.load(open(rd / "gate_d.json"))["status"]
    except Exception as e:  # noqa: BLE001
        gate = f"NOT_MEASURED ({type(e).__name__})"
    bd = res["host_pooled"].get("contrasts", {}).get("host|b-d")
    host = {"delta_d": -bd["delta_d"], "ci95": neg(bd["ci95"]), "delta_fa": -bd["delta_fa"], "delta_fa_ci95": neg(bd["delta_fa_ci95"])} if bd else None
    dd, db = s2["systems"].get("d", {}).get("d"), s2["systems"].get("b", {}).get("d")
    why = []
    donor_ok = dd is not None and db is not None and dd >= .30 and dd >= .9 * db
    if host is None or host["ci95"] is None or dd is None:
        verdict = "INCONCLUSIVE"; why.append("missing host contrast or donor cell")
    elif gate == "FAIL" or (db is not None and db >= .30 and dd < .9 * db):
        verdict = "FAIL"; why.append(f"donor or preservation degrades: donor d {dd} vs neutral {db}, gate {gate}")
    elif host["delta_d"] >= .10 and host["ci95"][0] > 0 and donor_ok and host["delta_fa_ci95"] and host["delta_fa_ci95"][1] <= .05 and gate == "PASS":
        verdict = "PASS"; why.append("host gain vs matched neutral >= .10 with lower > 0, donor floor and FA / preservation guards clear")
    elif donor_ok and host["ci95"][1] < .10:
        verdict = "FAIL"; why.append(f"powered competent host result excludes +.10: d-b {host}")
    else:
        verdict = "INCONCLUSIVE"; why.append(f"host d-b {host}; donor d {dd} vs b {db}; gate {gate}")
    res.update({"verdict": verdict, "why": why, "host_d_minus_b": host, "donor_d": {"d": dd, "b": db}, "preserve_gate_d": gate,
                "limits": "probe endpoint on host voices calibrated for false alarm only; one seed; the d arm is a mixed-donor prompt-dropout "
                          "estimate (no single-donor pair, so no interaction estimate); matched neutral = the A10 b arm (same trainer path, "
                          "row sampling identical by construction of train_vi.py)."})
    json.dump(res, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    L = [f"# A31F readout - verdict {verdict}", f"donor (U7S2) d: d {dd}  b {db}  all {json.dumps({k: v.get('d') for k, v in s2['systems'].items()})}",
         f"host pooled d - b: {host}", f"preservation gate d: {gate}"]
    for k in ("host_s11", "host_s12", "host_pooled"):
        h = res[k]
        L.append(f"{k}: n_pairs {h.get('n_pairs')} " + json.dumps({s: h.get("systems", {}).get(s, {}).get("host") for s in SYS}, ensure_ascii=False))
    L += why + [res["limits"]]
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("A10_READOUT_DONE")


if __name__ == "__main__":
    main()
