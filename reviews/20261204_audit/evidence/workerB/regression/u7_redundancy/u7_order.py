"""U7 realised-exposure matching (CPU, one-shot, before any training). train_r1.py draws target rows with
rng.sample(target_rows, 4) on the plan's row ORDER, so with equal pools the arms still receive different realised token
counts (sampling noise, ~±5 % on q). This script tries K deterministic row orders per arm (rows sorted by
sha256(f"order{k}|filename")), replays the exact sampler for the sentinel (1..S1) and resumed full run (S1+1..S2), and keeps
the order whose realised q / k / ħ / ʕ / ðˤ / zˤ counts (sentinel and full) are closest to the cross-arm expectation.
It rewrites roles.train_target of each arm's plan.json in that order (refuses if plan.u7.order_salt is already set).
usage: u7_order.py OUT.json ARM_DIR [ARM_DIR ...] [--k 64]"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import u7_sampler as SM  # noqa: E402

W = {"q": 4.0, "q@med": 1.0, "k": 1.0, "ħ": 1.0, "ʕ": 1.0, "ðˤ": 1.0, "zˤ": 1.0}


def main():
    out = Path(sys.argv[1])
    arms = [Path(a) for a in sys.argv[2:] if not a.startswith("--") and Path(a).is_dir()]
    K = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 64
    s1, s2 = 1500, 4000
    prep = {}
    for a in arms:
        plan = json.load(open(a / "plan.json", encoding="utf-8"))
        if plan["u7"].get("order_salt") is not None:
            sys.exit(f"{a}: order already fixed")
        prep[a] = SM.prepare(a)
    # cross-arm expectation (pool tokens per row x draws)
    exp = {}
    for ph, steps in (("sentinel", s1), ("full", s2)):
        draws = steps * 4
        exp[ph] = {f: sum(draws * sum(t["_c"][f] for t in prep[a][0]) / len(prep[a][0]) for a in arms) / len(arms) for f in W}
    rep = {"schema": "u7-order/1", "k": K, "expected": exp, "arms": {}}
    for a in arms:
        tgt, rp, _ = prep[a]
        best = None
        for k in range(K):
            order = sorted(tgt, key=lambda t: hashlib.sha256(f"order{k}|{t['filename']}".encode()).hexdigest())
            r1, r2 = SM.run(order, rp, s1, s1), SM.run(order, rp, s1, s2)
            L = sum(W[f] * (((r1["fed_tokens"][f] - exp["sentinel"][f]) / exp["sentinel"][f]) ** 2 +
                            ((r2["fed_tokens"][f] - exp["full"][f]) / exp["full"][f]) ** 2) for f in W)
            if best is None or L < best[0]:
                best = (L, k, order, r1, r2)
        L, k, order, r1, r2 = best
        dev = {ph: {f: round((r["fed_tokens"][f] - exp[ph][f]) / exp[ph][f], 4) for f in W} for ph, r in (("sentinel", r1), ("full", r2))}
        plan = json.load(open(a / "plan.json", encoding="utf-8"))
        by = {it["filename"]: it for it in plan["roles"]["train_target"]}
        plan["roles"]["train_target"] = [by[t["filename"]] for t in order]
        plan["u7"]["order_salt"] = f"order{k}"
        plan["u7"]["realised_rel_dev_vs_expectation"] = dev
        (a / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        rep["arms"][a.name] = {"order_salt": f"order{k}", "loss": L, "rel_dev": dev, "sentinel": r1, "full": r2}
        print(a.name, f"order{k}", round(L, 5), dev, flush=True)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
