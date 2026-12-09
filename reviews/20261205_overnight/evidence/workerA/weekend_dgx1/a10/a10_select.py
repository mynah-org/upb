"""A10 (weekend plan 20261204) balanced donor selection = u7_select.py UNCHANGED, with the plans stricter balance
checks added as weights and gates before the run (predeclared in PREREG_A10.md):
  q and plain k each matched to +-5 % across halves (U7 matched q only; k was 215/300/279 there),
  q and k by word position (init/med/fin) matched to +-10 % where the cross-half mean is >= 20 tokens,
  every other U7 gate unchanged (h, z, s etc. stay structural / reported).
usage: a10_select.py OUT.json --half-hours 1.35 --core-salt core2 --seed 20261202 --iters 400000 --no-control"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/u7_redundancy"))
import u7_select as S  # noqa: E402

S.W.update({"k": 4.0, "q@init": 1.0, "q@med": 1.0, "q@fin": 1.0, "k@init": 1.0, "k@med": 1.0, "k@fin": 1.0})
S.GATE.update({"k": .05})
POSG = {"q@init": .10, "q@med": .10, "q@fin": .10, "k@init": .10, "k@med": .10, "k@fin": .10}

if __name__ == "__main__":
    S.main()
    import json
    out = Path(sys.argv[1])
    rep = json.load(open(out, encoding="utf-8"))
    extra, ok = {}, rep["status"] == "PASS"
    for f, t in POSG.items():
        v = rep["half_feature_match"][f]["values"]
        m = sum(v.values()) / len(v)
        dev = rep["half_feature_match"][f]["max_rel_dev"]
        gated = m >= 20
        extra[f] = {"mean": round(m, 1), "max_rel_dev": dev, "gate": t if gated else None, "pass": (dev <= t) if gated else "pooled(<20)"}
        if gated and dev > t:
            ok = False
    rep["a10_extra_gates"] = extra
    rep["a10_k_gate"] = {"max_rel_dev": rep["half_feature_match"]["k"]["max_rel_dev"], "gate": .05}
    rep["u7_status"] = rep["status"]
    rep["status"] = "PASS" if ok else "FAIL"
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print("A10 status", rep["status"], json.dumps(extra, ensure_ascii=False), rep["a10_k_gate"])
