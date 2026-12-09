#!/usr/bin/env python3
"""Synthetic contradictory-gradient fixtures for train_r1_twin_pcgrad.pcgrad_combine (CPU, no model).
    test_pcgrad.py   -> prints PASS lines, exit 1 on the first failure."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/kab_contrast"))
import train_r1_twin_pcgrad as P  # noqa: E402


def T(*v):
    return [torch.tensor(v, dtype=torch.float32)]


def close(a, b, tol=1e-6):
    return all(torch.allclose(x, y, atol=tol) for x, y in zip(a, b))


def main():
    fails = 0
    # 1. opposing donors: both projected onto the normal plane of the other's ORIGINAL gradient
    out, info = P.pcgrad_combine({"ta": T(1.0, 0.0), "kab": T(-1.0, 1.0)})
    ok = close(out["ta"], T(0.5, 0.5)) and close(out["kab"], T(0.0, 1.0)) and sorted(info["projected"]) == ["kab<-ta", "ta<-kab"]
    ok &= abs(float(P.gdot(out["ta"], T(-1.0, 1.0)))) < 1e-6 and abs(float(P.gdot(out["kab"], T(1.0, 0.0)))) < 1e-6
    print("PASS" if ok else "FAIL", "opposing donors projected, results orthogonal to the other original"); fails += not ok
    # 2. agreeing donors: unchanged
    out, info = P.pcgrad_combine({"ta": T(1.0, 0.0), "kab": T(1.0, 1.0)})
    ok = close(out["ta"], T(1.0, 0.0)) and close(out["kab"], T(1.0, 1.0)) and info["projected"] == []
    print("PASS" if ok else "FAIL", "agreeing donors unchanged"); fails += not ok
    # 3. orthogonal donors (dot exactly 0): unchanged
    out, info = P.pcgrad_combine({"ta": T(1.0, 0.0), "kab": T(0.0, 2.0)})
    ok = close(out["ta"], T(1.0, 0.0)) and close(out["kab"], T(0.0, 2.0)) and info["projected"] == []
    print("PASS" if ok else "FAIL", "orthogonal donors unchanged"); fails += not ok
    # 4. multi-tensor parameter lists: the dot product is global over all tensors
    a = [torch.tensor([1.0, 0.0]), torch.tensor([[1.0]])]; b = [torch.tensor([-2.0, 0.0]), torch.tensor([[1.0]])]  # dot = -2 + 1 = -1
    out, _ = P.pcgrad_combine({"ta": a, "kab": b})
    exp_ta = [a[0] - (-1.0 / 5.0) * b[0], a[1] - (-1.0 / 5.0) * b[1]]
    ok = close(out["ta"], exp_ta) and abs(float(P.gdot(out["ta"], b))) < 1e-6
    print("PASS" if ok else "FAIL", "global dot over a list of tensors"); fails += not ok
    # 5. single donor: nothing to project
    out, info = P.pcgrad_combine({"ta": T(1.0, -1.0)})
    ok = close(out["ta"], T(1.0, -1.0)) and info["projected"] == []
    print("PASS" if ok else "FAIL", "single donor unchanged"); fails += not ok
    # 6. inputs are not modified in place
    g1, g2 = T(1.0, 0.0), T(-1.0, 1.0)
    P.pcgrad_combine({"ta": g1, "kab": g2})
    ok = close(g1, T(1.0, 0.0)) and close(g2, T(-1.0, 1.0))
    print("PASS" if ok else "FAIL", "inputs untouched"); fails += not ok
    print("PCGRAD_FIXTURES", "PASS" if not fails else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
