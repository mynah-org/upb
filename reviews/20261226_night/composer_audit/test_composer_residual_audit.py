#!/usr/bin/env python3
"""Synthetic regression tests for composer_residual_audit.py (numpy only).

Run:  python3 test_composer_residual_audit.py
(exit 0 = pass).  Also collectable by pytest if desired.

Planted regimes (8 hosts, d=16, deterministic seeds):
  * gate-shaped: delta_h = Dbar * 2*sigmoid(1.5 * z_h)  (per-dim sigmoid
    gate on the standardised host proxy -- exactly form (b)'s family).
    Required: (b) beats (a) by a wide margin on LOCO relMSE.
  * pure-additive: delta_h = Dbar for every host.
    Required: no other form beats (a) by more than 2% relative relMSE
    (a is not beaten by >2%; more expressive forms must not win on noise).
Plus fail-closed loader checks (missing h field; too few hosts).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "composer_residual_audit", HERE / "composer_residual_audit.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod  # dataclasses need the module registered
spec.loader.exec_module(mod)

D = 16
N_HOSTS = 8
N_PLAIN = 40
N_MOD = 40
NOISE = 0.05
HOST_NAMES = ["ð", "t", "r", "z", "s", "θ", "l", "ɣ"]


def make_hosts(regime: str, seed: int) -> list[mod.HostData]:
    rng = np.random.default_rng(seed)
    proxies = rng.normal(0.0, 1.0, size=(N_HOSTS, D))
    delta_bar = rng.normal(0.0, 0.5, size=D)
    # standardised host coordinates (population), per dim
    z = (proxies - proxies.mean(axis=0)) / proxies.std(axis=0)
    hosts = []
    for i, name in enumerate(HOST_NAMES):
        p = proxies[i]
        plain = p + rng.normal(0.0, NOISE, size=(N_PLAIN, D))
        if regime == "gate":
            true_delta = delta_bar * 2.0 * (1.0 / (1.0 + np.exp(-1.5 * z[i])))
        elif regime == "additive":
            true_delta = delta_bar.copy()
        else:  # pragma: no cover
            raise ValueError(regime)
        modified = p + true_delta + rng.normal(0.0, NOISE, size=(N_MOD, D))
        hosts.append(mod.HostData(name=name, plain=plain, mod=modified))
    return hosts


def relmse(result: dict, form: str) -> float:
    return result["aggregate"][form]["relMSE"]


def test_gate_regime_gated_beats_additive():
    result = mod.loco_audit(make_hosts("gate", seed=7))
    a, b = relmse(result, "a_additive"), relmse(result, "b_gated")
    print(f"[gate]     relMSE additive={a:.4f} gated={b:.4f} "
          f"inter={relmse(result, 'c_inter_ridge'):.4f} "
          f"bilinear={relmse(result, 'd_bilinear'):.4f}")
    assert b < a, "planted gate: gated form must beat additive"
    assert b <= 0.7 * a, f"planted gate: gated must win by >=30% (a={a:.4f} b={b:.4f})"
    assert result["aggregate"]["b_gated"]["cosine_delta_token_weighted"] > 0.9


def test_additive_regime_additive_not_beaten_by_over_2pct():
    result = mod.loco_audit(make_hosts("additive", seed=11))
    a = relmse(result, "a_additive")
    others = {f: relmse(result, f) for f in ("b_gated", "c_inter_ridge", "d_bilinear")}
    print(f"[additive] relMSE additive={a:.4f} others={ {k: round(v, 4) for k, v in others.items()} }")
    best_other = min(others.values())
    # "not beaten by >2%": best other relMSE must be >= a / 1.02
    assert best_other >= a / 1.02, (
        f"pure additive: another form beat additive by >2% relative "
        f"(a={a:.4f} best_other={best_other:.4f})"
    )


def test_fail_closed_missing_h_field():
    rows = [{"segment": "z", "score": 0.5}, {"segment": "zˤ", "score": 0.9}]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.json"
        p.write_text(json.dumps(rows))
        try:
            mod.load_probe_file(p)
        except mod.AuditError as exc:
            assert "no consistent numeric-vector field" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("missing h16 field must fail closed")


def test_fail_closed_too_few_hosts():
    rng = np.random.default_rng(3)
    rows = []
    for seg in ("z", "zˤ", "ð", "ðˤ"):
        for _ in range(5):
            rows.append({"segment": seg, "h16": rng.normal(0, 1, D).tolist()})
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "few.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        try:
            mod.audit_one_file(p)  # only 2 usable hosts, min is 3
        except mod.AuditError as exc:
            assert "LOCO needs >= 3 usable hosts" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("2-host cache must fail closed")


def test_loader_roundtrip_counts_and_strength_filter():
    rng = np.random.default_rng(5)
    rows = []
    for name in ("z", "ð", "t"):
        base = rng.normal(0, 1, D)
        for _ in range(6):
            rows.append({"segment": name, "h16": (base + rng.normal(0, NOISE, D)).tolist()})
        for _ in range(6):
            rows.append({"segment": name + "ˤ", "h16": (base + 0.4 + rng.normal(0, NOISE, D)).tolist(),
                         "strength": 1.0})
        rows.append({"segment": name + "ˤ", "h16": (base + 0.2).tolist(), "strength": 0.5})
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "roundtrip.json"
        p.write_text(json.dumps({"tokens": rows}, ensure_ascii=False))
        tokens, report = mod.load_probe_file(p)
        hosts, info = mod.build_host_table(tokens)
        assert report["h_dim"] == D and report["segment_key"] == "segment"
        assert {h.name for h in hosts} == {"z", "ð", "t"}
        assert info["n_mod_strength_other_excluded"] == 3
        assert all(len(h.mod) == 6 for h in hosts)


def main() -> int:
    test_gate_regime_gated_beats_additive()
    test_additive_regime_additive_not_beaten_by_over_2pct()
    test_fail_closed_missing_h_field()
    test_fail_closed_too_few_hosts()
    test_loader_roundtrip_counts_and_strength_filter()
    print("ALL TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
