"""experiments/prosody/retention_curves.py: retention/acquisition tables + pre-registered gates.

The paired statistic is STIT's in production; here a deterministic fake stit.paired.compare is
injected into sys.modules BEFORE retention_curves is imported (retention_curves resolves the compare
callable at call time and delegates all paired mathematics to experiments/nc1/paired_recognition.py,
which expects compare(pairs, kind=..., interval=..., boot=...) -> mean_change/interval95/p_sign/counts).
The fake mirrors the unit = sentence averaging of the real core and uses a [min, max] interval over the
per-unit differences, so uniform fixtures give collapsed, exactly known intervals.
"""
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _sign_p(worse, better):
    n = worse + better
    if n == 0:
        return 1.0
    k = min(worse, better)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 6)


def _fake_compare(pairs, kind="binary", interval="t", boot=2000, **kwargs):
    """Deterministic stand-in for stit.paired.compare with the same return shape."""
    by_unit = {}
    used = 0
    for unit, cand, base in pairs:
        if cand is None or base is None:
            continue
        used += 1
        by_unit.setdefault(unit, []).append(float(cand) - float(base))
    diffs = []
    for unit in sorted(by_unit, key=str):
        vals = by_unit[unit]
        diffs.append(sum(vals) / len(vals))
    worse = sum(d > 0 for d in diffs)
    better = sum(d < 0 for d in diffs)
    out = {"kind": kind, "units": len(diffs), "items": used,
           "items_unknown": len(pairs) - used, "units_worse": worse, "units_better": better,
           "mean_change": round(sum(diffs) / len(diffs), 6) if diffs else None,
           "p_sign": _sign_p(worse, better), "interval_kind": interval, "boot": boot}
    if diffs:
        out["interval95"] = [round(min(diffs), 6), round(max(diffs), 6)]
    return out


_MISSING = object()
_saved_stit = {k: sys.modules.get(k, _MISSING) for k in ("stit", "stit.paired")}
_real_stit_path = []
try:                                    # keep submodule imports working if the real STIT is present
    import stit as _real_stit_module
    _real_stit_path = list(getattr(_real_stit_module, "__path__", []) or [])
    _saved_stit = {k: sys.modules.get(k, _MISSING) for k in ("stit", "stit.paired")}
except Exception:
    pass

_fake_paired = types.ModuleType("stit.paired")
_fake_paired.compare = _fake_compare
_fake_stit = types.ModuleType("stit")
_fake_stit.__path__ = _real_stit_path
_fake_stit.paired = _fake_paired
sys.modules["stit.paired"] = _fake_paired
sys.modules["stit"] = _fake_stit


@pytest.fixture(autouse=True)
def _stub_stit_paired():
    """Stub installed for each test here, originals restored after -- no leak into other test files."""
    sys.modules["stit.paired"] = _fake_paired
    sys.modules["stit"] = _fake_stit
    yield
    for key, saved in _saved_stit.items():
        if saved is _MISSING:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = saved

_spec = importlib.util.spec_from_file_location(
    "retention_curves", REPO / "experiments/prosody/retention_curves.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

FLOOR = {"cs": 0.20, "fr": 0.10, "yo": 0.50}   # cs/fr calibrated (<=0.40), yo not


def _readout(tmp_path, name, edits_by_lang, *, caps=(), drop=(), extra=()):
    items = []
    for lang in sorted(edits_by_lang):
        edits = edits_by_lang[lang]
        for fn in ("s0", "s1", "s2"):
            if (lang, fn, 11) in drop:
                continue
            items.append({"condition": "c", "language": lang, "filename": fn, "seed": 11,
                          "edits": edits, "ref_len": 10,
                          "hit_max_frames": (lang, fn, 11) in caps})
    for lang, fn, seed, edits in extra:
        items.append({"condition": "c", "language": lang, "filename": fn, "seed": seed,
                      "edits": edits, "ref_len": 10, "hit_max_frames": (lang, fn, seed) in caps})
    by_lang = {}
    for it in items:
        by_lang.setdefault(it["language"], []).append(it)
    table = {}
    for lang in sorted(by_lang):
        rows = by_lang[lang]
        table[f"c|{lang}"] = {
            "per": sum(r["edits"] for r in rows) / sum(r["ref_len"] for r in rows),
            "hit_max_frames_rate": sum(bool(r["hit_max_frames"]) for r in rows) / len(rows),
            "valid": FLOOR[lang] <= 0.40}
    doc = {"status": "PARTIAL",
           "valid_languages": {l: FLOOR[l] <= 0.40 for l in FLOOR},
           "real_speech_floor": {l: {"per": FLOOR[l]} for l in FLOOR},
           "by_condition_language": table,
           "items": sorted(items, key=lambda r: (r["language"], r["filename"], r["seed"]))}
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


@pytest.fixture
def scenario(tmp_path):
    uniform = {l: 2 for l in FLOOR}
    parent = _readout(tmp_path, "parent.json", uniform)
    better = _readout(tmp_path, "better.json", {l: 1 for l in FLOOR},
                      caps={("fr", "s0", 11)}, extra=[("fr", "s3", 11, 1)])
    worse = _readout(tmp_path, "worse.json", {l: 4 for l in FLOOR}, drop={("cs", "s2", 11)})
    return {"parent": parent, "better": better, "worse": worse}


def _run(tmp_path, scenario, *, arms=("better", "worse"), gates=None, probes=(), md=False):
    out = tmp_path / (f"out{len(list(tmp_path.glob('out*.json')))}.json")
    args = [str(out), "--parent", f"parent={scenario['parent']}", "--boot", "200"]
    for a in arms:
        args += ["--arms", f"{a}={scenario[a]}"]
    for name, path in probes:
        args += ["--probe", f"{name}={path}"]
    md_path = None
    if md:
        md_path = tmp_path / "report.md"
        args += ["--md", str(md_path)]
    if gates is not None:
        gpath = tmp_path / "gates.json"
        gpath.write_text(json.dumps(gates))
        args += ["--gates", str(gpath)]
    code = rc.main(args)
    report = json.loads(out.read_text())
    return code, report, out, md_path


def test_stub_compare_is_resolved_and_paired_module_is_imported_by_path():
    assert rc.load_compare() is _fake_compare
    paired = rc.load_paired_module()
    assert paired.__file__.endswith("experiments/nc1/paired_recognition.py")
    assert callable(paired.items_of) and callable(paired.pair)


def test_tools_compare_missing_surfaces_clear_error(tmp_path, monkeypatch, capsys):
    def _boom():
        raise RuntimeError("STIT is not importable (stit.paired.compare unavailable: stubbed away)")
    monkeypatch.setattr(rc, "load_compare", _boom)
    out = tmp_path / "o.json"
    assert rc.main([str(out), "--parent", "parent=x.json"]) == 3
    assert "STIT is not importable" in capsys.readouterr().err
    assert not out.exists()


def test_floor_shapes():
    assert rc.calibrated_languages_from_floor(
        {"fr": {"per": 0.1}, "yo": {"per": 0.5}, "cs": 0.4, "hi": None, "ko": True}) == ["cs", "fr"]
    assert rc.calibrated_languages_from_floor(None) == []
    assert rc.calibrated_languages_from_floor({"fr": {"per": 0.41}}) == []
    assert rc.calibrated_languages_from_floor({"fr": {"per": 0.41}}, floor_max=0.45) == ["fr"]


def test_corpus_per_paired_deltas_caps_missing_pairs_and_calibration(tmp_path, scenario):
    code, rep, _, _ = _run(tmp_path, scenario)
    assert code == 0
    # calibrated set comes from the parent floor in the file; yo (0.50 > 0.40) is excluded.
    assert rep["calibrated_languages"] == ["cs", "fr"]
    assert rep["parent"]["real_speech_floor"] == {"cs": 0.2, "fr": 0.1, "yo": 0.5}
    assert rep["parent"]["languages"]["fr"]["corpus_per"] == pytest.approx(0.2)
    assert rep["gates"] == [] and rep["gates_summary"]["verdict"] == "NOT_EVALUATED"
    assert rep["unusable_pairs"] == []

    better = rep["arms"]["better"]
    assert better["status"] == "OK"
    for lang in ("cs", "fr", "yo"):
        le = better["languages"][lang]
        assert le["corpus_per"] == pytest.approx(0.1)
        assert le["parent_corpus_per"] == pytest.approx(0.2)
        assert le["paired"]["mean_change"] == pytest.approx(-0.1)
        assert le["paired"]["interval95"] == [-0.1, -0.1]
        assert le["paired"]["p_sign"] == pytest.approx(0.25)   # 3 sentences, all improved: 2/2^3
    # the capped item: fr corpus cap 1 of 4 item-seeds, paired cap 1 vs 0 over the 3 paired items
    assert better["languages"]["fr"]["cap_count"] == 1
    assert better["languages"]["fr"]["cap_rate"] == pytest.approx(0.25)
    assert better["languages"]["fr"]["paired"]["at_cap_candidate"] == 1
    assert better["languages"]["fr"]["paired"]["at_cap_baseline"] == 0
    # the extra fr item exists only on the arm side: counted and listed, not compared
    assert better["languages"]["fr"]["paired"]["only_candidate_items"] == [["fr", "s3", "11"]]
    assert better["languages"]["fr"]["paired"]["only_candidate"] == 1
    assert better["languages"]["fr"]["paired"]["only_baseline_items"] == []
    assert better["languages"]["fr"]["paired"]["items_paired"] == 3
    # calibrated aggregate pools cs+fr only; macro point is the mean of the per-language points
    cal = better["calibrated_aggregate"]
    assert cal["languages"] == ["cs", "fr"]
    assert cal["floor_calibrated_languages"] == ["cs", "fr"]
    assert cal["mean_change"] == pytest.approx(-0.1) and cal["items_paired"] == 6
    assert cal["p_sign"] < 0.05        # 6 calibrated sentences, all improved: 2/2^6
    assert better["macro_calibrated"]["languages"] == ["cs", "fr"]
    assert better["macro_calibrated"]["mean_paired_mean_change"] == pytest.approx(-0.1)
    assert better["languages"]["yo"]["calibrated"] is False

    worse = rep["arms"]["worse"]
    for lang in ("cs", "fr", "yo"):
        assert worse["languages"][lang]["corpus_per"] == pytest.approx(0.4)
        assert worse["languages"][lang]["paired"]["mean_change"] == pytest.approx(0.2)
    assert worse["languages"]["cs"]["paired"]["only_baseline_items"] == [["cs", "s2", "11"]]
    assert worse["languages"]["cs"]["paired"]["items_paired"] == 2
    assert worse["calibrated_aggregate"]["mean_change"] == pytest.approx(0.2)
    assert worse["calibrated_aggregate"]["items_paired"] == 5


def test_gates_pass_fail_and_inconclusive(tmp_path, scenario):
    gates = {
        "acquisition": [
            {"arm": "better", "language": "fr", "point_max": -0.05, "ci_upper_max": -0.05},
            {"arm": "worse", "language": "fr", "point_max": -0.05, "ci_upper_max": -0.05},
            {"arm": "ghost", "language": "fr", "ci_upper_max": 0.0},
        ],
        "retention_macro": [
            {"arm": "better", "point_max": 0.008, "ci_upper_max": 0.015},
            {"arm": "worse", "point_max": 0.008, "ci_upper_max": 0.015},
        ],
        "retention_per_language": [
            {"arm": "better", "point_max": 0.025, "ci_lower_max": 0.010},
            {"arm": "worse", "point_max": 0.025, "ci_lower_max": 0.010},
        ],
        "cap": [
            {"arm": "better", "language": "fr", "count_delta_max": 1},
            {"arm": "worse", "language": "fr", "count_delta_max": 0},
            {"arm": "better", "scope": "calibrated", "count_delta_max": 2},
            {"arm": "worse", "language": "fr", "count_delta_max": -1},
        ],
    }
    code, rep, _, _ = _run(tmp_path, scenario, gates=gates)
    assert code == 1                      # complete inputs, but FAIL/INCONCLUSIVE gates
    by_id = {g["id"]: g for g in rep["gates"]}
    assert by_id["acquisition:better:fr"]["verdict"] == "PASS"
    assert by_id["acquisition:worse:fr"]["verdict"] == "FAIL"
    assert by_id["acquisition:ghost:fr"]["verdict"] == "INCONCLUSIVE"
    assert by_id["retention_macro:better"]["verdict"] == "PASS"
    assert by_id["retention_macro:worse"]["verdict"] == "FAIL"
    # per-language defaults to the calibrated set (cs, fr -- not yo)
    assert by_id["retention_per_language:better:cs"]["verdict"] == "PASS"
    assert by_id["retention_per_language:better:fr"]["verdict"] == "PASS"
    assert by_id["retention_per_language:better:fr"]["significant_degradation_flag"] is False
    assert by_id["retention_per_language:worse:fr"]["verdict"] == "FAIL"
    assert by_id["retention_per_language:worse:fr"]["significant_degradation_flag"] is True
    assert "retention_per_language:better:yo" not in by_id
    assert by_id["cap:better:fr"]["verdict"] == "PASS"
    assert by_id["cap:better:fr"]["observed"]["count_delta"] == 1
    assert by_id["cap:worse:fr"]["verdict"] == "PASS"       # worse PER, but no extra caps
    assert by_id["cap:better:calibrated"]["verdict"] == "PASS"
    assert by_id["cap:worse:fr#2"]["verdict"] == "FAIL"     # delta 0 > bound -1
    assert rep["gates_summary"]["verdict"] == "FAIL"
    assert rep["gates_summary"]["counts"]["FAIL"] >= 4
    assert rep["gates_summary"]["counts"]["INCONCLUSIVE"] == 1


def test_gate_straddle_is_inconclusive_not_a_pass():
    arms = {"x": {"status": "OK",
                  "languages": {"fr": {"paired": {"mean_change": 0.02,
                                                  "interval95": [-0.01, 0.05], "p_sign": 0.5,
                                                  "items_paired": 12}}},
                  "calibrated_aggregate": {"mean_change": 0.02, "interval95": [-0.01, 0.05],
                                           "p_sign": 0.5, "items_paired": 60, "languages": ["fr"],
                                           "at_cap_candidate": 1, "at_cap_baseline": 0}}}
    verdicts = rc.evaluate_gates(
        {"retention_macro": [{"arm": "x", "point_max": 0.03, "ci_upper_max": 0.015}],
         "acquisition": [{"arm": "x", "language": "fr", "ci_upper_max": 0.015}]},
        arms, ["fr"])
    assert [v["verdict"] for v in verdicts] == ["INCONCLUSIVE", "INCONCLUSIVE"]
    # a gate with no thresholds at all can never pass (fail-closed), nor can an empty spec
    v2 = rc.evaluate_gates({"acquisition": [{"arm": "x", "language": "fr"}]}, arms, ["fr"])
    assert v2[0]["verdict"] == "INCONCLUSIVE"
    assert rc.evaluate_gates({"bogus_key": []}, arms, ["fr"])[0]["verdict"] == "INCONCLUSIVE"
    assert rc._gates_summary([], evaluated=True)["verdict"] == "INCONCLUSIVE"


def test_probe_cells_and_recall_fa_pairs(tmp_path, scenario):
    probe = {"cells": {
        "better|q|k|q|*|all": {"member": "marked", "rate_judged_marked": 0.80,
                               "ci95": [0.70, 0.88], "n_tokens": 50, "calibration": "validated"},
        "better|q|k|k|*|all": {"member": "plain", "rate_judged_marked": 0.04,
                               "ci95": [0.01, 0.10], "n_tokens": 48, "calibration": "validated"},
        "better|zˤ|z|zˤ|*|all": {"member": "marked", "rate_judged_marked": 0.75,
                                  "ci95": [0.60, 0.86], "n_tokens": 40},
        "MIN|q|k|q|*|all": {"rate_judged_marked": 0.5, "ci95": [0.4, 0.6], "n_tokens": 10},
        "bad|q|k|k|*|all": {"member": "plain", "verdict": "INCONCLUSIVE",
                            "rate_not_for_conclusions": 0.3, "n_tokens": 12},
    }}
    ppath = tmp_path / "probe.json"
    ppath.write_text(json.dumps(probe))
    code, rep, _, _ = _run(tmp_path, scenario, probes=[("kab", str(ppath))])
    assert code == 0
    entry = rep["probes"]["kab"]
    assert entry["status"] == "OK"
    keys = [c["key"] for c in entry["cells"]]
    assert keys == sorted(keys) and len(keys) == 5
    pairs = {(p["model"], p["pair"], p["position"], p["novelty"]): p for p in entry["pairs"]}
    qk = pairs[("better", "q|k", "*", "all")]
    assert qk["recall_rate"] == pytest.approx(0.80)          # q recall (marked member)
    assert qk["false_alarm_rate"] == pytest.approx(0.04)     # k false alarm (plain member)
    assert qk["marked_phone"] == "q" and qk["plain_phone"] == "k"
    zz = pairs[("better", "zˤ|z", "*", "all")]
    assert zz["recall_rate"] == pytest.approx(0.75) and zz["false_alarm_rate"] is None
    assert zz["false_alarm"] is None
    mn = pairs[("MIN", "q|k", "*", "all")]                    # key-only cell: fields from the key
    assert mn["recall_rate"] == pytest.approx(0.5)
    assert mn["recall"]["member"] == "marked" and mn["recall"]["phone"] == "q"
    bad = pairs[("bad", "q|k", "*", "all")]
    assert bad["false_alarm_rate"] is None                   # unvalidated: not a conclusion
    assert bad["false_alarm"]["rate_not_for_conclusions"] == pytest.approx(0.3)


def test_missing_arm_file_is_recorded_not_crashed(tmp_path, scenario):
    out = tmp_path / "o.json"
    code = rc.main([str(out), "--parent", f"parent={scenario['parent']}",
                    "--arms", f"better={scenario['better']}",
                    "--arms", f"ghost={tmp_path / 'does-not-exist.json'}"])
    assert code == 4
    rep = json.loads(out.read_text())
    assert rep["arms"]["better"]["status"] == "OK"
    assert rep["arms"]["ghost"]["status"] == "ERROR"
    assert "does-not-exist" in rep["arms"]["ghost"]["error"]
    assert any(e["scope"] == "arm" and e["name"] == "ghost" for e in rep["errors"])
    # a gate on the missing arm is INCONCLUSIVE (fail-closed), still no traceback
    out2 = tmp_path / "o2.json"
    gpath = tmp_path / "g.json"
    gpath.write_text(json.dumps(
        {"acquisition": [{"arm": "ghost", "language": "fr", "ci_upper_max": 0.0}]}))
    code2 = rc.main([str(out2), "--parent", f"parent={scenario['parent']}",
                     "--arms", f"ghost={tmp_path / 'does-not-exist.json'}",
                     "--gates", str(gpath)])
    assert code2 == 4
    rep2 = json.loads(out2.read_text())
    assert rep2["gates"][0]["verdict"] == "INCONCLUSIVE"


def test_markdown_and_deterministic_output(tmp_path, scenario):
    gates = {"retention_macro": [{"arm": "better", "point_max": 0.008, "ci_upper_max": 0.015},
                                 {"arm": "worse", "point_max": 0.008, "ci_upper_max": 0.015}]}
    code, rep, out1, md = _run(tmp_path, scenario, gates=gates, md=True)
    assert code == 1
    text = md.read_text()
    assert "better" in text and "worse" in text
    assert "cs, fr" in text and "yo" not in text.split("Calibrated languages")[1].splitlines()[0]
    assert "| PASS | retention_macro | better |" in text
    assert "| FAIL | retention_macro | worse |" in text
    # rerun: byte-identical JSON (deterministic ordering)
    out2 = tmp_path / "again.json"
    gpath = tmp_path / "gates.json"
    args = [str(out2), "--parent", f"parent={scenario['parent']}",
            "--arms", f"better={scenario['better']}", f"worse={scenario['worse']}",
            "--gates", str(gpath), "--boot", "200"]
    assert rc.main(args) == 1
    assert out2.read_bytes() == out1.read_bytes()
