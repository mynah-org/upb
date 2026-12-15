"""Pure tests for experiments/prosody/weight_delta.py.

Synthetic numpy state dicts only: no torch checkpoint files, no torch
import at module level. The torch loader (load_checkpoint) is therefore
NOT exercised here -- it needs a worker smoke with a real checkpoint
(see the module docstring). CLI loading is exercised through .npz
fixtures and injected/monkeypatched loaders.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import weight_delta as wd

REPO = Path(__file__).resolve().parents[1]
SQRT2 = math.sqrt(2.0)


def a(*vals, dtype=np.float64):
    return np.array(vals, dtype=dtype)


# --- import discipline -------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import weight_delta; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/weight_delta.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "import upbn", "from upbn")), line


# --- group_deltas: hand-computed case ---------------------------------------
#
# model.w: base [3,4,0,0] (norm 5) -> other [6,8,0,0]: delta norm 5, rel 1, cos 1
# model.b: base [0,0] (norm 0)   -> other [3,4]:       delta norm 5, rel None, cos None
# cpe.seg: base [1,0]            -> other [0,1]:       delta norm sqrt2, rel sqrt2, cos 0
# bos_emb: base [2,0]            -> other [2,0]:       delta norm 0, rel 0, cos 1 (no-dot key)

def hand_states():
    base = {"model.w": a(3, 4, 0, 0), "model.b": a(0, 0), "cpe.seg": a(1, 0), "bos_emb": a(2, 0)}
    other = {"model.w": a(6, 8, 0, 0), "model.b": a(3, 4), "cpe.seg": a(0, 1), "bos_emb": a(2, 0)}
    return base, other


def test_group_of_prefix_rule():
    assert wd.group_of("model.flow_lm.w") == "model"
    assert wd.group_of("cpe.seg.weight") == "cpe"
    assert wd.group_of("bos_emb") == "bos_emb"
    with pytest.raises(ValueError):
        wd.group_of("")


def test_group_deltas_hand_computed_tensors():
    base, other = hand_states()
    rep = wd.group_deltas(base, other)
    t = rep["tensors"]
    assert t["model.w"]["delta_norm"] == pytest.approx(5.0)
    assert t["model.w"]["relative_delta_norm"] == pytest.approx(1.0)
    assert t["model.w"]["cosine_base_other"] == pytest.approx(1.0)
    assert t["model.b"]["delta_norm"] == pytest.approx(5.0)
    assert t["model.b"]["relative_delta_norm"] is None     # zero base norm: undefined, not 0
    assert t["model.b"]["cosine_base_other"] is None
    assert t["cpe.seg"]["delta_norm"] == pytest.approx(SQRT2)
    assert t["cpe.seg"]["relative_delta_norm"] == pytest.approx(SQRT2)
    assert t["cpe.seg"]["cosine_base_other"] == pytest.approx(0.0)
    assert t["bos_emb"]["group"] == "bos_emb"
    assert t["bos_emb"]["relative_delta_norm"] == pytest.approx(0.0)
    assert rep["per_tensor"] is rep["tensors"] and rep["per_group"] is rep["groups"]


def test_group_deltas_hand_computed_groups_and_overall():
    base, other = hand_states()
    rep = wd.group_deltas(base, other)
    g = rep["groups"]["model"]   # concatenated [3,4,0,0,0,0] vs [6,8,0,0,3,4]
    assert g["base_norm"] == pytest.approx(5.0)
    assert g["other_norm"] == pytest.approx(math.sqrt(125.0))
    assert g["delta_norm"] == pytest.approx(math.sqrt(50.0))
    assert g["relative_delta_norm"] == pytest.approx(math.sqrt(50.0) / 5.0)
    assert g["cosine_base_other"] == pytest.approx(50.0 / (5.0 * math.sqrt(125.0)))
    assert g["tensors_compared"] == 2 and g["tensors"] == 2
    assert rep["groups"]["cpe"]["cosine_base_other"] == pytest.approx(0.0)
    ov = rep["overall"]          # base_sq 25+0+1+4=30, delta_sq 25+25+2+0=52
    assert ov["base_norm"] == pytest.approx(math.sqrt(30.0))
    assert ov["delta_norm"] == pytest.approx(math.sqrt(52.0))
    assert ov["tensors_compared"] == 4


def test_group_deltas_top_by_relative_excludes_undefined():
    base, other = hand_states()
    rep = wd.group_deltas(base, other)
    top = rep["top_tensors_by_relative_delta"]
    assert [r["tensor"] for r in top] == ["cpe.seg", "model.w", "bos_emb"]  # model.b (None) excluded
    assert wd.top_tensors_by_relative_delta(rep, n=1)[0]["tensor"] == "cpe.seg"
    assert wd.top_tensors_by_relative_delta(rep["tensors"], n=0) == []


def test_group_deltas_mismatch_is_reported_not_dropped():
    base = {"model.w": a(1, 2), "model.x": a(3.0), "cpe.a": a(1.0)}
    other = {"model.w": np.array([[1.0], [2.0]]), "model.y": a(1, 2), "cpe.a": a(2.0)}
    rep = wd.group_deltas(base, other)
    assert rep["only_in_base"] == ["model.x"] and rep["only_in_other"] == ["model.y"]
    assert rep["shape_mismatch"] == ["model.w"]
    assert rep["tensors"]["model.w"]["status"] == "shape_mismatch"
    assert rep["tensors"]["model.w"]["delta_norm"] is None
    assert rep["tensors"]["model.w"]["base_norm"] == pytest.approx(math.sqrt(5.0))
    assert rep["tensors"]["model.x"]["base_norm"] == pytest.approx(3.0)
    assert rep["tensors"]["model.y"]["other_norm"] == pytest.approx(math.sqrt(5.0))
    # group aggregates cover the compared subset only (cpe.a doubled: rel 1, cos 1)
    assert rep["groups"]["cpe"]["relative_delta_norm"] == pytest.approx(1.0)
    mg = rep["groups"]["model"]  # nothing comparable in this group
    assert mg["tensors_compared"] == 0 and mg["base_norm"] is None and mg["delta_norm"] is None
    assert mg["shape_mismatch"] == ["model.w"] and mg["only_in_base"] == ["model.x"]
    assert rep["overall"]["tensors_compared"] == 1


def test_group_deltas_fails_closed():
    with pytest.raises(ValueError, match="no comparable tensors"):
        wd.group_deltas({"model.a": a(1.0)}, {"cpe.b": a(1.0)})
    with pytest.raises(ValueError, match="empty"):
        wd.group_deltas({}, {"model.a": a(1.0)})
    with pytest.raises(ValueError, match="non-finite"):
        wd.group_deltas({"model.a": a(1.0)}, {"model.a": a(float("inf"))})
    with pytest.raises(ValueError, match="non-finite"):
        wd.group_deltas({"model.a": a(float("nan"))}, {"model.a": a(1.0)})
    with pytest.raises(ValueError, match="real numeric"):
        wd.group_deltas({"model.a": np.array([1j])}, {"model.a": np.array([1j])})
    with pytest.raises(ValueError, match="real numeric"):
        wd.group_deltas({"model.a": np.array(["x"])}, {"model.a": np.array(["y"])})
    with pytest.raises(TypeError):
        wd.group_deltas([("model.a", a(1.0))], {"model.a": a(1.0)})


# --- task vectors + cosines ---------------------------------------------------
#
# va = [model (1,0), cpe (0,1)]  (norm sqrt2)
# vb = [model (0,2), cpe (0,1)]  (norm sqrt5)   dot = 1 -> cos 1/sqrt10 overall

def task_fixtures():
    parent = {"model.w": a(1, 0), "cpe.a": a(1, 1)}
    va = wd.make_task_vector(parent, {"model.w": a(2, 0), "cpe.a": a(1, 2)})
    vb = {"model.w": a(0, 2), "cpe.a": a(0, 1)}   # caller-prepared
    return parent, va, vb


def test_make_task_vector_delta_and_exclusions():
    parent, va, _ = task_fixtures()
    assert np.array_equal(va["model.w"], a(1, 0)) and np.array_equal(va["cpe.a"], a(0, 1))
    grown = wd.make_task_vector(parent, {"model.w": np.zeros((3,)), "cpe.a": a(2, 2), "new.t": a(1.0)})
    assert set(grown) == {"cpe.a"}   # shape-mismatched and only-in-other tensors excluded, auditable
    assert wd.task_vector is wd.make_task_vector
    # fp16 inputs: delta is kept in float32, not rounded back to fp16
    v16 = wd.make_task_vector({"model.w": np.array([0.0], dtype=np.float16)},
                              {"model.w": np.array([0.1], dtype=np.float16)})
    assert v16["model.w"].dtype == np.float32
    assert v16["model.w"][0] == pytest.approx(float(np.float16(0.1)), rel=1e-6)


def test_task_vector_cosines_hand_computed():
    _, va, vb = task_fixtures()
    out = wd.task_vector_cosines({"vb": vb, "va": va})
    assert out["vectors"] == ["va", "vb"]
    pair = out["pairs"]["va"]["vb"]
    assert pair["groups"]["model"]["cosine"] == pytest.approx(0.0)
    assert pair["groups"]["cpe"]["cosine"] == pytest.approx(1.0)
    assert pair["overall"]["cosine"] == pytest.approx(1.0 / math.sqrt(10.0))
    assert pair["overall"]["norm_a"] == pytest.approx(SQRT2)
    assert pair["overall"]["norm_b"] == pytest.approx(math.sqrt(5.0))
    assert pair["overall"]["tensors_compared"] == 2
    assert "va" not in out["pairs"]["vb"]  # single direction, sorted names


def test_task_vector_cosines_aligned_opposite_and_zero():
    v = {"model.w": a(1, 2)}
    out = wd.task_vector_cosines({"par": v, "same": {"model.w": a(2, 4)},
                                  "opp": {"model.w": a(-1, -2)}, "zero": {"model.w": a(0, 0)}})
    p = out["pairs"]
    assert p["opp"]["par"]["overall"]["cosine"] == pytest.approx(-1.0)
    assert p["par"]["same"]["overall"]["cosine"] == pytest.approx(1.0)
    assert p["par"]["zero"]["overall"]["cosine"] is None       # zero norm: undefined
    assert p["par"]["zero"]["overall"]["norm_b"] == pytest.approx(0.0)


def test_task_vector_cosines_disjoint_and_invalid():
    out = wd.task_vector_cosines({"x": {"model.w": a(1.0)}, "y": {"cpe.a": a(1.0)}})
    pair = out["pairs"]["x"]["y"]
    assert pair["overall"]["cosine"] is None and pair["overall"]["tensors_compared"] == 0
    assert pair["only_in_a"] == ["model.w"] and pair["only_in_b"] == ["cpe.a"]
    assert wd.task_vector_cosines({"only": {"model.w": a(1.0)}})["pairs"] == {"only": {}}
    with pytest.raises(ValueError, match="empty"):
        wd.task_vector_cosines({})
    with pytest.raises(ValueError, match="empty"):
        wd.task_vector_cosines({"x": {}})


# --- merge ---------------------------------------------------------------------
#
# base + 0.5*d1 + 2*d2  (d1 sparse: no model.b)
# model.w [[1,2],[3,4]] -> [[1.5, 6.5],[3.5, 4.5]]; cpe [10,20]->[11,28]; model.b [5,5]->[7,3]

def merge_fixtures():
    base = {"model.w": np.array([[1.0, 2.0], [3.0, 4.0]]), "cpe.a": a(10, 20), "model.b": a(5, 5)}
    d1 = {"model.w": np.ones((2, 2)), "cpe.a": a(2, 0)}
    d2 = {"model.w": a(0, 2, 0, 0).reshape(2, 2), "cpe.a": a(0, 4), "model.b": a(1, -1)}
    return base, d1, d2


def test_merge_arithmetic_mapping_and_pairs_forms_agree():
    base, d1, d2 = merge_fixtures()
    expected_w = [[1.5, 6.5], [3.5, 4.5]]
    m1 = wd.merge(base, {"d1": (0.5, d1), "d2": (2.0, d2)})
    m2 = wd.merge(base, [(0.5, d1), (2.0, d2)])
    m3 = wd.merge(base, [("d1", 0.5, d1), ("d2", 2.0, d2)])
    for m in (m1, m2, m3):
        assert np.array_equal(m["model.w"], np.array(expected_w))
        assert np.array_equal(m["cpe.a"], a(11, 28))
        assert np.array_equal(m["model.b"], a(7, 3))
    # unit-weight mapping form: base + d1 + d2
    m4 = wd.merge(base, {"d1": d1, "d2": d2})
    assert np.array_equal(m4["model.b"], a(6, 4))
    # inputs untouched
    assert np.array_equal(base["model.w"], [[1.0, 2.0], [3.0, 4.0]])


def test_merge_empty_returns_independent_copy():
    base, _, _ = merge_fixtures()
    m = wd.merge(base, {})
    assert np.array_equal(m["cpe.a"], base["cpe.a"]) and m["cpe.a"] is not base["cpe.a"]
    m["cpe.a"][0] = -1.0
    assert base["cpe.a"][0] == 10.0


def test_merge_dtype_and_wrong_keys_fail_closed():
    base = {"model.w": a(1, 2, dtype=np.float32)}
    m = wd.merge(base, {"d": (1.0, {"model.w": a(1, 1)})})
    assert m["model.w"].dtype == np.float32 and np.array_equal(m["model.w"], a(2, 3, dtype=np.float32))
    with pytest.raises(ValueError, match="not in base"):
        wd.merge(base, {"d": (1.0, {"model.z": a(1.0)})})
    with pytest.raises(ValueError, match="shape"):
        wd.merge(base, {"d": (1.0, {"model.w": a(1, 2, 3)})})
    with pytest.raises(ValueError, match="finite"):
        wd.merge(base, {"d": (float("inf"), {"model.w": a(1, 1)})})
    with pytest.raises(TypeError):
        wd.merge(base, {"d": (True, {"model.w": a(1, 1)})})
    with pytest.raises(ValueError, match="duplicate"):
        wd.merge(base, [("d", 1.0, {"model.w": a(1, 1)}), ("d", 1.0, {"model.w": a(1, 1)})])
    with pytest.raises(TypeError):
        wd.merge(base, {"d": "not-a-delta"})


# --- norm_ratio_report ---------------------------------------------------------
#
# model.w norm 5, cpe.seg norm 2, model.b norm 1, encoder.mod norm 0; total sqrt30

def test_norm_ratio_report_sorted_ratios_and_conditioning():
    state = {"model.w": np.array([[3.0, 4.0]]), "cpe.seg": a(0, 2), "model.b": a(1, 0, 0, 0),
             "encoder.mod": a(0.0)}
    rep = wd.norm_ratio_report(state)
    assert [t["tensor"] for t in rep["tensors"]] == ["model.w", "cpe.seg", "model.b", "encoder.mod"]
    assert rep["tensors"][0]["norm"] == pytest.approx(5.0)
    assert rep["tensors"][0]["rms"] == pytest.approx(5.0 / SQRT2)
    assert rep["tensors"][1]["ratio_to_max_norm"] == pytest.approx(0.4)
    assert rep["total_norm"] == pytest.approx(math.sqrt(30.0))
    assert rep["groups"]["model"]["norm"] == pytest.approx(math.sqrt(26.0))
    assert rep["groups"]["model"]["ratio_to_total_norm"] == pytest.approx(math.sqrt(26.0 / 30.0))
    assert rep["norm_ratio_by_group"]["cpe"] == pytest.approx(2.0 / math.sqrt(30.0))
    cond = rep["conditioning"]   # default substrings: cpe + encoder -> norm sqrt(4+0)=2
    assert cond["tensors"] == ["cpe.seg", "encoder.mod"]
    assert cond["norm"] == pytest.approx(2.0)
    assert cond["ratio_to_total_norm"] == pytest.approx(2.0 / math.sqrt(30.0))


def test_norm_ratio_report_custom_and_absent_conditioning():
    state = {"model.w": a(3, 4), "model.b": a(1.0)}
    rep = wd.norm_ratio_report(state, conditioning_substrings=("model.w",))
    assert rep["conditioning"]["norm"] == pytest.approx(5.0)
    none_rep = wd.norm_ratio_report(state)
    assert none_rep["conditioning"]["tensors"] == []
    assert none_rep["conditioning"]["norm"] is None and none_rep["conditioning"]["ratio_to_total_norm"] is None
    zero = wd.norm_ratio_report({"model.w": a(0, 0)})
    assert zero["total_norm"] == 0.0 and zero["tensors"][0]["ratio_to_max_norm"] is None
    assert zero["groups"]["model"]["ratio_to_total_norm"] is None
    with pytest.raises(ValueError, match="empty"):
        wd.norm_ratio_report({})
    with pytest.raises(ValueError, match="non-empty"):
        wd.norm_ratio_report(state, conditioning_substrings=("",))


# --- split / flatten ------------------------------------------------------------

def test_split_flatten_roundtrip():
    state = {"model.w": a(1, 2), "model.b": a(3.0), "cpe.seg.weight": a(4.0), "bos_emb": a(5.0)}
    grouped = wd.split_by_group(state)
    assert set(grouped["model"]) == {"w", "b"} and grouped["cpe"]["seg.weight"] is state["cpe.seg.weight"]
    assert grouped["bos_emb"] == {"": state["bos_emb"]}
    flat = wd.flatten_grouped_state(grouped)
    assert set(flat) == set(state)
    for k in state:
        assert np.array_equal(flat[k], state[k])
    with pytest.raises(ValueError, match="dot-free"):
        wd.flatten_grouped_state({"bad.group": {"w": a(1.0)}})


# --- npz loader -------------------------------------------------------------------

def test_load_npz_state(tmp_path):
    p = tmp_path / "s.npz"
    np.savez(p, **{"model.w": np.array([1, 2], dtype=np.int64), "cpe.a": np.array([0.5], dtype=np.float64)})
    out = wd.load_npz_state(p)
    assert out["model.w"].dtype == np.float32 and np.array_equal(out["model.w"], a(1, 2, dtype=np.float32))
    assert out["cpe.a"].dtype == np.float32
    with pytest.raises(FileNotFoundError):
        wd.load_npz_state(tmp_path / "missing.npz")
    empty = tmp_path / "e.npz"
    np.savez(empty)
    with pytest.raises(ValueError, match="empty"):
        wd.load_npz_state(empty)


# --- CLI ----------------------------------------------------------------------------

def save_npz(path, state):
    np.savez(path, **state)
    return path


def cli_npz_fixtures(tmp_path):
    """base: model [1,0], cpe [1,0]. armA delta model [1,0], cpe [0,1];
    armB delta model [0,1], cpe [1,0]. Both arms: rel 1 per tensor (tie)."""
    base = save_npz(tmp_path / "base.npz", {"model.w": a(1, 0), "cpe.a": a(1, 0)})
    arm_a = save_npz(tmp_path / "a.npz", {"model.w": a(2, 0), "cpe.a": a(1, 1)})
    arm_b = save_npz(tmp_path / "b.npz", {"model.w": a(1, 1), "cpe.a": a(2, 0)})
    return base, arm_a, arm_b


def test_cli_npz_json_shape_and_content(tmp_path):
    base, arm_a, arm_b = cli_npz_fixtures(tmp_path)
    out = tmp_path / "out.json"
    rc = wd.main(["--base", str(base), "--weights", "ema", "--arms", f"armA={arm_a}",
                  "--arms", f"armB={arm_b}", "--out", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == wd.SCHEMA and rep["weights"] == "ema"
    assert rep["base"] == str(base) and rep["base_loader"] == "npz" and rep["base_weights_applied"] is None
    assert list(rep["arms"]) == ["armA", "armB"]
    arm = rep["arms"]["armA"]
    assert arm["loader"] == "npz" and arm["weights_applied"] is None and arm["tensors_compared"] == 2
    assert arm["overall"]["delta_norm"] == pytest.approx(SQRT2)
    assert arm["groups"]["model"]["relative_delta_norm"] == pytest.approx(1.0)
    assert [t["tensor"] for t in arm["top10_tensors_by_relative_delta"]] == ["cpe.a", "model.w"]  # tie -> name
    pair = rep["task_vector_cosines"]["pairs"]["armA"]["armB"]
    assert pair["overall"]["cosine"] == pytest.approx(0.0)
    assert rep["task_vector_cosines"]["vectors"] == ["armA", "armB"]


def test_cli_output_is_deterministic(tmp_path):
    base, arm_a, arm_b = cli_npz_fixtures(tmp_path)
    outs = []
    for i in (1, 2):
        out = tmp_path / f"out{i}.json"
        assert wd.main(["--base", str(base), "--arms", f"B={arm_b},A={arm_a}",
                        "--out", str(out)]) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert list(json.loads(outs[0])["arms"]) == ["A", "B"]  # sorted, not CLI order


def test_cli_injected_loader_receives_weights(tmp_path):
    seen = []
    states = {"base.pt": {"model.w": a(1, 0)}, "arm.pt": {"model.w": a(3, 0)}}

    def fake_loader(path, weights):
        seen.append((Path(path).name, weights))
        return states[Path(path).name]

    out = tmp_path / "o.json"
    rc = wd.main(["--base", "base.pt", "--weights", "raw", "--arms", "x=arm.pt",
                  "--out", str(out)], loader=fake_loader)
    assert rc == 0 and seen == [("base.pt", "raw"), ("arm.pt", "raw")]
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["arms"]["x"]["loader"] == "injected" and rep["arms"]["x"]["weights_applied"] == "raw"
    assert rep["arms"]["x"]["overall"]["relative_delta_norm"] == pytest.approx(2.0)


def test_cli_monkeypatched_load_checkpoint(tmp_path, monkeypatch):
    def fake_load(path, weights="ema"):
        return {"model.w": a(1, 0)} if "base" in str(path) else {"model.w": a(1, 3)}

    monkeypatch.setattr(wd, "load_checkpoint", fake_load)
    out = tmp_path / "o.json"
    rc = wd.main(["--base", str(tmp_path / "base.pt"), "--arms", f"arm={tmp_path}/arm.pt",
                  "--out", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["arms"]["arm"]["loader"] == "torch" and rep["arms"]["arm"]["weights_applied"] == "ema"
    assert rep["arms"]["arm"]["overall"]["delta_norm"] == pytest.approx(3.0)


def test_cli_top_n_truncates(tmp_path):
    base_state = {f"model.t{i:02d}": a(1.0) for i in range(12)}
    arm_state = {f"model.t{i:02d}": a(1.0 + (i + 1)) for i in range(12)}  # rel = i+1, descending t11..t00

    def loader(path, weights):
        return base_state if "base" in str(path) else arm_state

    out = tmp_path / "o.json"
    assert wd.main(["--base", "base.pt", "--arms", "x=arm.pt", "--out", str(out)], loader=loader) == 0
    top = json.loads(out.read_text(encoding="utf-8"))["arms"]["x"]["top10_tensors_by_relative_delta"]
    assert len(top) == 10 and top[0]["tensor"] == "model.t11" and top[-1]["tensor"] == "model.t02"


def test_parse_arm_specs_forms_and_errors():
    assert wd.parse_arm_specs(["a=x.pt", "b=y.pt"]) == [("a", Path("x.pt")), ("b", Path("y.pt"))]
    assert wd.parse_arm_specs(["a=x.pt,b=y.pt"]) == [("a", Path("x.pt")), ("b", Path("y.pt"))]
    for bad in (["noequals"], ["=x.pt"], ["a="], ["a b=x.pt"], ["a=x.pt", "a=y.pt"], []):
        with pytest.raises(ValueError):
            wd.parse_arm_specs(bad)


def test_cli_validation_fails_before_loading(tmp_path):
    calls = []

    def loader(path, weights):
        calls.append(str(path))
        return {"model.w": a(1.0)}

    out = tmp_path / "o.json"
    with pytest.raises(SystemExit) as exc:   # duplicate arm name
        wd.main(["--base", "b.pt", "--arms", "a=x.pt", "--arms", "a=y.pt", "--out", str(out)], loader=loader)
    assert exc.value.code == 2 and calls == [] and not out.exists()
    with pytest.raises(SystemExit) as exc:   # missing required args
        wd.main([], loader=loader)
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:   # bad weights choice
        wd.main(["--base", "b.pt", "--weights", "bogus", "--arms", "a=x.pt", "--out", str(out)], loader=loader)
    assert exc.value.code == 2 and calls == []


def test_cli_runtime_failure_writes_no_output(tmp_path, capsys):
    base = save_npz(tmp_path / "base.npz", {"model.w": a(1.0)})
    arm = save_npz(tmp_path / "arm.npz", {"cpe.a": a(1.0)})   # nothing comparable
    out = tmp_path / "o.json"
    rc = wd.main(["--base", str(base), "--arms", f"x={arm}", "--out", str(out)])
    assert rc == 1 and not out.exists() and "no comparable tensors" in capsys.readouterr().err
    rc = wd.main(["--base", str(tmp_path / "missing.npz"), "--arms", f"x={arm}", "--out", str(out)])
    assert rc == 1 and not out.exists()
