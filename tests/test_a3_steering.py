"""Pure tests for Track C A3 steering machinery (DESIGN_A3 sections 3/5).

Covers experiments/prosody/a3_steering.py (pure-numpy LOO Delta builder) and the
opt-in ``steering`` mode of experiments/prosody/activation_patching.py (spec syntax,
Delta provenance verification, steering arithmetic). No torch model, no GPU, no worker:
the GPU hook path is smoke-validated by the coordinator on a worker, not here.

Run on the dev machine: python3 -m pytest -q tests/test_a3_steering.py
"""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import a3_steering as a3
from experiments.prosody import activation_capture as ac
from experiments.prosody import activation_patching as ap

REPO = Path(__file__).resolve().parents[1]
LAYER12 = "transformer.layers.12"


def _hash(pair_id):
    return hashlib.sha256(f"capture:{pair_id}".encode()).hexdigest()


def _hashes(*pair_ids):
    return {p: _hash(p) for p in pair_ids}


def _rows():
    """Four pairs, dim 3, k=1. Hand-computed LOO means for held-out p2 are in the test."""
    return {
        "p1": {"host": [[0.0, 0.0, 0.0]], "mod": [[3.0, 0.0, 0.0]], "wrong": [[0.0, 3.0, 0.0]]},
        "p2": {"host": [[9.0, 9.0, 9.0]], "mod": [[9.0, 9.0, 9.0]], "wrong": [[9.0, 9.0, 9.0]]},
        "p3": {"host": [[1.0, 1.0, 1.0]], "mod": [[1.0, 4.0, 1.0]], "wrong": [[4.0, 1.0, 1.0]]},
        "p4": {"host": [[2.0, 0.0, 2.0]], "mod": [[5.0, 0.0, 5.0]], "wrong": [[2.0, 6.0, 5.0]]},
    }


def _row(fn, ipa):
    return {"filename": fn, "ipa": ipa, "language": "pt", "speaker": "s1",
            "audio": f"/d/{fn}.wav", "prompt_audio": "/d/prompt.wav"}


def _pair_a():
    pairs, unpaired = ac.select_pairs([_row("pairA__base", "a z a"),
                                       _row("pairA__replace_nasal", "a z̃ a")])
    assert unpaired == [] and len(pairs) == 1
    return pairs[0]


def example_c1_spec(**over):
    """Cell C1 runner spec (DESIGN_A3 section 4): delta_tgt @ target, alpha 1.0, L12."""
    spec = {
        "schema": ap.SCHEMA,
        "name": "a3-c1-dtgt-target-l12-a1.0-host",
        "checkpoint": "/ckpt/TRIM25P-S23@500.pt",
        "donor_checkpoint": "/ckpt/TRIM25P-S23@500.pt",
        "donor_captures": {"pairA": "captures/pairA__capture.npz"},
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1", "k": 1},
        "steering": {
            "delta_files": {"pairA": "deltas/pairA__delta.npz"},
            "vectors": ["tgt"],
            "coordinate_system": "symbol",
            "sign": 1,
        },
        "sites": [{"layer": LAYER12, "alpha": 1.0}],
        "note": "Track C A3 C1: LOPO delta_tgt at anchored target span, L12 alpha=1.0 (DESIGN_A3)",
    }
    spec.update(over)
    return spec


def example_c6_spec(**over):
    """Cell C6 runner spec: delta_tgt + delta_wrong @ target, alpha 1.0 each, L12."""
    spec = example_c1_spec(
        name="a3-c6-dtgtplusdwrong-target-l12-a1.0-host",
        steering={
            "delta_files": {"pairA": "deltas/pairA__delta.npz"},
            "vectors": ["tgt", "wrong"],
            "coordinate_system": "symbol",
            "sign": 1,
        },
        note="Track C A3 C6: LOPO delta_tgt+delta_wrong same-site sum, L12 alpha=1.0 ea. (DESIGN_A3)",
    )
    spec.update(over)
    return spec


# --- builder: hand-computed LOO means ------------------------------------------

def test_builder_hand_computed_loo_means_and_norms():
    rows = _rows()
    res = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    # estimators p1,p3,p4: tgt diffs [3,0,0],[0,3,0],[3,0,3] -> mean [2,1,1]
    np.testing.assert_allclose(res["delta_tgt"], [[2.0, 1.0, 1.0]])
    # wrong diffs [0,3,0],[3,0,0],[0,6,3] -> mean [1,3,1]
    np.testing.assert_allclose(res["delta_wrong"], [[1.0, 3.0, 1.0]])
    # zs diffs [3,-3,0],[-3,3,0],[3,-6,0] -> mean [1,-2,0] == tgt - wrong
    np.testing.assert_allclose(res["delta_zs"], [[1.0, -2.0, 0.0]])
    np.testing.assert_allclose(res["delta_zs"], res["delta_tgt"] - res["delta_wrong"])
    assert res["norms"]["tgt"] == pytest.approx(float(np.sqrt(6.0)))
    assert res["norms"]["wrong"] == pytest.approx(float(np.sqrt(11.0)))
    assert res["norms"]["zs"] == pytest.approx(float(np.sqrt(5.0)))
    prov = res["provenance"]
    assert prov["held_out_pair_id"] == "p2"
    assert prov["estimator_pair_ids"] == ["p1", "p3", "p4"]
    assert prov["layer"] == LAYER12 and prov["coordinate_system"] == "symbol"
    assert prov["k"] == 1 and prov["dim"] == 3
    assert prov["capture_hashes"] == _hashes("p1", "p3", "p4")
    assert prov["vector_names"] == ["tgt", "wrong", "zs"]


def test_builder_loo_exclusion_invariance_mutating_held_out():
    rows = _rows()
    base = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    mutated = copy.deepcopy(rows)
    for cond in ("host", "mod", "wrong"):
        mutated["p2"][cond] = (np.asarray(mutated["p2"][cond]) + 1000.0).tolist()
    got = a3.compute_loo_delta(mutated, "p2", layer=12, capture_hashes=_hashes(*rows))
    for key in ("delta_tgt", "delta_wrong", "delta_zs"):
        assert np.array_equal(base[key], got[key]), key
    assert base["norms"] == got["norms"]
    assert base["provenance"] == got["provenance"]
    # Sanity (non-vacuous): mutating an *estimator* row does move the Delta.
    moved = copy.deepcopy(rows)
    moved["p1"]["mod"] = [[30.0, 0.0, 0.0]]
    got2 = a3.compute_loo_delta(moved, "p2", layer=12, capture_hashes=_hashes(*rows))
    assert not np.allclose(base["delta_tgt"], got2["delta_tgt"])


def test_builder_never_reads_held_out_rows():
    rows = _rows()
    base = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    garbage = _rows()
    garbage["p2"] = {"host": [[float("nan")]], "mod": "not-an-array", "wrong": None}
    got = a3.compute_loo_delta(garbage, "p2", layer=12, capture_hashes=_hashes(*rows))
    assert np.array_equal(base["delta_tgt"], got["delta_tgt"])
    assert base["norms"] == got["norms"]


def test_builder_k2_layer0_and_tgt_only():
    rows = {
        "p1": {"host": [[0.0, 0.0], [1.0, 1.0]], "mod": [[1.0, 0.0], [1.0, 3.0]], "wrong": None},
        "p2": {"host": [[5.0, 5.0], [5.0, 5.0]], "mod": [[9.0, 9.0], [9.0, 9.0]], "wrong": None},
        "p3": {"host": [[0.0, 0.0], [0.0, 0.0]], "mod": [[3.0, 0.0], [0.0, 1.0]], "wrong": None},
    }
    res = a3.compute_loo_delta(rows, "p2", layer=0, capture_hashes=_hashes(*rows), k=2)
    # tgt diffs p1 [1,0],[0,2]; p3 [3,0],[0,1] -> mean [2,0],[0,1.5]
    np.testing.assert_allclose(res["delta_tgt"], [[2.0, 0.0], [0.0, 1.5]])
    assert res["delta_wrong"] is None and res["delta_zs"] is None
    assert res["provenance"]["vector_names"] == ["tgt"]
    assert res["provenance"]["layer"] == "transformer.layers.0"
    assert res["k"] == 2 and res["dim"] == 2
    assert res["norms"]["tgt"] == pytest.approx(float(np.sqrt(4.0 + 2.25)))


def test_builder_refusals():
    rows = _rows()
    with pytest.raises(a3.A3SteeringError, match="not in rows_by_pair"):
        a3.compute_loo_delta(rows, "nope", layer=12, capture_hashes=_hashes(*rows))
    with pytest.raises(a3.A3SteeringError, match="no estimator"):
        a3.compute_loo_delta({"p1": rows["p1"]}, "p1", layer=12)
    bad_dim = copy.deepcopy(rows)
    bad_dim["p1"]["mod"] = [[1.0, 2.0]]
    with pytest.raises(a3.A3SteeringError, match="estimator shape"):
        a3.compute_loo_delta(bad_dim, "p2", layer=12, capture_hashes=_hashes(*rows))
    bad_finite = copy.deepcopy(rows)
    bad_finite["p3"]["host"] = [[float("inf"), 0.0, 0.0]]
    with pytest.raises(a3.A3SteeringError, match="non-finite"):
        a3.compute_loo_delta(bad_finite, "p2", layer=12, capture_hashes=_hashes(*rows))
    mixed_wrong = copy.deepcopy(rows)
    mixed_wrong["p1"]["wrong"] = None
    with pytest.raises(a3.A3SteeringError, match="mixed|subset"):
        a3.compute_loo_delta(mixed_wrong, "p2", layer=12, capture_hashes=_hashes(*rows))
    with pytest.raises(a3.A3SteeringError, match="missing estimator"):
        a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes={"p1": _hash("p1")})
    with pytest.raises(a3.A3SteeringError, match="sha256"):
        a3.compute_loo_delta(rows, "p2", layer=12,
                             capture_hashes={"p1": "zz", "p3": _hash("p3"), "p4": _hash("p4")})
    with pytest.raises(a3.A3SteeringError, match="locked.*symbol"):
        a3.compute_loo_delta(rows, "p2", layer=12, coordinate_system="token",
                             capture_hashes=_hashes(*rows))
    with pytest.raises(a3.A3SteeringError, match="does not match"):
        a3.compute_loo_delta(rows, "p2", layer=12, k=2, capture_hashes=_hashes(*rows))


def test_builder_without_hashes_records_empty_lineage():
    rows = _rows()
    res = a3.compute_loo_delta(rows, "p2", layer=12)  # no capture_hashes supplied
    assert res["provenance"]["capture_hashes"] == {}
    assert res["provenance"]["capture_hashes_complete"] is False


# --- steering arithmetic (pure) ---------------------------------------------------

def test_alpha_zero_identity_arithmetic():
    orig, delta = [1.0, -2.0, 4.0], [10.0, 20.0, -4.0]
    assert ap.steering_row(orig, delta, 0.0) == orig
    assert ap.steering_row(orig, delta, 0.0) is orig
    assert ap.steering_row(tuple(orig), delta, 0) == tuple(orig)
    arr = np.asarray(orig)
    assert ap.steering_row(arr, np.asarray(delta), 0.0) is arr
    rows_o, rows_d = [[1.0, 2.0], [3.0, 4.0]], [[10.0, 10.0], [20.0, 20.0]]
    assert ap.steering_rows(rows_o, rows_d, 0.0) == rows_o
    assert ap.steering_row_multi(orig, [delta, delta], 0.0) == orig
    # C9 plumbing: alpha=0 site spec is the null spec.
    assert ap.is_null(example_c1_spec(sites=[{"layer": LAYER12, "alpha": 0.0}]))


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 1.0])
def test_steering_row_equals_blend_toward_target_plus_delta(alpha):
    # Gate-0b semantics: steering == anchored blend with donor = target + Delta.
    t, d = [1.0, -2.0, 4.0], [10.0, 20.0, -4.0]
    donor = [x + y for x, y in zip(t, d)]
    assert ap.steering_row(t, d, alpha) == ap.blend_row(t, donor, alpha)
    assert ap.steering_row(t, d, alpha, sign=-1) == ap.blend_row(
        t, [x - y for x, y in zip(t, d)], alpha)


def test_steering_row_sign_and_refusals():
    assert ap.steering_row([10.0, 10.0], [1.0, 2.0], 1.0, sign=-1) == [9.0, 8.0]  # C11 form
    assert ap.steering_row([10.0, 10.0], [1.0, 2.0], 0.5) == [10.5, 11.0]
    with pytest.raises(ValueError):
        ap.steering_row([1.0], [1.0], 0.5, sign=0)
    with pytest.raises(ValueError):
        ap.steering_row([1.0], [1.0], 0.5, sign=True)
    with pytest.raises(ValueError):  # length mismatch refuses even at alpha 0 (blend discipline)
        ap.steering_row([1.0, 2.0], [1.0], 0.0)
    with pytest.raises(ValueError):
        ap.steering_row([1.0], [1.0], 1.5)
    with pytest.raises(ValueError):
        ap.steering_rows([[1.0]], [[1.0], [2.0]], 0.5)


def test_two_vector_sum_semantics():
    t, d1, d2 = [0.0, 0.0], [1.0, 2.0], [10.0, 20.0]
    assert ap.steering_row_multi(t, [d1, d2], 1.0) == [11.0, 22.0]
    assert ap.steering_row_multi(t, [d1, d2], 0.5) == [5.5, 11.0]
    assert ap.steering_row_multi(t, [d1, d2], 1.0, sign=-1) == [-11.0, -22.0]
    with pytest.raises(ValueError):
        ap.steering_row_multi(t, [], 1.0)
    with pytest.raises(ValueError):
        ap.steering_row_multi(t, [[1.0]], 1.0)
    # combine_delta_vectors (file matrices): C6 sums tgt+wrong before scaling.
    vecs = {"tgt": np.array([[1.0, 2.0]]), "wrong": np.array([[10.0, 20.0]])}
    np.testing.assert_allclose(ap.combine_delta_vectors(vecs, ["tgt", "wrong"]), [[11.0, 22.0]])
    np.testing.assert_allclose(ap.combine_delta_vectors(vecs, ["tgt", "wrong"], sign=-1),
                               [[-11.0, -22.0]])
    np.testing.assert_allclose(ap.combine_delta_vectors(vecs, ["wrong"]), [[10.0, 20.0]])
    with pytest.raises(ap.SpecError, match="no delta_"):
        ap.combine_delta_vectors(vecs, ["zs"])
    with pytest.raises(ap.SpecError, match="twice"):
        ap.combine_delta_vectors(vecs, ["tgt", "tgt"])


# --- provenance verification ----------------------------------------------------

def _valid_provenance():
    rows = _rows()
    return a3.compute_loo_delta(rows, "p2", layer=12,
                                capture_hashes=_hashes(*rows))["provenance"]


def test_provenance_refusal_on_leaked_pair():
    base = _valid_provenance()
    assert ap.verify_delta_provenance(base, held_out_pair_id="p2", layer=LAYER12,
                                      vectors=["tgt"], k=1) is base

    def mutated(fn):
        prov = copy.deepcopy(base)
        fn(prov)
        return prov

    def check(prov, pattern, **kw):
        args = dict(held_out_pair_id="p2", layer=LAYER12, vectors=["tgt"], k=1)
        args.update(kw)
        with pytest.raises(ap.SpecError, match=pattern):
            ap.verify_delta_provenance(prov, **args)

    # The core LOO leak: estimator list includes the held-out pair itself.
    check(mutated(lambda p: p.__setitem__("estimator_pair_ids", ["p1", "p2", "p3"])),
          "INCLUDES the held-out pair")
    check(mutated(lambda p: p.__setitem__("held_out_pair_id", "pX")), "held_out_pair_id")
    check(mutated(lambda p: p.__setitem__("layer", "transformer.layers.0")), "layer")
    check(mutated(lambda p: p.__setitem__("coordinate_system", "token")), "coordinate_system")
    check(mutated(lambda p: p.pop("capture_hashes")), "missing required field")
    check(mutated(lambda p: p.__setitem__("capture_hashes", {})), "cover exactly")
    check(mutated(lambda p: p["capture_hashes"].__setitem__("pX", _hash("pX"))), "cover exactly")
    check(mutated(lambda p: p["capture_hashes"].pop("p1")), "cover exactly")
    check(mutated(lambda p: p["capture_hashes"].__setitem__("p1", "zz")), "sha256")
    check(mutated(lambda p: p.__setitem__("vector_names", ["tgt"])), "lacks requested",
          vectors=["wrong"])
    check(mutated(lambda p: p["norms"].pop("tgt")), "no norm")
    check(mutated(lambda p: p.__setitem__("k", 2)), "k=2")


def _delta_data(res, tamper=None):
    prov = copy.deepcopy(res["provenance"])
    if tamper:
        tamper(prov)
    data = {"delta_tgt": np.asarray(res["delta_tgt"], dtype=np.float32),
            "provenance_json": np.asarray(json.dumps(prov, sort_keys=True))}
    if res["delta_wrong"] is not None:
        data["delta_wrong"] = np.asarray(res["delta_wrong"], dtype=np.float32)
    if res["delta_zs"] is not None:
        data["delta_zs"] = np.asarray(res["delta_zs"], dtype=np.float32)
    return data


def test_validate_delta_capture_roundtrip_and_hash_lineage(tmp_path):
    rows = _rows()
    res = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    path = a3.write_delta_file(tmp_path / "p2__delta.npz", res)
    vecs2, prov2 = a3.read_delta_file(path)
    assert prov2 == res["provenance"]
    np.testing.assert_allclose(vecs2["tgt"], res["delta_tgt"], rtol=1e-6)

    rec = ap.validate_delta_capture(ap.load_delta_file(path), held_out_pair_id="p2",
                                    layer=LAYER12, vectors=["tgt", "wrong"], k=1,
                                    capture_hashes=_hashes("p1", "p3", "p4"))
    assert rec["provenance"]["held_out_pair_id"] == "p2"
    assert rec["hash_verified_pair_ids"] == ["p1", "p3", "p4"]
    assert rec["hash_unverified_pair_ids"] == []
    assert rec["norms"]["tgt"] == pytest.approx(float(np.sqrt(6.0)), rel=1e-5)
    assert rec["norms"]["wrong"] == pytest.approx(float(np.sqrt(11.0)), rel=1e-5)

    # No donor lineage supplied: hashes format-checked, reported unverified.
    rec2 = ap.validate_delta_capture(ap.load_delta_file(path), held_out_pair_id="p2",
                                     layer=LAYER12, vectors=["tgt"], k=1)
    assert rec2["hash_verified_pair_ids"] == []
    assert rec2["hash_unverified_pair_ids"] == ["p1", "p3", "p4"]
    # A declared donor hash that disagrees with provenance refuses.
    bad = _hashes("p1", "p3", "p4")
    bad["p1"] = _hash("other")
    with pytest.raises(ap.SpecError, match="capture hash mismatch"):
        ap.validate_delta_capture(ap.load_delta_file(path), held_out_pair_id="p2",
                                  layer=LAYER12, vectors=["tgt"], k=1, capture_hashes=bad)
    # Builder file without any hashes refuses at the runner (fail closed).
    res_nh = a3.compute_loo_delta(rows, "p2", layer=12)
    path_nh = a3.write_delta_file(tmp_path / "p2__delta_nh.npz", res_nh)
    with pytest.raises(ap.SpecError, match="cover exactly"):
        ap.validate_delta_capture(ap.load_delta_file(path_nh), held_out_pair_id="p2",
                                  layer=LAYER12, vectors=["tgt"], k=1)


def test_validate_delta_capture_leak_and_tampered_norm_refuse():
    rows = _rows()
    res = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    leaked = _delta_data(res, tamper=lambda p: p.__setitem__(
        "estimator_pair_ids", ["p1", "p2", "p3", "p4"]))
    with pytest.raises(ap.SpecError, match="INCLUDES the held-out pair"):
        ap.validate_delta_capture(leaked, held_out_pair_id="p2", layer=LAYER12,
                                  vectors=["tgt"], k=1)
    tampered = _delta_data(res, tamper=lambda p: p["norms"].__setitem__("tgt", 99.0))
    with pytest.raises(ap.SpecError, match="norm"):
        ap.validate_delta_capture(tampered, held_out_pair_id="p2", layer=LAYER12,
                                  vectors=["tgt"], k=1)
    wrong_layer = _delta_data(res)
    with pytest.raises(ap.SpecError, match="layer"):
        ap.validate_delta_capture(wrong_layer, held_out_pair_id="p2",
                                  layer="transformer.layers.0", vectors=["tgt"], k=1)


def test_preflight_deltas_coverage_and_happy_path(tmp_path):
    delta_path = tmp_path / "deltas/pairA__delta.npz"
    rows = {
        "pairA": {"host": [[0.0, 0.0]], "mod": [[1.0, 1.0]], "wrong": [[0.0, 1.0]]},
        "pairB": {"host": [[0.0, 0.0]], "mod": [[3.0, 1.0]], "wrong": [[0.0, 3.0]]},
    }
    res = a3.compute_loo_delta(rows, "pairA", layer=12, capture_hashes=_hashes(*rows))
    a3.write_delta_file(delta_path, res)
    spec = example_c1_spec()  # delta_files {"pairA": "deltas/pairA__delta.npz"}
    out = ap.preflight_deltas(spec, [{"base": "pairA"}], base_dir=tmp_path)
    assert out["pairA"]["provenance"]["estimator_pair_ids"] == ["pairB"]
    assert out["pairA"]["path"] == str(delta_path)
    assert len(out["pairA"]["path_sha256"]) == 64
    # Donor lineage cross-check: matching estimator hash verifies, wrong one refuses.
    ok = ap.preflight_deltas(spec, [{"base": "pairA"}], base_dir=tmp_path,
                             donor_hashes={"pairB": _hash("pairB")})
    assert ok["pairA"]["hash_verified_pair_ids"] == ["pairB"]
    with pytest.raises(ap.SpecError, match="capture hash mismatch"):
        ap.preflight_deltas(spec, [{"base": "pairA"}], base_dir=tmp_path,
                            donor_hashes={"pairB": _hash("nope")})
    with pytest.raises(ap.SpecError, match="missing"):
        ap.preflight_deltas(spec, [{"base": "pairA"}, {"base": "pairB"}], base_dir=tmp_path)
    with pytest.raises(ap.SpecError, match="extra"):
        ap.preflight_deltas(spec, [{"base": "pairB"}], base_dir=tmp_path)


# --- spec syntax ------------------------------------------------------------------

def test_spec_steering_c1_c6_examples_validate():
    c1 = ap.validate_spec(example_c1_spec())
    assert c1["steering"] == {"delta_files": {"pairA": "deltas/pairA__delta.npz"},
                              "vectors": ["tgt"], "coordinate_system": "symbol", "sign": 1}
    assert c1["anchored"] == {"mode": "A1", "k": 1}
    assert c1["sites"] == [{"layer": LAYER12, "frame_range": None, "alpha": 1.0}]
    assert not ap.is_null(c1)
    c6 = ap.validate_spec(example_c6_spec())
    assert c6["steering"]["vectors"] == ["tgt", "wrong"]
    assert ap.spec_sha(example_c1_spec()) != ap.spec_sha(example_c6_spec())
    # C9 plumbing form: same steering spec at alpha 0 is the null spec.
    assert ap.is_null(example_c1_spec(sites=[{"layer": LAYER12, "alpha": 0.0}]))
    # C7 distant form: anchored A1D + steering spec validates (span resolution refuses
    # per item on short suffixes -- see distant-span reuse test below).
    c7 = ap.validate_spec(example_c1_spec(anchored={"mode": "A1D", "k": 1}))
    assert c7["anchored"] == {"mode": "A1D", "k": 1} and c7["steering"]["vectors"] == ["tgt"]
    # C11 abolition-diagnostic form: sign -1 on the mod target.
    c11 = ap.validate_spec(example_c1_spec(
        direction={"target": "mod", "donor": "host"},
        steering={"delta_files": {"pairA": "deltas/pairA__delta.npz"}, "vectors": ["tgt"],
                  "coordinate_system": "symbol", "sign": -1}))
    assert c11["steering"]["sign"] == -1 and c11["direction"]["target"] == "mod"


def _steering_bad_specs():
    def mut(fn):
        spec = copy.deepcopy(example_c1_spec())
        fn(spec)
        return spec

    def set_st(key, value):
        return lambda s: s["steering"].__setitem__(key, value)

    return [
        mut(lambda s: s.pop("anchored")),
        mut(lambda s: s.__setitem__("sites", [{"layer": "transformer.layers.*", "alpha": 1.0}])),
        mut(lambda s: s.__setitem__("sites", [{"layer": LAYER12, "alpha": 1.0},
                                              {"layer": "transformer.layers.0", "alpha": 1.0}])),
        mut(set_st("coordinate_system", "token")),
        mut(set_st("vectors", [])),
        mut(set_st("vectors", ["bogus"])),
        mut(set_st("vectors", ["tgt", "tgt"])),
        mut(set_st("sign", 0)),
        mut(set_st("sign", True)),
        mut(set_st("delta_files", {})),
        mut(set_st("delta_files", {"pairA": "deltas/pairA.json"})),
        mut(set_st("bogus_key", 1)),
        mut(lambda s: s.__setitem__("steering", "tgt")),
        mut(lambda s: s.__setitem__("donor_pairing", {"pairA": "pairA"})),
        mut(lambda s: s.__setitem__("anchored", {"mode": "A1", "k": 1, "wrong_modifier": True})),
    ]


@pytest.mark.parametrize("bad", _steering_bad_specs())
def test_spec_steering_refusals(bad):
    with pytest.raises(ap.SpecError):
        ap.validate_spec(bad)


def test_legacy_spec_shape_unchanged_without_steering():
    legacy = {"schema": ap.SCHEMA, "name": "gate0b-l12", "checkpoint": "/ckpt/t.pt",
              "donor_captures": {"pairA": "donors/pairA__capture.npz"},
              "direction": {"target": "host", "donor": "mod"},
              "anchored": {"mode": "A1", "k": 1},
              "sites": [{"layer": LAYER12, "alpha": 1.0}]}
    norm = ap.validate_spec(legacy)
    assert "steering" not in norm and "donor_pairing" not in norm
    assert set(ap.FIELD_DESCRIPTIONS) >= {"steering", "anchored"}


# --- distant-span refusal reuse -----------------------------------------------------

def test_distant_span_refusal_reuse():
    from experiments.prosody.anchored_span import AnchoredSpanError, segment_distant_span
    from experiments.prosody.anchored_span import classify_pair
    host = ["a", "b", "c", "d", "e", "f", "g", "h"]
    mod = ["a", "b", "X", "d", "e", "f", "g", "h"]  # diff at 2, suffix len 5
    al = classify_pair(host, mod)
    assert segment_distant_span(al, 1) == ((6,), (6,))
    with pytest.raises(AnchoredSpanError):  # the existing refusal steering reuses
        segment_distant_span(al, 1, min_gap=6)
    # Through the runner resolver (A1D = C7/C8 application span): long suffix resolves...
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1D", "k": 1}) == ((6,), (6,))
    # ...short suffix refuses fail-closed (missing-sample stratum, never a nearer span).
    short_host, short_mod = ["a", "b", "c", "d"], ["a", "X", "c", "d"]
    with pytest.raises(ap.SpecError, match="distant span|past last segment"):
        ap.resolve_anchored_span(short_host, short_mod, {"mode": "A1D", "k": 1})


# --- factory construction (pure) -----------------------------------------------------

def test_factory_construction_with_steering_delta_records(tmp_path):
    pair = _pair_a()
    pairs, _ = ac.select_pairs([pair["host"], pair["mod"]])
    rows = {"pairA": {"host": [[0.0, 0.0]], "mod": [[1.0, 1.0]], "wrong": [[0.0, 1.0]]},
            "pairB": {"host": [[0.0, 0.0]], "mod": [[3.0, 1.0]], "wrong": [[0.0, 3.0]]}}
    res = a3.compute_loo_delta(rows, "pairA", layer=12, capture_hashes=_hashes(*rows))
    delta_path = a3.write_delta_file(tmp_path / "pairA__delta.npz", res)
    record = ap.validate_delta_capture(ap.load_delta_file(delta_path),
                                       held_out_pair_id="pairA", layer=LAYER12,
                                       vectors=["tgt"], k=1)
    record.update({"path": str(delta_path), "path_sha256": ap._sha256_file(delta_path)})
    loaded_donors = {"pairA": {"tokens_hash": np.asarray(ap.expected_tokens_hash(pair))}}
    gen = ap.make_generate_patched("/tmp/ap_a3_factory_out", pairs, example_c1_spec(),
                                   loaded_donors, delta_files_loaded={"pairA": record})
    assert callable(gen)
    with pytest.raises(ap.SpecError, match="missing|extra"):
        ap.make_generate_patched("/tmp/ap_a3_factory_out", pairs, example_c1_spec(),
                                 loaded_donors, delta_files_loaded={"other": record})


# --- a3review fixes: F2 factory re-verification, F4 completeness, F5 locked cells -----
# --- (F7 compute_all coverage, F8 legacy golden) ---------------------------------------


def test_unrequested_vector_tamper_refused():
    # F4: a tampered vector the run does not even request must refuse -- norm
    # recomputation covers every stored vector, not only requested ones.
    rows = _rows()
    res = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    # Provenance norm for the unrequested "wrong" vector is lied about.
    data = _delta_data(res, tamper=lambda p: p["norms"].__setitem__("wrong", 99.0))
    with pytest.raises(ap.SpecError, match="norm"):
        ap.validate_delta_capture(data, held_out_pair_id="p2", layer=LAYER12,
                                  vectors=["tgt"], k=1)
    # The stored array itself is scaled (its recomputed norm no longer matches).
    data2 = _delta_data(res)
    data2["delta_wrong"] = data2["delta_wrong"] * np.float32(3.0)
    with pytest.raises(ap.SpecError, match="norm"):
        ap.validate_delta_capture(data2, held_out_pair_id="p2", layer=LAYER12,
                                  vectors=["tgt"], k=1)
    # Sanity (non-vacuous): the untampered file validates for a tgt-only run, and
    # the returned norms now cover every stored vector.
    rec = ap.validate_delta_capture(_delta_data(res), held_out_pair_id="p2", layer=LAYER12,
                                    vectors=["tgt"], k=1)
    assert set(rec["norms"]) == {"tgt", "wrong", "zs"}


def test_provenance_vector_names_must_match_file_arrays():
    # F4: set(provenance vector_names) must equal set(file delta keys), fail closed.
    rows = _rows()
    res = a3.compute_loo_delta(rows, "p2", layer=12, capture_hashes=_hashes(*rows))
    # Provenance claims only tgt, but the file also stores wrong/zs arrays.
    data = _delta_data(res, tamper=lambda p: p.__setitem__("vector_names", ["tgt"]))
    with pytest.raises(ap.SpecError, match="vector_names"):
        ap.parse_delta_capture(data)
    with pytest.raises(ap.SpecError, match="vector_names"):
        ap.validate_delta_capture(data, held_out_pair_id="p2", layer=LAYER12,
                                  vectors=["tgt"], k=1)
    # Provenance claims wrong/zs, but the file stores only delta_tgt.
    data2 = {"delta_tgt": np.asarray(res["delta_tgt"], dtype=np.float32),
             "provenance_json": np.asarray(json.dumps(res["provenance"], sort_keys=True))}
    with pytest.raises(ap.SpecError, match="vector_names"):
        ap.validate_delta_capture(data2, held_out_pair_id="p2", layer=LAYER12,
                                  vectors=["tgt"], k=1)


def test_spec_steering_a2_segment_final_sec68():
    # Sec.68 lifts the DESIGN_A3 sec.4 exclusion for the preregistered A2
    # follow-up: segment-final steering at k=1 is admitted; A2 with k!=1
    # still refuses (anchored normaliser); A1/A1D unchanged.
    norm = ap.validate_spec(example_c1_spec(anchored={"mode": "A2", "k": 1}))
    assert norm["anchored"] == {"mode": "A2", "k": 1}
    with pytest.raises(ap.SpecError, match="A2 has no k"):
        ap.validate_spec(example_c1_spec(anchored={"mode": "A2", "k": 2}))
    # defence in depth: direct _normalise_steering call with A2 k!=1 refuses
    # on its own check (not only via the upstream anchored normaliser)
    with pytest.raises(ap.SpecError, match="k=1"):
        ap._normalise_steering(
            {"delta_files": {}, "vectors": ["tgt"], "coordinate_system": "symbol"},
            [{"layer": "transformer.layers.12", "alpha": 1.0}],
            {"mode": "A2", "k": 2})
    for mode in ("A1", "A1D"):
        norm = ap.validate_spec(example_c1_spec(anchored={"mode": mode, "k": 1}))
        assert norm["anchored"]["mode"] == mode


def test_spec_steering_vector_whitelist_locked():
    # F5: only [tgt] / [wrong] / [zs] / [tgt, wrong] (C1-C6, in this order) pass;
    # any other subset or order refuses at spec time.
    def with_vectors(vecs):
        return example_c1_spec(steering={
            "delta_files": {"pairA": "deltas/pairA__delta.npz"},
            "vectors": vecs, "coordinate_system": "symbol", "sign": 1})

    for vecs in (["tgt"], ["wrong"], ["zs"], ["tgt", "wrong"]):
        assert ap.validate_spec(with_vectors(vecs))["steering"]["vectors"] == vecs
    for vecs in (["tgt", "zs"], ["wrong", "zs"], ["tgt", "wrong", "zs"],
                 ["wrong", "tgt"], ["zs", "tgt"]):
        with pytest.raises(ap.SpecError, match="vectors"):
            ap.validate_spec(with_vectors(vecs))
    # Missing required steering keys refuse (never defaulted).
    no_vectors = example_c1_spec(steering={
        "delta_files": {"pairA": "deltas/pairA__delta.npz"},
        "coordinate_system": "symbol", "sign": 1})
    with pytest.raises(ap.SpecError, match="vectors"):
        ap.validate_spec(no_vectors)
    no_deltas = example_c1_spec(steering={
        "vectors": ["tgt"], "coordinate_system": "symbol", "sign": 1})
    with pytest.raises(ap.SpecError, match="delta_files"):
        ap.validate_spec(no_deltas)


def test_spec_steering_exact_layer_shape():
    # F5: Gate-0b specs use transformer.layers.<N> (build_gate0b.py:69); steering
    # requires exactly that shape at spec time -- arbitrary strings refuse now,
    # not late at runtime resolution.
    for layer in ("transformer.layers.0", "transformer.layers.6", "transformer.layers.12",
                  "transformer.layers.18", "transformer.layers.23"):
        norm = ap.validate_spec(example_c1_spec(sites=[{"layer": layer, "alpha": 1.0}]))
        assert norm["sites"][0]["layer"] == layer
    for layer in ("foo.bar", "layers.12", "transformer.layers", "transformer.layers.x",
                  "transformer.layers.*", "transformer.layers.-1", "encoder_output"):
        with pytest.raises(ap.SpecError, match="layer"):
            ap.validate_spec(example_c1_spec(sites=[{"layer": layer, "alpha": 1.0}]))


def test_compute_all_loo_deltas_each_held_out_gets_its_own_delta():
    # F7: compute_all_loo_deltas is the production entry (RECEIPT example); each
    # held-out pair must get its OWN LOO delta -- a mutation returning one pair's
    # delta for all held-outs must fail here.
    rows = _rows()
    all_deltas = a3.compute_all_loo_deltas(rows, layer=12, capture_hashes=_hashes(*rows))
    assert set(all_deltas) == set(rows)
    for pid, res in all_deltas.items():
        expected = a3.compute_loo_delta(rows, pid, layer=12, capture_hashes=_hashes(*rows))
        assert res["provenance"]["held_out_pair_id"] == pid
        assert pid not in res["provenance"]["estimator_pair_ids"]
        assert res["provenance"] == expected["provenance"]
        assert res["norms"] == expected["norms"]
        for key in ("delta_tgt", "delta_wrong", "delta_zs"):
            np.testing.assert_allclose(res[key], expected[key])
    # Mutation guard: held-outs genuinely differ (p1 tgt mean [1,1,1] vs p2 [2,1,1]).
    np.testing.assert_allclose(all_deltas["p1"]["delta_tgt"], [[1.0, 1.0, 1.0]])
    np.testing.assert_allclose(all_deltas["p2"]["delta_tgt"], [[2.0, 1.0, 1.0]])
    assert not np.allclose(all_deltas["p1"]["delta_tgt"], all_deltas["p2"]["delta_tgt"])
    assert all_deltas["p1"]["provenance"]["estimator_pair_ids"] == ["p2", "p3", "p4"]
    assert all_deltas["p2"]["provenance"]["estimator_pair_ids"] == ["p1", "p3", "p4"]


def _factory_setup(tmp_path):
    pair = _pair_a()
    pairs, _ = ac.select_pairs([pair["host"], pair["mod"]])
    rows = {"pairA": {"host": [[0.0, 0.0]], "mod": [[1.0, 1.0]], "wrong": [[0.0, 1.0]]},
            "pairB": {"host": [[0.0, 0.0]], "mod": [[3.0, 1.0]], "wrong": [[0.0, 3.0]]}}
    res = a3.compute_loo_delta(rows, "pairA", layer=12, capture_hashes=_hashes(*rows))
    delta_path = a3.write_delta_file(tmp_path / "pairA__delta.npz", res)
    record = ap.validate_delta_capture(ap.load_delta_file(delta_path),
                                       held_out_pair_id="pairA", layer=LAYER12,
                                       vectors=["tgt"], k=1)
    record.update({"path": str(delta_path), "path_sha256": ap._sha256_file(delta_path)})
    loaded_donors = {"pairA": {"tokens_hash": np.asarray(ap.expected_tokens_hash(pair))}}
    return pairs, loaded_donors, record


def test_factory_loaded_delta_records_reverified_at_construction(tmp_path):
    # F2: the delta_files_loaded path must not trust hand-built records -- provenance
    # and shape/norm checks re-run at construction, keyed to spec held-out/layer/k.
    pairs, loaded_donors, record = _factory_setup(tmp_path)
    gen = ap.make_generate_patched("/tmp/ap_a3_factory_out", pairs, example_c1_spec(),
                                   loaded_donors, delta_files_loaded={"pairA": record})
    assert callable(gen)  # sanity: the genuine preflight record still constructs

    leaked = copy.deepcopy(record)
    leaked["provenance"]["estimator_pair_ids"] = ["pairA", "pairB"]  # held-out leaks in
    leaked["provenance"]["capture_hashes"]["pairA"] = _hash("pairA")
    with pytest.raises(ap.SpecError, match="INCLUDES the held-out pair"):
        ap.make_generate_patched("/tmp/ap_a3_factory_out", pairs, example_c1_spec(),
                                 loaded_donors, delta_files_loaded={"pairA": leaked})

    wrong_layer = copy.deepcopy(record)
    wrong_layer["provenance"]["layer"] = "transformer.layers.0"
    with pytest.raises(ap.SpecError, match="layer"):
        ap.make_generate_patched("/tmp/ap_a3_factory_out", pairs, example_c1_spec(),
                                 loaded_donors, delta_files_loaded={"pairA": wrong_layer})

    # Malformed record: refuses at construction with SpecError, never a KeyError
    # mid-generate (the pre-fix factory accepted it and crashed at item build).
    malformed = copy.deepcopy(record)
    del malformed["vectors"]
    with pytest.raises(ap.SpecError, match="vectors"):
        ap.make_generate_patched("/tmp/ap_a3_factory_out", pairs, example_c1_spec(),
                                 loaded_donors, delta_files_loaded={"pairA": malformed})


def test_legacy_gate0b_spec_normalisation_golden():
    # F8: byte-identity pin for a minimal legacy (non-steering) Gate-0b-style spec
    # (shape of reviews/20261221_gate0a/build_gate0b.py:70-81). The A3 fixes must
    # not change legacy normalisation -- exact dict, exact JSON, exact sha.
    ckpt = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
    cap_out = "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B"
    note = ("Track C Gate-0b (TRIM25P pool rerun of Gate-0a) L12 alpha=1.0 mod->host "
            "(reviews/20261221_gate0a/DESIGN_GATE0B.md)")
    spec = {
        "schema": ap.SCHEMA,
        "name": "gate0b-l12-a1.0-host<-mod",
        "checkpoint": ckpt,
        "donor_checkpoint": ckpt,
        "donor_captures": {"pairA": f"{cap_out}/pairA__capture.npz"},
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1", "k": 1},
        "sites": [{"layer": "transformer.layers.12", "alpha": 1.0}],
        "note": note,
    }
    expected = {
        "schema": "upb-activation-patch/1",
        "name": "gate0b-l12-a1.0-host<-mod",
        "checkpoint": ckpt,
        "donor_checkpoint": ckpt,
        "donor_captures": {"pairA": f"{cap_out}/pairA__capture.npz"},
        "direction": {"target": "host", "donor": "mod"},
        "sites": [{"layer": "transformer.layers.12", "frame_range": None, "alpha": 1.0}],
        "anchored": {"mode": "A1", "k": 1},
        "note": note,
    }
    norm = ap.validate_spec(spec)
    assert norm == expected
    assert "steering" not in norm
    assert json.dumps(norm, ensure_ascii=False, sort_keys=True) == '{"anchored": {"k": 1, "mode": "A1"}, "checkpoint": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt", "direction": {"donor": "mod", "target": "host"}, "donor_captures": {"pairA": "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B/pairA__capture.npz"}, "donor_checkpoint": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt", "name": "gate0b-l12-a1.0-host<-mod", "note": "Track C Gate-0b (TRIM25P pool rerun of Gate-0a) L12 alpha=1.0 mod->host (reviews/20261221_gate0a/DESIGN_GATE0B.md)", "schema": "upb-activation-patch/1", "sites": [{"alpha": 1.0, "frame_range": null, "layer": "transformer.layers.12"}]}'
    assert ap.spec_sha(spec) == "fd19e563032a9d97c023ab2a49c32c3089fd31516f03bc8d7e26c054907a182c"


# --- import discipline ----------------------------------------------------------------

def test_no_torch_imports_in_a3_modules():
    code = ("import sys; from experiments.prosody import a3_steering, activation_patching; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout
    for rel in ("experiments/prosody/a3_steering.py", "experiments/prosody/activation_patching.py"):
        for line in (REPO / rel).read_text(encoding="utf-8").splitlines():
            assert not line.startswith(("import torch", "from torch")), (rel, line)
