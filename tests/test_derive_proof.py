"""Tests of the whole-checkpoint equality proof of the derivation tools (experiments/r9/next/derive_eos_ckpt.py).
Pure Python: tensors are stood in for by a small class with dtype / shape; the torch path runs on a worker."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import derive_eos_ckpt as de  # noqa: E402


class T:
    def __init__(self, vals, dtype="f32"):
        self.vals, self.dtype, self.shape = list(vals), dtype, (len(vals),)


EQ = lambda x, y: x.dtype == y.dtype and x.shape == y.shape and x.vals == y.vals      # noqa: E731


def ck():
    return {"schema": "s/2", "step": 1000, "config": {"seed": 1, "sources": {"a": "h"}}, "cpe_config": {"arm": "hybrid_v3", "shuffle_map": {"z": "ʁ"}},
            "model": {"flow_lm.out_eos.weight": T([1, 2]), "flow_lm.out_eos.bias": T([0]), "flow_lm.x": T([3])},
            "ema": {"model.flow_lm.out_eos.weight": T([1, 2]), "model.flow_lm.x": T([3])}, "cpe": {"w": T([5])},
            "optimizer": {"state": {0: {"exp_avg": T([0, 0])}}, "param_groups": [{"lr": 1e-4, "params": [0, 1]}]}, "sampler": ("a", 3)}


ALLOW = {("model", "flow_lm.out_eos.weight"), ("model", "flow_lm.out_eos.bias")}
diff = lambda a, b, allow=ALLOW: de.tree_diff(a, b, allow, tensor_equal=EQ)             # noqa: E731


def test_only_the_allowed_tensors_may_differ():
    a, b = ck(), ck()
    b["model"]["flow_lm.out_eos.weight"] = T([9, 9]); b["model"]["flow_lm.out_eos.bias"] = T([1])
    assert diff(a, b) == []
    b["ema"]["model.flow_lm.out_eos.weight"] = T([9, 9])                     # the other weight set's head is NOT allowed
    assert diff(a, b) == ["ema.model.flow_lm.out_eos.weight"]


@pytest.mark.parametrize("mutate,where", [
    (lambda c: c["optimizer"]["state"][0].__setitem__("exp_avg", T([0, 1])), "optimizer.state.0.exp_avg"),
    (lambda c: c["optimizer"]["param_groups"][0].__setitem__("lr", 2e-4), "optimizer.param_groups.0.lr"),
    (lambda c: c["config"]["sources"].__setitem__("a", "other"), "config.sources.a"),
    (lambda c: c.__setitem__("step", 1001), "step"),
    (lambda c: c.__setitem__("extra", 1), "extra (missing on one side)"),
    (lambda c: c["model"].pop("flow_lm.x"), "model.flow_lm.x (missing on one side)"),
    (lambda c: c["cpe"].__setitem__("w", T([5], "f16")), "cpe.w"),
    (lambda c: c.__setitem__("sampler", ("a", 4)), "sampler.1"),
    (lambda c: c.__setitem__("sampler", ["a", 3]), "sampler (type)"),
    (lambda c: c["optimizer"]["param_groups"].append({}), "optimizer.param_groups (length)"),
    (lambda c: c["cpe"].__setitem__("w", [5]), "cpe.w"),
])
def test_every_other_difference_is_found(mutate, where):
    a, b = ck(), ck()
    mutate(b)
    assert diff(a, b) == [where]


def test_objects_without_equality_are_reported_not_assumed_equal():
    class Odd:
        def __eq__(self, other):
            raise RuntimeError("no")
    a, b = ck(), ck()
    a["odd"], b["odd"] = Odd(), Odd()
    assert diff(a, b) == ["odd"]


def test_publish_names_the_file_only_after_a_passed_proof(tmp_path):
    p = tmp_path / "checkpoint.pt"
    (tmp_path / "checkpoint.pt.unverified").write_bytes(b"x")
    assert de.publish(str(p) + ".unverified", str(p), False) == str(p) + ".FAILED_PROOF" and not p.exists()
    (tmp_path / "checkpoint.pt.unverified").write_bytes(b"x")
    assert de.publish(str(p) + ".unverified", str(p), True) == str(p) and p.exists()


def test_check_weights_refuses_the_other_weight_set_and_failed_derivations(tmp_path):
    (tmp_path / "derivation.json").write_text(json.dumps({"status": "COMPLETE", "head_valid_for_weights": "raw"}))
    de.check_weights(str(tmp_path), "raw")
    with pytest.raises(RuntimeError):
        de.check_weights(str(tmp_path), "ema")
    (tmp_path / "derivation.json").write_text(json.dumps({"status": "FAILED", "head_valid_for_weights": "raw"}))
    with pytest.raises(RuntimeError):
        de.check_weights(str(tmp_path), "raw")


def test_an_allowed_path_is_the_whole_path_not_the_key_name():
    a, b = {"model": {"k": T([1])}, "ema": {"k": T([1])}}, {"model": {"k": T([2])}, "ema": {"k": T([2])}}
    assert de.tree_diff(a, b, {("model", "k")}, tensor_equal=EQ) == ["ema.k"]


def test_numpy_arrays_are_compared_by_numpy_not_handed_to_the_tensor_comparison():
    np = pytest.importorskip("numpy")
    boom = lambda x, y: (_ for _ in ()).throw(TypeError("a tensor comparison was called on a numpy array"))     # noqa: E731
    a, b = {"rng": ("MT19937", np.arange(4, dtype="uint32"), 3)}, {"rng": ("MT19937", np.arange(4, dtype="uint32"), 3)}
    assert de.tree_diff(a, b, set(), tensor_equal=boom) == []
    b["rng"][1][2] = 9
    assert de.tree_diff(a, b, set(), tensor_equal=boom) == ["rng.1"]
    assert de.tree_diff({"x": np.zeros(2, "float32")}, {"x": np.zeros(2, "float64")}, set(), tensor_equal=boom) == ["x"]
    assert de.tree_diff({"x": np.zeros(2)}, {"x": T([0, 0])}, set(), tensor_equal=EQ) == ["x"]                  # an array on one side, a tensor on the other
