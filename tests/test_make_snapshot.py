"""make_snapshot.py on a small synthetic checkpoint: weights kept tensor for tensor, optimizer dropped, the source
never touched, and every way of producing a wrong snapshot refused or detected (torch, CPU, isolated directory)."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_snapshot", ROOT / "tools" / "storage" / "make_snapshot.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def source(tmp_path, name="checkpoint_001000.pt", **over):
    g = torch.Generator().manual_seed(7)
    w = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    ck = {"schema": "upb-native-full-checkpoint/2", "step": 1000, "model": {"a.weight": w(8, 4), "a.bias": w(8), "n.steps": torch.tensor(3)}, "cpe": {"e.weight": w(5, 4)},
          "ema": {"model.a.weight": w(8, 4), "cpe.e.weight": w(5, 4)}, "cpe_config": {"dim": 4}, "optimizer": {"state": {0: {"exp_avg": w(8, 4), "exp_avg_sq": w(8, 4)}}, "param_groups": [{"lr": 1e-5}]},
          "acq_sampler": {"pos": 3, "order": [2, 0, 1]}, "rng_cpu": torch.get_rng_state(), "config": {"seed": 1}, **over}
    p = tmp_path / name
    torch.save(ck, p)
    return p, ck


def test_snapshot_keeps_every_weight_drops_only_the_optimizer_and_leaves_the_source_alone(tmp_path):
    src, ck = source(tmp_path)
    before = (src.stat().st_size, src.stat().st_mtime_ns, S.sha256_file(str(src)))
    out = tmp_path / "snap" / "checkpoint_001000.pt"; out.parent.mkdir()
    rc, index = S.make(str(src), str(out))
    assert rc == 0 and index["source_sha256"] == before[2] and index["dropped"] == ["optimizer"] and index["has_ema"]
    assert (src.stat().st_size, src.stat().st_mtime_ns, S.sha256_file(str(src))) == before
    snap = torch.load(out, map_location="cpu", weights_only=False)
    assert snap["optimizer"] is None and snap["snapshot"]["of_sha256"] == before[2] and set(snap) == set(ck) | {"snapshot"}
    for g in ("model", "ema", "cpe"):
        assert snap[g].keys() == ck[g].keys() and all(torch.equal(snap[g][k], ck[g][k]) and snap[g][k].dtype == ck[g][k].dtype for k in ck[g])
    assert snap["acq_sampler"] == ck["acq_sampler"] and torch.equal(snap["rng_cpu"], ck["rng_cpu"]) and snap["cpe_config"] == ck["cpe_config"]
    assert out.stat().st_size < src.stat().st_size
    assert S.verify(str(src), str(out))[0] == 0 and S.check(str(out))[0] == 0
    assert json.loads(out.with_suffix(".json").read_text())["snapshot_sha256"] == S.sha256_file(str(out))


def test_a_changed_weight_a_changed_field_or_a_foreign_source_fails_the_proof(tmp_path):
    src, ck = source(tmp_path)
    out = tmp_path / "s.pt"
    assert S.make(str(src), str(out))[0] == 0
    for mutate in (lambda s: s["model"]["a.bias"].add_(1e-6), lambda s: s["ema"].pop("cpe.e.weight"), lambda s: s["cpe"]["e.weight"].mul_(0), lambda s: s.__setitem__("step", 999),
                   lambda s: s["acq_sampler"].__setitem__("pos", 4), lambda s: s.__setitem__("optimizer", {"x": 1}), lambda s: s["model"].__setitem__("a.bias", s["model"]["a.bias"].double())):
        snap = torch.load(out, map_location="cpu", weights_only=False)
        mutate(snap)
        bad = tmp_path / "bad.pt"; torch.save(snap, bad)
        assert S.verify(str(src), str(bad))[0] == 4
        bad.unlink()
    other, _ = source(tmp_path, name="other.pt", step=1001)
    assert S.verify(str(other), str(out))[0] == 4                       # a snapshot proves nothing about another source
    snap = torch.load(out, map_location="cpu", weights_only=False); snap["model"]["a.bias"].add_(1.0); torch.save(snap, out)
    assert S.check(str(out))[0] == 4                                    # damaged after its index was written


def test_refusals_write_nothing(tmp_path):
    src, _ = source(tmp_path)
    out = tmp_path / "s.pt"
    assert S.make(str(src), str(out))[0] == 0
    assert S.make(str(src), str(out))[0] == 3                           # existing output
    assert S.make(str(out), str(tmp_path / "s2.pt"))[0] == 3 and not (tmp_path / "s2.pt").exists()      # a snapshot of a snapshot
    bare, _ = source(tmp_path, name="bare.pt", cpe={})
    assert S.make(str(bare), str(tmp_path / "s3.pt"))[0] == 3 and not (tmp_path / "s3.pt").exists()
    idx = tmp_path / "wrong.json"; idx.write_text(json.dumps({"full_sha256": "0" * 64}))
    wrong, _ = source(tmp_path, name="wrong.pt")
    assert S.make(str(wrong), str(tmp_path / "s4.pt"))[0] == 3 and not (tmp_path / "s4.pt").exists()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")) == []
    assert S.main(["make", str(src)]) == 2 and S.main(["nothing"]) == 2


def test_unusual_dtypes_tied_weights_nan_and_array_state_are_handled(tmp_path):
    """Review of 2026-12-12: bfloat16 and half weights, weights that share storage, NaN values and a numpy RNG state."""
    import numpy as np
    w = torch.randn(6, 3)
    tied = {"emb.weight": w, "head.weight": w, "h.weight": torch.randn(4, 3).half(), "b.weight": torch.randn(4, 3).to(torch.bfloat16), "nan.weight": torch.tensor([float("nan"), 1.0]),
            "flag": torch.tensor(True), "meta": {"decay": 0.999}}
    src, ck = source(tmp_path, model=tied, rng_numpy=np.random.RandomState(3).get_state(), loss=float("nan"), order=(1, 2))
    out = tmp_path / "s.pt"
    rc, index = S.make(str(src), str(out))
    assert rc == 0 and index["digests"]["model"]["shared"] == 1 and S.verify(str(src), str(out))[0] == 0
    snap = torch.load(out, map_location="cpu", weights_only=False)
    assert snap["model"]["emb.weight"].data_ptr() == snap["model"]["head.weight"].data_ptr()        # still tied
    for mutate in (lambda s: s["model"].__setitem__("head.weight", s["model"]["head.weight"].clone()),          # untied copy with equal values
                   lambda s: s["model"]["b.weight"].view(torch.int16).add_(1), lambda s: s.__setitem__("order", [1, 2]), lambda s: s["model"]["meta"].__setitem__("decay", 0.99),
                   lambda s: s["rng_numpy"][1].__setitem__(0, 7)):
        snap = torch.load(out, map_location="cpu", weights_only=False); mutate(snap)
        bad = tmp_path / "bad.pt"; torch.save(snap, bad)
        assert S.verify(str(src), str(bad))[0] == 4
        bad.unlink()


def test_a_source_without_optimizer_state_is_refused(tmp_path):
    src, _ = source(tmp_path, optimizer=None)
    assert S.make(str(src), str(tmp_path / "s.pt"))[0] == 3 and not (tmp_path / "s.pt").exists()


def test_a_checkpoint_without_ema_is_snapshotted_and_says_so(tmp_path):
    src, _ = source(tmp_path, ema=None)
    out = tmp_path / "s.pt"
    rc, index = S.make(str(src), str(out))
    assert rc == 0 and index["has_ema"] is False and index["digests"]["ema"] is None and S.verify(str(src), str(out))[0] == 0
