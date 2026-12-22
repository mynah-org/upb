"""Tests for reviews/20261222_neon_h1/build_a2.py (sec.68 entry builder):
mode-provenance refusal (F2), spec/entry shape, smoke/batch split."""
import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "build_a2", _REPO / "reviews" / "20261222_neon_h1" / "build_a2.py")
ba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ba)

BASES = ["pt__1__s", "pt__2__s"]


def _world(tmp_path, mode="A2"):
    stage = tmp_path / "stage"
    out = tmp_path / "entries"
    ddir = tmp_path / "deltas"
    ddir.mkdir(parents=True)
    (ddir / "build_receipt.json").write_text(json.dumps(
        {"params": {"mode": mode, "k": 1, "layers": [12]}}))
    caproot = tmp_path / "caps"
    caproot.mkdir()
    for b in BASES:
        (ddir / f"delta_{b}_L12.npz").write_bytes(b"x")
        (caproot / f"{b}__capture.npz").write_bytes(b"x")
    items = tmp_path / "items.json"
    items.write_text(json.dumps([f"{b}__base" for b in BASES]))
    ba.CAP_OUT = str(caproot)
    return stage, out, ddir, items


def test_happy_path_specs_and_split(tmp_path):
    stage, out, ddir, items = _world(tmp_path)
    assert ba.main([str(stage), str(out), str(ddir), str(items)]) == 0
    smoke = json.loads((out / "a2_smoke_entries.json").read_text())
    batch = json.loads((out / "a2_batch_entries.json").read_text())
    assert [e["id"] for e in smoke] == ["SA-E1-DGX-A2-C9-1"]
    assert [e["id"] for e in batch] == ["SA-E1-DGX-A2-C1-1",
                                        "SA-E1-DGX-A2-C2-1",
                                        "SA-E1-DGX-A2-C3-1"]
    spec = json.loads((stage / "spec_a2_C1.json").read_text())
    assert spec["anchored"] == {"mode": "A2", "k": 1}
    assert spec["sites"] == [{"layer": "transformer.layers.12", "alpha": 1.0}]
    assert spec["steering"]["vectors"] == ["tgt"]
    assert spec["direction"] == {"target": "host", "donor": "mod"}
    spec3 = json.loads((stage / "spec_a2_C3.json").read_text())
    assert spec3["steering"]["vectors"] == ["wrong"]
    # items file keeps the __base names the runner expects
    assert json.loads((stage / "items_hosts_a2.json").read_text()) == \
        [f"{b}__base" for b in BASES]


def test_wrong_mode_delta_dir_refused(tmp_path):
    stage, out, ddir, items = _world(tmp_path, mode="A1")
    assert ba.main([str(stage), str(out), str(ddir), str(items)]) == 2
    assert not (out / "a2_batch_entries.json").exists()


def test_missing_receipt_refused(tmp_path):
    stage, out, ddir, items = _world(tmp_path)
    (ddir / "build_receipt.json").unlink()
    assert ba.main([str(stage), str(out), str(ddir), str(items)]) == 2


def test_missing_delta_file_refused(tmp_path):
    stage, out, ddir, items = _world(tmp_path)
    (ddir / f"delta_{BASES[0]}_L12.npz").unlink()
    assert ba.main([str(stage), str(out), str(ddir), str(items)]) == 2
