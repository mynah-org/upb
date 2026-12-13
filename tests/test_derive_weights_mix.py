"""experiments/r9/next/derive_weights_mix.py (torch; run on a worker's CPU)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("derive_weights_mix", REPO / "experiments/r9/next/derive_weights_mix.py")
wm = importlib.util.module_from_spec(spec); spec.loader.exec_module(wm)


def ckpt():
    model = {"flow_lm.out_eos.weight": torch.ones(2, 3), "flow_lm.layer.weight": torch.full((2, 2), 2.0), "frozen.weight": torch.full((2,), 7.0)}
    cpe = {"core.weight": torch.full((3,), 4.0)}
    ema = {"model.flow_lm.out_eos.weight": torch.full((2, 3), 10.0), "model.flow_lm.layer.weight": torch.full((2, 2), 20.0), "cpe.core.weight": torch.full((3,), 40.0)}
    return {"model": model, "cpe": cpe, "ema": ema, "optimizer": {"x": 1}}


def test_only_the_selected_tensors_take_their_ema_value_and_the_ema_is_untouched():
    ck = ckpt()
    assert wm.mix(ck, ["model.flow_lm.out_eos"]) == {"model.flow_lm.out_eos": 1}
    assert float(ck["model"]["flow_lm.out_eos.weight"][0, 0]) == 10.0 and float(ck["model"]["flow_lm.layer.weight"][0, 0]) == 2.0
    assert float(ck["cpe"]["core.weight"][0]) == 4.0 and float(ck["model"]["frozen.weight"][0]) == 7.0
    assert float(ck["ema"]["model.flow_lm.out_eos.weight"][0, 0]) == 10.0
    ck["model"]["flow_lm.out_eos.weight"].zero_()                      # a copy, not the EMA's own tensor
    assert float(ck["ema"]["model.flow_lm.out_eos.weight"][0, 0]) == 10.0
    ck = ckpt(); ck["ema"]["model.flow_lm.out_eos_extra.weight"] = torch.zeros(1); ck["model"]["flow_lm.out_eos_extra.weight"] = torch.ones(1)
    assert wm.mix(ck, ["model.flow_lm.out_eos"]) == {"model.flow_lm.out_eos": 1} and float(ck["model"]["flow_lm.out_eos_extra.weight"][0]) == 1.0   # whole name parts only
    with pytest.raises(SystemExit, match="no prefix"):
        wm.mix(ckpt(), [])
    ck = ckpt()
    assert wm.mix(ck, ["cpe.", "model."]) == {"cpe.": 1, "model.": 2}
    assert float(ck["cpe"]["core.weight"][0]) == 40.0 and float(ck["model"]["flow_lm.layer.weight"][0, 0]) == 20.0 and float(ck["model"]["frozen.weight"][0]) == 7.0


def test_a_prefix_without_tensors_a_missing_counterpart_and_a_shape_mismatch_are_errors():
    with pytest.raises(SystemExit, match="selects no EMA tensor"):
        wm.mix(ckpt(), ["model.nothing"])
    ck = ckpt(); ck["ema"]["model.gone.weight"] = torch.ones(1)
    with pytest.raises(SystemExit, match="no raw counterpart"):
        wm.mix(ck, ["model."])
    ck = ckpt(); ck["ema"]["cpe.core.weight"] = torch.ones(5)
    with pytest.raises(SystemExit, match="another shape"):
        wm.mix(ck, ["cpe."])
    ck = ckpt(); ck["ema"] = None
    with pytest.raises(SystemExit, match="no EMA"):
        wm.mix(ck, ["cpe."])


def test_report_gives_the_relative_distance_per_group():
    rep = wm.report(ckpt(), depth=1)
    assert rep["cpe"]["relative_distance"] == pytest.approx(9.0) and rep["cpe"]["tensors"] == 1
    assert rep["model"]["tensors"] == 2 and rep["model"]["relative_distance"] == pytest.approx(9.0)


def test_command_line_writes_a_marked_diagnostic_file_and_refuses_to_overwrite(tmp_path):
    src = tmp_path / "ck.pt"; torch.save(ckpt(), src)
    out = tmp_path / "mix.pt"
    assert wm.main([str(src), str(out), "cpe."]) == 0
    d = torch.load(out, map_location="cpu", weights_only=False)
    assert d["optimizer"] is None and d["ema"] is None and d["chimera"]["ema_for_prefixes"] == {"cpe.": 1} and float(d["cpe"]["core.weight"][0]) == 40.0
    assert (tmp_path / "mix.json").exists() and wm.main([str(src), str(out), "cpe."]) == 6


def test_alpha_moves_the_selected_tensors_part_of_the_way_and_only_them():
    ck = ckpt()
    assert wm.mix(ck, ["cpe."], alpha=0.25) == {"cpe.": 1}
    assert float(ck["cpe"]["core.weight"][0]) == pytest.approx(4.0 + 0.25 * 36.0) and float(ck["model"]["flow_lm.layer.weight"][0, 0]) == 2.0
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(SystemExit, match="alpha"):
            wm.mix(ckpt(), ["cpe."], alpha=bad)


def test_average_is_the_mean_of_the_raw_weights_and_refuses_checkpoints_that_do_not_match(tmp_path):
    def run(scale, parent="p"):
        c = ckpt(); c["parent"] = {"sha256": parent}; c["cpe_config"] = {"arm": "hybrid_v3"}
        for part in ("model", "cpe"):
            c[part] = {k: v * scale for k, v in c[part].items()}
        c["model"]["count"] = torch.tensor(3)                               # a non-floating tensor: must be equal, is not averaged
        return c
    paths = []
    for i, sc in enumerate((1.0, 2.0, 6.0)):
        p = tmp_path / f"c{i}.pt"; torch.save(run(sc), p); paths.append(str(p))
    out = tmp_path / "avg.pt"
    assert wm.main(["--average", str(out), *paths]) == 0
    d = torch.load(out, map_location="cpu", weights_only=False)
    assert float(d["cpe"]["core.weight"][0]) == pytest.approx(4.0 * 3.0) and float(d["model"]["frozen.weight"][0]) == pytest.approx(7.0 * 3.0)
    assert d["ema"] is None and d["optimizer"] is None and len(d["chimera"]["sources"]) == 3 and int(d["model"]["count"]) == 3
    other = tmp_path / "other.pt"; torch.save(run(1.0, parent="q"), other)
    with pytest.raises(SystemExit, match="parent"):
        wm.main(["--average", str(tmp_path / "x.pt"), paths[0], str(other)])
    assert wm.main(["--average", str(out), *paths]) == 6
