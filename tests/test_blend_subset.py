"""Pure tests for experiments/prosody/blend_subset.py.

Synthetic plain-dict payloads only (nested lists as tensor values): no
torch, no checkpoint files. The torch IO path is smoke-validated on a
worker with a real checkpoint (endpoint tensor-equality vs the existing
BB1 transplant), as with derive_transplant.py.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import blend_subset as bs
from experiments.prosody import derive_transplant as dt

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "experiments/prosody/blend_subset.py"
PAT = ["model.flow_lm.transformer.*"]


def _payload(bb, cpe_lang=99.0, extra=1.0):
    return {
        "model": {
            "flow_lm.transformer.w": [[bb]],
            "flow_lm.flow_net.w": [[extra]],
            "flow_lm.out_eos.weight": [[1.0]],
        },
        "cpe": {"lang_film.w": [[cpe_lang]], "enc.w": [[2.0]]},
        "ema": {"model.flow_lm.transformer.w": [[bb]], "cpe.enc.w": [[2.0]]},
        "optimizer": {"state": "stale"},
        "step": 500,
    }


def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import blend_subset; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_help_runs_on_the_dev_machine():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=REPO,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--base", "--donor", "--alpha", "--blend", "--out", "--receipt"):
        assert flag in proc.stdout


def test_alpha_validation():
    assert bs.validate_alpha(0) == 0.0 and bs.validate_alpha(1) == 1.0 and bs.validate_alpha(0.25) == 0.25
    for bad in (-0.1, 1.1, float("nan"), float("inf"), "0.5", None, True):
        with pytest.raises(ValueError):
            bs.validate_alpha(bad)


def test_lerp_values_scalars_and_nested():
    assert bs.lerp_values(2.0, 10.0, 0.25) == pytest.approx(4.0)
    assert bs.lerp_values([[0.0, 10.0]], [[10.0, 20.0]], 0.5) == [[5.0, 15.0]]
    assert bs.lerp_values((1.0,), (3.0,), 0.5) == (2.0,)
    with pytest.raises(ValueError):
        bs.lerp_values([1.0], [1.0, 2.0], 0.5)


def test_blend_tensors_subset_only_and_inputs_unchanged():
    base = {"model.flow_lm.transformer.w": [[0.0]], "cpe.lang_film.w": [[5.0]]}
    donor = {"model.flow_lm.transformer.w": [[10.0]], "cpe.lang_film.w": [[9.0]]}
    new, blended, missing = bs.blend_tensors(base, donor, PAT, 0.5)
    assert new["model.flow_lm.transformer.w"] == [[5.0]]
    assert new["cpe.lang_film.w"] == [[5.0]]  # off-subset stays base (lang_film untouched)
    assert blended == ["model.flow_lm.transformer.w"] and missing == []
    assert base["model.flow_lm.transformer.w"] == [[0.0]] and donor["model.flow_lm.transformer.w"] == [[10.0]]


def test_alpha_endpoints_equal_base_and_donor_on_subset():
    base = {"model.flow_lm.transformer.w": [[3.0, 4.0]]}
    donor = {"model.flow_lm.transformer.w": [[7.0, 8.0]]}
    at0, _, _ = bs.blend_tensors(base, donor, PAT, 0.0)
    at1, _, _ = bs.blend_tensors(base, donor, PAT, 1.0)
    assert at0["model.flow_lm.transformer.w"] == [[3.0, 4.0]]
    assert at1["model.flow_lm.transformer.w"] == [[7.0, 8.0]]


def test_shape_mismatch_refuses():
    base = {"model.flow_lm.transformer.w": [[1.0, 2.0]]}
    donor = {"model.flow_lm.transformer.w": [[1.0]]}
    with pytest.raises(ValueError):
        bs.blend_tensors(base, donor, PAT, 0.5)


def test_payload_blend_all_containers_and_alpha1_equals_transplant():
    child = _payload(0.0)
    parent = _payload(10.0, cpe_lang=12345.0)  # donor lang_film shape/value must never leak in
    blended, info = bs.blend_checkpoint_payloads(child, parent, PAT, 0.25)
    assert blended["model"]["flow_lm.transformer.w"] == [[2.5]]
    assert blended["ema"]["model.flow_lm.transformer.w"] == [[2.5]]
    assert blended["model"]["flow_lm.flow_net.w"] == [[1.0]]
    assert blended["cpe"]["lang_film.w"] == [[99.0]]
    assert blended["optimizer"] is child["optimizer"]
    assert info["missing_patterns"] == []
    # alpha=1 must reproduce derive_transplant verbatim on the subset
    swapped, _ = dt.swap_checkpoint_payloads(child, parent, PAT)
    at1, _ = bs.blend_checkpoint_payloads(child, parent, PAT, 1.0)
    assert at1["model"] == swapped["model"] and at1["ema"] == swapped["ema"]


def test_write_blend_with_fake_loader_saver(tmp_path):
    child = _payload(0.0)
    parent = _payload(20.0)
    srcs = {"child.pt": child, "parent.pt": parent}
    for name, payload in srcs.items():
        (tmp_path / name).write_bytes(b"fake")
    def loader(p):
        return srcs[Path(p).name]
    def saver(payload, tmp):
        Path(tmp).write_bytes(b"derived")
        saver.payload = payload
    receipt = bs.write_blend(tmp_path / "child.pt", tmp_path / "parent.pt",
                             tmp_path / "out.pt", PAT, 0.5, loader=loader, saver=saver)
    assert receipt["alpha"] == 0.5 and receipt["schema"] == bs.SCHEMA
    assert saver.payload["model"]["flow_lm.transformer.w"] == [[10.0]]
    assert (tmp_path / "out.pt").exists() and (tmp_path / "out.pt.blend.json").exists()
    with pytest.raises(FileExistsError):  # refuse-to-overwrite
        bs.write_blend(tmp_path / "child.pt", tmp_path / "parent.pt",
                       tmp_path / "out.pt", PAT, 0.5, loader=loader, saver=saver)


def test_cli_rejects_bad_alpha_before_loading(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--base", str(tmp_path / "a.pt"), "--donor", str(tmp_path / "b.pt"),
         "--alpha", "1.5", "--blend", PAT[0], "--out", str(tmp_path / "o.pt")],
        cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2
    assert not (tmp_path / "o.pt").exists()
