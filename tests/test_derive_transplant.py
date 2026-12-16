"""Pure tests for experiments/prosody/derive_transplant.py.

Synthetic plain-dict payloads only (nested lists as tensor values): no
torch checkpoint files, no torch import -- the torch IO path needs a
worker smoke with a real checkpoint (the CLI logic is exercised here
through injected loader/saver fakes, as in test_weight_delta.py).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import derive_transplant as dt

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "experiments/prosody/derive_transplant.py"


# --- import discipline -------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import derive_transplant; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        assert not line.startswith(("import torch", "from torch", "import upbn", "from upbn")), line


def test_help_runs_on_the_dev_machine():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=REPO,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--base", "--donor", "--swap", "--out", "--receipt", "--allow-identity"):
        assert flag in proc.stdout


# --- swap_tensors (pure core) ------------------------------------------------

def test_swap_correctness_and_inputs_unchanged():
    base = {"model.flow_lm.out_eos.weight": [[1.0, 2.0]], "model.flow_lm.out_eos.bias": [0.1],
            "model.flow_lm.transformer.w": [[3.0]]}
    donor = {"model.flow_lm.out_eos.weight": [[9.0, 8.0]], "model.flow_lm.out_eos.bias": [0.9],
             "model.flow_lm.transformer.w": [[7.0]]}
    new, swapped, missing = dt.swap_tensors(base, donor, ["model.flow_lm.out_eos.*"])
    assert new["model.flow_lm.out_eos.weight"] == [[9.0, 8.0]]
    assert new["model.flow_lm.out_eos.bias"] == [0.9]
    assert new["model.flow_lm.transformer.w"] == [[3.0]]          # residual stays base
    assert swapped == ["model.flow_lm.out_eos.bias", "model.flow_lm.out_eos.weight"]
    assert missing == []
    assert base["model.flow_lm.out_eos.weight"] == [[1.0, 2.0]]   # inputs not mutated
    assert donor["model.flow_lm.out_eos.weight"] == [[9.0, 8.0]]
    assert new is not base


def test_identity_swap_with_itself_is_tensor_equal():
    base = {"model.a": [[1.0]], "cpe.b": [2.0]}
    new, swapped, missing = dt.swap_tensors(base, base, ["model.*", "cpe.*"])
    assert new == base
    assert swapped == ["cpe.b", "model.a"]
    assert missing == []


def test_shape_mismatch_refuses_per_tensor():
    base = {"model.flow_lm.out_eos.weight": [[1.0, 2.0]]}
    donor = {"model.flow_lm.out_eos.weight": [[1.0]]}
    with pytest.raises(ValueError, match=r"shape mismatch for tensor 'model\.flow_lm\.out_eos\.weight'.*base \[1, 2\] != donor \[1, 1\]"):
        dt.swap_tensors(base, donor, ["model.flow_lm.out_eos.*"])
    with pytest.raises(ValueError, match="ragged"):
        dt.swap_tensors(base, {"model.flow_lm.out_eos.weight": [[1.0], [1.0, 2.0]]},
                        ["model.flow_lm.out_eos.weight"])


def test_missing_pattern_and_missing_donor_are_reported_residuals_unchanged():
    base = {"a.w": [[1.0]], "b.w": [[2.0]], "keep.w": [[3.0]]}
    donor = {"a.w": [[9.0]]}
    new, swapped, missing = dt.swap_tensors(base, donor, ["a.*", "b.*", "c.*"])
    assert new == {"a.w": [[9.0]], "b.w": [[2.0]], "keep.w": [[3.0]]}
    assert swapped == ["a.w"]
    # documented union: unmatched pattern "c.*" + matched tensor absent in donor "b.w"
    assert missing == ["b.w", "c.*"]


def test_pattern_validation():
    good = {"a": [[1.0]]}
    for bad in ([], [""], ["a.*", "a.*"], ["a b.*"], "a.*", None):
        with pytest.raises(ValueError):
            dt.swap_tensors(good, good, bad)


def test_donor_only_tensors_are_never_inserted():
    base = {"model.a": [[1.0]]}
    donor = {"model.a": [[2.0]], "model.b": [[3.0]]}
    new, swapped, missing = dt.swap_tensors(base, donor, ["model.*"])
    assert new == {"model.a": [[2.0]]}
    assert swapped == ["model.a"] and missing == []


# --- swap_checkpoint_payloads (raw + EMA containers) -------------------------

def make_payloads():
    base = {
        "schema": "upb-test", "step": 2000,
        "model": {"flow_lm.out_eos.weight": [[1.0, 2.0]], "flow_lm.out_eos.bias": [0.1],
                  "flow_lm.transformer.layers.0.w": [[3.0]], "flow_lm.flow_net.w": [[4.0]]},
        "cpe": {"core.w": [5.0], "film.w": [[6.0]]},
        # flow_net / film.w deliberately absent from EMA (not trainable in this arm)
        "ema": {"model.flow_lm.out_eos.weight": [[10.0, 20.0]], "model.flow_lm.out_eos.bias": [1.0],
                "model.flow_lm.transformer.layers.0.w": [[30.0]], "cpe.core.w": [50.0]},
        "optimizer": {"state": {"p": [9.0]}}, "config": {"arm": "base"},
    }
    donor = {
        "schema": "upb-test", "step": 8000,
        "model": {"flow_lm.out_eos.weight": [[91.0, 92.0]], "flow_lm.out_eos.bias": [0.9],
                  "flow_lm.transformer.layers.0.w": [[93.0]], "flow_lm.flow_net.w": [[94.0]]},
        "cpe": {"core.w": [95.0], "film.w": [[96.0]]},
        "ema": {"model.flow_lm.out_eos.weight": [[110.0, 120.0]], "model.flow_lm.out_eos.bias": [1.9],
                "model.flow_lm.transformer.layers.0.w": [[130.0]], "cpe.core.w": [150.0]},
        "optimizer": {"state": {"p": [99.0]}}, "config": {"arm": "donor"},
    }
    return base, donor


def test_payload_swap_hits_raw_and_ema_and_preserves_everything_else():
    base, donor = make_payloads()
    new, info = dt.swap_checkpoint_payloads(base, donor, ["model.flow_lm.out_eos.*"])
    # raw container takes donor raw, EMA container takes donor EMA
    assert new["model"]["flow_lm.out_eos.weight"] == [[91.0, 92.0]]
    assert new["model"]["flow_lm.out_eos.bias"] == [0.9]
    assert new["ema"]["model.flow_lm.out_eos.weight"] == [[110.0, 120.0]]
    assert new["ema"]["model.flow_lm.out_eos.bias"] == [1.9]
    # residuals (incl. EMA-absent tensors) stay base
    assert new["model"]["flow_lm.transformer.layers.0.w"] == [[3.0]]
    assert new["model"]["flow_lm.flow_net.w"] == [[4.0]]
    assert new["ema"]["model.flow_lm.transformer.layers.0.w"] == [[30.0]]
    assert "model.flow_lm.flow_net.w" not in new["ema"]
    # other fields verbatim: same objects, optimizer carried unswapped
    assert new["optimizer"] is base["optimizer"]
    assert new["config"] is base["config"]
    assert new["step"] == 2000 and new["schema"] == "upb-test"
    assert set(new) == set(base)                      # no provenance key inserted
    # inputs untouched; containers are new dicts
    assert base["model"]["flow_lm.out_eos.weight"] == [[1.0, 2.0]]
    assert donor["model"]["flow_lm.out_eos.weight"] == [[91.0, 92.0]]
    assert new["model"] is not base["model"] and new["ema"] is not base["ema"]
    assert info["swapped_tensor_names"] == ["model.flow_lm.out_eos.bias", "model.flow_lm.out_eos.weight"]
    assert info["counts"] == {"raw:model": 2, "raw:cpe": 0, "ema": 2,
                              "total_container_swaps": 4, "unique_tensors_swapped": 2}
    assert info["missing_patterns"] == []
    shapes = {(t["container"], t["tensor"]): t["shape"] for t in info["tensors"]}
    assert shapes[("raw:model", "model.flow_lm.out_eos.weight")] == [1, 2]
    assert shapes[("ema", "model.flow_lm.out_eos.bias")] == [1]


def test_payload_encoder_swap_cpe_prefix():
    base, donor = make_payloads()
    new, info = dt.swap_checkpoint_payloads(base, donor, ["cpe.*"])
    assert new["cpe"] == {"core.w": [95.0], "film.w": [[96.0]]}
    assert new["ema"]["cpe.core.w"] == [150.0]
    assert "cpe.film.w" not in new["ema"]              # absent in base EMA: never invented
    assert new["model"]["flow_lm.out_eos.weight"] == [[1.0, 2.0]]
    assert info["swapped_tensor_names"] == ["cpe.core.w", "cpe.film.w"]
    assert info["containers"]["ema"]["missing_patterns"] == []   # cpe.core.w matched
    assert info["missing_patterns"] == []


def test_payload_ema_shape_mismatch_refuses_even_when_raw_matches():
    base, donor = make_payloads()
    donor["ema"]["model.flow_lm.out_eos.bias"] = [1.9, 2.9]
    with pytest.raises(ValueError, match="shape mismatch"):
        dt.swap_checkpoint_payloads(base, donor, ["model.flow_lm.out_eos.*"])


def test_payload_without_ema_is_preserved_and_raw_only_swapped():
    base, donor = make_payloads()
    base["ema"] = None
    new, info = dt.swap_checkpoint_payloads(base, donor, ["model.flow_lm.out_eos.*"])
    assert new["ema"] is None
    assert new["model"]["flow_lm.out_eos.weight"] == [[91.0, 92.0]]
    assert info["containers"]["ema"]["present"] is False
    assert info["missing_patterns"] == []


def test_payload_identity_and_malformed_payloads():
    base, _ = make_payloads()
    new, info = dt.swap_checkpoint_payloads(base, base, ["model.flow_lm.transformer.*", "cpe.*"])
    assert new["model"] == base["model"] and new["cpe"] == base["cpe"] and new["ema"] == base["ema"]
    assert info["counts"]["total_container_swaps"] > 0
    with pytest.raises(ValueError, match="missing 'cpe'"):
        dt.swap_checkpoint_payloads({"model": {}}, base, ["model.*"])
    bad, donor = make_payloads()
    bad["ema"]["model.gone.w"] = [[1.0]]
    with pytest.raises(ValueError, match="no raw counterpart"):
        dt.swap_checkpoint_payloads(bad, donor, ["model.*"])


# --- path spec validation ------------------------------------------------------

def test_validate_paths(tmp_path):
    a, b, out = tmp_path / "a.pt", tmp_path / "b.pt", tmp_path / "out.pt"
    assert dt.validate_paths(a, b, out) == (a, b, out, None)
    with pytest.raises(ValueError, match="same file"):
        dt.validate_paths(a, a, out)
    assert dt.validate_paths(a, a, out, allow_identity=True)[0] == a
    with pytest.raises(ValueError, match="overwrite a source"):
        dt.validate_paths(a, b, a)
    with pytest.raises(ValueError, match="overwrite a source"):
        dt.validate_paths(a, b, b)
    with pytest.raises(ValueError, match="output checkpoint path"):
        dt.validate_paths(a, b, out, receipt=out)
    with pytest.raises(ValueError, match="overwrite a source"):
        dt.validate_paths(a, b, out, receipt=b)
    # a symlink to a source is the same file
    link = tmp_path / "link.pt"
    link.symlink_to(a)
    with pytest.raises(ValueError, match="overwrite a source"):
        dt.validate_paths(a, b, link)


def test_sha256_streamed(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc" * 1000)
    assert dt.sha256_streamed(p) == hashlib.sha256(b"abc" * 1000).hexdigest()


# --- CLI -----------------------------------------------------------------------

def _fakes(base, donor, captured):
    def loader(path):
        return base if "base" in Path(path).name else donor

    def saver(payload, tmp_path):
        captured.append(payload)
        Path(tmp_path).write_bytes(b"derived-bytes")

    return loader, saver


def _run_cli(tmp_path, extra=(), patterns=("model.flow_lm.out_eos.*",)):
    base_p, donor_p = tmp_path / "base.pt", tmp_path / "donor.pt"
    base_p.write_bytes(b"base-bytes")
    donor_p.write_bytes(b"donor-bytes")
    out_p = tmp_path / "derived.pt"
    base, donor = make_payloads()
    captured = []
    loader, saver = _fakes(base, donor, captured)
    argv = ["--base", str(base_p), "--donor", str(donor_p), "--out", str(out_p)]
    for pat in patterns:
        argv += ["--swap", pat]
    argv += list(extra)
    rc = dt.main(argv, loader=loader, saver=saver)
    return rc, base_p, donor_p, out_p, base, donor, captured


def test_cli_success_receipt_fields_and_both_containers(tmp_path):
    rc, base_p, donor_p, out_p, base, donor, captured = _run_cli(
        tmp_path, patterns=("model.flow_lm.out_eos.*", "cpe.core.w"))
    assert rc == 0
    (payload,) = captured
    assert payload["model"]["flow_lm.out_eos.weight"] == [[91.0, 92.0]]
    assert payload["ema"]["model.flow_lm.out_eos.weight"] == [[110.0, 120.0]]
    assert payload["cpe"]["core.w"] == [95.0]
    assert payload["ema"]["cpe.core.w"] == [150.0]
    assert payload["optimizer"] is base["optimizer"]
    assert out_p.read_bytes() == b"derived-bytes"

    receipt_path = Path(str(out_p) + ".transplant.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema"] == dt.SCHEMA
    assert receipt["base"] == {"path": str(base_p), "sha256": hashlib.sha256(b"base-bytes").hexdigest()}
    assert receipt["donor"] == {"path": str(donor_p), "sha256": hashlib.sha256(b"donor-bytes").hexdigest()}
    assert receipt["out"]["sha256"] == hashlib.sha256(b"derived-bytes").hexdigest()
    assert receipt["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert receipt["patterns"] == ["model.flow_lm.out_eos.*", "cpe.core.w"]
    assert receipt["swapped_tensor_names"] == [
        "cpe.core.w", "model.flow_lm.out_eos.bias", "model.flow_lm.out_eos.weight"]
    assert receipt["counts"] == {"raw:model": 2, "raw:cpe": 1, "ema": 3,
                                 "total_container_swaps": 6, "unique_tensors_swapped": 3}
    entry = next(t for t in receipt["swapped_tensors"]
                 if t["container"] == "raw:model" and t["tensor"] == "model.flow_lm.out_eos.weight")
    assert entry["shape"] == [1, 2]
    assert receipt["missing"]["patterns"] == []
    assert receipt["missing"]["donor_tensors_by_container"] == {"raw:model": [], "raw:cpe": [], "ema": []}
    assert receipt["inference_only"] is True
    assert receipt["identity_control"] is False


def test_cli_refuses_to_overwrite_output_and_receipt(tmp_path):
    rc, base_p, donor_p, out_p, base, donor, captured = _run_cli(tmp_path)
    assert rc == 0
    assert dt.main(["--base", str(base_p), "--donor", str(donor_p), "--out", str(out_p),
                    "--swap", "model.flow_lm.out_eos.*"],
                   loader=_fakes(base, donor, [])[0], saver=_fakes(base, donor, [])[1]) == 1
    assert out_p.read_bytes() == b"derived-bytes"      # first build untouched
    assert len(captured) == 1                          # saver not called again


def test_cli_custom_receipt_path(tmp_path):
    receipt_p = tmp_path / "where" / "r.json"
    rc, *_ , out_p, base, donor, captured = _run_cli(tmp_path, extra=["--receipt", str(receipt_p)])
    assert rc == 0 and receipt_p.is_file()
    assert not Path(str(out_p) + ".transplant.json").exists()


def test_cli_missing_pattern_warns_but_succeeds_with_residuals(tmp_path, capsys):
    rc, base_p, donor_p, out_p, base, donor, captured = _run_cli(
        tmp_path, patterns=("model.flow_lm.out_eos.*", "model.nope.*"))
    assert rc == 0
    receipt = json.loads(Path(str(out_p) + ".transplant.json").read_text(encoding="utf-8"))
    assert receipt["missing"]["patterns"] == ["model.nope.*"]
    assert "warning" in capsys.readouterr().err
    assert captured[0]["model"]["flow_lm.transformer.layers.0.w"] == [[3.0]]


def test_cli_shape_mismatch_writes_nothing(tmp_path):
    base, donor = make_payloads()
    donor["model"]["flow_lm.out_eos.weight"] = [[1.0]]
    loader, saver = _fakes(base, donor, [])
    base_p, donor_p = tmp_path / "base.pt", tmp_path / "donor.pt"
    base_p.write_bytes(b"b"); donor_p.write_bytes(b"d")
    out_p = tmp_path / "derived.pt"
    rc = dt.main(["--base", str(base_p), "--donor", str(donor_p), "--out", str(out_p),
                  "--swap", "model.flow_lm.out_eos.*"], loader=loader, saver=saver)
    assert rc == 1
    assert not out_p.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_cli_spec_errors_exit_2_before_loading(tmp_path):
    def boom_loader(path):
        raise AssertionError("loader must not be called for a spec error")

    a, b, out = tmp_path / "a.pt", tmp_path / "b.pt", tmp_path / "o.pt"
    cases = [
        [],                                                                             # missing required
        ["--base", str(a), "--donor", str(b), "--out", str(out)],                      # no --swap
        ["--base", str(a), "--donor", str(b), "--out", str(out),
         "--swap", "x.*", "--swap", "x.*"],                                            # duplicate pattern
        ["--base", str(a), "--donor", str(a), "--out", str(out), "--swap", "x.*"],     # same sources
        ["--base", str(a), "--donor", str(b), "--out", str(a), "--swap", "x.*"],       # out overwrites base
    ]
    for argv in cases:
        with pytest.raises(SystemExit) as excinfo:
            dt.main(argv, loader=boom_loader, saver=boom_loader)
        assert excinfo.value.code == 2
