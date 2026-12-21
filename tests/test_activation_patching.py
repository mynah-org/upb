"""Pure tests for experiments/prosody/activation_patching.py (no torch model, no GPU, no worker).

Run on the dev machine: python3 -m pytest -q tests/test_activation_patching.py
The GPU patching loop itself is smoke-validated by the coordinator on a worker, not here.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import activation_capture as ac
from experiments.prosody import activation_patching as ap

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "experiments/prosody/activation_patching.py"


# --- helpers -------------------------------------------------------------------

def valid_spec(**over):
    spec = {
        "schema": ap.SCHEMA,
        "name": "host_to_mod_l12",
        "checkpoint": "/ckpt/target.pt",
        "donor_captures": {"pairA": "donors/pairA__capture.npz"},
        "direction": {"target": "mod", "donor": "host"},
        "sites": [
            {"layer": "transformer.layers.12", "frame_range": [0, None], "alpha": 1.0},
            {"layer": "transformer.layers.20", "alpha": 0.5},
        ],
    }
    spec.update(over)
    return spec


def _row(fn, ipa, **kw):
    row = {"filename": fn, "ipa": ipa, "language": "ar", "speaker": "s1",
           "audio": f"/d/{fn}.wav", "prompt_audio": "/d/prompt.wav"}
    row.update(kw)
    return row


def _pair():
    host = _row("pairA__base", "a z a")
    mod = _row("pairA__replace_z_with_zmod", "a zˤ a")
    pairs, unpaired = ac.select_pairs([host, mod])
    assert unpaired == [] and len(pairs) == 1
    return pairs[0]


def _pair_b():
    host = _row("pairB__base", "e z e")
    mod = _row("pairB__replace_z_with_zmod", "e zˤ e")
    pairs, unpaired = ac.select_pairs([host, mod])
    assert unpaired == [] and len(pairs) == 1
    return pairs[0]


def _donor_capture(pair, layer="transformer.layers.12", shape=(3, 2), value=1.0):
    return {
        ac.capture_key(layer, 0.0, "host"): np.full(shape, value, dtype=np.float32),
        "tokens_hash": np.asarray(ap.expected_tokens_hash(pair)),
    }


# --- import discipline -----------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import activation_patching; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        assert not line.startswith(("import torch", "from torch")), line


def test_help_runs_as_script_and_advertises_spec():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "--spec" in proc.stdout and "--out-dir" in proc.stdout


# --- spec validation -------------------------------------------------------------

def test_minimal_spec_normalises_with_same_checkpoint_default():
    s = ap.validate_spec(valid_spec())
    assert s["donor_checkpoint"] == "/ckpt/target.pt"          # optional: defaults to checkpoint
    assert s["sites"][0] == {"layer": "transformer.layers.12", "frame_range": [0, None], "alpha": 1.0}
    assert s["sites"][1]["frame_range"] is None                # omitted range = every frame
    assert s["sites"][1]["alpha"] == 0.5 and isinstance(s["sites"][1]["alpha"], float)
    assert s["direction"] == {"target": "mod", "donor": "host"}
    assert not ap.is_null(s)


def test_direction_shorthand_and_donor_checkpoint():
    s = ap.validate_spec(valid_spec(direction="mod->host", donor_checkpoint="/ckpt/parent.pt"))
    assert s["direction"] == {"target": "host", "donor": "mod"}
    assert s["donor_checkpoint"] == "/ckpt/parent.pt"


def test_spec_sha_stable_under_key_order_and_sensitive_to_alpha():
    a = ap.spec_sha(valid_spec())
    shuffled = dict(reversed(list(valid_spec().items())))
    assert ap.spec_sha(shuffled) == a
    changed = valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": 0.25}])
    assert ap.spec_sha(changed) != a


def test_null_spec_is_all_alpha_zero():
    s = ap.validate_spec(valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": 0},
                                           {"layer": "transformer.layers.3", "alpha": 0.0}]))
    assert ap.is_null(s)
    s2 = ap.validate_spec(valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": 0},
                                            {"layer": "transformer.layers.3", "alpha": 0.1}]))
    assert not ap.is_null(s2)


@pytest.mark.parametrize("bad", [
    {"schema": "upb-intervention/1"}, {"name": ""}, {"name": 3},
    {"checkpoint": ""}, {"checkpoint": None}, {"donor_checkpoint": ""}, {"donor_checkpoint": 7},
    {"extra_key": 1}, {"note": 3},
    {"donor_captures": {}}, {"donor_captures": []}, {"donor_captures": {"pairA": ""}},
    {"donor_captures": {"pairA": "x.json"}}, {"donor_captures": {"": "x.npz"}},
    {"donor_pairing": []}, {"donor_pairing": "pairA"}, {"donor_pairing": {"pairA": ""}},
    {"donor_pairing": {"": "pairA"}}, {"donor_pairing": {"pairA": 3}},
    {"direction": None}, {"direction": {"target": "mod", "donor": "mod"}},
    {"direction": {"target": "base", "donor": "host"}},
    {"direction": {"target": "mod"}}, {"direction": {"target": "mod", "donor": "host", "x": 1}},
    {"direction": "host=>mod"}, {"direction": "host->host"}, {"direction": "host->mod->host"},
    {"sites": []}, {"sites": None}, {"sites": "transformer.layers.12"},
    {"sites": [{"alpha": 1.0}]}, {"sites": [{"layer": "transformer.layers.12"}]},
    {"sites": [{"layer": "", "alpha": 1.0}]},
    {"sites": [{"layer": "a@b", "alpha": 1.0}]}, {"sites": [{"layer": "a__b", "alpha": 1.0}]},
    {"sites": [{"layer": 12, "alpha": 1.0}]},
    {"sites": [{"layer": "transformer.layers.12", "alpha": 1.0, "t": 0.5}]},
    {"sites": [{"layer": "transformer.layers.12", "alpha": 1.0},
               {"layer": "transformer.layers.12", "alpha": 0.5}]},
])
def test_spec_refusals(bad):
    with pytest.raises(ap.SpecError):
        ap.validate_spec(valid_spec(**bad))


@pytest.mark.parametrize("alpha", [-0.1, 1.1, 2, float("nan"), float("inf"), True, "1", None])
def test_alpha_refusals(alpha):
    with pytest.raises(ap.SpecError):
        ap.validate_spec(valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": alpha}]))


@pytest.mark.parametrize("fr", [[-1, 3], [3, 3], [4, 2], [0, "x"], [0], [0, 1, 2],
                                "0:3", [True, 3], [0, True], [0.5, 3], 3])
def test_frame_range_refusals(fr):
    with pytest.raises(ap.SpecError):
        ap.validate_spec(valid_spec(sites=[{"layer": "transformer.layers.12",
                                            "frame_range": fr, "alpha": 1.0}]))


@pytest.mark.parametrize("fr,expected", [(None, None), ([0, None], [0, None]),
                                         ([2, 5], [2, 5]), ((1, 2), [1, 2])])
def test_frame_range_accepted_forms(fr, expected):
    s = ap.validate_spec(valid_spec(sites=[{"layer": "transformer.layers.12",
                                            "frame_range": fr, "alpha": 1.0}]))
    assert s["sites"][0]["frame_range"] == expected


# --- blending arithmetic (fake tensors-as-lists) ---------------------------------

def test_blend_row_arithmetic_and_identities():
    orig, donor = [0.0, 10.0, -4.0], [10.0, 20.0, 4.0]
    assert ap.blend_row(orig, donor, 0.0) == orig
    assert ap.blend_row(orig, donor, 0) == orig
    assert ap.blend_row(orig, donor, 1.0) == donor
    assert ap.blend_row(orig, donor, 0.25) == [2.5, 12.5, -2.0]
    assert ap.blend_row(orig, donor, 0.5) == [5.0, 15.0, 0.0]
    assert ap.blend_row(tuple(orig), tuple(donor), 0.5) == (5.0, 15.0, 0.0)


@pytest.mark.parametrize("alpha", [-1.0, 1.5, float("nan"), True, "0.5"])
def test_blend_row_alpha_refusals(alpha):
    with pytest.raises(ValueError):
        ap.blend_row([1.0], [2.0], alpha)


def test_blend_row_length_mismatch_refuses_even_at_endpoints():
    with pytest.raises(ValueError):
        ap.blend_row([1.0, 2.0], [1.0], 0.5)
    with pytest.raises(ValueError):
        ap.blend_row([1.0, 2.0], [1.0], 0.0)
    with pytest.raises(ValueError):
        ap.blend_row([1.0], [1.0, 2.0], 1.0)


def test_blend_rows():
    orig = [[0.0, 0.0], [10.0, 10.0]]
    donor = [[10.0, 20.0], [30.0, 40.0]]
    assert ap.blend_rows(orig, donor, 0.5) == [[5.0, 10.0], [20.0, 25.0]]
    assert ap.blend_rows(orig, donor, 0.0) == orig
    with pytest.raises(ValueError):
        ap.blend_rows(orig, donor[:1], 0.5)


# --- frame-range slicing / donor index --------------------------------------------

def test_resolve_and_slice_frame_range():
    rows = [[float(i)] for i in range(5)]
    assert ap.resolve_frame_range(None, 5) == (0, 5)
    assert ap.resolve_frame_range([2, None], 5) == (2, 5)
    assert ap.resolve_frame_range([1, 3], 5) == (1, 3)
    assert ap.slice_frames(rows, [1, 3]) == [[1.0], [2.0]]
    assert ap.slice_frames(rows, None) == rows
    assert ap.slice_frames(rows, [4, None]) == [[4.0]]


@pytest.mark.parametrize("fr,n", [([0, 6], 5), ([5, None], 5), ([6, 7], 5),
                                  ([0, None], 0), (None, 0), ([3, 3], 5)])
def test_resolve_frame_range_refusals_never_truncate(fr, n):
    with pytest.raises(ValueError):
        ap.resolve_frame_range(fr, n)
    if isinstance(fr, list) and len(fr) == 2 and isinstance(fr[1], int) and n == 5:
        with pytest.raises(ValueError):   # slicing beyond the rows refuses, never truncates
            ap.slice_frames([[0.0]] * 5, fr)


def test_frame_wants_and_donor_row_index():
    assert ap.frame_wants_patch(0, None) and ap.frame_wants_patch(99, None)
    assert not ap.frame_wants_patch(0, [1, 3]) and ap.frame_wants_patch(1, [1, 3])
    assert not ap.frame_wants_patch(3, [1, 3]) and ap.frame_wants_patch(3, [1, None])
    assert ap.donor_row_index(2, [1, None], 5) == 2
    assert ap.donor_row_index(0, [1, None], 5) is None      # outside the declared range
    assert ap.donor_row_index(4, [1, 4], 3) is None          # range ended: by design unpatched
    with pytest.raises(ValueError):                          # open range, donor exhausted
        ap.donor_row_index(5, [1, None], 5)
    with pytest.raises(ValueError):
        ap.donor_row_index(3, None, 3)


def test_blend_frame_range_hand_computed():
    orig = [[0, 0], [10, 10], [20, 20], [30, 30]]
    donor = [[100, 100], [110, 110], [120, 120], [130, 130]]
    assert ap.blend_frame_range(orig, donor, [1, 3], 0.5) == [[60.0, 60.0], [70.0, 70.0]]
    assert ap.blend_frame_range(orig, donor, None, 1.0) == donor
    with pytest.raises(ValueError):
        ap.blend_frame_range(orig, donor, [0, 99], 0.5)
    with pytest.raises(ValueError):
        ap.blend_frame_range(orig, donor[:2], None, 0.5)


# --- tokens-hash alignment ---------------------------------------------------------

def test_expected_tokens_hash_matches_capture_convention():
    pair = _pair()
    assert ap.expected_tokens_hash(pair) == ac.pair_tokens_hash(pair["host"], pair["mod"])


def test_donor_tokens_hash_forms_and_alignment():
    expected = ap.expected_tokens_hash(_pair())
    assert ap.donor_tokens_hash({"tokens_hash": expected}) == expected
    assert ap.donor_tokens_hash({"tokens_hash": np.asarray(expected)}) == expected
    assert ap.donor_tokens_hash({"tokens_hash": np.asarray(expected.encode())}) == expected
    assert ap.donor_tokens_hash({"other": 1}) is None
    cap = _donor_capture(_pair())
    assert ap.assert_donor_aligned(cap, expected, label="pairA") == expected


def test_tokens_mismatch_and_missing_refuse_closed():
    expected = ap.expected_tokens_hash(_pair())
    with pytest.raises(ap.SpecError, match="mismatch"):
        ap.assert_donor_aligned({"tokens_hash": "0" * 64}, expected, label="pairA")
    with pytest.raises(ap.SpecError, match="no tokens_hash"):
        ap.assert_donor_aligned({}, expected, label="pairA")


# --- donor keys / matrices / coverage ------------------------------------------------

def test_donor_keys_for_pattern_filters_condition_time_and_routing():
    keys = [ac.capture_key("transformer.layers.12", 0.0, "host"),
            ac.capture_key("transformer.layers.12", 0.0, "mod"),
            ac.capture_key("transformer.layers.12", 0.5, "host"),
            ac.capture_key("transformer.layers.20", 0.0, "host"),
            ac.capture_key("transformer.layers.2", 0.0, "host"),
            ac.routing_key("transformer.layers.12", "host"),
            "tokens_hash", "single_row_never_matches"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.12", "host") == \
        ["transformer.layers.12@t0.00__host"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.1*", "host") == \
        ["transformer.layers.12@t0.00__host"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.*", "mod") == \
        ["transformer.layers.12@t0.00__mod"]
    assert ap.donor_keys_for_pattern(keys, "flow_net", "host") == []


def test_donor_key_for_layer():
    assert ap.donor_key_for_layer("transformer.layers.12", "host") == \
        "transformer.layers.12@t0.00__host"
    with pytest.raises(ap.SpecError):
        ap.donor_key_for_layer("transformer.layers.*", "host")
    with pytest.raises(ap.SpecError):
        ap.donor_key_for_layer("transformer.layers.12", "single")


def test_transformer_block_names_and_resolve_site_layers():
    discovered = ["transformer.layers.12", "transformer.layers.2",
                  "transformer.layers.12.attention", "transformer.norm",
                  "flow_net", "transformer.layers.12.mlp.0"]
    blocks = ap.transformer_block_names(discovered)
    assert blocks == ["transformer.layers.2", "transformer.layers.12"]   # numeric order
    assert ap.resolve_site_layers("transformer.layers.12", blocks) == ["transformer.layers.12"]
    assert ap.resolve_site_layers("transformer.layers.1*", blocks) == ["transformer.layers.12"]
    assert ap.resolve_site_layers("transformer.layers.*", blocks) == blocks
    with pytest.raises(ValueError, match="matched no discovered"):
        ap.resolve_site_layers("flow_net", blocks)


def test_validate_donor_matrix():
    assert ap.validate_donor_matrix(np.ones((3, 2), np.float32)) == (3, 2)
    assert ap.validate_donor_matrix([[1.0, 2.0], [3.0, 4.0]]) == (2, 2)
    for bad in [np.ones((3,), np.float32), np.ones((0, 2), np.float32),
                np.array([[np.inf, 1.0]]), np.array([[np.nan]]),
                np.array([["a"]], dtype=object), [[1.0], [1.0, 2.0]]]:
        with pytest.raises(ap.SpecError):
            ap.validate_donor_matrix(bad)


def test_validate_donor_capture_success_and_refusals():
    pair = _pair()
    spec = ap.validate_spec(valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": 1.0}]))
    rec = ap.validate_donor_capture(_donor_capture(pair), spec, "pairA", ap.expected_tokens_hash(pair))
    assert rec["donor_keys"] == {"transformer.layers.12": ["transformer.layers.12@t0.00__host"]}
    assert rec["shapes"] == {"transformer.layers.12@t0.00__host": [3, 2]}
    cap = _donor_capture(pair, layer="transformer.layers.99")   # wrong layer only
    with pytest.raises(ap.SpecError, match="no donor capture key"):
        ap.validate_donor_capture(cap, spec, "pairA", ap.expected_tokens_hash(pair))
    cap2 = _donor_capture(pair)
    cap2["tokens_hash"] = np.asarray("f" * 64)
    with pytest.raises(ap.SpecError, match="mismatch"):
        ap.validate_donor_capture(cap2, spec, "pairA", ap.expected_tokens_hash(pair))


def test_donor_coverage_exact():
    ap.validate_donor_coverage(["pairA"], {"pairA": "x.npz"})
    with pytest.raises(ap.SpecError, match="missing"):
        ap.validate_donor_coverage(["pairA", "pairB"], {"pairA": "x.npz"})
    with pytest.raises(ap.SpecError, match="extra"):
        ap.validate_donor_coverage(["pairA"], {"pairA": "x.npz", "pairB": "y.npz"})


# --- panel selection / preflight (no writes) ------------------------------------------

def _write_panel(tmp_path, rows):
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return panel


def _write_donor_npz(path, pair, layer="transformer.layers.12"):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {ac.capture_key(layer, 0.0, "host"): np.full((3, 2), 1.0, dtype=np.float32),
               "tokens_hash": np.asarray(ap.expected_tokens_hash(pair))}
    np.savez_compressed(path, **payload)
    return path


def test_preflight_panel_and_donors(tmp_path):
    pair = _pair()
    panel = _write_panel(tmp_path, [pair["host"], pair["mod"]])
    donor_path = _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair)
    spec = valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": 1.0}])
    ctx = ap.preflight_panel(panel, spec, items=["pairA"])
    assert [r["filename"] for r in ctx["target_rows"]] == [pair["mod"]["filename"]]
    donors = ap.preflight_donors(spec, ctx["selected_pairs"], base_dir=tmp_path)
    assert donors["pairA"]["path"] == str(donor_path)
    assert donors["pairA"]["tokens_hash"] == ap.expected_tokens_hash(pair)
    assert not (tmp_path / "out").exists()          # preflight writes nothing


def test_preflight_donors_missing_file_refuses(tmp_path):
    pair = _pair()
    panel = _write_panel(tmp_path, [pair["host"], pair["mod"]])
    spec = valid_spec(sites=[{"layer": "transformer.layers.12", "alpha": 1.0}])
    ctx = ap.preflight_panel(panel, spec)
    with pytest.raises(ap.SpecError, match="not found"):
        ap.preflight_donors(spec, ctx["selected_pairs"], base_dir=tmp_path)


def test_resolve_spec_path(tmp_path):
    assert ap.resolve_spec_path("a/b.npz", base_dir=tmp_path) == tmp_path / "a/b.npz"
    assert ap.resolve_spec_path("/abs/x.npz", base_dir=tmp_path) == Path("/abs/x.npz")
    assert ap.resolve_spec_path("a.npz") == Path("a.npz")
    assert ap.resolve_donor_path("a/b.npz", base_dir=tmp_path) == tmp_path / "a/b.npz"


def test_restrict_pairs_and_target_rows():
    pair = _pair()
    pairs, _ = ac.select_pairs([pair["host"], pair["mod"]])
    selected = ap.restrict_pairs(pairs, [pair["mod"]["filename"]], {"pairA": "x.npz"})
    assert [p["base"] for p in selected] == ["pairA"]
    assert ap.build_target_rows(selected, valid_spec(direction="host->mod")) == [pair["mod"]]
    assert ap.build_target_rows(selected, valid_spec(direction="mod->host")) == [pair["host"]]
    with pytest.raises(ap.SpecError):
        ap.restrict_pairs(pairs, None, {"other": "x.npz"})


# --- marker / quarantine / guard -------------------------------------------------------

def test_marker_and_result_names_are_non_standard():
    assert ap.MARKER == "PATCHED.json" and ap.RESULT_NAME == "results.patched.json"
    assert ap.STANDARD_RESULT_NAME == "results.json"
    assert ap.MARKER != ap.STANDARD_RESULT_NAME and ap.RESULT_NAME != ap.STANDARD_RESULT_NAME
    assert ap.RESULT_SCHEMA == "upb-activation-patched/1"
    assert ap.STANDARD_RESULT_NAME not in ap.PATCHED_GUARD_NAMES


def test_write_marker_roundtrip_and_no_overwrite(tmp_path):
    spec = valid_spec()
    out = tmp_path / "run"
    path = ap.write_marker(out, spec, extra={"checkpoint": "/ckpt/target.pt"})
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["schema"] == ap.MARKER_SCHEMA and body["status"] == "STARTED"
    assert body["specification"] == ap.validate_spec(spec)
    assert body["specification_sha256"] == ap.spec_sha(spec)
    assert body["checkpoint"] == "/ckpt/target.pt"
    with pytest.raises(FileExistsError):
        ap.write_marker(out, spec)


def test_build_patched_result_embeds_spec_without_mutating_input():
    evaluated = {"schema": "upb-native-eval/2", "status": "COMPLETE",
                 "contract": {"checks": {}}, "rows": [1]}
    snapshot = json.loads(json.dumps(evaluated))
    out = ap.build_patched_result(evaluated, valid_spec(), {"status": "COMPLETE"})
    assert evaluated == snapshot
    assert out["schema"] == "upb-activation-patched/1"
    assert out["evaluator_schema"] == "upb-native-eval/2"
    assert out["evaluator_contract_of_unintervened_sources"] == {"checks": {}}
    assert "contract" not in out and out["rows"] == [1]
    assert out["patch"]["specification"]["name"] == "host_to_mod_l12"
    assert out["patch"]["specification_sha256"] == ap.spec_sha(valid_spec())
    assert out["patch"]["null"] is False and out["patch"]["run"] == {"status": "COMPLETE"}


def test_finalize_renames_result_and_leaves_no_standard_name(tmp_path):
    eval_out = tmp_path / "evaluator"
    eval_out.mkdir()
    raw = {"schema": "upb-native-eval/2", "status": "COMPLETE", "contract": {"checks": {}}}
    (eval_out / "results.json").write_text(json.dumps(raw), encoding="utf-8")
    info = ap.finalize_patched_result(eval_out, valid_spec(), {"status": "COMPLETE"}, ok=True)
    assert info["patched_written"] is True and not (eval_out / "results.json").exists()
    patched = json.loads((eval_out / ap.RESULT_NAME).read_text(encoding="utf-8"))
    assert patched["schema"] == ap.RESULT_SCHEMA
    assert patched["patch"]["specification_sha256"] == ap.spec_sha(valid_spec())
    kept = json.loads((eval_out / ap.QUARANTINE).read_text(encoding="utf-8"))
    assert kept["schema"] == "upb-quarantined-evaluator-output/1"
    assert kept["original"]["schema"] == "upb-native-eval/2"
    ap.assert_no_standard_result(eval_out)                    # passes after finalize
    with pytest.raises(RuntimeError):
        ap.standard_readout_guard(eval_out)                   # but is never a standard readout


def test_finalize_unreadable_result_is_quarantined_byte_for_byte(tmp_path):
    eval_out = tmp_path / "evaluator"
    eval_out.mkdir()
    (eval_out / "results.json").write_bytes(b"{not json")
    info = ap.finalize_patched_result(eval_out, valid_spec(), ok=True)
    assert info["patched_written"] is False
    assert not (eval_out / "results.json").exists()
    assert (eval_out / (ap.QUARANTINE + ".unreadable")).read_bytes() == b"{not json"


def test_standard_readout_guard_names(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "results.json").write_text("{}")
    ap.standard_readout_guard(str(clean))                     # a standard readout passes
    with pytest.raises(RuntimeError):
        ap.assert_no_standard_result(clean)                   # ...its name is accounted for
    for i, name in enumerate(("PATCHED.json", "results.patched.json", "INTERVENED.json",
                              "results.intervened.json", ap.QUARANTINE)):
        d = tmp_path / f"m{i}"
        d.mkdir()
        (d / name).write_text("{}")
        with pytest.raises(RuntimeError):
            ap.standard_readout_guard(str(d))


# --- factory construction (pure; no torch imported) -------------------------------------

def test_factory_construction_validates_and_returns_callable():
    pair = _pair()
    pairs, _ = ac.select_pairs([pair["host"], pair["mod"]])
    loaded = {"pairA": _donor_capture(pair)}
    gen = ap.make_generate_patched("/tmp/ap_factory_out", pairs, valid_spec(),
                                   loaded)
    assert callable(gen)


def test_factory_refusals():
    pair = _pair()
    pairs, _ = ac.select_pairs([pair["host"], pair["mod"]])
    with pytest.raises(ValueError):
        ap.make_generate_patched("/tmp/ap_x", [], valid_spec())
    with pytest.raises(ap.SpecError):
        ap.make_generate_patched("/tmp/ap_x", pairs,
                                 valid_spec(sites=[{"layer": "x", "alpha": 2.0}]))
    with pytest.raises(ap.SpecError, match="missing|extra"):
        ap.make_generate_patched("/tmp/ap_x", pairs, valid_spec(), {"other": {}})
    with pytest.raises(ValueError):
        ap.make_generate_patched("/tmp/ap_x", pairs, valid_spec(),
                                 {"pairA": {}}, cfg_real=ap.PATCH_CFG_SENTINEL)


# --- CLI: validation before any write -----------------------------------------------------

def _cli_fixture(tmp_path, *, spec_over=None, write_donor=True):
    pair = _pair()
    panel = _write_panel(tmp_path, [pair["host"], pair["mod"]])
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"fake")
    if write_donor:
        _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair)
    spec = valid_spec(checkpoint=str(ckpt),
                      sites=[{"layer": "transformer.layers.12", "alpha": 1.0}])
    if spec_over:
        spec.update(spec_over)
    spec_path = tmp_path / "spec.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    argv = ["--spec", str(spec_path), "--panel", str(panel),
            "--out-dir", str(tmp_path / "out"), "--model-dir", str(tmp_path / "model"),
            "--pocket-root", str(tmp_path / "pocket"), "--phoneme-root", str(tmp_path / "phon")]
    return spec_path, ckpt, argv


def test_cli_bad_spec_writes_nothing(tmp_path):
    _, _, argv = _cli_fixture(tmp_path, spec_over={"sites": [{"layer": "transformer.layers.12",
                                                              "alpha": 1.5}]})
    with pytest.raises(SystemExit):
        ap.main(argv)
    assert not (tmp_path / "out").exists()


def test_cli_missing_donor_writes_nothing(tmp_path):
    _, _, argv = _cli_fixture(tmp_path, write_donor=False)
    with pytest.raises(SystemExit):
        ap.main(argv)
    assert not (tmp_path / "out").exists()


def test_cli_checkpoint_disagreement_writes_nothing(tmp_path):
    _, ckpt, argv = _cli_fixture(tmp_path)
    other = tmp_path / "other.pt"
    other.write_bytes(b"fake")
    argv += ["--checkpoint", str(other)]
    with pytest.raises(SystemExit):
        ap.main(argv)
    assert not (tmp_path / "out").exists()
    assert ckpt.exists()


def test_cli_refuses_existing_out_dir_without_marker(tmp_path):
    _, _, argv = _cli_fixture(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit):
        ap.main(argv)
    assert not (tmp_path / "out" / ap.MARKER).exists()


def test_cli_missing_spec_file_writes_nothing(tmp_path):
    out = tmp_path / "out"
    argv = ["--spec", str(tmp_path / "nope.json"), "--panel", str(tmp_path / "p.jsonl"),
            "--out-dir", str(out), "--model-dir", "m", "--pocket-root", "p", "--phoneme-root", "ph"]
    with pytest.raises(SystemExit):
        ap.main(argv)
    assert not out.exists()


# --- mismatched-donor pairing (opt-in donor_pairing) ----------------------------------

def _two_pair_panel(tmp_path):
    pair_a, pair_b = _pair(), _pair_b()
    rows = [pair_a["host"], pair_a["mod"], pair_b["host"], pair_b["mod"]]
    panel = _write_panel(tmp_path, rows)
    all_pairs, unpaired = ac.select_pairs(rows)
    assert unpaired == [] and {p["base"] for p in all_pairs} == {"pairA", "pairB"}
    return pair_a, pair_b, panel, all_pairs


def _pairing_spec(**over):
    spec = valid_spec(
        donor_captures={"pairA": "donors/pairA__capture.npz"},
        donor_pairing={"pairB": "pairA"},          # pairB's donor is pairA's capture
        sites=[{"layer": "transformer.layers.12", "alpha": 1.0}],
    )
    spec.update(over)
    return spec


def test_donor_pairing_mismatched_resolves_donor_from_mapped_base(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    assert ap.expected_tokens_hash(pair_a) != ap.expected_tokens_hash(pair_b)  # precondition
    _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair_a)   # donor pairA's capture
    spec = _pairing_spec()
    assert ap.validate_spec(spec)["donor_pairing"] == {"pairB": "pairA"}
    assert ap.validate_donor_pairing(["pairA", "pairB"], {"pairB": "pairA"},
                                     all_bases=["pairA", "pairB"]) == \
        {"pairA": "pairA", "pairB": "pairA"}
    ctx = ap.preflight_panel(panel, spec)   # both pairs selected; only pairA's donor required
    assert ctx["donor_pairing"] == {"pairA": "pairA", "pairB": "pairA"}
    assert ctx["expected_donor_tokens_hash"] == {"pairA": ap.expected_tokens_hash(pair_a)}
    donors = ap.preflight_donors(spec, ctx["selected_pairs"], base_dir=tmp_path,
                                 all_pairs=ctx["pairs"])
    assert list(donors) == ["pairA"]                       # pairB's own capture not required
    assert donors["pairA"]["tokens_hash"] == ap.expected_tokens_hash(pair_a)  # DONOR pair's hash
    assert set(donors["pairA"]["used_for_selected"]) == {"pairA", "pairB"}
    assert donors["pairA"]["mismatched"] is True
    gen = ap.make_generate_patched(tmp_path / "o", ctx["selected_pairs"], spec,
                                   {"pairA": _donor_capture(pair_a)},
                                   all_pairs=ctx["pairs"])
    assert callable(gen)
    with pytest.raises(ap.SpecError):      # mismatched donor unverifiable without the panel
        ap.make_generate_patched(tmp_path / "o2", ctx["selected_pairs"], spec,
                                 {"pairA": _donor_capture(pair_a)})


def test_without_donor_pairing_mismatched_donor_captures_still_refused(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair_a)
    spec = valid_spec(donor_captures={"pairA": "donors/pairA__capture.npz"},
                      sites=[{"layer": "transformer.layers.12", "alpha": 1.0}])
    assert "donor_pairing" not in ap.validate_spec(spec)     # default shape unchanged
    with pytest.raises(ap.SpecError, match="missing"):
        ap.preflight_panel(panel, spec)
    with pytest.raises(ap.SpecError, match="missing"):
        ap.make_generate_patched(tmp_path / "o", all_pairs, spec,
                                 {"pairA": _donor_capture(pair_a)}, all_pairs=all_pairs)


def test_donor_pairing_stale_key_refused(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    spec = _pairing_spec(donor_pairing={"pairZZ": "pairA"})
    with pytest.raises(ap.SpecError, match="stale"):
        ap.preflight_panel(panel, spec)
    with pytest.raises(ap.SpecError, match="stale"):
        ap.validate_donor_pairing(["pairA", "pairB"], {"pairZZ": "pairA"},
                                  all_bases=["pairA", "pairB"])


def test_donor_pairing_donor_base_not_in_panel_refused(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    spec = _pairing_spec(donor_pairing={"pairB": "pairZZ"})
    with pytest.raises(ap.SpecError, match="not pair bases in the panel"):
        ap.preflight_panel(panel, spec)
    with pytest.raises(ap.SpecError, match="not pair bases in the panel"):
        ap.validate_donor_pairing(["pairA", "pairB"], {"pairB": "pairZZ"},
                                  all_bases=["pairA", "pairB"])
    with pytest.raises(ap.SpecError, match="not pair bases in the panel"):
        ap.make_generate_patched(tmp_path / "o", all_pairs, spec,
                                 {"pairA": _donor_capture(pair_a), "pairZZ": {}},
                                 all_pairs=all_pairs)


def test_donor_pairing_donor_tokens_hash_mismatch_refused(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    # donor file for the mapped donor base pairA carries pairB's hash: wrong for the DONOR pair
    _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair_b)
    spec = _pairing_spec()
    ctx = ap.preflight_panel(panel, spec)    # panel preflight passes (no donor load yet)
    with pytest.raises(ap.SpecError, match="mismatch"):
        ap.preflight_donors(spec, ctx["selected_pairs"], base_dir=tmp_path,
                            all_pairs=ctx["pairs"])


def test_donor_pairing_donor_not_selected_isolated(tmp_path):
    # Review-required isolation: donor base pairA is NOT among the selected
    # pairs, so no identity use can mask a missing/wrong hash check.
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    spec = _pairing_spec()
    selected = [p for p in all_pairs if p["base"] == "pairB"]
    _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair_a)
    donors = ap.preflight_donors(spec, selected, base_dir=tmp_path, all_pairs=all_pairs)
    assert list(donors) == ["pairA"]
    assert donors["pairA"]["tokens_hash"] == ap.expected_tokens_hash(pair_a)
    assert donors["pairA"]["used_for_selected"] == ["pairB"]
    assert donors["pairA"]["mismatched"] is True
    _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair_b)  # host hash in donor file
    with pytest.raises(ap.SpecError, match="mismatch"):
        ap.preflight_donors(spec, selected, base_dir=tmp_path, all_pairs=all_pairs)
    with pytest.raises(ap.SpecError):      # mismatched donor unverifiable without the panel
        ap.preflight_donors(spec, selected, base_dir=tmp_path)


def test_donor_pairing_extra_donor_capture_key_refused(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    spec = _pairing_spec(donor_captures={"pairA": "donors/pairA__capture.npz",
                                         "pairB": "donors/pairB__capture.npz"})
    with pytest.raises(ap.SpecError, match="extra"):
        ap.preflight_panel(panel, spec)
    with pytest.raises(ap.SpecError, match="extra"):
        ap.validate_donor_coverage(["pairA", "pairB"],
                                   {"pairA": "x.npz", "pairB": "y.npz"},
                                   donor_pairing={"pairB": "pairA"},
                                   all_bases=["pairA", "pairB"])


def test_donor_pairing_identity_mapping_recorded(tmp_path):
    pair_a, pair_b, panel, all_pairs = _two_pair_panel(tmp_path)
    _write_donor_npz(tmp_path / "donors/pairA__capture.npz", pair_a)
    _write_donor_npz(tmp_path / "donors/pairB__capture.npz", pair_b)
    spec = _pairing_spec(
        donor_captures={"pairA": "donors/pairA__capture.npz",
                        "pairB": "donors/pairB__capture.npz"},
        donor_pairing={"pairA": "pairA"})    # explicit identity: allowed, recorded as identity
    norm = ap.validate_spec(spec)
    assert norm["donor_pairing"] == {"pairA": "pairA"}
    unmapped = valid_spec(donor_captures=spec["donor_captures"], sites=spec["sites"])
    assert ap.spec_sha(spec) != ap.spec_sha(unmapped)   # the declared identity is in the hash
    ctx = ap.preflight_panel(panel, spec)
    assert ctx["donor_pairing"] == {"pairA": "pairA", "pairB": "pairB"}
    donors = ap.preflight_donors(spec, ctx["selected_pairs"], base_dir=tmp_path,
                                 all_pairs=ctx["pairs"])
    assert donors["pairA"]["used_for_selected"] == ["pairA"]
    assert donors["pairA"]["mismatched"] is False
    out = ap.build_patched_result({"schema": "upb-native-eval/2", "status": "COMPLETE"},
                                  spec, {"status": "COMPLETE"})
    assert out["patch"]["specification"]["donor_pairing"] == {"pairA": "pairA"}
    marker = ap.write_marker(tmp_path / "run", spec)
    body = json.loads(marker.read_text(encoding="utf-8"))
    assert body["specification"]["donor_pairing"] == {"pairA": "pairA"}


# --- anchored-span mode (Track C v2, Neon #18) --------------------------------

def _anchored_spec(**over):
    spec = valid_spec(
        anchored={"mode": "A1", "k": 1},
        sites=[{"layer": "transformer.layers.12", "alpha": 1.0},
               {"layer": "transformer.layers.20", "alpha": 0.5}])
    spec.update(over)
    return spec


def test_anchored_spec_accepted_and_hashed():
    norm = ap.validate_spec(_anchored_spec())
    assert norm["anchored"] == {"mode": "A1", "k": 1}
    assert ap.spec_sha(_anchored_spec()) != ap.spec_sha(valid_spec())


def test_anchored_absent_keeps_legacy_shape():
    norm = ap.validate_spec(valid_spec())
    assert "anchored" not in norm


def test_anchored_rejects_bad_mode_k_and_frame_range():
    with pytest.raises(ap.SpecError):
        ap.validate_spec(_anchored_spec(anchored={"mode": "A9"}))
    with pytest.raises(ap.SpecError):
        ap.validate_spec(_anchored_spec(anchored={"mode": "A1", "k": 3}))
    with pytest.raises(ap.SpecError):
        ap.validate_spec(_anchored_spec(anchored={"mode": "A2", "k": 2}))
    with pytest.raises(ap.SpecError):
        ap.validate_spec(_anchored_spec(
            sites=[{"layer": "transformer.layers.12", "frame_range": [0, None], "alpha": 1.0}]))


def test_resolve_anchored_span_a1_a2():
    host = [10, 11, 12, 13, 14, 15]
    mod = [10, 11, 12, 99, 98, 13, 14, 15]
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1", "k": 1}) == ((3,), (5,))
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1", "k": 2}) == ((3, 4), (5, 6))
    assert ap.resolve_anchored_span(host, mod, {"mode": "A2"}) == ((2,), (4,))


def test_resolve_anchored_span_refuses_complex_and_identical():
    host = [10, 11, 12, 13]
    with pytest.raises(ap.SpecError):
        ap.resolve_anchored_span(host, host, {"mode": "A1", "k": 1})
    changed = [42, 11, 12, 99, 13]
    with pytest.raises(ap.SpecError):
        ap.resolve_anchored_span(host, changed, {"mode": "A1", "k": 1})


def test_resolve_anchored_span_segment_substitution():
    host = ["a", "b", "xx", "d", "e"]
    mod = ["a", "b", "yy", "d", "e"]
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1", "k": 1}) == ((3,), (3,))
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1", "k": 2}) == ((3, 4), (3, 4))
    assert ap.resolve_anchored_span(host, mod, {"mode": "A2"}) == ((2,), (2,))


def test_resolve_anchored_span_width2_substitution_refused():
    with pytest.raises(ap.SpecError):
        ap.resolve_anchored_span(["a", "b", "c", "d"], ["a", "x", "y", "d"], {"mode": "A2"})


# --- anchored prefill donor keys / capture validation (Track C v2) ----------

def test_prefill_donor_key_for_layer():
    assert ap.prefill_donor_key_for_layer("transformer.layers.12", "host") == \
        "transformer.layers.12_prefill@t0.00__host"
    with pytest.raises(ap.SpecError):
        ap.prefill_donor_key_for_layer("transformer.layers.*", "host")
    with pytest.raises(ap.SpecError):
        ap.prefill_donor_key_for_layer("transformer.layers.12", "single")


def test_donor_keys_for_pattern_anchored_only_prefill():
    keys = ["transformer.layers.12@t0.00__host",
            "transformer.layers.12_prefill@t0.00__host",
            "transformer.layers.20_prefill@t0.00__host",
            "transformer.layers.12_prefill@t0.50__host",
            "tokens_hash"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.12", "host") == \
        ["transformer.layers.12@t0.00__host"]  # legacy mode never sees prefill rows
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.12", "host", anchored=True) == \
        ["transformer.layers.12_prefill@t0.00__host"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.*", "host", anchored=True) == \
        ["transformer.layers.12_prefill@t0.00__host",
         "transformer.layers.20_prefill@t0.00__host"]


def _anchored_donor_capture(pair, *, offset=2, rows=6, with_extras=True):
    cap = {
        ac.capture_key("transformer.layers.12_prefill", 0.0, "host"):
            np.full((rows, 2), 1.0, dtype=np.float32),
        ac.capture_key("transformer.layers.20_prefill", 0.0, "host"):
            np.full((rows, 2), 1.0, dtype=np.float32),
        "tokens_hash": np.asarray(ap.expected_tokens_hash(pair)),
    }
    if with_extras:
        cap["prefill_offset__host"] = np.asarray(offset)
        cap["segments__host"] = np.asarray(["a", "z", "a"])
    return cap


def test_validate_donor_capture_anchored_prefill():
    pair = _pair()
    spec = ap.validate_spec(_anchored_spec())
    rec = ap.validate_donor_capture(_anchored_donor_capture(pair), spec, "pairA",
                                    ap.expected_tokens_hash(pair))
    assert rec["donor_keys"]["transformer.layers.12"] == \
        ["transformer.layers.12_prefill@t0.00__host"]
    assert rec["anchored"] == {"mode": "A1", "k": 1, "donor_offset": 2, "donor_segments": 3}
    # legacy (non-prefill) capture refuses under an anchored spec
    with pytest.raises(ap.SpecError, match="no prefill donor capture key"):
        ap.validate_donor_capture(_donor_capture(pair), spec, "pairA",
                                  ap.expected_tokens_hash(pair))
    # missing extras refuse
    with pytest.raises(ap.SpecError, match="lacks prefill extras"):
        ap.validate_donor_capture(_anchored_donor_capture(pair, with_extras=False), spec,
                                  "pairA", ap.expected_tokens_hash(pair))
    # row-count geometry mismatch refuses (offset 2 + 3 segments + 1 != 5)
    with pytest.raises(ap.SpecError, match="expected offset 2"):
        ap.validate_donor_capture(_anchored_donor_capture(pair, rows=5), spec,
                                  "pairA", ap.expected_tokens_hash(pair))


def test_cpe_symbols_delegates_and_refuses_without_segmenter():
    from types import SimpleNamespace
    from upbn import phonetics_v2 as v2
    fake_cpe = SimpleNamespace(cfg=SimpleNamespace(
        segmenter=v2.SegmenterConfig(), phonetic_word_boundaries=False))
    syms = ap.cpe_symbols(fake_cpe, "a z a")
    assert len(syms) == 3
    with pytest.raises((ap.SpecError, ValueError)):
        ap.cpe_symbols(SimpleNamespace(cfg=SimpleNamespace()), "a z a")


def test_donor_keys_legacy_wildcard_excludes_prefill():
    # F3: legacy matching must never see _prefill keys, even via wildcards.
    keys = ["transformer.layers.12@t0.00__host",
            "transformer.layers.12_prefill@t0.00__host"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.*", "host") == \
        ["transformer.layers.12@t0.00__host"]
    assert ap.donor_keys_for_pattern(keys, "transformer.layers.*", "host", anchored=True) == \
        ["transformer.layers.12_prefill@t0.00__host"]


def test_require_integral_offset():
    assert ap.require_integral_offset(14) == 14
    assert ap.require_integral_offset(14.0) == 14
    for bad in (14.5, float("inf"), float("nan"), "x", None):
        with pytest.raises(ap.SpecError):
            ap.require_integral_offset(bad)


def test_anchored_unapplied_detection():
    entries = {"transformer.layers.12": [
        {"pattern": "transformer.layers.12", "anchored": True, "applied_prefill_positions": []},
        {"pattern": "transformer.layers.12", "anchored": True, "applied_prefill_positions": [30]}],
        "transformer.layers.20": [
            {"pattern": "transformer.layers.20", "applied_prefill_positions": []}]}
    assert ap.anchored_unapplied(entries) == [("transformer.layers.12", "transformer.layers.12")]
    assert ap.anchored_unapplied({}) == []
    assert ap.anchored_unapplied(None) == []


def test_offset_from_extra_strictness():
    # F7 residuals: multi-element, bool, negative, fractional all refuse.
    assert ap.offset_from_extra(np.asarray(14)) == 14
    assert ap.offset_from_extra(np.asarray(14.0)) == 14
    assert ap.offset_from_extra(np.array([14])) == 14
    for bad in (np.asarray([14, 15]), np.asarray(True), np.asarray(-1),
                np.asarray(14.5), np.asarray(float("nan"))):
        with pytest.raises(ap.SpecError):
            ap.offset_from_extra(bad)
    with pytest.raises(ap.SpecError):
        ap.require_integral_offset(True)


def test_anchored_a1d_spec_and_resolution():
    norm = ap.validate_spec(_anchored_spec(anchored={"mode": "A1D", "k": 1}))
    assert norm["anchored"] == {"mode": "A1D", "k": 1}
    host = ["a", "b", "c", "d", "e", "f", "g", "h"]
    mod = ["a", "b", "X", "d", "e", "f", "g", "h"]
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1D", "k": 1}) == ((6,), (6,))
    assert ap.resolve_anchored_span(host, mod, {"mode": "A1D", "k": 2}) == ((6, 7), (6, 7))
    with pytest.raises(ap.SpecError):                            # short suffix refuses
        ap.resolve_anchored_span(host, mod, {"mode": "A1D", "k": 3})
    with pytest.raises(ap.SpecError):
        ap.validate_spec(_anchored_spec(anchored={"mode": "A9"}))


def test_wrong_modifier_spec_and_helper():
    norm = ap.validate_spec(_anchored_spec(anchored={"mode": "A1", "k": 1, "wrong_modifier": True}))
    assert norm["anchored"] == {"mode": "A1", "k": 1, "wrong_modifier": True}
    norm2 = ap.validate_spec(_anchored_spec())
    assert "wrong_modifier" not in norm2["anchored"]  # absent keeps legacy shape
    with pytest.raises(ap.SpecError):
        ap.validate_spec(_anchored_spec(anchored={"mode": "A1", "wrong_modifier": "yes"}))
    assert ap.donor_tokens_for_resolution(["a", "b"], ["a", "X"], True) == ["a", "X"]
    assert ap.donor_tokens_for_resolution(["a", "b"], None, False) == ["a", "b"]
    with pytest.raises(ap.SpecError):
        ap.donor_tokens_for_resolution(["a", "b"], None, True)
