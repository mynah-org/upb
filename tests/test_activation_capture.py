"""Pure tests for experiments/prosody/activation_capture.py (no torch model, no GPU, no worker).

Run on the dev machine: python3 -m pytest -q tests/test_activation_capture.py
The GPU capture loop itself is smoke-validated by the coordinator on a worker, not here.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import activation_analysis as aa
from experiments.prosody import activation_capture as ac

REPO = Path(__file__).resolve().parents[1]


# --- import discipline ---------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import activation_capture; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/activation_capture.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch")), line


# --- parse_timesteps -------------------------------------------------------------

def test_parse_timesteps_default_grid_and_sequence():
    assert ac.parse_timesteps("0.1,0.5,0.9") == (0.1, 0.5, 0.9)
    assert ac.parse_timesteps(" 0.9 , 0.1 ") == (0.1, 0.9)
    assert ac.parse_timesteps([0.5, 0.1]) == (0.1, 0.5)
    assert ac.parse_timesteps([0, 1]) == (0.0, 1.0)


@pytest.mark.parametrize("bad", ["", " ", [], "0.1,0.1", [0.1, 0.1], [0.1, 0.104],
                                 "-0.1", "1.5", [-1.0], [float("nan")], [float("inf")],
                                 [True], ["0.1"], "abc", "0.1,x", None, 0.5])
def test_parse_timesteps_refusals(bad):
    with pytest.raises(ValueError):
        ac.parse_timesteps(bad)


def test_factory_accepts_comma_string_timesteps():
    # regression: list("0.1,0.5,0.9") char-splits the string; the factory must pass it through
    host, mod = _pair_rows()
    pairs, _ = ac.select_pairs([host, mod])
    gen = ac.make_generate_capture("/tmp/ac_factory_out", pairs, timesteps="0.1,0.5,0.9")
    assert callable(gen)


# --- capture keys ------------------------------------------------------------------

def test_capture_key_roundtrip():
    key = ac.capture_key("transformer.layers.23", 0.5, "mod")
    assert key == "transformer.layers.23@t0.50__mod"
    assert ac.parse_capture_key(key) == ("transformer.layers.23", 0.5, "mod")
    assert ac.parse_capture_key(ac.capture_key("z_pre_eos", ac.PRE_FLOW_T, "host")) == \
        ("z_pre_eos", 0.0, "host")
    assert ac.parse_capture_key(ac.capture_key("flow_net", ac.UNKNOWN_T, "host")) == \
        ("flow_net", -1.0, "host")


@pytest.mark.parametrize("layer,t,cond", [
    ("", 0.5, "host"), ("a@b", 0.5, "host"), ("a__b", 0.5, "host"),
    ("enc", 0.5, "base"), ("enc", 1.5, "host"), ("enc", -0.5, "host"),
    ("enc", float("nan"), "host"), ("enc", True, "host"),
])
def test_capture_key_refusals(layer, t, cond):
    with pytest.raises(ValueError):
        ac.capture_key(layer, t, cond)


@pytest.mark.parametrize("key", ["nope", "enc@t0.50", "enc@t0.50__base", "enc@tx__host"])
def test_parse_capture_key_refusals(key):
    with pytest.raises(ValueError):
        ac.parse_capture_key(key)


# --- tokens hash ---------------------------------------------------------------------

def test_tokens_hash_stable_and_order_sensitive():
    h1 = ac.tokens_hash(["a", "z", "a"], ["a", "zˤ", "a"])
    h2 = ac.tokens_hash(["a", "z", "a"], ["a", "zˤ", "a"])  # a second checkpoint, same tokens
    assert h1 == h2 and len(h1) == 64
    assert ac.tokens_hash(["a", "zˤ", "a"], ["a", "z", "a"]) != h1  # flipped host/mod labelling
    assert ac.tokens_hash(["a", "z"], ["a", "zˤ"]) != h1


@pytest.mark.parametrize("host,mod", [([], ["a"]), (["a"], []), ("az", ["a"]), (["a", ""], ["a"])])
def test_tokens_hash_refusals(host, mod):
    with pytest.raises(ValueError):
        ac.tokens_hash(host, mod)


# --- pair selection --------------------------------------------------------------------

def _row(fn, ipa, **kw):
    base = {"filename": fn, "ipa": ipa, "language": "ar", "speaker": "s1",
            "audio": f"/d/{fn}.wav", "prompt_audio": "/d/prompt.wav"}
    base.update(kw)
    return base


def test_select_pairs_filename_suffix_convention():
    rows = [_row("u__replace_z_with_zmod", "a zˤ a"), _row("u__base", "a z a"),
            _row("lonely", "a k a")]
    pairs, unpaired = ac.select_pairs(rows)
    assert [(p["base"], p["source"]) for p in pairs] == [("u", "filename_suffix")]
    assert pairs[0]["host"]["ipa"] == "a z a" and pairs[0]["mod"]["ipa"] == "a zˤ a"
    assert pairs[0]["prompt_unverified"] is False
    assert unpaired == ["lonely"]


def test_select_pairs_intervention_convention():
    host = _row("x__base", "a ɖ a", original_filename="x",
                intervention={"kind": "base", "old": "ɖ", "new": "ɖ"})
    mod = _row("x__replace_ɖ_with_d", "a d a", original_filename="x",
               intervention={"kind": "single_segment", "old": "ɖ", "new": "d"})
    pairs, unpaired = ac.select_pairs([mod, host])
    assert [(p["base"], p["source"]) for p in pairs] == [("x", "intervention")]
    assert pairs[0]["host"] is host and pairs[0]["mod"] is mod
    assert unpaired == []


def test_select_pairs_pair_id_convention():
    a = _row("a.wav", "a b a", pair_id="mp-1",
             challenge={"partner_filename": "b.wav", "segment": "b", "partner_segment": "p"})
    b = _row("b.wav", "a p a", pair_id="mp-1",
             challenge={"partner_filename": "a.wav", "segment": "p", "partner_segment": "b"})
    pairs, _ = ac.select_pairs([b, a])
    assert len(pairs) == 1 and pairs[0]["source"] == "pair_id" and pairs[0]["base"] == "mp-1"
    assert pairs[0]["host"]["filename"] == "a.wav"  # sorted-filename labelling for symmetric pairs


@pytest.mark.parametrize("rows", [
    [_row("u__base", "a z a"), _row("u__replace", "a zˤ a b")],                       # segment count
    [_row("u__base", "a z a"), _row("u__replace", "a zˤ a", language="fr")],          # language
    [_row("u__base", "a z a"), _row("u__replace", "a zˤ a", prompt_audio="/d/other.wav")],  # prompt
    [_row("u__base", "a z a"), _row("u__base", "a z a")],                             # duplicate filename
    [_row("u__base", "a z a"), _row("v__base", "a k a"), _row("u__replace", "a zˤ a"),
     _row("u__replace2", "a zˤˤ a")],                                                 # two mods, one base*
    [_row("u__base", "a z a", boundary_events=[None]), _row("u__replace", "a zˤ a")],  # typed mismatch
])
def test_select_pairs_refusals(rows):
    with pytest.raises(ValueError):
        ac.select_pairs(rows)


def test_select_pairs_asymmetric_partner_refused():
    a = _row("a.wav", "a b a", pair_id="mp-1", challenge={"partner_filename": "zzz.wav"})
    b = _row("b.wav", "a p a", pair_id="mp-1", challenge={"partner_filename": "a.wav"})
    with pytest.raises(ValueError, match="partner_filename"):
        ac.select_pairs([a, b])


def test_select_pairs_missing_prompt_flagged_not_assumed():
    host = _row("u__base", "a z a"); del host["prompt_audio"]
    mod = _row("u__replace", "a zˤ a"); del mod["prompt_audio"]
    pairs, _ = ac.select_pairs([host, mod])
    assert pairs[0]["prompt_unverified"] is True


def test_select_pairs_for_items():
    rows = [_row("u__base", "a z a"), _row("u__replace", "a zˤ a"),
            _row("v__base", "a k a"), _row("v__replace", "a kˤ a")]
    pairs, _ = ac.select_pairs(rows)
    assert [p["base"] for p in ac.select_pairs_for_items(pairs, ["u__base"])] == ["u"]
    assert [p["base"] for p in ac.select_pairs_for_items(pairs, ["v"])] == ["v"]
    assert len(ac.select_pairs_for_items(pairs, None)) == 2
    with pytest.raises(ValueError):
        ac.select_pairs_for_items(pairs, ["ghost"])
    with pytest.raises(ValueError):
        ac.select_pairs_for_items(pairs, ["u", "u"])


def test_load_items_forms(tmp_path):
    path = tmp_path / "items.json"
    path.write_text('["a", "b"]')
    assert ac.load_items(str(path)) == ["a", "b"]
    assert ac.load_items('["a"]') == ["a"]
    assert ac.load_items('{"items": ["x"]}') == ["x"]
    with pytest.raises(ValueError):
        ac.load_items('["a", 2]')


# --- layer resolution (pure, discovered-name lists) -------------------------------------

FLOW = ["transformer", "transformer.layers.0", "transformer.layers.1", "transformer.layers.2",
        "flow_net", "flow_net.blocks.0", "out_eos", "input_linear"]
CPE = ["front", "ctx_blocks.0", "out_proj"]


def test_resolve_default_layers():
    labels = ac.resolve_layer_patterns(FLOW, CPE, None, has_flow_net=True)
    assert labels == ["encoder_output", "flow_net", "transformer.layers.2", "z_pre_eos"]


def test_resolve_patterns_and_typo_refusal():
    labels = ac.resolve_layer_patterns(FLOW, CPE, ["transformer.layers.1", "z_cond", "encoder.front"],
                                       has_flow_net=True)
    assert labels == ["encoder.front", "transformer.layers.1", "z_cond"]
    with pytest.raises(ValueError, match="matched no discovered"):
        ac.resolve_layer_patterns(FLOW, CPE, ["transformer.layers.99"], has_flow_net=True)


def test_resolve_fail_closed_without_backbone_or_flow_net():
    with pytest.raises(ValueError, match="transformer.layers.<N>"):
        ac.resolve_layer_patterns(["out_eos"], CPE, None, has_flow_net=True)
    with pytest.raises(ValueError, match="flow_net"):
        ac.resolve_layer_patterns(FLOW, CPE, None, has_flow_net=False)
    with pytest.raises(ValueError):
        ac.validate_layer_patterns(["dup", "dup"])
    with pytest.raises(ValueError):
        ac.validate_layer_patterns([""])
    assert ac.validate_layer_patterns(None) == ()


# --- npz writing + activation_analysis interop -------------------------------------------

def _pair_rows():
    return _row("u__base", "a z a"), _row("u__replace", "a zˤ a")


def _mats(offset=0.0, frames=4):
    host = ac.capture_key("encoder_output", 0.0, "host")
    mod = ac.capture_key("encoder_output", 0.0, "mod")
    z_host = ac.capture_key("z_pre_eos", 0.0, "host")
    z_mod = ac.capture_key("z_pre_eos", 0.0, "mod")
    return {
        host: np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) + offset,
        mod: np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]) + offset,
        z_host: np.arange(frames * 2, dtype=float).reshape(frames, 2) + offset,
        z_mod: np.arange(frames * 2, dtype=float).reshape(frames, 2) * 2 + offset,
    }


def test_write_capture_roundtrip_readable_by_activation_analysis(tmp_path):
    host, mod = _pair_rows()
    h = ac.pair_tokens_hash(host, mod)
    path_a = tmp_path / "parent__capture.npz"
    path_b = tmp_path / "child__capture.npz"
    ac.write_capture(path_a, _mats(0.0), h)
    ac.write_capture(path_b, _mats(0.5), h)  # child checkpoint: same tokens -> same hash
    cap_a, cap_b = aa.load_capture(path_a), aa.load_capture(path_b)
    assert aa.tokens_hash_of(cap_a) == h == aa.tokens_hash_of(cap_b)
    assert ac.assert_capture_alignment(cap_a, cap_b)["tokens_hash"] == h

    report = aa.compare(str(path_a), str(path_b),
                        contrast=(ac.capture_key("z_pre_eos", 0.0, "host"),
                                  ac.capture_key("z_pre_eos", 0.0, "mod"),
                                  ac.capture_key("z_pre_eos", 0.0, "host"),
                                  ac.capture_key("z_pre_eos", 0.0, "mod")))
    assert report["alignment"]["status"] == "hash_match"
    assert report["contrast"]["status"] == "computed"
    assert report["contrast"]["n_tokens"] == 4
    delta = aa.contrast_alignment(cap_a[ac.capture_key("z_pre_eos", 0.0, "host")],
                                  cap_a[ac.capture_key("z_pre_eos", 0.0, "mod")],
                                  cap_b[ac.capture_key("z_pre_eos", 0.0, "host")],
                                  cap_b[ac.capture_key("z_pre_eos", 0.0, "mod")])
    assert delta["n_tokens"] == 4 and delta["shape_delta_a"] == [4, 2]


def test_write_capture_refusals_and_no_overwrite(tmp_path):
    h = ac.tokens_hash(["a"], ["aˤ"])
    good = _mats()
    with pytest.raises(ValueError):
        ac.write_capture(tmp_path / "x.npz", {"badkey": np.zeros((2, 2))}, h)
    with pytest.raises(ValueError):
        ac.write_capture(tmp_path / "x.npz",
                         {ac.capture_key("enc", 0.0, "host"): np.zeros((2,))}, h)
    nanm = dict(good)
    k = ac.capture_key("enc", 0.0, "host")
    nanm[k] = np.array([[np.nan, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        ac.write_capture(tmp_path / "x.npz", nanm, h)
    with pytest.raises(ValueError):
        ac.write_capture(tmp_path / "x.npz", good, "")
    assert not (tmp_path / "x.npz").exists()
    path = tmp_path / "ok.npz"
    ac.write_capture(path, good, h)
    with pytest.raises(FileExistsError):
        ac.write_capture(path, good, h)


def test_assert_capture_alignment_refusals():
    h = ac.tokens_hash(["a", "z", "a"], ["a", "zˤ", "a"])
    h2 = ac.tokens_hash(["a", "z", "a"], ["a", "s", "a"])
    a = {"tokens_hash": np.asarray(h), ac.capture_key("z", 0.0, "host"): np.zeros((3, 2))}
    b_other = {"tokens_hash": np.asarray(h2), ac.capture_key("z", 0.0, "host"): np.zeros((3, 2))}
    b_short = {"tokens_hash": np.asarray(h), ac.capture_key("z", 0.0, "host"): np.zeros((2, 2))}
    with pytest.raises(ValueError, match="hash mismatch"):
        ac.assert_capture_alignment(a, b_other)
    with pytest.raises(ValueError, match="token count"):
        ac.assert_capture_alignment(a, b_short)
    with pytest.raises(ValueError, match="missing"):
        ac.assert_capture_alignment(a, {})


# --- CLI validation: exit nonzero WITHOUT writing --------------------------------------------

def _panel(tmp_path, rows):
    path = tmp_path / "panel.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _base_argv(tmp_path, panel):
    return ["--checkpoint", str(tmp_path / "ck.pt"), "--panel", str(panel),
            "--out-dir", str(tmp_path / "out"), "--model-dir", str(tmp_path / "m"),
            "--pocket-root", str(tmp_path / "p"), "--phoneme-root", str(tmp_path / "ph")]


def test_cli_bad_timesteps_exits_without_writing(tmp_path):
    host, mod = _pair_rows()
    panel = _panel(tmp_path, [host, mod])
    with pytest.raises(SystemExit) as exc:
        ac.main(_base_argv(tmp_path, panel) + ["--timesteps", "0.1,0.1"])
    assert exc.value.code != 0
    assert not (tmp_path / "out").exists()


def test_cli_cfg_sentinel_collision_exits_without_writing(tmp_path):
    host, mod = _pair_rows()
    panel = _panel(tmp_path, [host, mod])
    with pytest.raises(SystemExit) as exc:
        ac.main(_base_argv(tmp_path, panel) + ["--cfg", str(ac.CAPTURE_CFG_SENTINEL)])
    assert exc.value.code != 0
    assert not (tmp_path / "out").exists()


def test_cli_unmatched_panel_exits_without_writing(tmp_path):
    panel = _panel(tmp_path, [_row("lonely", "a z a")])
    with pytest.raises(SystemExit):
        ac.main(_base_argv(tmp_path, panel))
    assert not (tmp_path / "out").exists()


def test_cli_unknown_items_exits_without_writing(tmp_path):
    host, mod = _pair_rows()
    panel = _panel(tmp_path, [host, mod])
    items = tmp_path / "items.json"
    items.write_text('["ghost"]')
    with pytest.raises(SystemExit):
        ac.main(_base_argv(tmp_path, panel) + ["--items", str(items)])
    assert not (tmp_path / "out").exists()


def test_cli_missing_panel_exits_without_writing(tmp_path):
    with pytest.raises(SystemExit):
        ac.main(_base_argv(tmp_path, tmp_path / "absent.jsonl"))
    assert not (tmp_path / "out").exists()


def test_cli_segment_mismatch_panel_exits_without_writing(tmp_path):
    panel = _panel(tmp_path, [_row("u__base", "a z a"), _row("u__replace", "a zˤ a b")])
    with pytest.raises(SystemExit):
        ac.main(_base_argv(tmp_path, panel))
    assert not (tmp_path / "out").exists()


# --- attention routing helpers (pure, hand-computed) --------------------------------------

import math


def test_cursor_com_hand_cases():
    assert ac.cursor_com([0.0, 0.0, 1.0, 0.0]) == 2.0
    assert ac.cursor_com([1.0, 1.0, 1.0, 1.0]) == pytest.approx(1.5)
    assert ac.cursor_com([0.5, 0.5]) == pytest.approx(0.5)
    assert ac.cursor_com([3.0, 1.0]) == pytest.approx(0.25)
    assert ac.cursor_com([1.0]) == 0.0


def test_entropy_hand_cases():
    assert ac.entropy([0.0, 1.0, 0.0]) == 0.0
    assert ac.entropy([1.0, 1.0, 1.0, 1.0]) == pytest.approx(math.log(4.0))
    assert ac.entropy([0.5, 0.5]) == pytest.approx(math.log(2.0))
    assert ac.entropy([1.0]) == 0.0


def test_final_and_target_mass_hand_cases():
    assert ac.final_mass([1.0, 2.0, 1.0]) == pytest.approx(0.25)
    assert ac.target_mass([1.0, 2.0, 1.0], 1) == pytest.approx(0.5)
    assert ac.target_mass([1.0, 2.0, 1.0], 0, 1) == pytest.approx(0.75)
    assert ac.target_mass([0.0, 0.0, 4.0], 2) == 1.0


@pytest.mark.parametrize("fn,args", [
    (ac.cursor_com, ([],)), (ac.cursor_com, ([-1.0, 2.0],)), (ac.cursor_com, ([0.0, 0.0],)),
    (ac.cursor_com, ([float("nan")],)), (ac.cursor_com, ([True, 0.0],)), (ac.cursor_com, ("12",)),
    (ac.entropy, ([0.0],)), (ac.final_mass, ([],)), (ac.final_mass, ([0.0, 0.0],)),
    (ac.target_mass, ([1.0, 1.0], 2)), (ac.target_mass, ([1.0, 1.0], -1)),
    (ac.target_mass, ([1.0, 1.0], 1, 0)), (ac.target_mass, ([1.0, 1.0], 0.5)),
])
def test_routing_weight_refusals(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


def test_head_mean_weights():
    assert ac.head_mean_weights([[1.0, 0.0], [3.0, 2.0]]) == [2.0, 1.0]
    assert ac.head_mean_weights([[2.0, 4.0]]) == [2.0, 4.0]
    with pytest.raises(ValueError):
        ac.head_mean_weights([])
    with pytest.raises(ValueError, match="ragged"):
        ac.head_mean_weights([[1.0], [1.0, 2.0]])
    with pytest.raises(ValueError):
        ac.head_mean_weights([[-1.0, 0.0]])


def test_target_value_norm():
    assert ac.target_value_norm([[3.0, 4.0], [0.0, 0.0]]) == pytest.approx(2.5)
    assert ac.target_value_norm([[1.0, 2.0, 2.0]]) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        ac.target_value_norm([])
    with pytest.raises(ValueError):
        ac.target_value_norm([[float("inf")]])


def test_routing_row_and_summarize_hand_computed():
    # head-mean of [[0,1,0],[0,3,0]] is [0,2,0]: com=1, ent=0, final=0, target@1 = 1
    row = ac.routing_row([[0.0, 1.0, 0.0], [0.0, 3.0, 0.0]],
                         value_vectors=[[3.0, 4.0], [0.0, 0.0]], target_index=1)
    assert row == (1.0, 0.0, 0.0, 1.0, 2.5, 3.0)
    assert ac.ROUTING_COLUMNS == ("cursor_com", "entropy", "final_mass", "target_mass",
                                  "target_value_norm", "n_positions")
    frame = ac.summarize_frame([[1.0, 1.0]])
    assert frame["cursor_com"] == pytest.approx(0.5)
    assert frame["entropy"] == pytest.approx(math.log(2.0))
    assert frame["final_mass"] == pytest.approx(0.5)
    assert frame["target_mass"] == 0.0 and frame["target_value_norm"] == 0.0
    assert frame["n_positions"] == 2.0
    frames = ac.summarize_routing([[[1.0]], [[1.0, 1.0], [1.0, 3.0]]])
    assert [f["n_positions"] for f in frames] == [1.0, 2.0]
    with pytest.raises(ValueError):
        ac.routing_row([[0.0, 0.0]])
    with pytest.raises(ValueError):
        ac.summarize_routing([])


def test_first_diff_index():
    assert ac.first_diff_index(["a", "z", "a"], ["a", "zˤ", "a"]) == 1
    assert ac.first_diff_index(["a"], ["a"]) is None
    with pytest.raises(ValueError):
        ac.first_diff_index(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        ac.first_diff_index([], [])


def test_routing_key_roundtrip_and_refusals():
    key = ac.routing_key("transformer.layers.3", "mod")
    assert key == "transformer.layers.3@attn__mod"
    assert ac.parse_routing_key(key) == ("transformer.layers.3", "mod")
    assert ac.validate_capture_key(key) == ("transformer.layers.3", "mod")
    assert ac.validate_capture_key("enc@t0.50__host") == ("enc", 0.5, "host")
    for bad in ["x@attn__base", "x@attn__", "@attn__host", "a@b@attn__host"]:
        with pytest.raises(ValueError):
            ac.parse_routing_key(bad)
    with pytest.raises(ValueError):
        ac.routing_key("a__b", "host")


def test_routing_matrix_roundtrip_via_activation_analysis(tmp_path):
    host, mod = _pair_rows()
    h = ac.pair_tokens_hash(host, mod)
    mats = _mats()
    mats[ac.routing_key("transformer.layers.3", "host")] = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 3.0], [2.0, 0.5, 0.0, 1.0, 2.5, 4.0]])
    mats[ac.routing_key("transformer.layers.3", "mod")] = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 3.0], [2.5, 0.5, 0.0, 1.0, 2.5, 4.0]])
    path_a = tmp_path / "parent__capture.npz"
    path_b = tmp_path / "child__capture.npz"
    ac.write_capture(path_a, mats, h)
    ac.write_capture(path_b, dict(mats), h)
    cap = aa.load_capture(path_a)
    arr = cap[ac.routing_key("transformer.layers.3", "host")]
    assert arr.shape == (2, 6)
    assert aa.tokens_hash_of(cap) == h
    assert ac.assert_capture_alignment(cap, aa.load_capture(path_b))["n_common_layers"] >= 5
    with pytest.raises(ValueError):
        ac.write_capture(tmp_path / "bad.npz",
                         {"x@attn__base": np.zeros((2, 6))}, h)
    assert not (tmp_path / "bad.npz").exists()


def test_newest_query_rows_strips_singleton_dims():
    # regression (smoke2): (heads, 1, positions) from the newest-query matmul
    # reached routing_row un-stripped and failed validation on every frame.
    nested = [[[0.5, 0.5]], [[0.25, 0.75]]]
    assert ac.newest_query_rows(nested) == [[0.5, 0.5], [0.25, 0.75]]
    assert ac.newest_query_rows([[0.5, 0.5], [0.25, 0.75]]) == [[0.5, 0.5], [0.25, 0.75]]
    row = ac.routing_row(ac.newest_query_rows(nested))
    assert row[0] == pytest.approx(0.625)  # head-mean [.375, .625] centre of mass


# --- single-row mode ------------------------------------------------------------------

def _pv_row(fn="pv500_cap.wav", ipa="a z a"):
    return {"filename": fn, "ipa": ipa, "language": "ar", "speaker": "s1",
            "audio": f"/d/{fn}.wav", "prompt_audio": "/d/prompt.wav"}


def test_single_tokens_hash_stability_and_disjointness():
    row = _pv_row()
    h1 = ac.single_tokens_hash(row)
    h2 = ac.single_tokens_hash(dict(row))  # same row, another checkpoint's run
    assert h1 == h2 and len(h1) == 64
    assert ac.single_tokens_hash(_pv_row(ipa="a zˤ a")) != h1
    # disjoint from the pair-mode hash over the same segment list
    assert h1 != ac.tokens_hash(["a", "z", "a"], ["a", "z", "a"])
    with pytest.raises(ValueError):
        ac.single_tokens_hash({"filename": "x"})
    with pytest.raises(ValueError):
        ac.single_tokens_hash({"filename": "x", "ipa": "  "})


def test_single_target_index_is_last_segment():
    assert ac.single_target_index(_pv_row(ipa="a z a b")) == 3
    assert ac.single_target_index(_pv_row(ipa="a")) == 0
    with pytest.raises(ValueError):
        ac.single_target_index({"filename": "x", "ipa": ""})


def test_select_single_rows_items_limit_and_order():
    rows = [_pv_row("c.wav", "a k a"), _pv_row("a.wav", "a z a"), _pv_row("b.wav", "a s a")]
    assert [r["filename"] for r in ac.select_single_rows(rows)] == ["c.wav", "a.wav", "b.wav"]
    assert [r["filename"] for r in ac.select_single_rows(rows, ["b.wav", "c.wav"])] == \
        ["b.wav", "c.wav"]
    assert [r["filename"] for r in ac.select_single_rows(rows, limit=2)] == ["c.wav", "a.wav"]
    assert [r["filename"] for r in ac.select_single_rows(rows, ["b.wav", "c.wav"], limit=1)] == \
        ["b.wav"]


@pytest.mark.parametrize("rows,items,limit", [
    ([_pv_row("a.wav")], ["ghost.wav"], None),          # unknown item (incl. pair-base misuse)
    ([_pv_row("a.wav")], ["a.wav", "a.wav"], None),     # duplicate items
    ([_pv_row("a.wav"), _pv_row("a.wav")], None, None),  # duplicate filename
    ([{"filename": "a.wav", "language": "ar"}], None, None),        # missing ipa
    ([{"filename": "a.wav", "ipa": "a z a"}], None, None),          # missing language
    ([_pv_row("a.wav")], None, 0), ([_pv_row("a.wav")], None, True),
    ([_pv_row("a.wav")], None, -2), ([], None, None),
])
def test_select_single_rows_refusals(rows, items, limit):
    with pytest.raises(ValueError):
        ac.select_single_rows(rows, items, limit=limit)


def test_single_condition_keys_roundtrip():
    assert ac.capture_key("encoder_output", 0.0, "single") == "encoder_output@t0.00__single"
    assert ac.parse_capture_key("encoder_output@t0.00__single") == ("encoder_output", 0.0, "single")
    assert ac.parse_routing_key(ac.routing_key("transformer.layers.3", "single")) == \
        ("transformer.layers.3", "single")
    assert "single" in ac.VALID_CONDITIONS and "single" not in ac.CONDITIONS


def test_factory_mode_mixing_refusals(tmp_path):
    host, mod = _pair_rows()
    pairs, _ = ac.select_pairs([host, mod])
    row = _pv_row()
    with pytest.raises(ValueError, match="mix"):
        ac.make_generate_capture(tmp_path, pairs, timesteps="0.1", mode="single")
    with pytest.raises(ValueError, match="mix"):
        ac.make_generate_capture(tmp_path, [], timesteps="0.1", mode="pair", single_rows=[row])
    with pytest.raises(ValueError):
        ac.make_generate_capture(tmp_path, [], timesteps="0.1", mode="bogus", single_rows=[row])
    with pytest.raises(ValueError):
        ac.make_generate_capture(tmp_path, [], timesteps="0.1", mode="single")
    with pytest.raises(ValueError):
        ac.make_generate_capture(tmp_path, [], timesteps="0.1", mode="pair")
    gen = ac.make_generate_capture(tmp_path, [], timesteps="0.1", mode="single",
                                   single_rows=[row])
    assert callable(gen)


def _single_mats(offset=0.0):
    return {
        ac.capture_key("encoder_output", 0.0, "single"):
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) + offset,
        ac.capture_key("z_pre_eos", 0.0, "single"):
            np.arange(8, dtype=float).reshape(4, 2) + offset,
        ac.routing_key("transformer.layers.3", "single"): np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 3.0], [2.0, 0.5, 0.0, 1.0, 2.5, 4.0],
             [2.5, 0.4, 0.1, 0.0, 2.5, 5.0], [3.0, 0.3, 0.4, 0.0, 2.5, 6.0]]) + offset,
    }


def test_single_capture_roundtrip_and_cross_checkpoint_alignment(tmp_path):
    row = _pv_row()
    h = ac.single_tokens_hash(row)
    path_a = tmp_path / "pv500_cap__capture_single.npz"
    path_b = tmp_path / "pv500_cap_child__capture_single.npz"
    ac.write_capture(path_a, _single_mats(0.0), h)
    ac.write_capture(path_b, _single_mats(0.5), h)  # child checkpoint, same row -> same hash
    cap_a, cap_b = aa.load_capture(path_a), aa.load_capture(path_b)
    assert aa.tokens_hash_of(cap_a) == h == aa.tokens_hash_of(cap_b)
    assert ac.assert_capture_alignment(cap_a, cap_b)["tokens_hash"] == h
    assert cap_a[ac.routing_key("transformer.layers.3", "single")].shape == (4, 6)
    report = aa.compare(str(path_a), str(path_b))
    assert report["alignment"]["status"] == "hash_match"
    assert report["n_matched"] == 4  # 3 matrices + the tokens_hash entry itself


def test_cli_limit_with_pair_mode_exits_without_writing(tmp_path):
    host, mod = _pair_rows()
    panel = _panel(tmp_path, [host, mod])
    with pytest.raises(SystemExit) as exc:
        ac.main(_base_argv(tmp_path, panel) + ["--limit", "2"])
    assert exc.value.code != 0
    assert not (tmp_path / "out").exists()


def test_cli_single_unknown_items_exits_without_writing(tmp_path):
    panel = _panel(tmp_path, [_pv_row("a.wav"), _pv_row("b.wav", "a s a")])
    items = tmp_path / "items.json"
    items.write_text('["ghost.wav"]')
    with pytest.raises(SystemExit):
        ac.main(_base_argv(tmp_path, panel) + ["--mode", "single", "--items", str(items)])
    assert not (tmp_path / "out").exists()


def test_cli_single_bad_row_and_limit_exits_without_writing(tmp_path):
    bad = _panel(tmp_path, [{"filename": "a.wav", "language": "ar"}])  # no ipa
    with pytest.raises(SystemExit):
        ac.main(_base_argv(tmp_path, bad) + ["--mode", "single"])
    assert not (tmp_path / "out").exists()
    good = _panel(tmp_path, [_pv_row("a.wav")])
    with pytest.raises(SystemExit) as exc:
        ac.main(_base_argv(tmp_path, good) + ["--mode", "single", "--limit", "0"])
    assert exc.value.code != 0
    assert not (tmp_path / "out").exists()


# ---- Track C v2 prefill-capture extension (opt-in) -------------------------

def test_write_capture_prefill_extras_roundtrip(tmp_path):
    path = tmp_path / "c.npz"
    ac.write_capture(path, {ac.capture_key("enc", 0.1, "host"): np.zeros((2, 3), np.float32)}, "h" * 64,
                     extra_arrays={"segments__host": np.array([1, 2, 3]),
                                   "prefill_offset__host": np.array(14)})
    got = dict(np.load(path))
    assert got["segments__host"].tolist() == [1, 2, 3]
    assert int(got["prefill_offset__host"]) == 14
    assert ac.capture_key("enc", 0.1, "host") in got


def test_write_capture_default_has_no_extras(tmp_path):
    path = tmp_path / "c2.npz"
    ac.write_capture(path, {ac.capture_key("enc", 0.1, "host"): np.zeros((2, 3), np.float32)}, "h" * 64)
    assert "prefill_offset__host" not in dict(np.load(path))
    path2 = tmp_path / "c3.npz"
    ac.write_capture(path2, {ac.capture_key("enc", 0.1, "host"): np.zeros((2, 3), np.float32)}, "h" * 64,
                     extra_arrays={"prefill_offset__x": np.array(14.0)})
    assert dict(np.load(path2))["prefill_offset__x"].dtype == np.int64


def test_prefill_capture_key_naming():
    assert ac.capture_key("tf3_prefill", 0.0, "host") == "tf3_prefill@t0.00__host"
    assert ac.capture_key("tf3_prefill", 0.0, "single") == "tf3_prefill@t0.00__single"


def test_cpe_symbols_pt_pair_geometry():
    # Real §57 PT pair (instrument.json of the 2026-12-21 smoke): whitespace
    # words (26) vs CPE symbols (132) -- anchored geometry must use symbols.
    from types import SimpleNamespace
    from upbn import phonetics_v2 as v2
    fake_cpe = SimpleNamespace(cfg=SimpleNamespace(
        segmenter=v2.SegmenterConfig(), phonetic_word_boundaries=False))
    host = ("mˌuɾɐlidˈadɨ nˈɛʃtɐ fˌɐbˈulɐ dʊ kˌɐsɐdˈoɹ sɨ ʁˌepɹɨbˈeɪŋdɨ ɐ "
            "vˌaɪdˈadɨ dʊʃ ˌɐʃtɹˈɔluɡʊʃ kɨ kˈeɾeɪŋ ˌɐdiviɲˈaɹ ˈɐʃ kˈowzɐʃ dʊ "
            "sˈiʊ nˌɐʊ̃ ˌeɪŋteɪŋdˈeɪŋdʊ pˈelɐ maɪˈɔɹ pˈaɾətɨ ˈɐʃ dɐ tˈɛʁɐ")
    mod = host.replace("nˌɐʊ̃", "nˌɐ̃ʊ̃")
    lh, lm = ac.cpe_symbols(fake_cpe, host), ac.cpe_symbols(fake_cpe, mod)
    assert len(lh) == len(lm) > len(host.split())
    diffs = [i for i, (a, b) in enumerate(zip(lh, lm)) if a != b]
    assert len(diffs) == 1  # single-symbol substitution (nasalised ɐ̃)
    with pytest.raises(ValueError):
        ac.cpe_symbols(SimpleNamespace(cfg=SimpleNamespace()), host)  # no segmenter


def test_pair_write_skip_reason_prefill_exempt():
    # F2 (independent review): insertion pairs differ in prefill rows per side;
    # legacy phases keep the equality rule.
    assert ac.pair_write_skip_reason("prefill", 10, 12) is None
    assert ac.pair_write_skip_reason("prefill", 10, 10) is None
    assert ac.pair_write_skip_reason("real", 10, 12) == \
        "host/mod token counts differ: 10 vs 12"
    assert ac.pair_write_skip_reason("real", 10, 10) is None
    assert ac.pair_write_skip_reason("probe", 3, 4) is not None
