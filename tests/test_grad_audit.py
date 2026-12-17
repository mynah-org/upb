"""Pure tests for experiments/prosody/grad_audit.py (no torch model, no GPU, no worker).

Run on the dev machine: python3 -m pytest -q tests/test_grad_audit.py
The torch runner is smoke-validated by the coordinator on a worker, not here.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import grad_audit as ga

REPO = Path(__file__).resolve().parents[1]


# --- import discipline ---------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import grad_audit; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/grad_audit.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch")), line


# --- batch-spec parsing --------------------------------------------------------

def test_parse_batch_spec_plain_and_masked():
    b = ga.parse_batch_spec("DE_all=data/de.jsonl")
    assert (b.name, b.manifest, b.mask_tokens) == ("DE_all", "data/de.jsonl", None)
    b = ga.parse_batch_spec("DE_cx=data/de.jsonl:mask=ç,x")
    assert b.mask_tokens == ("ç", "x")
    b = ga.parse_batch_spec("ES_r=data/es.jsonl:mask=r,ɾ")
    assert b.mask_tokens == ("r", "ɾ")
    b = ga.parse_batch_spec("PV_replay=/abs/path/pv.jsonl")
    assert b.manifest == "/abs/path/pv.jsonl"


@pytest.mark.parametrize("bad", ["", "no-equals.jsonl", "=manifest.jsonl", "NAM E=m.jsonl",
                                 "N=", "N=m.jsonl:mask=", "N=m.jsonl:mask=ç,,x",
                                 "N=m.jsonl:mask=ç,ç", "N=m.jsonl:mask", "N=m.jsonl:foo=ç",
                                 "N=m.jsonl:", None, 3])
def test_parse_batch_spec_refusals(bad):
    with pytest.raises(ValueError):
        ga.parse_batch_spec(bad)


def test_parse_batch_specs_duplicates_and_empty():
    with pytest.raises(ValueError):
        ga.parse_batch_specs(["A=a.jsonl", "A=b.jsonl"])
    with pytest.raises(ValueError):
        ga.parse_batch_specs([])
    with pytest.raises(ValueError):
        ga.parse_batch_specs("A=a.jsonl")
    specs = ga.parse_batch_specs(["A=a.jsonl", "B=b.jsonl:mask=ç"])
    assert [s.name for s in specs] == ["A", "B"]
    d = specs[1].as_dict()
    assert d == {"name": "B", "manifest": "b.jsonl", "mask_tokens": ["ç"]}
    assert specs[0].as_dict()["mask_tokens"] is None


# --- grouping / banding ----------------------------------------------------------

def test_audit_group_of_mirrors_objective3():
    assert ga.audit_group_of("cpe.encoder.weight") == "encoder_cpe"
    assert ga.audit_group_of("model.flow_lm.transformer.layers.0.attn.q.weight") == "bb_L00"
    assert ga.audit_group_of("model.flow_lm.transformer.layers.17.mlp.fc1.weight") == "bb_L17"
    assert ga.audit_group_of("model.flow_lm.transformer.layers.23.x") == "bb_L23"
    assert ga.audit_group_of("model.flow_lm.flow_net.net.0.weight") == "flow_net"
    assert ga.audit_group_of("model.flow_lm.out_eos.weight") == "out_eos"
    assert ga.audit_group_of("model.flow_lm.input_linear.weight") == "input_linear"
    assert ga.audit_group_of("model.flow_lm.speaker_proj_weight") == "speaker_proj"
    assert ga.audit_group_of("model.flow_lm.out_norm.weight") == "out_norm"
    assert ga.audit_group_of("model.flow.something.weight") == "flow_objective"
    assert ga.audit_group_of("bare_name") == "other_backbone"  # no model. prefix: falls through
    with pytest.raises(ValueError):
        ga.audit_group_of("model.flow_lm.transformer.layers.x.weight")
    with pytest.raises(ValueError):
        ga.audit_group_of("")


def test_subgroup_and_band():
    assert ga.subgroup_of("model.flow_lm.transformer.layers.3.self_attn.q.weight") == "bb_L03_attn"
    assert ga.subgroup_of("model.flow_lm.transformer.layers.3.mlp.fc.weight") == "bb_L03_mlp"
    assert ga.subgroup_of("model.flow_lm.transformer.layers.3.norm.weight") == "bb_L03_other"
    assert ga.subgroup_of("cpe.x.weight") == "encoder_cpe"
    assert ga.band_of_group("bb_L00") == "L0_5"
    assert ga.band_of_group("bb_L05") == "L0_5"
    assert ga.band_of_group("bb_L06") == "L6_11"
    assert ga.band_of_group("bb_L11_mlp") == "L6_11"
    assert ga.band_of_group("bb_L12") == "L12_17"
    assert ga.band_of_group("bb_L17_attn") == "L12_17"
    assert ga.band_of_group("bb_L18") == "L18_23"
    assert ga.band_of_group("bb_L23") == "L18_23"
    assert ga.band_of_group("bb_L24") == "L24_plus"
    assert ga.band_of_group("encoder_cpe") == "encoder_cpe"
    assert ga.band_of_group("flow_net") == "flow_net"
    assert ga.band_of_group("out_eos") == "out_eos"


# --- flatten / cosine / projection math -------------------------------------------

def _named():
    return {
        "model.flow_lm.transformer.layers.0.attn.w": np.array([1.0, 0.0]),
        "model.flow_lm.transformer.layers.0.mlp.w": np.array([[2.0], [0.0]]),
        "cpe.enc.w": np.array([3.0]),
        "model.flow_lm.out_eos.w": np.array([0.0, 4.0]),
    }


def test_flatten_grads_group_and_subgroup():
    g = ga.flatten_grads(_named(), "group")
    assert np.allclose(g["bb_L00"], [1, 0, 2, 0])          # sorted names: attn before mlp
    assert np.allclose(g["encoder_cpe"], [3])
    assert np.allclose(g["out_eos"], [0, 4])
    s = ga.flatten_grads(_named(), "subgroup")
    assert np.allclose(s["bb_L00_attn"], [1, 0])
    assert np.allclose(s["bb_L00_mlp"], [2, 0])
    with pytest.raises(ValueError):
        ga.flatten_grads(_named(), "bogus-level")
    with pytest.raises(ValueError):
        ga.flatten_grads({}, "group")
    with pytest.raises(ValueError):
        ga.flatten_grads({"cpe.x": np.array([np.nan])}, "group")
    with pytest.raises(ValueError):
        ga.flatten_grads({"cpe.x": np.array(["a"])}, "group")


def test_cosine_math_and_zero_none():
    assert ga.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert ga.cosine([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert ga.cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert ga.cosine([2, 0], [1, 1]) == pytest.approx(1 / np.sqrt(2))
    assert ga.cosine([0, 0], [1, 0]) is None
    assert ga.cosine([1, 0], [0, 0]) is None
    assert ga.cosine([0, 0], [0, 0]) is None
    with pytest.raises(ValueError):
        ga.cosine([1, 0], [1, 0, 0])
    assert ga.vec_norm([3, 4]) == pytest.approx(5.0)
    assert ga.vec_norm([0, 0]) == 0.0


def test_project_out_math():
    p = ga.project_out([1, 1, 0], [1, 0, 0])
    assert np.allclose(p, [0, 1, 0])
    assert ga.cosine(p, [1, 0, 0]) == pytest.approx(0.0)
    # zero direction: returns a copy of vec (copy, not alias)
    v = np.array([1.0, 2.0])
    p2 = ga.project_out(v, [0, 0])
    assert np.allclose(p2, v) and p2 is not v
    with pytest.raises(ValueError):
        ga.project_out([1], [1, 2])


def _grouped():
    # two batches over groups bb_L00 (identical), encoder_cpe (opposite), out_eos (zero in B)
    return {
        "A": {"bb_L00": np.array([1.0, 0]), "encoder_cpe": np.array([1.0]), "out_eos": np.array([0.0, 1])},
        "B": {"bb_L00": np.array([1.0, 0]), "encoder_cpe": np.array([-1.0]), "out_eos": np.array([0.0, 0])},
    }


def test_cosine_and_projected_matrices():
    cm = ga.cosine_matrix(_grouped())
    assert cm["bb_L00"]["A"]["B"] == pytest.approx(1.0)
    assert cm["encoder_cpe"]["A"]["B"] == pytest.approx(-1.0)
    assert cm["out_eos"]["A"]["B"] is None               # B zero -> None, not 0
    assert cm["bb_L00"]["A"]["A"] == pytest.approx(1.0)
    pm = ga.projected_cosine_matrix(_grouped(), "A")
    assert pm["bb_L00"]["A"]["A"] is None                # reference projects to itself -> zero
    assert pm["bb_L00"]["A"]["B"] is None
    assert pm["encoder_cpe"]["A"]["B"] is None
    norms = ga.norms_by_group(_grouped())
    assert norms["B"]["out_eos"] == 0.0
    assert norms["A"]["bb_L00"] == pytest.approx(1.0)


def test_projected_matrix_zero_reference_is_all_none():
    grouped = {"PV": {"g": np.array([0.0, 0])}, "X": {"g": np.array([1.0, 0])}}
    pm = ga.projected_cosine_matrix(grouped, "PV")
    assert pm["g"]["PV"]["X"] is None and pm["g"]["X"]["X"] is None
    with pytest.raises(ValueError):
        ga.projected_cosine_matrix(grouped, "missing")


def test_projected_removes_common_mode():
    # B = 2*PV + orthogonal; after projection B is orthogonal to PV and to itself stays 1
    grouped = {"PV": {"g": np.array([1.0, 0])}, "X": {"g": np.array([2.0, 1])},
               "Y": {"g": np.array([5.0, -1])}}
    pm = ga.projected_cosine_matrix(grouped, "PV")
    assert pm["g"]["X"]["Y"] == pytest.approx(-1.0)      # [0,1] vs [0,-1]
    raw = ga.cosine_matrix(grouped)
    assert raw["g"]["X"]["Y"] > 0.5                      # raw cosine hidden by common mode


def test_grouped_validation_fail_closed():
    with pytest.raises(ValueError):
        ga.cosine_matrix({"A": {"g": np.array([1.0])}, "B": {"h": np.array([1.0])}})
    with pytest.raises(ValueError):
        ga.cosine_matrix({"A": {"g": np.array([1.0])}, "B": {"g": np.array([1.0, 2])}})
    with pytest.raises(ValueError):
        ga.cosine_matrix({})
    with pytest.raises(ValueError):
        ga.validate_named_grads({"A": {"x": np.zeros(2)}, "B": {"x": np.zeros(3)}})
    with pytest.raises(ValueError):
        ga.validate_named_grads({"A": {"x": np.zeros(2)}, "B": {"y": np.zeros(2)}})
    assert ga.validate_named_grads({"A": {"x": np.zeros(2)}, "B": {"x": np.zeros(2)}}) == ["x"]


def test_band_grads_and_summary():
    grouped = {
        "PV": {"bb_L00": np.array([1.0, 0]), "bb_L06": np.array([0.0, 1]), "encoder_cpe": np.array([1.0])},
        "X": {"bb_L00": np.array([1.0, 0]), "bb_L06": np.array([0.0, -1]), "encoder_cpe": np.array([1.0])},
    }
    bands = ga.band_grads(grouped)
    assert np.allclose(bands["PV"]["L0_5"], [1, 0])
    assert np.allclose(bands["X"]["L6_11"], [0, -1])
    assert ga.band_members(grouped) == {"L0_5": ["bb_L00"], "L6_11": ["bb_L06"],
                                        "encoder_cpe": ["encoder_cpe"]}
    s = ga.summarize_gradients(grouped, "PV")
    assert s["bands"]["cosines"]["L0_5"]["PV"]["X"] == pytest.approx(1.0)
    assert s["bands"]["cosines"]["L6_11"]["PV"]["X"] == pytest.approx(-1.0)
    assert s["bands"]["cosines"]["encoder_cpe"]["PV"]["X"] == pytest.approx(1.0)
    assert s["bands"]["projected_cosines"]["L0_5"]["PV"]["X"] is None
    assert s["reference_batch"] == "PV"
    assert set(s["bands"]["members"]) == {"L0_5", "L6_11", "encoder_cpe"}
    with pytest.raises(ValueError):
        ga.summarize_gradients(grouped, "nope")


def test_end_to_end_named_to_summary():
    a, b = _named(), _named()
    b["model.flow_lm.transformer.layers.0.attn.w"] = np.array([0.0, 1.0])
    b["cpe.enc.w"] = np.array([-3.0])
    named = {"PV_replay": a, "DE": b}
    assert ga.validate_named_grads(named)
    grouped = {k: ga.flatten_grads(v, "group") for k, v in named.items()}
    s = ga.summarize_gradients(grouped, "PV_replay")
    # bb_L00: A=[1,0,2,0], B=[0,1,2,0] -> cos = 4/5
    assert s["cosines"]["bb_L00"]["PV_replay"]["DE"] == pytest.approx(0.8)
    assert s["cosines"]["encoder_cpe"]["PV_replay"]["DE"] == pytest.approx(-1.0)
    validate = json.dumps(s)  # JSON-serialisable (None -> null)
    assert '"PV_replay"' in validate


# --- activation mean + drift -------------------------------------------------------

def test_mean_activation_and_drift():
    ref = ga.mean_activation({"bb_L00": [np.array([[1.0, 0], [3, 0]]), np.array([[0.0, 2]])],
                              "encoder_output": [np.array([[2.0, 2]])]})
    assert np.allclose(ref["bb_L00"], [4 / 3, 2 / 3])
    assert np.allclose(ref["encoder_output"], [2, 2])
    other = {"bb_L00": np.array([4.0, 2]), "encoder_output": np.array([2.0, 2])}
    d = ga.drift_stats(ref, other)
    assert d["bb_L00"]["norm_reference"] == pytest.approx(np.sqrt(20) / 3)
    assert d["bb_L00"]["delta_norm"] == pytest.approx(np.sqrt((8 / 3) ** 2 + (4 / 3) ** 2))
    assert d["bb_L00"]["rel"] == pytest.approx(d["bb_L00"]["delta_norm"] / d["bb_L00"]["norm_reference"])
    assert d["encoder_output"]["rel"] == pytest.approx(0.0)
    assert d["encoder_output"]["cos"] == pytest.approx(1.0)
    json.dumps(d)


def test_drift_zero_reference_and_mismatches():
    d = ga.drift_stats({"l": np.zeros(2)}, {"l": np.array([1.0, 0])})
    assert d["l"]["rel"] is None and d["l"]["cos"] is None
    assert d["l"]["norm_reference"] == 0.0 and d["l"]["delta_norm"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ga.drift_stats({"l": np.zeros(2)}, {"m": np.zeros(2)})
    with pytest.raises(ValueError):
        ga.drift_stats({"l": np.zeros(2)}, {"l": np.zeros(3)})
    with pytest.raises(ValueError):
        ga.mean_activation({"l": [np.zeros(3), np.zeros((2, 2))]})
    with pytest.raises(ValueError):
        ga.mean_activation({"l": []})
    with pytest.raises(ValueError):
        ga.mean_activation({"l": [np.array([[np.inf, 0]])]})
    with pytest.raises(ValueError):
        ga.mean_activation({"l": [np.zeros(3)]})  # 1-D refused


# --- token frame mask ---------------------------------------------------------------

def test_token_matches_exact_only():
    assert ga.token_matches("ç", ["ç", "x"])
    assert ga.token_matches("x", ["ç", "x"])
    assert not ga.token_matches("tˤ", ["t"])       # no base-char tolerance
    assert not ga.token_matches("tˤ", ["ç", "x"])
    assert ga.token_matches("ˈtʃ", ["tʃ"])          # leading stress stripped
    assert ga.token_matches("tʃ", ["ˈtʃ"])
    assert not ga.token_matches("ç", ["c"])         # NFC ç != c


def test_uniform_token_frame_mask():
    # 4 segments, 8 frames -> 2 frames each; ç is segment 1, x is segment 3
    m = ga.uniform_token_frame_mask(["a", "ç", "ka", "x"], ["ç", "x"], 8)
    assert m == [False, False, True, True, False, False, True, True]
    # uneven: 3 segments, 10 frames -> bounds round: 0,3,7,10
    m = ga.uniform_token_frame_mask(["r", "a", "a"], ["r"], 10)
    assert m == [True] * 3 + [False] * 7
    # no match -> all False (caller fails closed upstream)
    assert ga.uniform_token_frame_mask(["a", "b"], ["ç"], 4) == [False] * 4
    # fewer frames than segments: some spans empty, mask still length T
    m = ga.uniform_token_frame_mask(["a", "ç", "x"], ["ç"], 2)
    assert len(m) == 2
    with pytest.raises(ValueError):
        ga.uniform_token_frame_mask(["a"], [], 4)
    with pytest.raises(ValueError):
        ga.uniform_token_frame_mask([], ["ç"], 4)
    with pytest.raises(ValueError):
        ga.uniform_token_frame_mask(["a"], ["ç"], 0)
    with pytest.raises(ValueError):
        ga.uniform_token_frame_mask(["a"], "ç", 4)  # bare string refused


# --- CLI (pure paths only: --help, spec errors, refuse-overwrite) ---------------------

def test_cli_help_and_spec_refusal():
    help_run = subprocess.run([sys.executable, "-m", "experiments.prosody.grad_audit", "--help"],
                              cwd=REPO, capture_output=True, text=True, timeout=60)
    assert help_run.returncode == 0, help_run.stderr
    for flag in ("--checkpoint", "--batch", "--model-dir", "--pocket-root", "--weights", "--out",
                 "--drift-checkpoint", "--rows", "--micro-batch-size", "--device",
                 "--project-reference", "--eos-weight", "--seed",
                 "--extend-language", "--allow-identical-drift",
                 "--microbatch-cosines", "--microbatch-pair", "--microbatch-topk"):
        assert flag in help_run.stdout, flag


def test_cli_refuses_existing_out_and_bad_specs_before_loading(tmp_path):
    base = [sys.executable, "-m", "experiments.prosody.grad_audit",
            "--checkpoint", str(tmp_path / "ck.pt"), "--model-dir", str(tmp_path),
            "--pocket-root", str(tmp_path), "--device", "cpu"]
    # missing checkpoint file -> fail closed (torch import happens after these checks?
    # path checks run before torch import in main; either way nonzero + no output)
    out = tmp_path / "audit.json"
    proc = subprocess.run(base + ["--batch", "A=m.jsonl", "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert not out.exists()
    # duplicate batch names -> argparse error before any loading
    proc = subprocess.run(base + ["--batch", "A=a.jsonl", "--batch", "A=b.jsonl",
                                  "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert not out.exists()
    # existing out refused
    out.write_text("{}")
    proc = subprocess.run(base + ["--batch", "A=m.jsonl", "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert out.read_text() == "{}"  # untouched


def test_schema_and_limits_constants():
    assert ga.SCHEMA == "upb-grad-audit/1"
    assert ga.CHECKPOINT_SCHEMA == "upb-native-full-checkpoint/2"
    joined = " ".join(ga.LIMITS)
    for needle in ("trajectory", "uniform", "PV_replay", "mean hidden",
                   "donor-admission fork", "micro-batch", "identical"):
        assert needle in joined


# --- fork extension (branch-point mode; pure mirror of encoder.add_language) -----

def test_parse_extend_language_forms():
    assert ga.parse_extend_language("es") == ("es", ())
    assert ga.parse_extend_language("es:fr") == ("es", ("fr",))
    assert ga.parse_extend_language("es:fr,it") == ("es", ("fr", "it"))
    assert ga.parse_extend_language(" es : fr , de ") == ("es", ("fr", "de"))


@pytest.mark.parametrize("bad", ["", "  ", ":fr", "es:", "es:es", "es:fr,fr", "es:fr,,de",
                                 "e s", "es:fr,", None, 3])
def test_parse_extend_language_refusals(bad):
    with pytest.raises(ValueError):
        ga.parse_extend_language(bad)


def test_extend_validation_against_languages():
    langs = ["cs", "en", "de"]
    ga.validate_extend_against_languages("es", ("de",), langs)
    assert ga.extended_languages(langs, "es") == ["cs", "en", "de", "es"]
    with pytest.raises(ValueError):
        ga.validate_extend_against_languages("de", (), langs)       # already present
    with pytest.raises(ValueError):
        ga.validate_extend_against_languages("es", ("pt",), langs)  # init not registered
    with pytest.raises(ValueError):
        ga.extended_languages(["de", "de"], "es")                   # malformed registry


def test_new_language_row_trainer_rule():
    rows = np.array([[0.0, 0.0],        # null row 0
                     [2.0, 4.0],        # de (id 1)
                     [4.0, 8.0]])       # fr (id 2)
    langs = ["de", "fr"]
    assert np.allclose(ga.new_language_row(rows, langs, ()), [0, 0])          # trainer default: zero row
    assert np.allclose(ga.new_language_row(rows, langs, ("de",)), [2, 4])
    assert np.allclose(ga.new_language_row(rows, langs, ("fr", "de")), [3, 6])  # mean of init rows
    with pytest.raises(ValueError):
        ga.new_language_row(rows, langs, ("es",))
    with pytest.raises(ValueError):
        ga.new_language_row(rows[:2], langs, ())                              # rows != langs+1 (null row counts)
    grown = ga.extend_film_rows(rows, langs, ("fr", "de"))
    assert grown.shape == (4, 2)
    assert np.array_equal(grown[:3], rows)                                    # old rows untouched
    assert np.allclose(grown[3], [3, 6])
    grown[0, 0] = 99.0
    assert rows[0, 0] == 0.0                                                  # copy, not alias


def test_fork_extension_replicates_encoder_add_language():
    # The exact code path acquire3's donor-admission fork calls
    # (upbn/acquire3.py: enc.add_language(lang, init_from=init or None, profile=profile)).
    torch = pytest.importorskip("torch")
    from upbn.encoder import EncoderConfig, UPBEncoder

    def tiny():
        enc = UPBEncoder(EncoderConfig(arm="flat_v2", d_enc=16, d_model=32, lang_rank=4,
                                       languages=["de", "fr"]))
        with torch.no_grad():
            enc.lang_film.w.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4))
        return enc

    enc = tiny()
    before = enc.lang_film.w.detach().numpy().copy()
    enc.add_language("es", init_from=["de", "fr"], profile={"stress": "known"})
    want = ga.extend_film_rows(before, ["de", "fr"], ("de", "fr"))
    assert np.allclose(enc.lang_film.w.detach().numpy(), want)
    assert enc.cfg.languages == ["de", "fr", "es"]
    assert enc.cfg.profiles["es"] == {"stress": "known"}

    enc2 = tiny()
    enc2.add_language("es", init_from=None, profile=None)   # trainer default: empty --init-language-from
    got2 = enc2.lang_film.w.detach().numpy()
    assert np.allclose(got2, ga.extend_film_rows(before, ["de", "fr"], ()))
    assert np.allclose(got2[3], 0.0)


# --- drift identity guards (Phase A queue-entry regression) ------------------------

def test_drift_identity_violation_paths_and_shas(tmp_path):
    a = tmp_path / "SEQDEESR-S11" / "checkpoint_000500.pt"
    b = tmp_path / "DEACQ-S11" / "checkpoint_000500.pt"
    sha_a, sha_b = "a" * 64, "b" * 64
    msg = ga.drift_identity_violation(a, a, sha_a, sha_a)
    assert msg and "itself" in msg                                   # the 2026-12-17 entry failure
    msg2 = ga.drift_identity_violation(a, b, sha_a, sha_a)
    assert msg2 and "sha256" in msg2                                 # same file, different path/copy
    assert ga.drift_identity_violation(a, b, sha_a, sha_b) is None   # the intended audit
    assert ga.drift_identity_violation(a, a, sha_a, sha_a, allow_identical=True) is None
    assert ga.drift_identity_violation(a, b, None, None) is None     # pre-load: path-only check


def test_synthetic_two_model_drift_is_nonzero():
    # Two different "models" on the same inputs must not drift by zero: this is
    # the synthetic reproduction the Phase A entry failure bypassed.
    caps_a = {"bb_L00": [np.array([[1.0, 0.0], [3.0, 0.0]])],
              "encoder_output": [np.array([[2.0, 2.0]])]}
    caps_b = {"bb_L00": [np.array([[1.0, 2.0], [3.0, 2.0]])],
              "encoder_output": [np.array([[4.0, 2.0]])]}
    d = ga.drift_stats(ga.mean_activation(caps_a), ga.mean_activation(caps_b))
    assert d["bb_L00"]["rel"] > 0.0 and d["bb_L00"]["cos"] < 1.0
    assert d["encoder_output"]["rel"] > 0.0
    same = ga.drift_stats(ga.mean_activation(caps_a), ga.mean_activation(caps_a))
    assert same["bb_L00"]["rel"] == 0.0 and same["bb_L00"]["cos"] == 1.0  # identical control still exact


# --- micro-batch cosine core --------------------------------------------------------

def test_microbatch_cosine_summary():
    s = ga.microbatch_cosine_summary([0.1, -0.2, None, 0.0, -0.05])
    assert s["n"] == 4 and s["n_none"] == 1
    assert s["mean"] == pytest.approx((0.1 - 0.2 + 0.0 - 0.05) / 4)
    assert s["min"] == pytest.approx(-0.2)
    assert s["frac_lt_minus_0_10"] == pytest.approx(0.25)
    assert s["frac_lt_0"] == pytest.approx(0.5)
    empty = ga.microbatch_cosine_summary([None, None])
    assert empty["n"] == 0 and empty["mean"] is None and empty["frac_lt_0"] is None
    with pytest.raises(ValueError):
        ga.microbatch_cosine_summary([np.inf])
    with pytest.raises(ValueError):
        ga.microbatch_cosine_summary("0.1")


def test_select_microbatch_subgroups():
    def mat(c):
        return {"DE_all": {"DE_all": 1.0, "ES_all": c}, "ES_all": {"DE_all": c, "ES_all": 1.0}}
    cosines = {"encoder_cpe": mat(-0.17), "bb_L00_attn": mat(0.02), "bb_L01_attn": mat(-0.06),
               "bb_L01_mlp": mat(0.30), "bb_L02_mlp": mat(None), "flow_net": mat(-0.50)}
    sel, got = ga.select_microbatch_subgroups(cosines, ("DE_all", "ES_all"), topk=1)
    assert sel == ["bb_L01_attn", "encoder_cpe"]          # encoder always; worst bb only; flow_net excluded
    assert got["encoder_cpe"] == pytest.approx(-0.17) and got["bb_L01_attn"] == pytest.approx(-0.06)
    sel0, _ = ga.select_microbatch_subgroups(cosines, ("DE_all", "ES_all"), topk=0)
    assert sel0 == ["encoder_cpe"]
    with pytest.raises(ValueError):
        ga.select_microbatch_subgroups(cosines, ("DE_all", "ZZ"), topk=1)


# --- CLI fail-closed paths for the new guards (no model load) -----------------------

def _cli(tmp_path):
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"dummy")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"dummy")
    pocket = tmp_path / "pocket"
    pocket.mkdir()
    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"filename": "r1", "language": "de", "audio": "a.wav", "ipa": "a"}\n')
    return ck, model_dir, pocket, manifest


def test_cli_refuses_identical_drift_checkpoint_before_loading(tmp_path):
    ck, model_dir, pocket, manifest = _cli(tmp_path)
    out = tmp_path / "audit.json"
    proc = subprocess.run([sys.executable, "-m", "experiments.prosody.grad_audit",
                           "--checkpoint", str(ck), "--drift-checkpoint", str(ck),
                           "--batch", f"DE_all={manifest}", "--model-dir", str(model_dir),
                           "--pocket-root", str(pocket), "--device", "cpu",
                           "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "itself" in proc.stderr
    assert not out.exists()


def test_cli_refuses_malformed_extend_and_pair_before_loading(tmp_path):
    ck, model_dir, pocket, manifest = _cli(tmp_path)
    out = tmp_path / "audit.json"
    base = [sys.executable, "-m", "experiments.prosody.grad_audit",
            "--checkpoint", str(ck), "--batch", f"DE_all={manifest}",
            "--model-dir", str(model_dir), "--pocket-root", str(pocket),
            "--device", "cpu", "--out", str(out)]
    proc = subprocess.run(base + ["--extend-language", "es:es"], cwd=REPO,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0 and not out.exists()
    proc = subprocess.run(base + ["--microbatch-cosines", "--microbatch-pair", "DE_all,ZZ"],
                          cwd=REPO, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0 and not out.exists()
