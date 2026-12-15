"""Tests for experiments/prosody/activation_analysis.py.

Hand-computed small matrices only (known CKA / Procrustes values derived in
the comments); no torch, no model. All expected values are closed-form.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import activation_analysis as aa

REPO = Path(__file__).resolve().parents[1]


def m(rows):
    return np.array(rows, dtype=np.float64)


# Hand case used across tests (both already column-centred):
#   X = [[1,0],[0,1],[-1,0],[0,-1]], X^T X = diag(2,2),  ||.||_F^2 = 8
#   Y = [[2,0],[0,1],[-2,0],[0,-1]], Y^T Y = diag(8,2),  ||.||_F^2 = 68
#   X^T Y = diag(4,2), ||.||_F^2 = 20  ->  CKA = 20/sqrt(8*68) = 20/sqrt(544)
X4 = m([[1, 0], [0, 1], [-1, 0], [0, -1]])
Y4 = m([[2, 0], [0, 1], [-2, 0], [0, -1]])
CKA_HAND = 20.0 / math.sqrt(544.0)

ROT = m([[0, -1], [1, 0]])  # +90-degree rotation, orthogonal


# --- import discipline --------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import activation_analysis; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/activation_analysis.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "import upbn", "from upbn")), line


# --- linear CKA: known cases --------------------------------------------------

def test_cka_identical_is_one():
    assert aa.linear_cka(X4, X4) == pytest.approx(1.0)


def test_cka_orthogonal_feature_transform_is_one():
    # Y = X @ R (orthogonal feature rotation): linear CKA is invariant.
    assert aa.linear_cka(X4, X4 @ ROT.T) == pytest.approx(1.0)
    # isotropic scaling of either side is also invariant
    assert aa.linear_cka(X4, 3.0 * X4) == pytest.approx(1.0)
    assert aa.linear_cka(-2.0 * X4, X4) == pytest.approx(1.0)


def test_cka_hand_computed_value_and_symmetry():
    assert aa.linear_cka(X4, Y4) == pytest.approx(CKA_HAND)
    assert aa.linear_cka(Y4, X4) == pytest.approx(CKA_HAND)


def test_cka_zero_for_uncorrelated_1d():
    # 1-D centred: dot([1,1,-1,-1], [1,-1,1,-1]) = 1-1-1+1 = 0 -> CKA 0
    assert aa.linear_cka(m([[1], [1], [-1], [-1]]), m([[1], [-1], [1], [-1]])) == pytest.approx(0.0)
    # 1-D sign flip: squared HSIC -> CKA 1 (scale/sign invariance)
    assert aa.linear_cka(m([[1], [1], [-1], [-1]]), m([[-1], [-1], [1], [1]])) == pytest.approx(1.0)


def test_cka_simultaneous_token_permutation_invariant_one_sided_is_not():
    perm = [2, 0, 3, 1]
    # same permutation on both sides: alignment preserved, CKA unchanged
    assert aa.linear_cka(X4[perm], Y4[perm]) == pytest.approx(CKA_HAND)
    # permuting ONE side breaks alignment: swapping Y rows 0<->1 gives
    # X^T Yswap = [[2,1],[2,1]] with ||.||_F^2 = 10 -> CKA = 10/sqrt(544),
    # a different (hand-derived) value. (Full reversal would coincide here:
    # this symmetric hand case is invariant under it.)
    got = aa.linear_cka(X4, Y4[[1, 0, 2, 3]])
    assert got == pytest.approx(10.0 / math.sqrt(544.0))
    assert got != pytest.approx(CKA_HAND)


def test_cka_undefined_when_centred_matrix_is_zero():
    const = m([[1, 2], [1, 2], [1, 2]])
    assert aa.linear_cka(const, m([[1, 0], [0, 1], [2, 3]])) is None
    assert aa.linear_cka(m([[5.0, 5.0]]), m([[1.0, 2.0]])) is None  # single token centres to 0


def test_cka_accepts_int_and_list_inputs():
    assert aa.linear_cka([[1, 0], [0, 1], [-1, 0], [0, -1]], [[1, 0], [0, 1], [-1, 0], [0, -1]]) == pytest.approx(1.0)


# --- bootstrap ----------------------------------------------------------------

SPREAD_X = None  # built in the test below (fixed-seed fixture)


def spread_matrices():
    rng = np.random.default_rng(20261215)
    return rng.normal(size=(24, 6)), rng.normal(size=(24, 4)) + 0.3 * rng.normal(size=(24, 6))[:, :4]


def test_bootstrap_determinism_and_shape():
    x, y = spread_matrices()
    r1 = aa.cka_bootstrap(x, y, 200, seed=42)
    r2 = aa.cka_bootstrap(x, y, 200, seed=42)
    assert r1 == r2                                    # seeded: byte-stable result
    assert r1["cka"] == pytest.approx(aa.linear_cka(x, y))
    assert r1["n_boot"] == 200 and r1["n_boot_used"] == 200 and r1["n_tokens"] == 24
    assert 0.0 <= r1["ci_low"] <= r1["ci_high"] <= 1.0
    r3 = aa.cka_bootstrap(x, y, 200, seed=43)
    assert (r3["ci_low"], r3["ci_high"]) != (r1["ci_low"], r1["ci_high"])  # seed matters


def test_linear_cka_boot_returns_dict():
    d = aa.linear_cka(X4, Y4, boot=50, seed=3)
    assert isinstance(d, dict) and d["cka"] == pytest.approx(CKA_HAND)
    assert d["ci_low"] is not None and d["ci_low"] <= d["ci_high"]
    with pytest.raises(ValueError):
        aa.linear_cka(X4, Y4, boot=-1)
    with pytest.raises(ValueError):
        aa.linear_cka(X4, Y4, boot=True)
    with pytest.raises(ValueError):
        aa.cka_bootstrap(X4, Y4, 0)
    with pytest.raises(ValueError):
        aa.cka_bootstrap(X4, Y4, 10, seed=-1)


# --- Procrustes -----------------------------------------------------------------

def test_procrustes_zero_for_rotation_related():
    y = X4 @ ROT.T                      # Y is X rotated in feature space
    assert aa.procrustes_residual(X4, y) == pytest.approx(0.0, abs=1e-12)
    assert aa.procrustes_residual(X4, X4) == pytest.approx(0.0, abs=1e-12)


def test_procrustes_scale_documented_choice():
    y = 3.0 * (X4 @ ROT.T)
    # without scaling the 3x magnitude is fully penalised: ||X - 3X||/||X|| = 2
    assert aa.procrustes_residual(X4, y) == pytest.approx(2.0)
    # with isotropic scaling fitted, the same pair is exact
    assert aa.procrustes_residual(X4, y, scale=True) == pytest.approx(0.0, abs=1e-12)


def test_procrustes_rectangular_dims_and_centring():
    # Y pads X with a zero column (n,3); a rectangular Q recovers X exactly.
    y = np.hstack([X4, np.zeros((4, 1))])
    assert aa.procrustes_residual(X4, y) == pytest.approx(0.0, abs=1e-12)
    # raw (uncentred) inputs: a pure token-mean shift must not count
    assert aa.procrustes_residual(X4 + 100.0, X4 @ ROT.T - 7.0) == pytest.approx(0.0, abs=1e-9)


def test_procrustes_undefined_and_degenerate():
    assert aa.procrustes_residual(m([[1, 1], [1, 1]]), X4[:2]) is None   # centred X is zero
    zero_y = np.zeros((4, 2))
    assert aa.procrustes_residual(X4, zero_y) == pytest.approx(1.0)
    assert aa.procrustes_residual(X4, zero_y, scale=True) == pytest.approx(1.0)


# --- layer_cosine ---------------------------------------------------------------

def test_layer_cosine_identical_and_orthogonal():
    s = aa.layer_cosine(X4, X4)
    assert s["n_tokens"] == 4 and s["n_compared"] == 4 and s["n_excluded_zero_norm"] == 0
    assert s["mean"] == pytest.approx(1.0) and s["median"] == pytest.approx(1.0)
    assert s["q1"] == 1.0 and s["q3"] == 1.0 and s["iqr"] == 0.0
    # every row orthogonal to its counterpart -> cosines all 0
    s0 = aa.layer_cosine(m([[1, 0], [0, 1]]), m([[0, 1], [-1, 0]]))
    assert s0["median"] == pytest.approx(0.0) and s0["mean"] == pytest.approx(0.0)


def test_layer_cosine_known_mixed_values():
    # cosines: row0 = 1 (parallel), row1 = 0 (orthogonal); median of [0,1] = .5
    s = aa.layer_cosine(m([[1, 0], [1, 0]]), m([[2, 0], [0, 3]]))
    assert s["mean"] == pytest.approx(0.5) and s["median"] == pytest.approx(0.5)
    assert s["q1"] == pytest.approx(0.25) and s["q3"] == pytest.approx(0.75)
    assert s["iqr"] == pytest.approx(0.5)


def test_layer_cosine_zero_rows_excluded_and_counted():
    s = aa.layer_cosine(m([[0, 0], [1, 0], [0, 1]]), m([[5, 5], [1, 0], [0, 0]]))
    # row0 zero in X, row2 zero in Y: only row1 compared (cosine 1)
    assert s["n_compared"] == 1 and s["n_excluded_zero_norm"] == 2
    assert s["median"] == pytest.approx(1.0)
    s_none = aa.layer_cosine(m([[0, 0]]), m([[1, 1]]))
    assert s_none["n_compared"] == 0 and s_none["median"] is None and s_none["mean"] is None


# --- fail-closed validation -----------------------------------------------------

@pytest.mark.parametrize("fn", [aa.linear_cka, aa.procrustes_residual, aa.layer_cosine])
def test_token_count_mismatch_fails_closed(fn):
    with pytest.raises(ValueError, match="token count mismatch"):
        fn(m([[1, 0], [0, 1]]), m([[1, 0]]))


@pytest.mark.parametrize("bad", [
    np.array([1.0, 2.0, 3.0]),                    # 1-D
    np.zeros((2, 2, 2)),                          # 3-D
    np.zeros((0, 2)),                               # zero tokens
    np.array([[1.0, np.nan], [0.0, 1.0]]),        # NaN
    np.array([[1.0, np.inf], [0.0, 1.0]]),        # inf
    np.array([["a", "b"], ["c", "d"]]),           # strings
    np.array([[1 + 2j, 0], [0, 1 + 0j]]),         # complex
])
def test_invalid_matrices_fail_closed(bad):
    with pytest.raises((ValueError, TypeError)):
        aa.linear_cka(bad, m([[1.0, 0.0], [0.0, 1.0]]))


def test_string_input_fails_closed():
    with pytest.raises(TypeError):
        aa.linear_cka("not-a-matrix", X4)


# --- capture loading --------------------------------------------------------------

def save_capture(path: Path, arrays: dict) -> Path:
    np.savez(path, **arrays)
    return path


def test_load_capture_roundtrip_and_pickle_refusal(tmp_path):
    p = save_capture(tmp_path / "cap.npz", {"layer0": X4, "seed": np.array(11)})
    cap = aa.load_capture(p)
    assert set(cap) == {"layer0", "seed"} and np.allclose(cap["layer0"], X4)
    with pytest.raises(FileNotFoundError):
        aa.load_capture(tmp_path / "missing.npz")
    empty = tmp_path / "empty.npz"
    np.savez(empty)
    with pytest.raises(ValueError):
        aa.load_capture(empty)
    # an object array must be refused (allow_pickle=False), never unpickled
    evil = tmp_path / "evil.npz"
    np.savez(evil, bad=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError):
        aa.load_capture(evil)
    text = tmp_path / "not.npz"
    text.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        aa.load_capture(text)


def test_tokens_hash_of_variants():
    assert aa.tokens_hash_of({}) is None
    assert aa.tokens_hash_of({"tokens_hash": np.array("abc")}) == "abc"
    assert aa.tokens_hash_of({"tokens_sha256": np.array(b"def")}) == "def"
    assert aa.tokens_hash_of({"tokens_digest": np.array(["ghi"])}) == "ghi"
    assert aa.tokens_hash_of({"tokens_hash": np.array(["a", "b"])}) is None  # not scalar


# --- compare ----------------------------------------------------------------------

def make_captures(tmp_path: Path, hash_a="tok123", hash_b="tok123"):
    a = {"layer0": X4,
         "layer1": X4 @ ROT.T,
         "lat": m([[1, 2], [3, 4], [5, 6]]),          # token-count mismatch vs b
         "seed": np.array(11),                        # matched non-matrix
         "only_a": m([[1, 0], [0, 1]]),
         "tokens_hash": np.array(hash_a)}
    b = {"layer0": X4.copy(),
         "layer1": X4.copy(),
         "lat": m([[1, 2], [3, 4]]),
         "seed": np.array(11),
         "only_b": m([[1, 0], [0, 1]]),
         "tokens_hash": np.array(hash_b)}
    pa = save_capture(tmp_path / "a.npz", a)
    pb = save_capture(tmp_path / "b.npz", b)
    return a, b, pa, pb


def layers_by_name(report):
    return {l["name"]: l for l in report["layers"]}


def test_compare_matched_unmatched_and_skipped(tmp_path):
    a, b, pa, pb = make_captures(tmp_path)
    rep = aa.compare_captures(a, b, tokens_equal=False)
    assert rep["schema"] == aa.SCHEMA and rep["capture_a"] == ""
    assert rep["alignment"]["status"] == "hash_match" and rep["alignment"]["verified"] is True
    L = layers_by_name(rep)
    assert [l["name"] for l in rep["layers"]] == sorted(L)   # deterministic order
    assert L["layer0"]["status"] == "compared" and L["layer0"]["cka"] == pytest.approx(1.0)
    assert L["layer0"]["procrustes_residual"] == pytest.approx(0.0, abs=1e-12)
    assert L["layer0"]["layer_cosine"]["median"] == pytest.approx(1.0)
    assert L["layer1"]["cka"] == pytest.approx(1.0)          # rotation-related
    assert L["lat"]["status"] == "shape_mismatch" and L["lat"]["cka"] is None
    assert "token count mismatch" in L["lat"]["error"]
    assert L["seed"]["status"] == "skipped_non_matrix"
    assert L["tokens_hash"]["status"] == "skipped_non_matrix"  # reported, not dropped
    assert rep["only_in_a"] == ["only_a"] and rep["only_in_b"] == ["only_b"]
    assert rep["excluded_by_pattern"] == []
    assert rep["n_matched"] == 5


def test_compare_pattern_filtering_reports_excluded(tmp_path):
    a, b, _, _ = make_captures(tmp_path)
    rep = aa.compare_captures(a, b, patterns=["layer*"])  # "layer0" has no underscore
    assert [l["name"] for l in rep["layers"]] == ["layer0", "layer1"]
    assert rep["only_in_a"] == [] and rep["only_in_b"] == []
    assert rep["excluded_by_pattern"] == ["lat", "only_a", "only_b", "seed", "tokens_hash"]
    rep2 = aa.compare_captures(a, b, patterns="layer1")
    assert [l["name"] for l in rep2["layers"]] == ["layer1"]


def test_compare_hash_mismatch_refuses_metrics(tmp_path):
    a, b, _, _ = make_captures(tmp_path, hash_b="DIFFERENT")
    rep = aa.compare_captures(a, b)
    assert rep["alignment"]["status"] == "hash_mismatch" and rep["alignment"]["verified"] is False
    assert rep["alignment"]["tokens_hash_a"] == "tok123"
    for layer in rep["layers"]:
        assert layer["cka"] is None and layer["procrustes_residual"] is None
        assert layer["layer_cosine"] is None
    assert layers_by_name(rep)["layer0"]["status"] == "alignment_mismatch"


def test_compare_alignment_assertion_paths(tmp_path):
    a, b, _, _ = make_captures(tmp_path)
    a2 = {k: v for k, v in a.items() if k != "tokens_hash"}
    b2 = {k: v for k, v in b.items() if k != "tokens_hash"}
    rep = aa.compare_captures(a2, b2)
    assert rep["alignment"]["status"] == "unverified" and rep["alignment"]["verified"] is False
    assert layers_by_name(rep)["layer0"]["status"] == "compared"   # computed but flagged
    rep_t = aa.compare_captures(a2, b2, tokens_equal=True)
    assert rep_t["alignment"]["status"] == "caller_asserted"
    rep_o = aa.compare_captures(a, b2)                              # hash on one side only
    assert rep_o["alignment"]["status"] == "one_sided_hash"


def test_compare_paths_boot_and_scale(tmp_path):
    _, _, pa, pb = make_captures(tmp_path)
    rep = aa.compare(str(pa), str(pb), boot=40, seed=5)
    assert rep["capture_a"] == str(pa) and rep["capture_b"] == str(pb)
    L = layers_by_name(rep)
    assert L["layer0"]["cka_ci_low"] is not None and L["layer0"]["cka_ci_low"] <= L["layer0"]["cka"]
    rep_s = aa.compare_captures(aa.load_capture(pa), aa.load_capture(pb), scale=True)
    assert layers_by_name(rep_s)["layer0"]["procrustes_scale"] is True


def test_compare_invalid_array_is_reported_per_layer(tmp_path):
    a = {"layer0": X4, "bad": m([[np.nan, 1.0], [0.0, 1.0]])}
    b = {"layer0": X4.copy(), "bad": m([[1.0, 0.0], [0.0, 1.0]])}
    rep = aa.compare_captures(a, b, tokens_equal=True)
    L = layers_by_name(rep)
    assert L["bad"]["status"] == "invalid_array" and "non-finite" in L["bad"]["error"]
    assert L["layer0"]["status"] == "compared"     # whole table not aborted


# --- contrast alignment ---------------------------------------------------------------
#
# Hosts carry a dominant "base" direction; the deltas carry the contrast.
#   A_host rows along (1,0); dA mean = [1,0], centred dA = [[2,0],[0,1],[-1,0],[-1,-1]]
#   B_host rows along (0,1)

def contrast_fixture():
    a_host = m([[3, 0], [4, 0], [5, 0], [6, 0]])
    da = m([[3, 0], [1, 1], [0, 0], [0, -1]])
    b_host = m([[0, 3], [0, 4], [0, 5], [0, 6]])
    return a_host, a_host + da, b_host, da


def test_contrast_preserved_under_rotation():
    a_host, a_mod, b_host, da = contrast_fixture()
    db = da @ ROT.T                       # same delta structure, features rotated
    out = aa.contrast_alignment(a_host, a_mod, b_host, b_host + db)
    assert out["procrustes_residual"] == pytest.approx(0.0, abs=1e-12)
    assert out["delta_norm_ratio"] == pytest.approx(1.0)
    assert out["delta_norm_a"] == pytest.approx(math.sqrt(12.0))
    assert out["n_tokens"] == 4 and out["shape_delta_a"] == [4, 2] and out["shape_delta_b"] == [4, 2]
    # mean-delta cosine is RAW (same-basis gauge): mean(dA)=[1,0] rotated to
    # [0,1] in B, so the raw cosine is 0 even though the delta is perfectly
    # preserved -- exactly why it is documented as gauge-dependent, and why
    # the residual (alignment up to rotation) is the discriminating number.
    assert out["mean_delta_norm_a"] == pytest.approx(1.0)
    assert out["mean_delta_cosine"] == pytest.approx(0.0)


def test_contrast_collapsed_onto_base_direction_in_b():
    a_host, a_mod, b_host, da = contrast_fixture()
    db_collapsed = m([[0, 2], [0, 2], [0, 2], [0, 2]])   # constant shift along B's base direction
    out = aa.contrast_alignment(a_host, a_mod, b_host, b_host + db_collapsed)
    # centred dB is zero: no rotation can recover A's token-varying delta
    assert out["procrustes_residual"] == pytest.approx(1.0)
    assert out["mean_delta_cosine"] == pytest.approx(0.0)          # low, vs preserved-case structure
    assert out["delta_norm_ratio"] == pytest.approx(4.0 / math.sqrt(12.0))
    preserved = aa.contrast_alignment(a_host, a_mod, b_host, b_host + da @ ROT.T)
    assert out["procrustes_residual"] > preserved["procrustes_residual"] + 0.9


def test_contrast_norm_ratio_scaling():
    a_host, a_mod, b_host, da = contrast_fixture()
    out = aa.contrast_alignment(a_host, a_mod, b_host, b_host + 2.5 * da)
    assert out["delta_norm_ratio"] == pytest.approx(2.5)
    assert out["mean_delta_cosine"] == pytest.approx(1.0)   # same basis here: meaningful
    assert out["procrustes_residual"] == pytest.approx(1.5)             # scale penalised by default
    out_s = aa.contrast_alignment(a_host, a_mod, b_host, b_host + 2.5 * da, scale=True)
    assert out_s["procrustes_residual"] == pytest.approx(0.0, abs=1e-12)


def test_contrast_zero_delta_is_none_not_silent():
    a_host, a_mod, b_host, da = contrast_fixture()
    out = aa.contrast_alignment(a_host, a_host.copy(), b_host, b_host + da)  # A has no contrast
    assert out["delta_norm_a"] == 0.0 and out["delta_norm_ratio"] is None
    assert out["mean_delta_cosine"] is None and out["procrustes_residual"] is None


def test_contrast_mismatches_fail_closed():
    a_host, a_mod, b_host, da = contrast_fixture()
    with pytest.raises(ValueError, match="token count mismatch"):
        aa.contrast_alignment(a_host, a_mod, b_host[:3], (b_host + da)[:3])
    with pytest.raises(ValueError, match="shape mismatch"):
        aa.contrast_alignment(a_host, np.zeros((4, 3)), b_host, b_host + da)
    with pytest.raises(ValueError):
        aa.contrast_alignment(a_host, a_mod, b_host, np.array([[np.nan, 0.0]] * 4))


def test_compare_contrast_block_computed_and_missing_key():
    a_host, a_mod, b_host, da = contrast_fixture()
    cap_a = {"A_host": a_host, "A_mod": a_mod}
    cap_b = {"B_host": b_host, "B_mod": b_host + da @ ROT.T}
    rep = aa.compare_captures(cap_a, cap_b, tokens_equal=True,
                              contrast=("A_host", "A_mod", "B_host", "B_mod"))
    assert rep["contrast"]["status"] == "computed"
    assert rep["contrast"]["keys"] == {"a_host": "A_host", "a_mod": "A_mod",
                                       "b_host": "B_host", "b_mod": "B_mod"}
    assert rep["contrast"]["procrustes_residual"] == pytest.approx(0.0, abs=1e-12)
    rep_none = aa.compare_captures(cap_a, cap_b, tokens_equal=True)
    assert rep_none["contrast"] is None
    rep_missing = aa.compare_captures(cap_a, cap_b, tokens_equal=True,
                                      contrast=("A_host", "nope", "B_host", "B_mod"))
    assert rep_missing["contrast"]["status"] == "missing_key"
    assert rep_missing["contrast"]["missing_keys"] == ["a:nope"]
    assert rep_missing["contrast"]["procrustes_residual"] is None
    with pytest.raises(ValueError):
        aa.compare_captures(cap_a, cap_b, contrast=("only-one",))


def test_cli_contrast_block_and_missing_key_exit(tmp_path):
    a_host, a_mod, b_host, da = contrast_fixture()
    pa = save_capture(tmp_path / "ca.npz", {"A_host": a_host, "A_mod": a_mod})
    pb = save_capture(tmp_path / "cb.npz", {"B_host": b_host, "B_mod": b_host + 2.5 * da})
    out = tmp_path / "cr.json"
    rc = aa.main([str(pa), str(pb), "--contrast", "A_host", "A_mod", "B_host", "B_mod",
                  "--tokens-equal", "--out", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["contrast"]["status"] == "computed"
    assert rep["contrast"]["delta_norm_ratio"] == pytest.approx(2.5)
    out2 = tmp_path / "cr2.json"
    rc2 = aa.main([str(pa), str(pb), "--contrast", "A_host", "A_mod", "B_host", "absent",
                   "--tokens-equal", "--out", str(out2)])
    assert rc2 == 1
    rep2 = json.loads(out2.read_text(encoding="utf-8"))
    assert rep2["contrast"]["status"] == "missing_key"


# --- CLI -----------------------------------------------------------------------------

def test_cli_smoke_out_and_stdout(tmp_path, capsys):
    _, _, pa, pb = make_captures(tmp_path)
    out = tmp_path / "report.json"
    assert aa.main([str(pa), str(pb), "--out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == aa.SCHEMA and rep["alignment"]["status"] == "hash_match"
    assert capsys.readouterr().out == ""
    # unverified alignment: stdout report + stderr warning, still exit 0
    a2 = tmp_path / "a2.npz"; b2 = tmp_path / "b2.npz"
    np.savez(a2, layer0=X4); np.savez(b2, layer0=X4)
    assert aa.main([str(a2), str(b2)]) == 0
    captured = capsys.readouterr()
    rep2 = json.loads(captured.out)
    assert rep2["alignment"]["status"] == "unverified"
    assert "WARNING" in captured.err


def test_cli_tokens_equal_and_keys_and_boot(tmp_path):
    _, _, pa, pb = make_captures(tmp_path)
    out = tmp_path / "r.json"
    rc = aa.main([str(pa), str(pb), "--keys", "layer*", "--boot", "20", "--seed", "1",
                  "--tokens-equal", "--out", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    # the stored hashes match, which outranks the caller assertion (documented)
    assert rep["alignment"]["status"] == "hash_match"
    assert [l["name"] for l in rep["layers"]] == ["layer0", "layer1"]
    assert rep["layers"][0]["cka_ci_low"] is not None


def test_cli_hash_mismatch_exit1_but_report_written(tmp_path):
    _, _, pa, pb = make_captures(tmp_path, hash_b="nope")
    out = tmp_path / "r.json"
    assert aa.main([str(pa), str(pb), "--out", str(out)]) == 1
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["alignment"]["status"] == "hash_mismatch"


def test_cli_missing_capture_and_bad_args(tmp_path, capsys):
    _, _, pa, pb = make_captures(tmp_path)
    assert aa.main([str(tmp_path / "absent.npz"), str(pb)]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    with pytest.raises(SystemExit) as ei:
        aa.main([str(pa), str(pb), "--boot", "-3"])
    assert ei.value.code == 2
    with pytest.raises(SystemExit) as ei:
        aa.main([str(pa)])
    assert ei.value.code == 2
