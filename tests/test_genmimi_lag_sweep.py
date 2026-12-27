"""Pure-numpy tests for standalone/genmimi_lag_sweep.py (E2 Stage-0).

Mac-runnable:  python3 -m pytest -q tests/test_genmimi_lag_sweep.py

Covers: planted-lag recovery (+2, negative, and the +5 sweep
boundary), shuffled-labels null at chance, lag-boundary behaviour
(edge dropping, never wrap/cross sequence), speaker-disjoint split,
frame-bootstrap CI plumbing, spans input, and fail-closed refusal of
degenerate inputs (SystemExit with cause, never a silent result).
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "genmimi_lag_sweep", ROOT / "standalone" / "genmimi_lag_sweep.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def _auc(result, lag):
    return g._lag_auc(result, lag)


# --------------------------------------------------------- planted lags --
def test_planted_lag_plus2_recovered():
    X, y, spk, seq = g.make_synthetic(planted_lag=2, seed=0)
    r = g.sweep_lags(X, y, spk, seq, max_lag=5, seed=0)
    assert r["best_lag"]["lag"] == 2
    assert r["best_lag"]["auc_macro"] >= 0.80
    assert _auc(r, 0) < r["best_lag"]["auc_macro"] - 0.05
    assert [e["lag"] for e in r["lags"]] == list(range(-5, 6))


@pytest.mark.parametrize("planted", [-3, 5])
def test_planted_lag_negative_and_boundary(planted):
    # -3: sign convention in the other direction; +5: peak exactly on
    # the sweep boundary still recovered from the surviving pairs.
    X, y, spk, seq = g.make_synthetic(planted_lag=planted, seed=1)
    r = g.sweep_lags(X, y, spk, seq, max_lag=5, seed=0)
    assert r["best_lag"]["lag"] == planted
    assert r["best_lag"]["auc_macro"] >= 0.80


def test_selftest_subprocess_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "standalone" / "genmimi_lag_sweep.py"),
         "--selftest"], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "SELFTEST PASS" in proc.stdout
    assert '"best_lag": 2' in proc.stdout


# ------------------------------------------------------------------- null --
def _within_seq_shuffle(y, seq, seed=999):
    rng = np.random.default_rng(seed)
    out = y.copy()
    for s in sorted(set(seq.tolist())):
        idx = np.where(seq == s)[0]
        out[idx] = out[idx][rng.permutation(len(idx))]
    return out


def test_null_shuffled_labels_at_chance():
    X, y, spk, seq = g.make_synthetic(planted_lag=2, seed=0)
    r = g.sweep_lags(X, _within_seq_shuffle(y, seq), spk, seq,
                     max_lag=5, seed=0)
    aucs = [e["auc_macro"] for e in r["lags"] if e["auc_macro"] is not None]
    assert aucs and max(aucs) < 0.65
    assert 0.40 <= float(np.mean(aucs)) <= 0.60


def test_null_via_shuffle_labels_flag():
    X, y, spk, seq = g.make_synthetic(planted_lag=2, seed=0)
    r = g.sweep_lags(X, y, spk, seq, max_lag=5, seed=0,
                     shuffle_labels=True)
    aucs = [e["auc_macro"] for e in r["lags"] if e["auc_macro"] is not None]
    assert aucs and max(aucs) < 0.65
    assert 0.40 <= float(np.mean(aucs)) <= 0.60


# ------------------------------------------------------- lag boundaries --
def test_build_lagged_edges_no_wrap_no_crossing():
    X = np.arange(10, dtype=np.float64).reshape(-1, 1)
    y = np.arange(10)
    groups = np.array([0] * 5 + [1] * 5)
    Xl, yl, t_idx = g.build_lagged(X, y, groups, lag=2)
    # t+2 must stay in-group: t in {0,1,2} and {5,6,7}; features are
    # X[t+2], never wrapped to the sequence start or the other group.
    assert t_idx.tolist() == [0, 1, 2, 5, 6, 7]
    assert Xl.ravel().tolist() == [2.0, 3.0, 4.0, 7.0, 8.0, 9.0]
    assert yl.tolist() == [0, 1, 2, 5, 6, 7]
    Xl, yl, t_idx = g.build_lagged(X, y, groups, lag=-1)
    assert t_idx.tolist() == [1, 2, 3, 4, 6, 7, 8, 9]
    assert Xl.ravel().tolist() == [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0]
    # |lag| >= group length: empty, not wrapped.
    Xl, yl, t_idx = g.build_lagged(X, y, groups, lag=5)
    assert len(t_idx) == 0


def test_short_sequences_boundary_lags_recorded_not_fatal():
    X, y, spk, seq = g.make_synthetic(planted_lag=0, seed=3, n_seq=12, T=4)
    r = g.sweep_lags(X, y, spk, seq, max_lag=5, seed=0)
    by_lag = {e["lag"]: e for e in r["lags"]}
    for lag in (-5, -4, 4, 5):
        assert by_lag[lag]["auc_macro"] is None
        assert by_lag[lag]["n_train_pairs"] == 0
        assert "reason" in by_lag[lag]
    assert by_lag[0]["auc_macro"] is not None


# ------------------------------------------------------------ split / CI --
def test_speaker_disjoint_split_recorded():
    X, y, spk, seq = g.make_synthetic(planted_lag=1, seed=0)
    r = g.sweep_lags(X, y, spk, seq, max_lag=3, seed=0)
    assert "speaker-disjoint" in r["split"]["mode"]
    assert not (set(r["split"]["train_speakers"])
                & set(r["split"]["test_speakers"]))


def test_bootstrap_ci_present():
    X, y, spk, seq = g.make_synthetic(planted_lag=2, seed=0, n_seq=12, T=80)
    r = g.sweep_lags(X, y, spk, seq, max_lag=2, seed=0, bootstrap=20)
    best = [e for e in r["lags"] if e["lag"] == r["best_lag"]["lag"]][0]
    assert best["n_bootstrap_reps"] > 0
    lo, hi = best["ci95"]
    assert 0.0 <= lo <= hi <= 1.0
    assert lo - 0.05 <= best["auc_macro"] <= hi + 0.05


def test_binary_scores_positive_class_only():
    X, y, spk, seq = g.make_synthetic(planted_lag=1, seed=0, n_classes=2)
    r = g.sweep_lags(X, y, spk, seq, max_lag=2, seed=0)
    entry = [e for e in r["lags"] if e["lag"] == 1][0]
    assert set(entry["auc_per_class"]) == {"1"}
    assert entry["excluded_classes"]["0"]


# ------------------------------------------------------------------ spans --
def test_spans_convert_and_refuse_overlap():
    y = g.spans_to_frame_y(6, [0, 3], [3, 5], [1, 0])
    assert y.tolist() == [1, 1, 1, 0, 0, -1]
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.spans_to_frame_y(6, [0, 2], [3, 5], [1, 0])
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.spans_to_frame_y(6, [0], [7], [1])
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.spans_to_frame_y(6, [2], [2], [1])


def test_npz_spans_roundtrip_and_mixed_schema_refusal(tmp_path):
    X, y, spk, seq = g.make_synthetic(planted_lag=0, seed=0, n_seq=4, T=30)
    spans = []
    for s in sorted(set(seq.tolist())):
        base = int(s) * 30
        spans += [[base, base + 10, 0], [base + 10, base + 30, 1]]
    p = tmp_path / "spans.npz"
    np.savez(p, X=X, spans=np.array(spans), spk=spk, seq=seq)
    X2, y2, spk2, seq2, _ = g.load_arrays([str(p)])
    expect = np.tile(np.array([0] * 10 + [1] * 20), 4)
    assert y2.tolist() == expect.tolist()
    q = tmp_path / "noy.npz"
    np.savez(q, X=X, y=y)  # labels but no speaker ids: mixed schema
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.load_arrays([str(p), str(q)])


# ------------------------------------------------------------- degenerate --
def test_degenerate_inputs_refuse():
    X, y, spk, seq = g.make_synthetic(planted_lag=0, seed=0, n_seq=8, T=40)
    cases = [
        lambda: g.sweep_lags(X, np.zeros(len(y), dtype=int), spk, seq),
        lambda: g.sweep_lags(X, y[:-1], spk, seq),
        lambda: g.sweep_lags(X.ravel(), y, spk, seq),
        lambda: g.sweep_lags(np.full_like(X, np.nan), y, spk, seq),
        lambda: g.sweep_lags(X[:0], y[:0], spk[:0], seq[:0]),
        lambda: g.sweep_lags(X, np.full(len(y), -1), spk, seq),
        lambda: g.sweep_lags(X, y, np.array(["only"] * len(y)), seq),
        lambda: g.sweep_lags(X, y, None, seq, split_mode="speaker"),
        lambda: g.sweep_lags(X, y, spk, seq, min_support=10 ** 9),
        lambda: g.sweep_lags(X, y, spk, seq, max_lag=-1),
    ]
    for fn in cases:
        with pytest.raises(SystemExit, match="FAIL-CLOSED"):
            fn()


def test_cli_refuses_missing_x_and_missing_out(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, y=np.array([0, 1, 0, 1]))
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.main([str(bad), "--out", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.main([str(bad)])
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        g.main(["--out", str(tmp_path / "o.json")])


def test_cli_end_to_end_json(tmp_path):
    X, y, spk, seq = g.make_synthetic(planted_lag=2, seed=0)
    p = tmp_path / "in.npz"
    np.savez(p, X=X, y=y, spk=spk, seq=seq)
    out = tmp_path / "out.json"
    rc = g.main([str(p), "--out", str(out), "--null-shuffle",
                 "--bootstrap", "10"])
    assert rc == 0
    import json
    blob = json.loads(out.read_text())
    assert blob["schema"] == g.SCHEMA
    assert blob["best_lag"]["lag"] == 2
    assert blob["null_shuffle"]["best_lag"]["auc_macro"] < 0.65
    assert blob["inputs"][0]["n_frames"] == len(y)

