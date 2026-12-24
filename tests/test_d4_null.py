"""Synthetic tests for d4_null analyze logic (pure numpy, no dump files)."""
import importlib.util
import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "d4_null", _REPO / "reviews/20261224_mac2/d4_null.py")
dn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dn)


def _fixture(tmp_path, n=24, planted=True):
    rng = np.random.default_rng(5)
    B = rng.random((n, 4, 24, 16)).astype(np.float32) * 0.3
    T = B.copy()
    if planted:
        # heads (layer 1, head 13) and (21,13): BASE holds term10 then collapses,
        # TRUNC decays after content end -> signal in both halves
        B[:, 2, 1, 13] = 0.45; B[:, 3, 1, 13] = 0.05
        T[:, 0, 1, 13] = 0.05; T[:, 1, 1, 13] = 0.05
        B[:, 2, 21, 13] = 0.44; B[:, 3, 21, 13] = 0.06
        T[:, 0, 21, 13] = 0.06; T[:, 1, 21, 13] = 0.06
    cache = tmp_path / "cache.npz"
    np.savez_compressed(str(cache), base=B, trunc=T, bins=np.array(dn.BINS))
    return cache


def test_split_half_reliable_on_planted(tmp_path):
    cache = _fixture(tmp_path)
    out = tmp_path / "out.json"
    dn.do_analyze(str(cache), str(out), perms=20, seed=0)
    res = json.load(open(out))
    assert res["topk_overlap"]["K16"] >= 2 / 16
    assert res["collapse_signflip_p_top16median"] < 0.05
    assert res["band_shares"]["L0-5"] >= 0
    assert abs(sum(res["band_shares"].values()) - 1.0) < 1e-6


def test_null_not_significant_on_noise(tmp_path):
    cache = _fixture(tmp_path, planted=False)
    out = tmp_path / "out.json"
    dn.do_analyze(str(cache), str(out), perms=20, seed=0)
    res = json.load(open(out))
    assert res["perm_p_top16"] > 0.2
    assert res["diverge_swap_perm_p_top16"] > 0.2
