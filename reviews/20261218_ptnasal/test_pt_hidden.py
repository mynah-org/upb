"""Pure tests (no audio, no torch): hidden pooling + codepoints + compare logic."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pt_hidden_export as H  # noqa: E402
import feat_candidates as F  # noqa: E402
import compare_extract as C  # noqa: E402


def test_codepoints():
    assert [ord(c) for c in H.ATILDE] == [0x250, 0x303]
    assert [ord(c) for c in H.A] == [0x250]
    assert [ord(c) for c in H.UTILDE] == [0x169]
    assert [ord(c) for c in F.ADIPH] == [0x250, 0x303, 0x28A, 0x303]
    assert [ord(c) for c in F.UTILDE_NFD] == [0x75, 0x303]
    assert F.NASAL_CONS_SYMS == {"m", "n", "ŋ", "ɲ"}


def test_pool_hidden_numpy_standins():
    # hidden_states stand-ins: [1, T, D] numpy arrays per layer
    hs = [np.arange(1 * 4 * 3, dtype="float32").reshape(1, 4, 3) + 10 * L for L in (12, 6)]
    out = H.pool_hidden(hs, [0, 1], [1, 2])
    assert out.shape == (2, 3)
    # hs[0] = arange + 120: frames1,2 mean = [3,4,5]+[6,7,8] /2 + 120
    assert np.allclose(out[0], [124.5, 125.5, 126.5])
    assert np.allclose(out[1], [64.5, 65.5, 66.5])


def test_feature_baseline_matches_identity_calib():
    # f0 must reproduce identity_calib --one-vs-rest feature (port check)
    row = {"max_post": {F.ATILDE: 0.4, "ɐ": 0.3, "a": 0.5}}
    fv = F.features(row, "atilde")
    assert abs(fv["f0_ovr"] - (np.log(0.4) - np.log(0.5))) < 1e-12
    # diphthong-aware: numerator picks the diphthong symbol
    row2 = {"max_post": {F.ATILDE: 0.05, F.ADIPH: 0.6, "ɐ": 0.3}}
    fv2 = F.features(row2, "atilde")
    assert abs(fv2["f1_diph_ovr"] - (np.log(0.6) - np.log(0.3))) < 1e-12
    # NO_EVIDENCE when positive below floor
    row3 = {"max_post": {"ɐ": 0.9}}
    assert F.features(row3, "atilde")["f0_ovr"] == F.NO_EVIDENCE


def test_lda_probe_separates_synthetic():
    import probe_fit as PF
    rng = np.random.default_rng(7)
    Xp = rng.normal(2.0, 1.0, size=(60, 16))
    Xn = rng.normal(-2.0, 1.0, size=(60, 16))
    fit = PF.fit_lda(Xp, Xn, 0.1)
    sp, sn = PF.score(Xp, fit), PF.score(Xn, fit)
    assert PF.auc(list(sp), list(sn)) > 0.99
    t = PF.best_threshold(list(sp), list(sn))
    rec, fa, ba, A = PF.rates(sp, sn, t)
    assert rec >= 0.95 and fa <= 0.05 and ba >= 0.95


def test_compare_detects_diff(tmp_path):
    old = tmp_path / "old.jsonl"
    new = tmp_path / "new.jsonl"
    rows_old = [{"filename": "f1", "j": 0, "status": "ok", "sym": "ɐ", "max_post": {"ɐ": 0.5}}]
    rows_new = [{"filename": "f1", "j": 0, "status": "ok", "sym": "ɐ", "max_post": {"ɐ": 0.6}}]
    old.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_old) + "\n", encoding="utf-8")
    new.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_new) + "\n", encoding="utf-8")
    out = tmp_path / "cmp.json"
    assert C.main([str(old), str(new), str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["diffs"].get("max_post") == 1
