"""voicing.py: periodicity of a consonant window and its calibration (numpy; synthetic signals)."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("voicing", ROOT / "experiments" / "r9" / "next" / "voicing.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
SR = 16000
RNG = np.random.default_rng(0)


def voiced(n):
    t = np.arange(n) / SR
    return (0.5 * np.sign(np.sin(2 * np.pi * 140 * t)) + 0.05 * RNG.standard_normal(n)).astype("float32")      # a buzz with a little noise


def voiceless(n):
    return (0.3 * RNG.standard_normal(n)).astype("float32")                                                 # frication


def test_periodicity_separates_a_buzz_from_noise_and_silence_has_no_reading():
    pv = np.median([p for p, _ in V.frame_features(voiced(4000), SR)])
    pu = np.median([p for p, _ in V.frame_features(voiceless(4000), SR)])
    assert pv > 0.7 and pu < 0.35
    lv = np.median([q for _, q in V.frame_features(voiced(4000), SR)]); lu = np.median([q for _, q in V.frame_features(voiceless(4000), SR)])
    assert lv > lu + 10
    assert V.frame_features(np.zeros(4000, dtype="float32"), SR) == []


def test_the_window_is_the_token_not_its_neighbours():
    x = np.concatenate([voiced(3200), voiceless(3200), voiced(3200)])        # 0.2 s each: vowel, consonant, vowel
    centres = [5.0, 15.0, 25.0]                                              # 20 ms frames: 0.1, 0.3, 0.5 s
    mid = V.token_reading(x, SR, centres, 1)
    assert mid["periodicity"] < 0.35 and mid["window_s"] == [0.2, 0.4]
    assert V.token_reading(x, SR, centres, 0)["periodicity"] > 0.7
    assert V.token_reading(x, SR, [None, None, None], 1) is None and V.token_reading(x[:100], SR, [0.0], 0) is None


def rows(n_per=60):
    out, speaker = [], {}
    for sym, mean in (("z", 0.8), ("zˤ", 0.75), ("s", 0.2), ("sˤ", 0.25)):
        for i in range(n_per):
            fn = f"{sym}{i}"
            speaker[fn] = f"spk{i % 30}"
            out.append({"filename": fn, "j": 0, "sym": sym, "periodicity": float(np.clip(mean + 0.08 * RNG.standard_normal(), 0, 1)), "low_ratio_db": 0.0})
    return out, speaker


def test_calibration_fits_on_half_the_speakers_reads_on_the_other_and_gates_each_pair():
    real, speaker = rows()
    c = V.calibrate(real, ["z", "zˤ"], ["s", "sˤ"], speaker)
    assert c["status"] == "validated" and 0.3 < c["threshold"] < 0.7 and set(c["pairs"]) == {"z|s", "zˤ|sˤ"} and c["pairs"]["z|s"]["auc"] > 0.95
    assert V.apply(c, [{"sym": "zˤ", "periodicity": 0.8}, {"sym": "zˤ", "periodicity": 0.1}, {"sym": "zˤ", "periodicity": None}, {"sym": "z", "periodicity": 0.9}], "zˤ") == \
        {"status": "MEASURED", "tokens": 3, "read": 2, "judged_voiced": 1, "share_voiced": 0.5}
    mixed = [dict(r, periodicity=0.5) if r["sym"] in ("zˤ", "sˤ") else r for r in real]      # the emphatic pair is not separated: the rule is rejected as a whole
    bad = V.calibrate(mixed, ["z", "zˤ"], ["s", "sˤ"], speaker)
    assert bad["status"] == "rejected" and V.apply(bad, real, "zˤ")["status"] == "INCONCLUSIVE"
    few = V.calibrate(real[:20], ["z", "zˤ"], ["s", "sˤ"], speaker)
    assert few["status"] == "not_tested"
