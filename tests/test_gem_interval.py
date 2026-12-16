import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "gem_interval", ROOT / "experiments/prosody/gem_interval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gi = load()
SR = 16000
LONG = "\u02d0"


def vowel(dur, freq=140.0, amp=0.5):
    t = np.arange(int(dur * SR)) / SR
    return amp * np.sin(2 * np.pi * freq * t) * np.hanning(len(t)) ** 0.25


def silence(dur):
    return np.zeros(int(dur * SR))


def burst(dur=0.015, amp=0.25, seed=3):
    rng = np.random.default_rng(seed)
    return amp * rng.standard_normal(int(dur * SR)) * np.hanning(int(dur * SR))


def make_word(closure_s, scale=1.0, vdur=0.16):
    """a + closure + burst + o, all scaled in time when scale != 1."""
    parts = [vowel(vdur * scale), silence(closure_s * scale), burst(0.015 * scale),
             vowel(vdur * scale, freq=180.0)]
    x = np.concatenate(parts)
    return x, len(x) / SR


def measure(x, total_s, k=1, n=3):
    feat = gi.frame_features(x, SR)
    return gi.find_interval(feat, 0.0, 0.0, total_s, k, n)


def test_known_interval_lengths():
    # interval (closure+burst) of 0.135 s must be recovered within a frame window
    x, tot = make_word(0.12)
    f = measure(x, tot)
    assert f["status"] == "measured", f
    assert 0.09 <= f["interval_s"] <= 0.19, f
    assert f["closure_s"] >= 0.07, f
    # a short closure must measure clearly shorter than a long one
    x2, tot2 = make_word(0.04)
    f2 = measure(x2, tot2)
    assert f2["status"] == "measured", f2
    assert f["interval_s"] - f2["interval_s"] >= 0.05, (f, f2)
    # interval must sit between the vowels, at the known position
    assert 0.10 <= f["interval_start_s"] <= 0.22, f
    assert abs(f["interval_end_s"] - f["interval_start_s"] - f["interval_s"]) < 0.01


def test_rate_invariance_of_rate_norm():
    x1, t1 = make_word(0.12, scale=1.0)
    x2, t2 = make_word(0.12, scale=1.6)
    f1 = measure(x1, t1)
    f2 = measure(x2, t2)
    assert f1["status"] == f2["status"] == "measured", (f1, f2)
    r1 = gi.rate_norm(f1["interval_s"], 0.0, t1, 3)
    r2 = gi.rate_norm(f2["interval_s"], 0.0, t2, 3)
    assert r2 > 0 and abs(r1 - r2) / r1 < 0.30, (r1, r2, f1, f2)


def test_label_swap_does_not_change_span():
    # swapping the geminate/singleton label must not move any boundary:
    # plan geometry is label-free and find_interval has no label input at all.
    x, tot = make_word(0.12)
    feat = gi.frame_features(x, SR)
    base = gi.find_interval(feat, 0.0, 0.0, tot, 1, 3)

    def plan(seg, kind):
        row = {"filename": "u1", "speaker": "it-1", "half": 0, "audio": "u1.flac",
               "words": [{"word": "ato", "start": 0.0, "end": tot}],
               "tokens": [{"j": 1, "seg": seg, "kind": kind,
                           "key": seg.replace(LONG, "")}]}
        plans, excluded = gi.plan_row(row, [["a", seg, "o"]])
        assert excluded == [] and len(plans) == 1
        return plans[0]

    p_single = plan("t", "single")
    p_gem = plan("t" + LONG, "gem")
    for field in ("word_start", "word_end", "k", "n_phones", "prev_vowel",
                  "next_vowel", "context", "word_index"):
        assert p_single[field] == p_gem[field], field
    assert p_single["cls"] == "plain" and p_gem["cls"] == "marked"
    assert p_single["sym"] == "t" and p_gem["sym"] == "tL"
    f_single = gi.find_interval(feat, 0.0, p_single["word_start"], p_single["word_end"],
                                p_single["k"], p_single["n_phones"])
    f_gem = gi.find_interval(feat, 0.0, p_gem["word_start"], p_gem["word_end"],
                             p_gem["k"], p_gem["n_phones"])
    assert f_single == f_gem == base


def test_spirantised_weak_closure_is_short_and_flagged():
    # lenited stop: voiced noisy gap, shallow dip -> measured short, flagged;
    # never inflated into a geminate-length silent closure
    rng = np.random.default_rng(7)
    gap_t = np.arange(int(0.05 * SR)) / SR
    gap = 0.13 * np.sin(2 * np.pi * 120 * gap_t) + 0.10 * rng.standard_normal(len(gap_t)) * 0.4
    x = np.concatenate([vowel(0.16), gap, vowel(0.16, freq=180.0)])
    f = measure(x, len(x) / SR)
    assert f["status"] == "measured", f
    assert f["interval_s"] < 0.12, f
    assert "weak_closure" in f["flags"], f


def test_abstains_without_vowels_or_following_vowel():
    # pure hiss has relative level but fails the vowel spectral tests everywhere.
    # (Pure digital silence is degenerate for utterance-relative dB and is not
    # a realistic utterance; abstention there is no_interval, also a refusal.)
    rng = np.random.default_rng(1)
    f = measure(0.2 * rng.standard_normal(int(0.5 * SR)), 0.5)
    assert f["status"] == "abstained" and f["reason"] == "no_flanking_vowel_peak", f
    f_sil = measure(silence(0.5), 0.5)
    assert f_sil["status"] == "abstained", f_sil
    x = np.concatenate([vowel(0.16), silence(0.2)])
    f2 = measure(x, len(x) / SR)
    assert f2["status"] == "abstained", f2


def test_word_boundary_and_non_intervocalic_tokens_excluded():
    row = {"filename": "u", "speaker": "s", "half": 0, "audio": "u.flac",
           "words": [{"word": "tato", "start": 0.0, "end": 0.4},
                     {"word": "pato", "start": 0.5, "end": 0.9}],
           "tokens": [{"j": 0, "seg": "t", "kind": "single", "key": "t"},       # word-initial
                      {"j": 6, "seg": "t" + LONG, "kind": "gem", "key": "t"},   # intervocalic in word 2
                      {"j": 2, "seg": "t", "kind": "single", "key": "t"}]}      # intervocalic in word 1
    phones = [["t", "a", "t", "o"], ["p", "a", "t" + LONG, "o"]]
    plans, excluded = gi.plan_row(row, phones)
    assert [(p["j"], p["word_index"]) for p in plans] == [(6, 1), (2, 0)]
    reasons = {(e.get("j"), e["reason"]) for e in excluded}
    assert (0, "not_intervocalic_within_word") in reasons


def test_plan_rejects_mismatch_and_non_target():
    row = {"filename": "u", "speaker": "s", "half": 0, "audio": "u.flac",
           "words": [{"word": "ato", "start": 0.0, "end": 0.4}],
           "tokens": [{"j": 1, "seg": "k", "kind": "single", "key": "k"},
                      {"j": 1, "seg": "s", "kind": "single", "key": "s"},
                      {"j": 9, "seg": "t", "kind": "single", "key": "t"}]}
    plans, excluded = gi.plan_row(row, [["a", "t", "o"]])
    assert plans == []
    assert [e["reason"] for e in excluded] == ["seg_mismatch", "not_target_stop", "j_out_of_range"]


def test_rate_norm_and_features_arithmetic():
    assert gi.rate_norm(0.12, 0.0, 0.6, 3) == 0.6
    assert gi.rate_norm(None, 0.0, 0.6, 3) is None
    found = {"status": "measured", "interval_s": 0.12, "closure_s": 0.1,
             "vowel1_s": 0.12, "vowel2_s": 0.24}
    feats = gi.measurement_features(found, 0.0, 0.6, 3, utt_rate=10.0)
    assert feats["rate_norm"] == 0.6 and feats["utt_rate_norm"] == 1.2
    assert abs(feats["vowel_ratio"] - 0.12 / 0.18) < 1e-3


def test_speaker_norm_pools_classes_label_blind():
    rows = []
    for i, (kind, v) in enumerate([("gem", 2.0), ("gem", 2.2), ("single", 1.0), ("single", 1.1)]):
        rows.append({"speaker": "s1", "key": "t", "kind": kind, "status": "measured",
                     "rate_norm": v})
    gi.add_speaker_norm(rows)
    # median of pooled classes = 1.55 for every token of this speaker+base
    for r in rows:
        assert r["speaker_norm_source"] == "speaker_base"
        assert abs(r["speaker_norm"] - r["rate_norm"] / 1.55) < 1e-3


def test_frame_features_shapes_and_levels():
    x, tot = make_word(0.12)
    feat = gi.frame_features(x, SR)
    assert len(feat["db"]) == len(feat["zcr"]) == len(feat["hf_ratio"]) > 50
    assert feat["db"].max() <= 1.0  # relative to the 95th-percentile frame, so ~0 by construction
    mask = gi.vowel_like_mask(feat)
    assert mask[:20].mean() > 0.5          # first vowel frames are vowel-like
    assert mask.mean() > 0.2
