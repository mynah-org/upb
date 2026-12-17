import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments/prosody/boundary_gaps.py"


def load():
    spec = importlib.util.spec_from_file_location("boundary_gaps", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bg = load()


def words(*specs):
    return [{"word": w, "start": s, "end": e} for w, s, e in specs]


# --- gap classification -----------------------------------------------------

def test_class_thresholds():
    assert bg.classify_gap_s(0.0) == "B0"
    assert bg.classify_gap_s(0.0999) == "B0"
    assert bg.classify_gap_s(0.10) == "B1"
    assert bg.classify_gap_s(0.2999) == "B1"
    assert bg.classify_gap_s(0.30) == "B2"
    assert bg.classify_gap_s(1.5) == "B2"


# --- reference measurement ---------------------------------------------------

def test_reference_gaps_and_lengthening():
    wt = words(("a", 0.0, 0.2), ("bb", 0.25, 0.65), ("c", 1.0, 1.2))
    phones = [["a"], ["b", "b"], ["k"]]
    m = bg.measure_gaps(wt, phones_by_word=phones)
    assert m["status"] == "measured", m
    assert [g["gap_s"] for g in m["gaps"]] == [0.05, 0.35]
    assert [g["class"] for g in m["gaps"]] == ["B0", "B2"]
    # utterance: total dur 0.8 / 4 phones = 0.2 s/phone; word1: 0.4/2=0.2 -> ratio 1.0
    assert m["words"][1]["sec_per_phone_ratio"] == 1.0
    assert m["gaps"][1]["prev_sec_per_phone_ratio"] == 1.0
    # lengthened pre-boundary word: slow word before a big gap reads > 1
    wt2 = words(("a", 0.0, 0.6), ("b", 0.9, 1.1))
    m2 = bg.measure_gaps(wt2, phones_by_word=[["a"], ["b"]])
    # utt spp = 0.8/2 = 0.4; word0 spp = 0.6 -> ratio 1.5
    assert m2["gaps"][0]["prev_sec_per_phone_ratio"] == 1.5
    assert m2["gaps"][0]["class"] == "B2"


def test_lengthening_null_without_segmentation():
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 0.5)))
    assert m["status"] == "measured"
    assert m["words"][0]["sec_per_phone_ratio"] is None
    assert m["gaps"][0]["prev_n_phones"] is None


def test_boundary_label_swap_does_not_change_gap():
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7))
    m1 = bg.measure_gaps(wt, boundary_events=[None, None], boundary_known=True)
    m2 = bg.measure_gaps(wt, boundary_events=["major", None], boundary_known=True)
    assert m1["gaps"][0]["gap_s"] == m2["gaps"][0]["gap_s"] == 0.3
    assert m1["gaps"][0]["boundary_event"] is None
    assert m2["gaps"][0]["boundary_event"] == "major"


def test_unknown_boundary_is_not_a_negative():
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7))
    m = bg.measure_gaps(wt, boundary_events=["major", None], boundary_known=False)
    assert m["status"] == "measured"
    assert m["gaps"][0]["boundary_event"] is None
    assert m["gaps"][0]["boundary_known"] is False


def test_sidecar_known_list_format():
    # g1-a01 sidecar emits boundary_known as a per-word bool list, events target-aligned
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7), ("c", 0.8, 1.0))
    m = bg.measure_gaps(wt, boundary_events=[None, "minor", "major"],
                        boundary_known=[True, True, True])
    assert m["status"] == "measured", m
    assert m["gaps"][1]["boundary_event"] == "minor"
    assert m["gaps"][1]["boundary_known"] is True
    # all-False known (unannotated row) -> labels unknown, gaps still measured
    m2 = bg.measure_gaps(wt, boundary_events=[None] * 3, boundary_known=[False] * 3)
    assert m2["status"] == "measured" and m2["gaps"][1]["boundary_event"] is None
    # length-mismatched known list refuses
    m3 = bg.measure_gaps(wt, boundary_events=[None] * 3, boundary_known=[True])
    assert m3["status"] == "abstained" and m3["reason"] == "bad_boundary_events"


def test_validation_defects_fail_closed():
    cases = [
        (words(("a", 0.0, 0.2)), "too_few_words"),
        ([{"word": "a"}, {"word": "b", "start": 0.3, "end": 0.5}], "missing_times"),
        (words(("a", 0.4, 0.2), ("b", 0.5, 0.7)), "inverted_word"),
        (words(("a", 0.3, 0.5), ("b", 0.1, 0.2)), "non_monotonic"),
        (words(("a", 0.0, 0.5), ("b", 0.4, 0.7)), "negative_gap"),
    ]
    for wt, reason in cases:
        m = bg.measure_gaps(wt)
        assert m["status"] == "abstained", (wt, m)
        assert m["reason"] == reason, (wt, m)


def test_bad_boundary_events_abstain():
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7))
    m = bg.measure_gaps(wt, boundary_events=["major"], boundary_known=True)
    assert m["status"] == "abstained" and m["reason"] == "bad_boundary_events"
    m = bg.measure_gaps(wt, boundary_events=["bogus", None], boundary_known=True)
    assert m["status"] == "abstained" and m["reason"] == "bad_boundary_events"
    m = bg.measure_gaps(wt, phones_by_word=[["a"]])
    assert m["status"] == "abstained" and m["defects"] == ["bad_phones_by_word"]
    m = bg.measure_gaps(wt, phones_by_word=[[], ["b"]])
    assert m["status"] == "abstained" and m["defects"] == ["bad_phones_by_word"]


def test_target_slice_from_split_source():
    row = {"filename": "f1", "ipa": "b c", "duration": 2.0,
           "split": {"source_audio": "/src/a.wav", "words_prompt": 1}}
    src = {"path": "/src/a.wav", "words": words(("a", 0.0, 0.2), ("b", 0.5, 0.7), ("c", 1.0, 1.3))}
    rec = bg.reference_item(row, src, None, [["b"], ["k"]])
    assert rec["status"] == "measured", rec
    assert [w["word"] for w in rec["words"]] == ["b", "c"]
    assert rec["gaps"][0]["gap_s"] == 0.3
    # without the joined source the row refuses, never guesses timings
    rec2 = bg.reference_item(row, None, None, None)
    assert rec2["status"] == "abstained" and rec2["reason"] == "source_missing"
    # pool row without split/source refuses as no_word_timings
    rec3 = bg.reference_item({"filename": "f2", "ipa": "a b"}, None, None, None)
    assert rec3["reason"] == "no_word_timings"


def test_joined_source_times_use_source_clock():
    # pool duration is the cut target (1.0 s) but source word times run to 3 s on the
    # full-recording clock: bounds must use the SOURCE duration, not the pool row's.
    row = {"filename": "f1", "ipa": "b c", "duration": 1.0,
           "split": {"source_audio": "/src/a.wav", "words_prompt": 1}}
    src = {"path": "/src/a.wav", "duration": 3.0,
           "words": words(("a", 0.0, 0.2), ("b", 1.5, 1.7), ("c", 2.2, 2.4))}
    rec = bg.reference_item(row, src, None, [["b"], ["k"]])
    assert rec["status"] == "measured", rec
    # a direct row is still bounds-checked on its own clock
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 5.0)), duration=1.0)
    assert m["status"] == "abstained" and m["reason"] == "out_of_bounds"


def test_word_ipa_mismatch_abstains():
    row = {"filename": "f", "ipa": "a x", "words": words(("a", 0.0, 0.2), ("b", 0.3, 0.5))}
    rec = bg.reference_item(row, None, None, None)
    assert rec["status"] == "abstained" and rec["reason"] == "word_ipa_mismatch"


def test_out_of_bounds_duration_gate():
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 9.9)), duration=1.0)
    assert m["status"] == "abstained" and m["reason"] == "out_of_bounds"


# --- forced alignment core ---------------------------------------------------

def test_words_from_viterbi_and_coverage():
    # phones: w0=[a], w1=[b]; path tokens are flat phone indices (owner identity)
    path = [-1, 0, -1, -1, 1, 1, -1]
    wt, cov, n = bg.words_from_viterbi(path, [0, 1], [["a"], ["b"]])
    assert cov == 1.0 and n == 2
    assert wt[0]["start"] == 0.02 and wt[0]["end"] == 0.04
    assert wt[1]["start"] == 0.08
    # word 1's only phone never gets a frame -> unlocated, coverage halves
    wt2, cov2, _ = bg.words_from_viterbi([-1, 0, -1, -1, -1], [0, 1], [["a"], ["b"]])
    assert cov2 == 0.5 and wt2[1]["start"] is None


def test_forced_gaps_recover_blank_gap():
    # frames: 0 blank, 1-2 a, 3-7 blank (0.10 s of blanks), 8-9 b
    path = [-1, 0, 0, -1, -1, -1, -1, -1, 1, 1]
    wt, cov, _ = bg.words_from_viterbi(path, [0, 1], [["a"], ["b"]])
    rec = bg.forced_gaps(wt, [["a"], ["b"]], ["a", "b"], cov)
    assert rec["status"] == "measured", rec
    assert rec["gaps"][0]["gap_s"] == 0.1 and rec["gaps"][0]["class"] == "B1"


def test_coverage_gate_refuses_below_95pct():
    req = [f"w{i}" for i in range(10)]
    phones = [["a"]] * 10
    path = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # w9 never located -> coverage 0.9
    wt, cov, _ = bg.words_from_viterbi(path, list(range(10)), phones)
    assert cov == 0.9
    rec = bg.forced_gaps(wt, phones, req, cov)
    assert rec["status"] == "abstained" and rec["reason"] == "coverage_below_gate"
    assert "gaps" not in rec  # refused: no gap classes emitted


def test_forced_empty_request_abstains():
    wt, cov, _ = bg.words_from_viterbi([], [], [])
    rec = bg.forced_gaps(wt, [], [], cov)
    assert rec["status"] == "abstained" and rec["reason"] == "empty_request"


# --- energy proxy --------------------------------------------------------------

def _levels(loud_frames, quiet_frames, loud_db=-20.0, quiet_db=-70.0, n_quiet_blocks=1, loud2=10):
    lv = [loud_db] * loud_frames
    for _ in range(n_quiet_blocks):
        lv += [quiet_db] * quiet_frames + [loud_db] * loud2
    return lv


def test_energy_proxy_finds_internal_gap_only():
    lv = _levels(10, 15)  # 15 quiet frames = 0.30 s internal gap
    out = bg.energy_gaps_from_levels(lv)
    assert out["speech_found"] is True
    assert out["gaps"] == [{"start_s": round(10 * 0.02, 4), "end_s": round(25 * 0.02, 4),
                            "gap_s": 0.3, "class": "B2"}]
    # leading/trailing quiet is span, not an internal gap
    lv2 = [-70.0] * 20 + [-20.0] * 20 + [-70.0] * 20
    out2 = bg.energy_gaps_from_levels(lv2)
    assert out2["speech_found"] is True and out2["gaps"] == []
    assert out2["speech_span_s"] == [0.4, 0.8]


def test_energy_proxy_refuses_flat_or_silent():
    assert bg.energy_gaps_from_levels([-70.0] * 50)["speech_found"] is False
    assert bg.energy_gaps_from_levels([-30.0] * 50)["speech_found"] is False  # no dynamic range
    assert bg.energy_gaps_from_levels([])["speech_found"] is False


def test_energy_proxy_short_gaps_dropped():
    lv = _levels(10, 1, loud2=10)  # single quiet frame < PROXY_MIN_GAP_S... 1 frame = 0.02 s
    out = bg.energy_gaps_from_levels(lv)
    assert out["gaps"] == []


# --- CLI -----------------------------------------------------------------------

FAKE_STIT = '''
def expected_phones(w):
    return [c for c in w if c.isalpha()]

def map_phones(phones, inventory, cfg=None):
    ids, owner, unmapped = [], [], []
    for j, p in enumerate(phones):
        if p in inventory:
            ids.append(inventory[p]); owner.append(j)
        else:
            unmapped.append(p)
    return {"ids": ids, "owner": owner, "rules": {}, "unmapped": unmapped,
            "collapsed": [], "dropped": []}

def viterbi_states(logp, targets, blank, k=None):
    return None

def verify(logp, targets, blank, cfg=None, n_phones=None, tail_frames=50):
    return {"status": "ABSTAINED", "reason": "fake", "fit": None, "p_complete": None}

'''

FAKE_SB = '''
import numpy as np

def frame_levels(x, sr, frame_s):
    n = max(1, int(round(frame_s * sr)))
    k = len(x) // n
    if k == 0:
        return np.zeros(0)
    fr = np.asarray(x[: k * n], dtype=np.float64).reshape(k, n)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-12)
'''


def _fake_stit_src(tmp):
    d = tmp / "stit_src" / "stit"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "ctc_tail.py").write_text(FAKE_STIT)
    (d / "speech_bounds.py").write_text(FAKE_SB)
    return tmp / "stit_src"


def _run_cli(args):
    return subprocess.run([sys.executable, str(SCRIPT)] + args,
                          capture_output=True, text=True, cwd=ROOT)


def test_cli_help_and_subcommands():
    r = _run_cli(["--help"])
    assert r.returncode == 0 and "reference" in r.stdout and "generate" in r.stdout
    r = _run_cli(["reference", "--help"])
    assert r.returncode == 0 and "--sidecar" in r.stdout
    r = _run_cli(["generate", "--help"])
    assert r.returncode == 0 and "--mode" in r.stdout


def test_cli_reference_end_to_end(tmp_path):
    src = _fake_stit_src(tmp_path)
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps({"filename": "u1", "ipa": "aa bb", "language": "it",
                               "words": words(("aa", 0.0, 0.2), ("bb", 0.6, 0.9))}) + "\n"
                   + json.dumps({"filename": "u2", "ipa": "aa bb",
                                 "words": words(("aa", 0.5, 0.2), ("bb", 0.6, 0.9))}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["reference", str(man), "--out", str(out), "--stit-src", str(src)])
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["schema"] == "upb-boundary-gaps/1"
    assert d["summary"]["measured"] == 1 and d["summary"]["abstained"] == 1
    assert d["summary"]["abstain_reasons"] == {"inverted_word": 1}
    assert d["items"][0]["gaps"][0]["class"] == "B2"
    assert d["items"][0]["words"][0]["n_phones"] == 2
    # refuse overwrite
    r2 = _run_cli(["reference", str(man), "--out", str(out), "--stit-src", str(src)])
    assert r2.returncode == 6


def test_cli_reference_no_segment(tmp_path):
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps({"filename": "u1", "ipa": "aa bb",
                               "words": words(("aa", 0.0, 0.2), ("bb", 0.3, 0.5))}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["reference", str(man), "--out", str(out), "--no-segment"])
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["items"][0]["status"] == "measured"
    assert d["items"][0]["words"][0]["sec_per_phone_ratio"] is None
    assert d["stit_module"] is None


def test_cli_proxy_end_to_end(tmp_path):
    src = _fake_stit_src(tmp_path)
    sr = 16000
    tone = (0.4 * np.sin(2 * np.pi * 200 * np.arange(int(0.3 * sr)) / sr)).astype("float32")
    gapsig = np.concatenate([tone, np.zeros(int(0.4 * sr)), tone])
    wav = tmp_path / "g.wav"
    import soundfile as sf
    sf.write(str(wav), gapsig, sr)
    man = tmp_path / "gen.jsonl"
    man.write_text(json.dumps({"filename": "g1", "audio": str(wav), "ipa": "aa bb",
                               "language": "en"}) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["generate", str(man), "--out", str(out), "--mode", "proxy",
                 "--stit-src", str(src)])
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    it = d["items"][0]
    assert it["status"] == "measured" and it["boundary_attributed"] is False
    assert it["vad_ground_truth"] is False
    assert any(g["gap_s"] >= 0.3 for g in it["gaps"]), it


# --- Neon #4 regression tests (each fails on the fe4fa4cd revision) ----------

def test_classify_rejects_negative_and_nan():
    import pytest as _pt
    with _pt.raises(ValueError):
        bg.classify_gap_s(-0.5)
    with _pt.raises(ValueError):
        bg.classify_gap_s(float("nan"))
    with _pt.raises(ValueError):
        bg.classify_gap_s(float("inf"))


def test_computed_float_edges_classify_on_rounded_gap():
    # 0.3 - 0.2 == 0.09999999999999998 unrounded (old code: B0); rounded 0.1 -> B1
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 0.5)))
    assert m["status"] == "measured" and m["gaps"][0]["gap_s"] == 0.1
    assert m["gaps"][0]["class"] == "B1"
    # 0.7 - 0.4 == 0.29999999999999993 unrounded (old code: B1); rounded 0.3 -> B2
    m = bg.measure_gaps(words(("a", 0.0, 0.4), ("b", 0.7, 0.9)))
    assert m["gaps"][0]["gap_s"] == 0.3 and m["gaps"][0]["class"] == "B2"


def test_words_target_does_not_bypass_ipa_identity():
    row = {"filename": "f1", "ipa": "b c", "duration": 2.0,
           "split": {"source_audio": "/src/a.wav", "words_prompt": 1, "words_target": 2}}
    src = {"path": "/src/a.wav", "words": words(("a", 0.0, 0.2), ("x", 0.5, 0.7), ("c", 1.0, 1.3))}
    rec = bg.reference_item(row, src, None, None)
    assert rec["status"] == "abstained" and rec["reason"] == "word_ipa_mismatch"
    bad = dict(row, split=dict(row["split"], words_target="2"))
    rec = bg.reference_item(bad, src, None, None)
    assert rec["status"] == "abstained" and rec["reason"] == "word_ipa_mismatch"
    bad2 = dict(row, split=dict(row["split"], words_target=True))
    rec = bg.reference_item(bad2, src, None, None)
    assert rec["status"] == "abstained" and rec["reason"] == "word_ipa_mismatch"


def test_string_split_does_not_crash_reference_item():
    row = {"filename": "f1", "ipa": "a b", "duration": 2.0, "split": "train",
           "words": words(("a", 0.0, 0.2), ("b", 0.5, 0.7))}
    rec = bg.reference_item(row, None, None, None)
    assert rec["status"] == "measured", rec


def test_inline_non_dict_words_fail_closed():
    row = {"filename": "f1", "ipa": "a b", "words": [{"word": "a", "start": 0.0, "end": 0.2}, "junk"]}
    wt, defect = bg.target_word_times(row, None)
    assert wt is None and defect == "bad_words_entry"


def test_partial_coverage_gaps_without_bridging():
    wt = [{"word": "a", "start": 0.0, "end": 0.2}, {"word": "b", "start": None, "end": None},
          {"word": "c", "start": 1.0, "end": 1.3}, {"word": "d", "start": 1.6, "end": 1.9}]
    m = bg.measure_gaps(wt, allow_partial=True)
    assert m["status"] == "measured", m
    assert [g["index"] for g in m["gaps"]] == [2]  # only c->d; a->c must NOT bridge over b
    assert m["unaligned_words"] == 1 and m["skipped_pairs"] == 2
    assert m["words"][1]["dur_s"] is None


def test_forced_partial_coverage_at_gate_measures_pairs():
    phones = [["a"], ["b"], ["c"], ["d"], ["e"]]
    wt = [{"word_index": i, "start": (None if i == 2 else i * 0.5),
           "end": (None if i == 2 else i * 0.5 + 0.2)} for i in range(5)]
    rec = bg.forced_gaps(wt, phones, list("abcde"), coverage=0.8, min_coverage=0.8)
    assert rec["status"] == "measured", rec
    assert rec["unaligned_words"] == 1 and rec["skipped_pairs"] == 2
    assert [g["index"] for g in rec["gaps"]] == [0, 3]


def test_energy_proxy_nonfinite_and_click_bridging():
    pg = bg.energy_gaps_from_levels([-30.0] * 10 + [float("nan")] + [-30.0] * 10)
    assert pg.get("defect") == "non_finite_levels" and pg["speech_found"] is False
    # a 1-frame click inside a long quiet run must not split the pause
    levels = [-25.0] * 20 + [-60.0] * 30 + [-20.0] + [-60.0] * 30 + [-25.0] * 20
    pg = bg.energy_gaps_from_levels(levels)
    assert pg["speech_found"], pg
    big = [g for g in pg["gaps"] if g["gap_s"] >= 1.0]
    assert len(big) == 1, pg["gaps"]


def test_cli_sidecar_missing_filename_fails_closed(tmp_path):
    src = _fake_stit_src(tmp_path)
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps({"ipa": "a b", "language": "en",
                                "words": [{"word": "a", "start": 0.0, "end": 0.2},
                                          {"word": "b", "start": 0.5, "end": 0.7}]}) + "\n",
                   encoding="utf-8")
    side = tmp_path / "side.jsonl"
    side.write_text(json.dumps({"filename": "other", "boundary_events": [None, None],
                                "boundary_known": [False, False]}) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["reference", str(man), "--out", str(out), "--sidecar", str(side),
                  "--no-segment", "--stit-src", str(src)])
    assert r.returncode == 4, r.stderr  # measured nothing -> exit 4 (fail-closed abstain)
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["items"][0]["reason"] == "sidecar_missing"


def test_cli_generate_forced_requires_model(tmp_path):
    src = _fake_stit_src(tmp_path)
    man = tmp_path / "gen.jsonl"
    man.write_text(json.dumps({"filename": "g1", "audio": "/nope.wav", "ipa": "aa"}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["generate", str(man), "--out", str(out), "--mode", "forced",
                 "--stit-src", str(src)])
    assert r.returncode != 0  # no model-dir: fail closed before any measurement
    assert not out.exists()
