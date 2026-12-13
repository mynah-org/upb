"""Pure-Python tests for the M1--M4 measure decision helpers."""
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "measures" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_m2_alignment_ties_and_cap_categories():
    m = load("m2_forensics")
    assert [x["op"] for x in m.align(["a", "b"], ["a", "c"])] == ["equal", "sub"]
    silent = m.classify_cap(["a", "b"], ["a", "b"], [[0.0, 0.1], [0.2, 0.3]], 0.3)
    assert silent["category"] == "SILENT TAIL"
    stall = m.classify_cap(["a", "b", "c"], ["a", "b"], [[0.0, 0.1], [0.2, 0.3]], 0.3)
    assert stall["category"] == "STALL"
    babble = m.classify_cap(["a", "b"], ["a", "b", "c"], [[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]], 0.5)
    assert babble["category"] == "BABBLE"
    substituted_final = m.classify_cap(["a", "b"], ["a", "x"], [[0.0, 0.1], [0.2, 0.3]], 0.3)
    assert substituted_final["category"] == "STALL"


def test_m2_shared_stop_frames_are_counted_per_system():
    m = load("m2_forensics")
    rows = [{"system": "A", "stop_frame": 10, "item": "x"}, {"system": "A", "stop_frame": 10, "item": "y"},
            {"system": "A", "stop_frame": 12, "item": "z"}]
    assert m.shared_stop_frames(rows)["A"][0]["stop_frame"] == 10
    assert m.shared_stop_frames(rows)["A"][0]["items"] == 2


def test_m1_ceiling_requires_both_rate_and_interval_rules():
    m = load("m1_codec_analysis")
    pair = {"paired_tokens": 4, "real_rate": 1.0, "codec_rate": 0.0, "calibration_statuses": ["validated"],
            "pairs": [("a", 0.0, 1.0), ("b", 0.0, 1.0), ("c", 0.0, 1.0), ("d", 0.0, 1.0)]}
    r = m.decide_probe(pair)
    assert r["decision"] == "CEILING" and r["below_0.90"]
    pair["codec_rate"] = 0.95
    assert m.decide_probe(pair)["decision"] == "NO CEILING"


def test_m1_recognizer_reports_recall_and_twin_false_alarm():
    m = load("m1_codec_analysis")
    rows = []
    for condition in ("real", "codec"):
        rows.append({"language": "kab", "condition": condition, "filename": "x", "seed": 11,
                     "ref": ["q", "k"], "hyp": ["q", "q"], "hit_max_frames": False})
    out = m.recognizer_pairs(rows)["q|k"]
    assert out["status"] == "MEASURED"
    assert out["conditions"]["real"]["target_recall"] == 1.0
    assert out["conditions"]["real"]["twin_false_alarm"] == 1.0


def test_m3_shared_types_and_diffuse_branch():
    m = load("m3_confusions")
    base = {("x", "11"): {"ref": ["a", "b"], "hyp": ["a", "b"]}}
    cand = {("x", "11"): {"ref": ["a", "b"], "hyp": ["x", "b"]}}
    r = m.compare_arm(base, cand, {"a"})
    assert r["branch"] == "UNSUPPORTED"  # each group has only one paired token


def test_m4_flags_largest_speaker_overlap_and_hard_sound_count():
    m = load("m4_corpus")
    rows = [{"language": "kab", "speaker": "s1", "duration": 1, "audio": "a", "ipa": "q zˤ sˤ", "source": "cv"},
            {"language": "kab", "speaker": "s1", "duration": 1, "audio": "b", "ipa": "q", "source": "cv"},
            {"language": "kab", "speaker": "s2", "duration": 1, "audio": "c", "ipa": "x", "source": "cv"}]
    scans = [{"path": name, "status": "MEASURED", "measures": {"silent": False, "clip_frac": 0.0,
                                                                      "snr_db_est": 30.0, "lead_s_est": 0.1,
                                                                      "trail_s_est": 0.1}}
              for name in ("a", "b", "c")]
    out = m.summarize_rows(rows, scan_rows=scans,
                           panel_rows=[{"language": "kab", "speaker": "s1"}], segmenter=lambda word: word.split())
    rec = out["kab"]
    assert rec["largest_speaker_share"] == 2 / 3
    assert "largest speaker above 50%" in rec["flags"]
    assert "panel speakers present in training" in rec["flags"]
    assert rec["hard_sound_tokens"]["q"] == 2


def test_m2b_energy_primary_and_class_margins():
    m = load("m2b_forensics")
    manifest = [
        {"system": "G1-EMA", "item": "a", "language": "cs", "ipa": "a b", "hit_cap": True, "stratum": "parent"},
        {"system": "G1-EMA", "item": "b", "language": "cs", "ipa": "a b", "hit_cap": True, "stratum": "parent"},
        {"system": "G1-EMA", "item": "c", "language": "cs", "ipa": "a b", "hit_cap": True, "stratum": "parent"},
    ]
    observations = [
        {"system": "G1-EMA", "item": "a", "measure": "duration_s", "value": 10.0},
        {"system": "G1-EMA", "item": "a", "measure": "trail_s_est", "value": 3.0},
        {"system": "G1-EMA", "item": "b", "measure": "duration_s", "value": 10.0},
        {"system": "G1-EMA", "item": "b", "measure": "trail_s_est", "value": 0.4},
        {"system": "G1-EMA", "item": "c", "measure": "duration_s", "value": 10.0},
        {"system": "G1-EMA", "item": "c", "measure": "trail_s_est", "value": 0.5},
    ]
    recognition = [
        {"system": "G1-EMA", "item": "b", "status": "MEASURED", "phones": ["a", "b", "x"],
         "times": [[0.0, 0.1], [0.2, 0.3], [8.8, 9.0]]},
        {"system": "G1-EMA", "item": "c", "status": "MEASURED", "phones": ["a"],
         "times": [[0.0, 0.1]]},
    ]
    validity = {"G1-EMA": {"valid_languages": {"cs": True}}}
    out = m.analyse(manifest, observations, recognition, validity,
                    segmenter=lambda _: ["a", "b"])
    row = out["strata"]["parent"]["G1-EMA"]
    assert row["tail_primary"]["at_least_2s"] == 1
    assert row["class_counts"]["SILENT TAIL"] == 1
    assert row["class_counts"]["BABBLE"] == 1
    assert row["class_counts"]["STALL"] == 1


def test_m2b_self_check_refuses_a_non_discriminating_class_table():
    m = load("m2b_forensics")
    check = m._self_check([{"class": "SILENT TAIL"}] * 10, "STOP HEAD / INFERENCE RATE BOUND")
    assert not check["accepted"]
    assert "cannot discriminate" in check["reasons"][0]

