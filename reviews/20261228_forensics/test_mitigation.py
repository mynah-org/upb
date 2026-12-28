#!/usr/bin/env python3
"""Pure-python tests for the terminal-silence gate and the taxonomy rules.

Run: python3 -m pytest -q reviews/20261228_forensics/test_mitigation.py
No audio, network, or GPU is involved: the gate is tested on synthetic
20 ms frame-level sequences, the taxonomy on synthetic record dicts.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import mitigation as M
import analyze_forensics as F

NOISE = -75.0
SPEECH = -20.0


def run_gate(levels, completions=None, **cfgkw):
    gate = M.TerminalSilenceGate(M.GateConfig(**cfgkw))
    if completions is None:
        completions = [1.0] * len(levels)
    last = None
    for lvl, c in zip(levels, completions):
        last = gate.push(lvl, c)
        if last.stop:
            break
    return gate, last


def test_gate_fires_complete_after_hangover_with_completion():
    levels = [NOISE] * 25 + [SPEECH] * 50 + [NOISE] * 100
    comps = [0.0] * 75 + [1.0] * 100
    gate, d = run_gate(levels, comps, hangover_s=0.64)
    assert d.stop and d.reason == "complete"
    # last speech frame index 74; stop after 32 inactive frames (0.64 s)
    assert d.frame_index == 74 + 32
    assert abs(d.speech_s - 1.0) < 1e-9


def test_gate_blocked_without_completion_until_hard_hangover():
    levels = [NOISE] * 25 + [SPEECH] * 50 + [NOISE] * 300
    gate, d = run_gate(levels, [0.0] * len(levels), hangover_s=0.64,
                       hard_hangover_s=3.0)
    assert d.stop and d.reason == "forced_hard_hangover"
    assert d.frame_index == 74 + 150  # 150 frames = 3.0 s


def test_internal_pause_shorter_than_hangover_does_not_fire():
    levels = ([SPEECH] * 50 + [NOISE] * 25 + [SPEECH] * 50
              + [NOISE] * 25 + [SPEECH] * 50 + [NOISE] * 100)
    gate, d = run_gate(levels, hangover_s=0.64)
    assert d.stop and d.reason == "complete"
    # fired only in the final silence, well past the internal pauses
    assert d.frame_index > 175


def test_internal_pause_blocked_by_completion_evidence():
    # 2 s internal pause (< hard 3 s) with completion=0 there: no soft stop.
    levels = [SPEECH] * 50 + [NOISE] * 100 + [SPEECH] * 50 + [NOISE] * 100
    comps = [0.0] * 150 + [1.0] * 150
    gate, d = run_gate(levels, comps, hangover_s=0.64, hard_hangover_s=3.0)
    # last speech frame is index 199; stop = 199 + 32 hangover frames
    assert d.stop and d.frame_index == 199 + 32


def test_min_speech_guard_prevents_stop_on_blip():
    levels = [SPEECH] * 5 + [NOISE] * 400  # 0.1 s of "speech"
    sim = M.simulate_gate(levels, [1.0] * len(levels))
    assert sim["stop_frame"] is None


def test_quiet_speech_is_detected_adaptively():
    # overall quiet output: speech at -45 dBFS on a -78 dBFS floor.
    levels = [-78.0] * 25 + [-45.0] * 50 + [-78.0] * 100
    gate, d = run_gate(levels, hangover_s=0.64)
    assert d.speech_s > 0.8
    assert d.stop


def test_quiet_tail_below_margin_is_inactive():
    # tail at noise+5 dB (below the +10 dB margin) must not hold the gate open
    levels = [NOISE] * 10 + [SPEECH] * 50 + [NOISE + 5.0] * 100
    gate, d = run_gate(levels, hangover_s=0.64)
    assert d.stop and d.reason == "complete"


def test_gate_is_causal_prefix_property():
    levels = [NOISE] * 10 + [SPEECH] * 50 + [NOISE] * 100
    sim1 = M.simulate_gate(levels, [1.0] * len(levels))
    extended = levels + [SPEECH] * 200  # future loud frames change nothing
    sim2 = M.simulate_gate(extended, [1.0] * len(extended))
    assert sim1["stop_frame"] == sim2["stop_frame"]


def test_simulate_gate_frames_saved_math():
    levels = [NOISE] * 10 + [SPEECH] * 50 + [NOISE] * 90
    sim = M.simulate_gate(levels, [1.0] * len(levels), M.GateConfig(hangover_s=0.64))
    assert sim["frames_saved"] == len(levels) - 1 - sim["stop_frame"] > 0


def test_naive_trim_stop_frame():
    rel = [-60.0] * 5 + [-5.0] * 10 + [-40.0] * 10 + [-1.0] + [-60.0] * 5
    assert M.naive_trim_stop_frame(rel, 35.0) == 25
    assert M.naive_trim_stop_frame(rel, 50.0) == 25
    rel2 = [-60.0] * 5 + [-5.0] * 10 + [-40.0] * 10
    assert M.naive_trim_stop_frame(rel2, 35.0) == 14
    assert M.naive_trim_stop_frame(rel2, 50.0) == 24


# --- taxonomy ------------------------------------------------------------------

def base_rec(**kw):
    rec = {"audio_ok": True, "sb_found": True, "frames": 80,
           "max_frames_cfg": 375, "hit_max_frames": False,
           "trail_sb": 0.2, "ref_trail_sb": 0.3, "span_sb_ratio": 0.95,
           "duration_ratio": 0.95, "rms_dbfs": -25.0, "peak_p99_sb": -15.0,
           "asr_usable": True, "asr_present": True, "n_target": 10,
           "recall_f": 0.95, "suffix_missing": 0, "internal_run": 0,
           "internal_substantive": 0, "last_matched": True,
           "per_valid": False, "recognised_per": 0.2, "recog_ipa_len": 40,
           "sibling_recog_median_len": 40, "cer": 0.1,
           "ipa_trigram_repeat_share": 0.0, "ipa_imm_repeat_frac": 0.0,
           "asr_max_same_run": 1, "max_internal_pause_sb": 0.3,
           "quiet_extent_s": 0.0, "tail3_rel_db": -60.0, "lead_sb": 0.1}
    rec.update(kw)
    return rec


def test_shorter_than_reference_alone_is_not_premature():
    cat, *_ = F.classify_row(base_rec(span_sb_ratio=0.45, duration_ratio=0.5))
    assert cat == "complete_natural"


def test_frame_cap_by_flag_and_by_count():
    cat, *_ = F.classify_row(base_rec(hit_max_frames=True, frames=375))
    assert cat == "frame_cap"
    cat, *_ = F.classify_row(base_rec(hit_max_frames=False, frames=375))
    assert cat == "frame_cap"


def test_unmeasurable_near_silent():
    cat, reasons, _, _ = F.classify_row(
        base_rec(rms_dbfs=-67.0, peak_p99_sb=-60.0))
    assert cat == "unmeasurable" and reasons


def test_premature_stop_requires_suffix_evidence():
    cat, *_ = F.classify_row(base_rec(recall_f=0.4, suffix_missing=4,
                                      last_matched=False))
    assert cat == "premature_stop_suspected"
    # same short duration without suffix-missing evidence: not premature
    cat, *_ = F.classify_row(base_rec(recall_f=0.9, suffix_missing=0,
                                      span_sb_ratio=0.5, duration_ratio=0.5))
    assert cat == "complete_natural"


def test_terminal_omission_moderate_suffix():
    cat, *_ = F.classify_row(base_rec(recall_f=0.7, suffix_missing=3,
                                      last_matched=False))
    assert cat == "terminal_omission_suspected"


def test_internal_omission_middle_run_final_present():
    cat, *_ = F.classify_row(base_rec(recall_f=0.7, suffix_missing=0,
                                      internal_run=4, internal_substantive=3,
                                      last_matched=True))
    assert cat == "internal_omission_suspected"


def test_excess_trail_is_relative_to_reference():
    cat, *_ = F.classify_row(base_rec(trail_sb=2.0, ref_trail_sb=0.3))
    assert cat == "complete_excess_terminal_silence"
    cat, *_ = F.classify_row(base_rec(trail_sb=2.0, ref_trail_sb=1.9))
    assert cat == "complete_natural"


def test_babble_nontermination_burst_pattern():
    cat, *_ = F.classify_row(base_rec(
        span_sb_ratio=3.0, max_internal_pause_sb=17.5, trail_sb=0.0,
        asr_present=False, asr_usable=False, recall_f=None, frames=348))
    assert cat == "repetition_babble_suspected"


def test_script_mismatch_abstains_from_asr_omission():
    # ASR text present but in another script: recall 0 must not fire omission
    cat, *_ = F.classify_row(base_rec(
        asr_usable=False, recall_f=0.0, suffix_missing=12, last_matched=False,
        per_valid=False))
    assert cat == "complete_natural"


def test_fuzzy_content_arabic_normalisation():
    fc = F.fuzzy_content("فَكَأَنَّ الدِّينَ أَقْوَى",
                         "فكأن الدين أقوى")
    assert fc["recall_f"] == 1.0
    fc2 = F.fuzzy_content("حي الديار ديار جلق واستزِد",
                          "هيدياديا جلك وستزد")
    assert fc2["suffix_missing"] == 0 and fc2["last_matched"]


def test_ipa_stats_repetition():
    st = F.ipa_stats(["a", "b", "c"] * 20)
    assert st["ipa_trigram_repeat_share"] > 0.35
    st2 = F.ipa_stats(["a", "b", "c", "d", "e"])
    assert st2["ipa_trigram_repeat_share"] == 0.0


def test_aggregate_shares_sum_to_rows():
    recs = [{"category": "complete_natural"}, {"category": "frame_cap"}]
    agg = F.aggregate(recs)
    assert agg["n"] == 2
    assert agg["complete_natural"] == {"count": 1, "share": 0.5}
    assert agg["unmeasurable"] == {"count": 0, "share": 0.0}
