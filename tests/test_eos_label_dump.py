"""Labels of a head-silenced EOS dump: the pure decisions (alignment to the last expected phone, energy end, the D1
rule, the split by speaker). The recogniser run itself is worker-only."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "r9" / "next"))
spec = importlib.util.spec_from_file_location("eos_label_dump", ROOT / "experiments" / "r9" / "next" / "eos_label_dump.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)


def hyp(seq, start=10, step=5):
    """[(id, first, last)] of a recognised sequence, one symbol every `step` frames."""
    return [(s, start + i * step, start + i * step + 2) for i, s in enumerate(seq)]


def test_the_greedy_path_is_collapsed_with_frame_spans():
    assert E.collapse([0, 0, 5, 5, 0, 5, 7, 7, 7, 0], 0) == [(5, 2, 3), (5, 5, 5), (7, 6, 8)]


def test_the_content_end_is_the_last_expected_phone_not_the_babble_after_it():
    ref = [1, 2, 3, 4]
    a = E.align_last(ref, [1, 2, 3, 4, 9, 9, 4, 9])                 # complete content, then a tail that repeats the last phone
    assert a == {"hyp_index": 3, "matched_last": True, "errors_to_end": 0}
    b = E.align_last(ref, [1, 2, 9, 4, 9, 9])                       # one substitution inside
    assert b["hyp_index"] == 3 and b["errors_to_end"] == 1
    c = E.align_last(ref, [1, 2, 3])                                # the last phone never comes: cut content
    assert c["hyp_index"] is None or not c["matched_last"]
    assert E.align_last([], [1])["hyp_index"] is None and E.align_last(ref, [])["hyp_index"] is None


def test_labels_follow_the_d1_rule():
    ref = [1, 2, 3, 4]
    good = E.label(ref, hyp(ref), 19.2, 0.62)                       # last phone ends at (25+2+1)*0.02 = 0.56 s, energy 0.62 s
    assert good["reject"] is None and good["end_min"] == 0.56 and good["end_max"] == 0.62 and good["non_speech_tail"] is False
    tail = E.label(ref, hyp(ref + [9, 9, 9]), 19.2, 18.9)           # complete content, then noise to the cap
    assert tail["reject"] is None and tail["non_speech_tail"] is True and tail["end_min"] == tail["end_max"] == 0.56
    assert E.label(ref, hyp([9, 8, 7, 6, 5]), 19.2, 1.0)["reject"] in ("phone_error", "last_phone_not_aligned")
    assert E.label(ref, hyp([1, 2, 3]), 19.2, 1.0)["reject"] in ("last_phone_not_aligned", "phone_error") or E.label(ref, hyp([1, 2, 3]), 19.2, 1.0)["last_phone_exact"] is False
    assert E.label(None, hyp(ref), 19.2, 1.0)["reject"] == "unmapped_phone"
    assert E.label(ref, hyp(ref), 19.2, None)["reject"] == "no_energy_end"


def test_energy_end_and_items():
    x = [0.0] * 1600 + [0.5, -0.5] * 800 + [0.0001] * 3200          # 0.1 s silence, 0.1 s tone, 0.2 s near-silence at 16 kHz
    assert E.energy_end(x, 16000) == 0.2 and E.energy_end([0.0] * 1000, 16000) is None
    row = {"condition": "c", "filename": "f", "seed": 11, "language": "kab", "speaker": "s1"}
    it = E.item(row, {"end_min": 1.0, "end_max": 1.2, "reject": None})
    assert it["id"] == "c|f|11" and it["split"] in ("fit", "replay", "confirm") and it["censored_at"] is None
    assert E.item({**row, "filename": "g"}, {"reject": "x"})["split"] == it["split"]          # same speaker, same split
