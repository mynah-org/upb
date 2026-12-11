"""Labels of a head-silenced EOS dump: the pure decisions. A label that is too early teaches the stop head to cut, so
the cases here are mostly the ones that must be REJECTED (second evening review, findings 15-19)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "r9" / "next"))
spec = importlib.util.spec_from_file_location("eos_label_dump", ROOT / "experiments" / "r9" / "next" / "eos_label_dump.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)


def hyp(seq, start=10, step=5, gaps=None):
    """[(id, first, last)]: one symbol every `step` frames; gaps = {position: extra frames before it}."""
    out, t = [], start
    for i, s in enumerate(seq):
        t += (gaps or {}).get(i, 0)
        out.append((s, t, t + 2)); t += step
    return out


def lab(ref, h, e_end=19.0, **kw):
    return E.label(ref, hyp(h, **kw), 19.2, e_end)


def test_the_greedy_path_is_collapsed_with_frame_spans():
    assert E.collapse([0, 0, 5, 5, 0, 5, 7, 7, 7, 0], 0) == [(5, 2, 3), (5, 5, 5), (7, 6, 8)]


def test_complete_content_then_babble_is_labelled_at_the_last_expected_phone_with_a_margin():
    ref = [1, 2, 3, 4, 5, 6]
    r = lab(ref, ref + [9, 9, 9])
    assert r["reject"] is None and r["non_speech_tail"] is True
    assert r["end_min"] == r["last_phone_end_s"] == round((10 + 5 * 5 + 2 + 1) * 0.02, 3) and r["end_max"] == round(r["end_min"] + 0.2, 3)
    early_energy = lab(ref, ref, e_end=0.3)                          # energy ends 0.26 s before the recognised last phone
    assert early_energy["reject"] is None and early_energy["end_min"] == round(early_energy["last_phone_end_s"] - 0.1, 3) <= early_energy["end_max"]
    quiet = lab(ref, ref, e_end=0.8)                                 # no tail: both estimates agree
    assert quiet["reject"] is None and quiet["non_speech_tail"] is False and quiet["end_min"] <= quiet["end_max"] == 0.8
    one_sub = lab(ref, [1, 9, 3, 4, 5, 6, 9])                        # an error far from the end is tolerated
    assert one_sub["reject"] is None and one_sub["phone_error_to_end"] == round(1 / 6, 4)


def test_cut_items_are_rejected_whatever_follows():
    ref = [1, 2, 3, 4, 5, 6]
    assert lab(ref, [1, 2, 3, 4, 5, 9, 9, 9])["reject"] == "last_phone_not_matched"          # cut before the last phone, then babble
    assert lab(ref, [1, 2, 3, 4, 5])["reject"] == "last_phone_not_matched"
    assert lab(ref, [1, 2, 3, 4, 5, 9, 6, 9])["reject"] in ("break_before_last_phone", "last_phone_not_matched")      # the babble happens to hold the last phone
    assert lab(ref, [1, 2, 3, 4, 5, 6], gaps={5: 40})["reject"] == "break_before_last_phone" # the last phone comes 0.8 s late
    assert lab([1, 2, 3, 4, 5, 6, 10, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6, 10, 99, 99])["reject"] is not None     # the last four phones never spoken
    assert lab([1, 2, 4, 3, 4], [1, 2, 4, 9, 9, 9])["reject"] is not None                    # the final phone also occurs earlier


def test_an_end_that_could_be_two_places_or_a_garbled_end_is_rejected():
    assert lab([1, 2, 3, 4, 5, 4], [1, 2, 3, 4, 8, 9, 9])["reject"] is not None             # final phone substituted, an earlier one matches
    assert lab([1, 2, 3, 4], [1, 2, 3, 4, 4])["reject"] in (None, "ambiguous_end")           # a repeated last phone: either the first, or refused
    assert lab([1, 2, 3, 4, 5, 6], [1, 2, 9, 8, 5, 6])["reject"] == "end_of_text_not_recognised"     # two errors among the last four
    assert lab([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [9, 8, 7, 6, 5, 4, 7, 8, 9, 10])["reject"] == "phone_error"   # a clean end after a garbled text
    assert E.label(None, hyp([1]), 19.2, 1.0)["reject"] == "unmapped_phone"
    assert lab([1, 2, 3, 4], [1, 2, 3, 4], e_end=None)["reject"] == "no_energy_end"


def test_energy_end_ignores_a_click_a_noise_floor_and_bad_samples():
    tone = [0.5, -0.5] * 800
    x = [0.0] * 1600 + tone + [0.0001] * 3200                        # 0.1 s silence, 0.1 s tone, 0.2 s near-silence at 16 kHz
    assert E.energy_end(x, 16000) == 0.2
    assert E.energy_end(x + [0.9] * 320 + [0.0] * 1600, 16000) == 0.2          # one 20 ms click after the speech is not an end
    assert E.energy_end([0.0] * 1000, 16000) is None and E.energy_end([0.00001, -0.00001] * 4000, 16000) is None
    assert E.energy_end(tone + [float("nan")] * 320, 16000) is None


def test_items_carry_the_split_of_their_speaker():
    row = {"condition": "c", "filename": "f", "seed": 11, "language": "kab", "speaker": "s1"}
    it = E.item(row, {"end_min": 1.0, "end_max": 1.2, "reject": None})
    assert it["id"] == "c|f|11" and it["split"] in ("fit", "replay", "confirm") and it["censored_at"] is None
    assert E.item({**row, "filename": "g"}, {"reject": "x"})["split"] == it["split"]


def test_the_prefix_posterior_finds_the_end_of_the_text_and_refuses_a_cut_one():
    np = __import__("pytest").importorskip("numpy")
    V, blank = 6, 0

    def logp(seq, tail):
        """Each symbol: one spike frame then four blank frames; then `tail` frames of babble on symbol 5."""
        rows = []
        for s in seq:
            rows += [s] + [blank] * 4
        rows += [5 if i % 3 == 0 else blank for i in range(tail)]
        p = np.full((len(rows), V), 0.02); p[np.arange(len(rows)), rows] = 0.9
        return np.log(p / p.sum(1, keepdims=True))
    ref = [1, 2, 3, 4]
    margin, fit = E.prefix_trace(logp(ref, 60), ref, blank)
    t, why = E.content_end(margin, fit)
    assert why is None and t == 15 and margin[14] < 2.0                      # the last symbol's spike is frame 15
    lab = E.label_ctc(ref, logp(ref, 60), blank, 19.2, 1.6)
    assert lab["reject"] is None and lab["non_speech_tail"] is True and abs(lab["last_phone_end_s"] - 0.34) < 0.05 and lab["end_max"] == round(lab["last_phone_end_s"] + 0.2, 3)
    cut = E.label_ctc(ref, logp([1, 2, 3], 60), blank, 19.2, 1.6)           # the last symbol never comes
    assert cut["reject"] == "text_never_complete"
    echo = E.label_ctc(ref, logp([1, 2, 3], 10)[:20].tolist() + logp([4], 60).tolist(), blank, 19.2, 1.6)      # the "last symbol" shows up only later, weakly? no: a clear later spike
    assert echo["reject"] is None or echo["last_phone_end_s"] > 0.4          # if accepted, the end is where that symbol really is, never before it
    late = E.label_ctc(ref, logp(ref, 5), blank, 19.2, 0.4)                # complete only at the very end of the audio: no room to confirm it
    assert late["reject"] == "text_complete_only_at_the_cap"
    assert E.label_ctc(None, logp(ref, 60), blank, 19.2, 1.0)["reject"] == "unmapped_phone"
