"""Dataset timing re-join contract (reviews/20261223_mac_research/timing_rejoin.py).

The reference harness is the executable form of DATASET_CONTRACT_DESIGN.md.
These tests pin its fail-closed statuses so a future builder copying the
harness cannot silently reintroduce the fail-open cases found in the
2026-12-23 audit (empty join, words-disagreeing duplicates, None-key join,
silently skipped duration check).
"""
import importlib.util
import pathlib

_PATH = pathlib.Path(__file__).resolve().parent.parent / "reviews" / "20261223_mac_research" / "timing_rejoin.py"
_spec = importlib.util.spec_from_file_location("timing_rejoin", _PATH)
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)


def _row(aid, sha, text, ipa, words=None):
    r = {"audio_id": aid, "audio_sha256": sha, "text": text, "ipa": ipa}
    if words is not None:
        r["words"] = words
    return r


W = [{"word": "a", "start": 0.0, "end": 0.5}]


def test_full_synthetic_suite_passes():
    tr._synthetic_tests()  # asserts internally; any failure raises here


def test_duplicates_disagreeing_on_words_are_ambiguous():
    out, rep = tr.rejoin([_row("p", "A", "oi", "ˈoj")],
                         [_row("s1", "A", "oi", "ˈoj", W),
                          _row("s2", "A", "oi", "ˈoj", [{"word": "a", "start": 0.1, "end": 0.9}])])
    assert out[0]["timing_status"] == "ambiguous" and rep["ambiguous"] == 1
    assert "words" not in out[0]


def test_matched_source_without_words_is_no_timings_not_joined():
    for sw in (None, []):
        out, rep = tr.rejoin([_row("p", "A", "oi", "ˈoj")], [_row("s1", "A", "oi", "ˈoj", sw)])
        assert out[0]["timing_status"] == "no_timings" and rep["no_timings"] == 1
        assert "words" not in out[0]


def test_rows_without_audio_sha256_never_join():
    out, _ = tr.rejoin([_row("p", None, "oi", "ˈoj")], [_row("s", None, "oi", "ˈoj", W)])
    assert out[0]["timing_status"] == "no_source"
    assert "words" not in out[0]


def test_unknown_duration_is_invalid_not_unchecked_join():
    out, _ = tr.rejoin([_row("p", "A", "oi", "ˈoj")], [_row("s1", "A", "oi", "ˈoj", W)],
                       duration_of={"other": 9.9})
    assert out[0]["timing_status"] == "timing_invalid:duration_unknown"
