"""Pure tests for the sec44 trim rule in experiments/r9/build_trim_manifests.py.

Synthetic durations only (no audio, no STIT).  The boundary cases pin the
measured night-5 precedent: trim iff the saving beyond the +0.15 s pad is
strictly more than 0.10 s (trail > 0.25 s); trail exactly 0.25 s (saving
exactly 0.10 s) stays verbatim -- as in both precedent builds.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments/r9/build_trim_manifests.py"


def load():
    spec = importlib.util.spec_from_file_location("build_trim_manifests", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bt = load()


def dec(total, end, **kw):
    return bt.decide(total, end, **kw)


# --- threshold boundaries (total 10.0 s throughout) --------------------------

def test_trail_below_0_1_verbatim():
    d = dec(10.0, 9.95)  # trail 0.05
    assert d["action"] == "verbatim" and d["cut_s"] is None


def test_trail_0_10_to_0_24_verbatim_under_precedent_rule():
    # Literal sec44 shorthand would trim some of these; the measured TRIM
    # builds kept them all verbatim (saving beyond the pad < 0.10 s).
    for end in (9.90, 9.85, 9.80, 9.76):
        d = dec(10.0, end)
        assert d["action"] == "verbatim", (end, d)


def test_trail_exactly_0_25_saving_exactly_0_10_verbatim():
    d = dec(10.0, 9.75)  # trail 0.25, saving exactly 0.10 -> strict > fails
    assert d["action"] == "verbatim" and d["cut_s"] is None
    assert abs(d["saving_s"] - 0.10) < 1e-9


def test_trail_0_26_trims_at_end_plus_pad():
    d = dec(10.0, 9.74)
    assert d["action"] == "trim"
    assert abs(d["cut_s"] - 9.89) < 1e-9
    assert abs(d["saving_s"] - 0.11) < 1e-9


def test_large_trail_trims():
    d = dec(10.0, 7.0)
    assert d["action"] == "trim" and abs(d["cut_s"] - 7.15) < 1e-9


def test_no_speech_verbatim_counted_separately():
    d = dec(10.0, None)
    assert d["action"] == "verbatim_no_speech"
    assert d["trail_s"] is None and d["cut_s"] is None


def test_end_at_or_beyond_total_verbatim():
    assert dec(10.0, 10.0)["action"] == "verbatim"
    assert dec(10.0, 10.02)["action"] == "verbatim"


def test_cut_beyond_eof_never_trims_even_with_negative_min_saving():
    # With a (hypothetical) literal rule, trail 0.12 < pad 0.15 would put the
    # cut past the end of file; the builder must stay verbatim.
    d = bt.decide(10.0, 9.88, pad_s=0.15, min_saving_s=-1.0)
    assert d["action"] == "verbatim"


def test_params_are_explicit_not_hardcoded():
    # min_saving 0.0: trail 0.20 (saving 0.05) now trims.
    assert bt.decide(10.0, 9.80, pad_s=0.15, min_saving_s=0.0)["action"] == "trim"
    # larger pad moves the cut but not the decision boundary shape.
    d = bt.decide(10.0, 9.70, pad_s=0.20, min_saving_s=0.10)
    assert d["action"] == "verbatim"  # trail 0.30, saving exactly 0.10
    d = bt.decide(10.0, 9.69, pad_s=0.20, min_saving_s=0.10)
    assert d["action"] == "trim" and abs(d["cut_s"] - 9.89) < 1e-9


# --- output naming -----------------------------------------------------------

def test_output_name_precedent_form():
    assert bt.trimmed_output_name("fr", "/x/mls_frv/audio/12713_10527_000307.flac") \
        == "fr__12713_10527_000307.flac"
    assert bt.trimmed_output_name("en", "/x/en__r9__123.wav") == "en__en__r9__123.flac"


def test_output_name_sanitizes():
    assert bt.trimmed_output_name("de", "/x/a b/c:d.wav") == "de__c_d.flac"


# --- row transform -----------------------------------------------------------

def test_transform_trim_replaces_only_audio_and_duration():
    row = {"filename": "f1", "audio": "/src/a.flac", "duration": 9.0,
           "language": "es", "prompt_audio": "/src/prompt.flac", "ipa": "x"}
    out = bt.transform_row(row, dec(10.0, 7.0), target_audio="/out/es__a.flac",
                           target_duration=7.15)
    assert out["audio"] == "/out/es__a.flac" and out["duration"] == 7.15
    assert out["prompt_audio"] == "/src/prompt.flac"  # prompt never trimmed
    assert out["ipa"] == "x" and out["filename"] == "f1"
    assert row["audio"] == "/src/a.flac" and row["duration"] == 9.0  # untouched


def test_transform_verbatim_keeps_row_identical():
    row = {"audio": "/src/a.flac", "duration": 9.0, "language": "es"}
    out = bt.transform_row(row, dec(10.0, 9.95))
    assert out == row and out is not row


def test_transform_trim_requires_target():
    try:
        bt.transform_row({"audio": "/a"}, dec(10.0, 7.0))
    except ValueError:
        return
    raise AssertionError("trim without target_audio must raise")


# --- stats helper ------------------------------------------------------------

def test_trail_stats():
    s = bt.trail_stats([3.0, 1.0, 2.0])
    assert s == {"n": 3, "min_s": 1.0, "median_s": 2.0, "p90_s": 2.8, "max_s": 3.0}
    assert bt.trail_stats([])["n"] == 0 and bt.trail_stats([])["median_s"] is None
