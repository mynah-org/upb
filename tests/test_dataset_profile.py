"""Pure tests for experiments/prosody/dataset_profile.py (synthetic fixtures only).

No torch, no model loads, no worker/network: the tool uses only stdlib plus
the sibling phonetic_coverage tool (itself stdlib + upbn.phonetics_v2 /
upbn.schema_v3).
"""
import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments" / "prosody" / "dataset_profile.py"
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("dataset_profile", SCRIPT)
dp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dp  # dataclasses in the sibling resolve via sys.modules
_spec.loader.exec_module(dp)


def write_pool(tmp_path, name, rows):
    path = tmp_path / name
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def load_profile(pool, base=None, **kwargs):
    return dp.build_profile(pool, base, **kwargs)


def expected_effective(counts):
    total = sum(counts)
    entropy = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    return math.exp(entropy)


# ---------------------------------------------------------------- imports / pure helpers

def test_imports_without_torch():
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import importlib.util; "
        "s = importlib.util.spec_from_file_location('dp', %r); "
        "m = importlib.util.module_from_spec(s); sys.modules['dp'] = m; s.loader.exec_module(m); "
        "print('torch' in sys.modules)"
    ) % (str(ROOT), str(SCRIPT))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_biphone_triphone_pure_and_pool_counts(tmp_path):
    # Pure helpers on toy IPA: stress stripped, within-word only.
    assert dp.segment_sequences_for_ipa("ˈkata pola") == [
        ["k", "a", "t", "a"],
        ["p", "o", "l", "a"],
    ]
    assert dp.segment_sequences_for_ipa("tˤa") == [["tˤ", "a"]]
    assert dp.ngram_counts([["k", "a", "t", "a"]], 2) == {
        ("k", "a"): 1,
        ("a", "t"): 1,
        ("t", "a"): 1,
    }

    pool = write_pool(
        tmp_path,
        "ctx.jsonl",
        [
            {"ipa": "kata", "language": "en"},
            {"ipa": "ˈtata", "language": "en"},
            {"ipa": "kata pola", "language": "fr"},
        ],
    )
    profile = load_profile(pool)
    inv = profile["phonetic_inventory"]
    bi = inv["biphones"]
    assert bi["counts"] == {
        "a t": 3,
        "k a": 2,
        "l a": 1,
        "o l": 1,
        "p o": 1,
        "t a": 4,
    }
    assert bi["distinct_count"] == 6
    assert bi["total_count"] == 12
    # No biphone crosses the word boundary in "kata pola".
    assert "a p" not in bi["counts"]
    # Top list: (-count, segments) order; stress never appears in a segment.
    assert [(e["ngram"], e["count"]) for e in bi["top"]] == [
        ("t a", 4),
        ("a t", 3),
        ("k a", 2),
        ("l a", 1),
        ("o l", 1),
        ("p o", 1),
    ]
    tri = inv["triphones"]
    assert tri["counts"] == {
        "a t a": 3,
        "k a t": 2,
        "o l a": 1,
        "p o l": 1,
        "t a t": 1,
    }
    assert tri["distinct_count"] == 5
    assert tri["total_count"] == 8
    # Per-language summaries.
    en = inv["languages"]["en"]
    assert en["biphones"]["counts"] == {"a t": 2, "k a": 1, "t a": 3}
    assert en["biphones"]["distinct_count"] == 3
    fr = inv["languages"]["fr"]
    assert fr["biphones"]["distinct_count"] == 6
    assert fr["triphones"]["counts"] == {
        "a t a": 1,
        "k a t": 1,
        "o l a": 1,
        "p o l": 1,
    }


def test_speaker_entropy_effective_pure():
    counts = {"s1": 2, "s2": 1, "s3": 1}
    expected_entropy = -(
        0.5 * math.log(0.5) + 0.25 * math.log(0.25) + 0.25 * math.log(0.25)
    )
    assert dp.shannon_entropy(counts) == pytest.approx(expected_entropy)
    assert dp.effective_count(counts) == pytest.approx(math.exp(expected_entropy))
    assert dp.effective_count(counts) == pytest.approx(2.8284271247461903)
    assert dp.effective_speaker_count({"a": 1, "b": 1, "c": 1, "d": 1}) == pytest.approx(4.0)
    assert dp.effective_count({"only": 7}) == pytest.approx(1.0)
    assert dp.shannon_entropy({}) is None
    assert dp.effective_count({}) is None
    assert dp.effective_count({"zero": 0}) is None


def test_speaker_top5_and_effective_equal_length_rows(tmp_path):
    rows = []
    for speaker, n in [("a", 6), ("b", 5), ("c", 4), ("d", 3), ("e", 2), ("f", 1)]:
        rows.extend({"ipa": "ka", "language": "en", "speaker": speaker} for _ in range(n))
    pool = write_pool(tmp_path, "spk.jsonl", rows)
    sp = load_profile(pool)["size_quality"]["speakers"]
    assert sp["speaker_count"] == 6
    assert sp["rows_with_speaker"] == 21
    assert sp["rows_without_speaker"] == 0
    assert sp["speaker_row_counts"] == {"a": 6, "b": 5, "c": 4, "d": 3, "e": 2, "f": 1}
    assert list(sp["speaker_row_counts"]) == sorted(sp["speaker_row_counts"])
    # Equal-length rows: token shares equal row shares.
    assert sp["top5_speaker_share"] == pytest.approx(20 / 21, abs=1e-6)
    assert sp["top5_speaker_token_share"] == pytest.approx(20 / 21, abs=1e-6)
    assert sp["top5_speaker_row_share"] == pytest.approx(20 / 21, abs=1e-6)
    expected = expected_effective([6, 5, 4, 3, 2, 1])
    assert sp["effective_speaker_count"] == pytest.approx(expected, abs=1e-6)
    assert sp["effective_speaker_count_by_tokens"] == pytest.approx(expected, abs=1e-6)
    assert sp["effective_speaker_count_by_rows"] == pytest.approx(expected, abs=1e-6)
    assert sp["top_speakers_by_rows"][0] == {
        "speaker": "a",
        "row_count": 6,
        "row_share": round(6 / 21, 6),
    }
    counts = [e["row_count"] for e in sp["top_speakers_by_rows"]]
    assert counts == sorted(counts, reverse=True)


def test_speaker_token_weighting_differs_from_rows(tmp_path):
    pool = write_pool(
        tmp_path,
        "spk2.jsonl",
        [
            {"ipa": "katakata", "language": "en", "speaker": "s1"},  # 8 tokens, 1 row
            {"ipa": "ka", "language": "en", "speaker": "s2"},
            {"ipa": "ka", "language": "en", "speaker": "s2"},
            {"ipa": "ka", "language": "en", "speaker": "s2"},
            {"ipa": "ta", "language": "en"},  # no speaker
        ],
    )
    sp = load_profile(pool)["size_quality"]["speakers"]
    assert sp["speaker_count"] == 2
    assert sp["rows_with_speaker"] == 4
    assert sp["rows_without_speaker"] == 1
    assert sp["speaker_token_counts"] == {"s1": 8, "s2": 6}
    assert sp["speaker_row_counts"] == {"s1": 1, "s2": 3}
    # Primary effective count is over speaker TOKEN shares (8/14, 6/14).
    assert sp["effective_speaker_count"] == pytest.approx(
        expected_effective([8, 6]), abs=1e-6
    )
    assert sp["effective_speaker_count_by_tokens"] == pytest.approx(
        expected_effective([8, 6]), abs=1e-6
    )
    assert sp["effective_speaker_count_by_rows"] == pytest.approx(
        expected_effective([1, 3]), abs=1e-6
    )
    assert sp["effective_speaker_count_by_tokens"] != pytest.approx(
        sp["effective_speaker_count_by_rows"]
    )


def test_text_repetition_and_duplicate_ipa(tmp_path):
    assert dp.normalize_text("  Hello\t WORLD ") == "hello world"
    assert dp.normalize_text(123) == ""
    assert dp.normalize_text(None) == ""
    pool = write_pool(
        tmp_path,
        "rep.jsonl",
        [
            {"ipa": "kata", "language": "en", "text": "Hello  world"},
            {"ipa": "kata", "language": "en", "text": "hello world"},
            {"ipa": "kata", "language": "en", "text": "HELLO WORLD"},
            {"ipa": "tata", "language": "en", "transcript": "Another"},
            {"ipa": "tata", "language": "en", "text": "  another "},
            {"ipa": "pola", "language": "en"},
        ],
    )
    sq = load_profile(pool)["size_quality"]
    tr = sq["text_repetition"]
    assert tr["rows_with_text"] == 5
    assert tr["rows_without_text"] == 1
    assert tr["rows_by_text_field"] == {"text": 4, "transcript": 1}
    assert tr["unique_texts"] == 2
    assert tr["unique_ratio"] == pytest.approx(0.4)
    assert tr["duplicate_text_rows"] == 3
    assert tr["repetition_ratio"] == pytest.approx(0.6)
    assert tr["most_duplicated_count"] == 3
    assert tr["most_duplicated_texts"][0] == {"text": "hello world", "count": 3}
    dup = sq["duplicate_ipa"]
    assert dup["rows_used"] == 6
    assert dup["unique_ipa_strings"] == 3
    assert dup["unique_ratio"] == pytest.approx(0.5)
    assert dup["duplicate_ipa_ratio"] == pytest.approx(0.5)
    assert dup["duplicate_ipa_rows"] == 3
    assert dup["most_duplicated_ipa_count"] == 3
    assert dup["most_duplicated_ipas"][0] == {"ipa": "kata", "count": 3}


def test_duration_and_skipped_rows_reuse_conventions(tmp_path):
    pool = write_pool(
        tmp_path,
        "dur.jsonl",
        [
            {"ipa": "kata", "language": "en", "duration": 1.0, "speaker": "s1"},
            {"ipa": "kata", "language": "en", "duration": "soon"},
            {"ipa": "gata", "language": "en", "duration": 3.0},
            "{not json",
            {"language": "en"},
            {"ipa": "…", "language": "en"},
        ],
    )
    profile = load_profile(pool)
    sq = profile["size_quality"]
    assert sq["rows_total"] == 6
    assert sq["rows_used"] == 3
    assert sq["rows_skipped"] == 3
    assert sq["skipped_reasons"] == {
        "invalid_json": 1,
        "missing_ipa": 1,
        "no_phonetic_segments": 1,
    }
    assert sq["duration_count"] == 2
    assert sq["total_duration"] == 4.0
    assert sq["mean_duration"] == 2.0
    assert sq["median_duration"] == 2.0
    assert sq["duration"]["p50"] == 2.0
    assert sq["invalid_duration_rows"] == 1
    assert sq["languages"] == ["en"]
    assert sq["rows_by_language"] == {"en": 3}


# ---------------------------------------------------------------- gap vs base

def _gap_fixture(tmp_path):
    base = write_pool(
        tmp_path, "base.jsonl", [{"ipa": "kata tˤa kʰa", "language": "en"}]
    )
    pool = write_pool(
        tmp_path, "pool.jsonl", [{"ipa": "pata ʃa dˤa", "language": "ar"}]
    )
    return pool, base


def test_gap_vs_base_lists_and_traits(tmp_path):
    pool, base = _gap_fixture(tmp_path)
    profile = load_profile(pool, base)
    gap = profile["gap_vs_base"]
    assert gap["new_segments"] == ["d", "p", "ʃ"]
    assert gap["new_base_segments"] == gap["new_segments"]
    assert gap["new_segment_count"] == 3
    assert gap["lost_segments"] == ["k"]
    assert gap["lost_base_segments"] == ["k"]
    assert gap["lost_segment_count"] == 1
    assert gap["new_combos"] == [["d", "pharyngealized"]]
    assert gap["new_base_modifier_combos"] == gap["new_combos"]
    assert gap["new_combo_count"] == 1
    assert gap["new_modifier_hosts"] == [["pharyngealized", "d"]]
    assert gap["new_modifier_host_count"] == 1
    assert gap["traits_absent_vs_base_pool"] == ["aspirated"]
    assert gap["traits_absent_count"] == 1
    assert gap["new_traits"] == []

    inv = profile["phonetic_inventory"]
    assert inv["single_host_traits"] == ["pharyngealized"]
    assert inv["traits_absent_vs_base_pool"] == ["aspirated"]
    assert inv["traits_present"] == ["pharyngealized"]
    assert inv["modifier_host_table"] == [
        {
            "modifier": "pharyngealized",
            "hosts": ["d"],
            "host_count": 1,
            "tokens": 1,
            "characters": ["ˤ"],
        }
    ]
    assert inv["pooled"]["base_modifier_combo_counts"] == {"d|pharyngealized": 1}
    assert inv["languages"]["ar"]["single_host_traits"] == ["pharyngealized"]

    # Without a base: gap is None and traits-absent is None (not []).
    nobase = load_profile(pool)
    assert nobase["gap_vs_base"] is None
    assert nobase["base_pool_path"] is None
    assert nobase["phonetic_inventory"]["traits_absent_vs_base_pool"] is None


# ---------------------------------------------------------------- exposure

def test_exposure_math_hand_example():
    # draws = 10 * 4 * 0.5 = 20; k: 20 * 25/100 = 5; a: 20 * 75/100 = 15.
    assert dp.expected_exposure(
        25, 100, steps=10, batch_size=4, donor_share=0.5
    ) == pytest.approx(5.0)
    out = dp.expected_exposures(
        {"k": 25, "a": 75}, 100, steps=10, batch_size=4, donor_share=0.5
    )
    assert out == {"a": pytest.approx(15.0), "k": pytest.approx(5.0)}
    assert list(out) == ["a", "k"]  # sorted keys
    # Total defaults to the sum of counts.
    assert dp.expected_exposures(
        {"k": 1, "a": 3}, steps=10, batch_size=10, donor_share=1.0
    ) == {"a": pytest.approx(75.0), "k": pytest.approx(25.0)}
    assert dp.compute_expected_exposure is dp.expected_exposure

    with pytest.raises(ValueError):
        dp.expected_exposure(1, 100, steps=10, batch_size=4, donor_share=1.5)
    with pytest.raises(ValueError):
        dp.expected_exposure(1, 100, steps=-1, batch_size=4, donor_share=0.5)
    with pytest.raises(ValueError):
        dp.expected_exposure(1, 0, steps=10, batch_size=4, donor_share=0.5)
    with pytest.raises(ValueError):
        dp.expected_exposure(-1, 100, steps=10, batch_size=4, donor_share=0.5)


def test_exposure_integration_and_partial_rejection(tmp_path):
    pool = write_pool(tmp_path, "exp.jsonl", [{"ipa": "kata", "language": "en"}])
    profile = load_profile(
        pool, exposure_steps=100, batch_size=2, donor_share=0.5
    )
    exp = profile["exposure"]
    assert exp["status"] == "computed"
    assert "EXPECTED" in exp["label"]
    assert "uniform" in exp["caveat"]
    assert exp["parameters"] == {
        "steps": 100,
        "batch_size": 2,
        "donor_share": 0.5,
        "total_expected_token_draws": 100.0,
    }
    assert exp["denominators"] == {"segments": 4, "base_segments": 4, "combos": 4}
    assert exp["segments"] == {"a": 50.0, "k": 25.0, "t": 25.0}
    assert exp["base_segments"] == {"a": 50.0, "k": 25.0, "t": 25.0}
    assert exp["combos"] == []
    layer = profile["coverage_layers"]["expected_exposure"]
    assert layer["status"] == "computed"
    assert layer["base_segment_count_with_positive_expected_exposure"] == 3

    # Combo exposure: denominator is total base-bearing tokens (2 here).
    pool2 = write_pool(tmp_path, "exp2.jsonl", [{"ipa": "tˤa", "language": "ar"}])
    prof2 = load_profile(
        pool2, exposure={"steps": 10, "batch-size": 10, "donor_share": 1.0}
    )
    assert prof2["exposure"]["combos"] == [
        {
            "base": "t",
            "modifier": "pharyngealized",
            "pool_count": 1,
            "expected_exposure": 50.0,
        }
    ]

    with pytest.raises(ValueError):
        load_profile(pool, exposure_steps=100)  # partial set fails closed
    with pytest.raises(ValueError):
        load_profile(pool, exposure_steps=100, batch_size=2, donor_share=2.0)


# ---------------------------------------------------------------- provenance / layers

def test_provenance_missing_verbatim_and_layers(tmp_path):
    block = dp.provenance_block()
    assert block == {
        "source_name": None,
        "url": None,
        "revision": None,
        "licence": None,
        "split": None,
        "g2p": None,
        "transforms": None,
        "missing": sorted(
            ["source_name", "url", "revision", "licence", "split", "g2p", "transforms"]
        ),
    }
    partial = dp.provenance_block({"source-name": "Synth One", "licence": "CC0-1.0"})
    assert partial["source_name"] == "Synth One"
    assert partial["url"] is None
    assert "source_name" not in partial["missing"]
    assert "licence" not in partial["missing"]
    assert partial["missing"] == sorted(partial["missing"])

    verbatim = dp.provenance_block(
        {"source_name": "  spaced name  ", "transforms": "a|b;c"}
    )
    assert verbatim["source_name"] == "  spaced name  "
    assert verbatim["transforms"] == "a|b;c"

    with pytest.raises(ValueError):
        dp.provenance_block({"invented_field": "x"})
    with pytest.raises(ValueError):
        dp.provenance_block({"revision": 123})

    pool = write_pool(tmp_path, "prov.jsonl", [{"ipa": "kata", "language": "en"}])
    profile = load_profile(pool, provenance={"source_name": "Synth"})
    assert profile["provenance"]["source_name"] == "Synth"
    assert profile["provenance"]["licence"] is None
    assert "licence" in profile["provenance"]["missing"]

    layers = profile["coverage_layers"]
    assert set(layers) == {
        "theoretical",
        "annotated",
        "expected_exposure",
        "demonstrated_competence",
    }
    theo = layers["theoretical"]
    assert theo["representable_base_segment_count"] > 0
    assert theo["representable_modifier_count"] > 0
    assert theo["per_language_theoretical_inventory"] is None
    assert layers["annotated"]["base_segment_count"] == 3
    assert layers["annotated"]["status"] == "measured_from_manifest"
    exp_layer = layers["expected_exposure"]
    assert exp_layer["status"] == "not_computed"
    assert exp_layer["total_expected_token_draws"] is None
    demo = layers["demonstrated_competence"]
    assert demo["status"] == "not_measured_by_this_tool"
    assert demo["base_segment_count"] is None
    assert demo["base_modifier_combo_count"] is None


# ---------------------------------------------------------------- writers

def test_csv_writer_with_base_and_without(tmp_path):
    pool, base = _gap_fixture(tmp_path)
    profile = load_profile(
        pool, base, provenance={"source_name": "Synthetic"},
        exposure_steps=10, batch_size=10, donor_share=1.0,
    )
    csv_path = tmp_path / "card.csv"
    assert dp.write_csv(profile, csv_path) == csv_path
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["kind", "name", "pool_count", "base_count", "new"]
        rows = list(reader)
    by_key = {(r["kind"], r["name"]): r for r in rows}
    assert by_key[("segment", "p")] == {
        "kind": "segment", "name": "p", "pool_count": "1", "base_count": "0", "new": "true",
    }
    assert by_key[("segment", "k")]["pool_count"] == "0"
    assert by_key[("segment", "k")]["base_count"] == "1"
    assert by_key[("segment", "k")]["new"] == "false"
    assert by_key[("segment", "a")]["pool_count"] == "4"
    assert by_key[("base_segment", "d")]["new"] == "true"
    assert by_key[("base_segment", "k")]["new"] == "false"
    assert by_key[("combo", "d|pharyngealized")]["new"] == "true"
    assert by_key[("combo", "t|pharyngealized")]["pool_count"] == "0"
    assert by_key[("combo", "t|pharyngealized")]["base_count"] == "1"
    assert by_key[("modifier", "pharyngealized")]["pool_count"] == "1"
    assert by_key[("modifier", "aspirated")]["pool_count"] == "0"
    assert by_key[("modifier_host", "pharyngealized|d")]["new"] == "true"
    assert by_key[("modifier_host", "pharyngealized|t")]["new"] == "false"
    # Deterministic ordering: fixed kind order, names sorted within a kind.
    kinds_in_order = []
    for r in rows:
        if r["kind"] not in kinds_in_order:
            kinds_in_order.append(r["kind"])
    assert kinds_in_order == ["segment", "base_segment", "combo", "modifier", "modifier_host"]
    for kind in kinds_in_order:
        names = [r["name"] for r in rows if r["kind"] == kind]
        assert names == sorted(names)

    # Without a base pool: base_count/new are empty (not assessed).
    nobase_rows = dp.csv_rows(load_profile(pool))
    assert nobase_rows
    assert all(r["base_count"] == "" and r["new"] == "" for r in nobase_rows)


def test_markdown_and_json_writers(tmp_path):
    pool, base = _gap_fixture(tmp_path)
    profile = load_profile(
        pool, base, provenance={"source_name": "Synthetic"},
        exposure_steps=10, batch_size=10, donor_share=1.0,
    )
    md = dp.render_markdown(profile)
    for needle in [
        "# Dataset profile: Synthetic",
        "## Provenance",
        "## Coverage layers",
        "Theoretically representable",
        "Annotated in this pool",
        "Expected exposure",
        "EXPECTED exposure under uniform sampling",
        "Demonstrated competence",
        "Not measured by this tool",
        "## Gap vs base pool",
        "New segments",
        "- `d`",
        "## Segment context: biphones and triphones",
        "Single-host traits",
        "`pharyngealized`",
        "## Exposure (expected, uniform sampling)",
    ]:
        assert needle in md, needle

    md_path = tmp_path / "card.md"
    assert dp.write_markdown(profile, md_path) == md_path
    assert md_path.read_text(encoding="utf-8") == md

    json_path = tmp_path / "card.json"
    assert dp.write_json(profile, json_path) == json_path
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == profile
    assert list(loaded) == sorted(loaded)
    assert loaded["schema"] == "upb-dataset-profile/1"


def test_markdown_without_base_or_exposure(tmp_path):
    pool = write_pool(tmp_path, "plain.jsonl", [{"ipa": "kata", "language": "en"}])
    md = dp.render_markdown(load_profile(pool))
    assert "No base pool supplied; gap analysis not computed." in md
    assert "Not computed" in md
    assert "### 4. Demonstrated competence" in md


# ---------------------------------------------------------------- empty / bare

def test_empty_pool_and_bare_rows(tmp_path):
    empty = write_pool(tmp_path, "empty.jsonl", [])
    profile = load_profile(empty)
    sq = profile["size_quality"]
    assert sq["rows_used"] == 0
    assert sq["duration"] is None
    assert sq["total_duration"] is None
    assert sq["mean_duration"] is None
    assert sq["median_duration"] is None
    assert sq["speakers"]["speaker_count"] == 0
    assert sq["speakers"]["effective_speaker_count"] is None
    assert sq["speakers"]["top5_speaker_share"] is None
    assert sq["text_repetition"]["unique_ratio"] is None
    assert sq["text_repetition"]["most_duplicated_count"] == 0
    assert sq["duplicate_ipa"]["duplicate_ipa_ratio"] is None
    assert profile["phonetic_inventory"]["biphones"]["distinct_count"] == 0
    assert profile["exposure"]["status"] == "not_computed"
    assert dp.csv_rows(profile) == []
    csv_path = tmp_path / "empty.csv"
    dp.write_csv(profile, csv_path)
    assert csv_path.read_text(encoding="utf-8") == "kind,name,pool_count,base_count,new\n"
    md = dp.render_markdown(profile)
    assert "no valid durations" in md

    bare = write_pool(
        tmp_path, "bare.jsonl", [{"ipa": "kata", "language": "fr"}]
    )
    bare_profile = load_profile(bare)
    assert bare_profile["size_quality"]["speakers"]["speaker_count"] == 0
    assert bare_profile["size_quality"]["speakers"]["effective_speaker_count"] is None
    assert bare_profile["size_quality"]["text_repetition"]["rows_with_text"] == 0


# ---------------------------------------------------------------- determinism

def test_deterministic_profile_csv_markdown(tmp_path):
    pool, base = _gap_fixture(tmp_path)
    kwargs = dict(
        provenance={"source_name": "Synthetic", "licence": "CC0"},
        exposure_steps=50, batch_size=8, donor_share=0.25,
    )
    first = load_profile(pool, base, **kwargs)
    second = load_profile(pool, base, **kwargs)
    assert json.dumps(first, ensure_ascii=False, sort_keys=True) == json.dumps(
        second, ensure_ascii=False, sort_keys=True
    )
    assert dp.csv_rows(first) == dp.csv_rows(second)
    assert dp.render_markdown(first) == dp.render_markdown(second)
    pooled = first["phonetic_inventory"]["pooled"]
    assert list(pooled["segment_counts"]) == sorted(pooled["segment_counts"])
    assert list(pooled["base_segment_counts"]) == sorted(pooled["base_segment_counts"])
    assert first["gap_vs_base"]["new_segments"] == sorted(first["gap_vs_base"]["new_segments"])
    assert first["phonetic_inventory"]["single_host_traits"] == sorted(
        first["phonetic_inventory"]["single_host_traits"]
    )


# ---------------------------------------------------------------- CLI

def test_cli_end_to_end_files_and_stdout(tmp_path, capsys):
    pool, base = _gap_fixture(tmp_path)
    out_json = tmp_path / "card.json"
    out_csv = tmp_path / "card.csv"
    out_md = tmp_path / "card.md"
    assert dp.main(
        [
            str(pool),
            "--base", str(base),
            "--source-name", "Synthetic CLI",
            "--licence", "CC0-1.0",
            "--exposure-steps", "100",
            "--batch-size", "2",
            "--donor-share", "0.5",
            "--out-json", str(out_json),
            "--out-csv", str(out_csv),
            "--out-md", str(out_md),
        ]
    ) == 0
    assert capsys.readouterr().out == ""  # files requested: nothing on stdout
    for path in (out_json, out_csv, out_md):
        assert path.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema"] == "upb-dataset-profile/1"
    assert loaded["provenance"]["source_name"] == "Synthetic CLI"
    assert loaded["provenance"]["licence"] == "CC0-1.0"
    assert loaded["provenance"]["url"] is None
    assert "url" in loaded["provenance"]["missing"]
    assert loaded["exposure"]["status"] == "computed"
    assert loaded["gap_vs_base"]["new_segments"] == ["d", "p", "ʃ"]
    assert out_csv.read_text(encoding="utf-8").splitlines()[0] == (
        "kind,name,pool_count,base_count,new"
    )
    assert "Synthetic CLI" in out_md.read_text(encoding="utf-8")

    # No --out-json: JSON card on stdout.
    assert dp.main([str(pool)]) == 0
    stdout_obj = json.loads(capsys.readouterr().out)
    assert stdout_obj["schema"] == "upb-dataset-profile/1"
    assert stdout_obj["size_quality"]["rows_used"] == 1


def test_cli_rejects_partial_or_invalid_exposure(tmp_path):
    pool = write_pool(tmp_path, "cli.jsonl", [{"ipa": "kata", "language": "en"}])
    with pytest.raises(SystemExit):
        dp.main([str(pool), "--exposure-steps", "10"])
    with pytest.raises(SystemExit):
        dp.main(
            [
                str(pool),
                "--exposure-steps", "10",
                "--batch-size", "4",
                "--donor-share", "1.5",
            ]
        )
    with pytest.raises(SystemExit):
        dp.main(
            [
                str(pool),
                "--exposure-steps", "-1",
                "--batch-size", "4",
                "--donor-share", "0.5",
            ]
        )


def test_cli_missing_file_returns_2(tmp_path, capsys):
    assert dp.main([str(tmp_path / "nope.jsonl")]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_script_invocation_from_other_cwd(tmp_path):
    pool = write_pool(
        tmp_path,
        "script.jsonl",
        [{"ipa": "kata", "language": "en", "speaker": "s1", "duration": 1.5}],
    )
    out_json = tmp_path / "script-card.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(pool), "--out-json", str(out_json)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["size_quality"]["rows_used"] == 1
    assert loaded["size_quality"]["median_duration"] == 1.5

    bad = subprocess.run(
        [
            sys.executable, str(SCRIPT), str(pool),
            "--exposure-steps", "10",
            "--batch-size", "4",
            "--donor-share", "2.0",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
