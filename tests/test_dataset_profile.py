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


# ---------------------------------------------------------------- cumulative scenarios

def _scenario_fixture(tmp_path):
    base = write_pool(
        tmp_path, "g1.jsonl",
        [{"ipa": "kata", "language": "en", "filename": "g1.wav"}],
    )
    pool1 = write_pool(
        tmp_path, "fr.jsonl",
        [{"ipa": "pata dˤa", "language": "fr", "filename": "fr1.wav"}],
    )
    # First pool2 row reuses pool1's filename: it must be dropped as a
    # duplicate (its ʃa must NOT enter the cumulative merge). The second
    # row only repeats segments/combos pool1 already added.
    pool2 = write_pool(
        tmp_path, "kab.jsonl",
        [
            {"ipa": "ʃa", "language": "kab", "filename": "fr1.wav"},
            {"ipa": "pata dˤa", "language": "kab", "filename": "kab1.wav"},
        ],
    )
    return base, pool1, pool2


def test_cumulative_scenarios_pool2_adds_nothing_after_pool1(tmp_path):
    base, pool1, pool2 = _scenario_fixture(tmp_path)
    block = dp.build_scenario_gaps(base, [pool1, pool2])
    assert block["status"] == "computed"
    assert block["original_base_path"] == str(base)
    assert block["pool_paths_in_order"] == [str(base), str(pool1), str(pool2)]
    stages = block["stages"]
    assert len(stages) == 3
    # Stage 0: the original base; nothing new vs itself, no incremental gain.
    assert stages[0]["added_pool_path"] is None
    assert stages[0]["new_segments_vs_original_base"] == []
    assert stages[0]["incremental_new_segments"] == []
    assert stages[0]["base_segment_count_cumulative"] == 3  # k, a, t
    assert stages[0]["rows_used_cumulative"] == 1
    # Stage 1 (+FR): p and d are new segments, d|pharyngealized a new combo/host.
    s1 = stages[1]
    assert s1["added_pool_path"] == str(pool1)
    assert s1["new_segments_vs_original_base"] == ["d", "p"]
    assert s1["cumulative_new_segments"] == ["d", "p"]
    assert s1["incremental_new_segments"] == ["d", "p"]
    assert s1["new_combos_vs_original_base"] == [["d", "pharyngealized"]]
    assert s1["incremental_new_combos"] == [["d", "pharyngealized"]]
    assert s1["new_modifier_hosts_vs_original_base"] == [["pharyngealized", "d"]]
    assert s1["incremental_new_modifier_hosts"] == [["pharyngealized", "d"]]
    assert s1["merge_stage"]["duplicate_filename_rows_dropped"] == 0
    # Stage 2 (+KAB): pool2 adds NOTHING given pool1 (its ʃa row was a
    # duplicate filename and was dropped, not counted).
    s2 = stages[2]
    assert s2["added_pool_path"] == str(pool2)
    assert s2["incremental_new_segments"] == []
    assert s2["incremental_new_segment_count"] == 0
    assert s2["incremental_new_combos"] == []
    assert s2["incremental_new_modifier_hosts"] == []
    assert s2["new_segments_vs_original_base"] == ["d", "p"]
    assert "ʃ" not in s2["new_segments_vs_original_base"]
    assert s2["merge_stage"]["duplicate_filename_rows_dropped"] == 1
    assert s2["merge_stage"]["duplicate_filenames"] == ["fr1.wav"]
    assert s2["merge_cumulative"]["duplicate_filename_rows_dropped"] == 1
    assert s2["merge_cumulative"]["duplicate_filenames"] == ["fr1.wav"]
    assert block["dedup"]["duplicate_filename_rows_dropped"] == 1
    assert block["final_cumulative"]["new_segment_count_vs_original_base"] == 2
    assert block["final_cumulative"]["new_combo_count_vs_original_base"] == 1
    assert block["final_cumulative"]["new_modifier_host_count_vs_original_base"] == 1

    # The same block rides on a normal profile (additive key), and the
    # annotated coverage layer summarises it without changing its keys.
    profile = load_profile(pool2, base, scenarios=[pool1, pool2])
    assert profile["cumulative_scenarios"] == block
    layers = profile["coverage_layers"]
    assert set(layers) == {
        "theoretical", "annotated", "expected_exposure", "demonstrated_competence",
    }
    summary = layers["annotated"]["cumulative_scenarios"]
    assert summary["status"] == "computed"
    assert summary["stage_count"] == 3
    assert summary["final_new_segment_count_vs_original_base"] == 2
    assert summary["duplicate_filename_rows_dropped"] == 1
    assert layers["demonstrated_competence"]["status"] == "not_measured_by_this_tool"
    # Deterministic: rebuilding gives an identical block.
    assert dp.build_scenario_gaps(base, [pool1, pool2]) == block
    # Scenarios require a base.
    with pytest.raises(ValueError):
        load_profile(pool2, scenarios=[pool1])


def test_merge_manifest_rows_dedup_counting(tmp_path):
    first = write_pool(
        tmp_path, "a.jsonl",
        [
            {"ipa": "kata", "language": "en", "filename": "one.wav"},
            {"ipa": "tata", "language": "en", "filename": "  one.wav  "},
            {"ipa": "pata", "language": "en"},  # no filename: always kept
            {"ipa": "lata", "language": "en", "filename": ""},  # unusable: kept
        ],
    )
    second = write_pool(
        tmp_path, "b.jsonl",
        [
            {"ipa": "ʃa", "language": "fr", "filename": "one.wav"},  # dup across files
            {"ipa": "dala", "language": "fr", "filename": "two.wav"},
        ],
    )
    merged = dp.merge_manifest_rows([first, second])
    assert merged["paths"] == [str(first), str(second)]
    # Kept: one.wav (first), pata, lata, two.wav. Dropped: the within-file
    # repeat of one.wav and the cross-file one.wav.
    assert [row["ipa"] for row in merged["rows"]] == ["kata", "pata", "lata", "dala"]
    dedup = merged["dedup"]
    assert dedup["duplicate_filename_rows_dropped"] == 2
    assert dedup["duplicate_filenames"] == ["one.wav"]
    assert dedup["rows_without_usable_filename_kept"] == 2
    assert dedup["rows_with_filename_kept"] == 2
    assert merged["per_pool"][0]["duplicate_filename_rows_dropped"] == 1
    assert merged["per_pool"][1]["duplicate_filename_rows_dropped"] == 1
    assert merged["per_pool"][1]["duplicate_filenames"] == ["one.wav"]
    assert dp.filename_dedup_key({"filename": " x.wav "}) == "x.wav"
    assert dp.filename_dedup_key({"filename": ""}) is None
    assert dp.filename_dedup_key({"filename": 7}) is None
    assert dp.filename_dedup_key({}) is None
    assert dp.filename_dedup_key("not-a-row") is None


# ---------------------------------------------------------------- context coverage

def test_vowel_context_classification_toy_ipa():
    assert dp.vowel_class_for_base("i") == {
        "base": "i", "height": "close", "backness": "front",
        "label": "close/front", "source": "BASES_V2",
    }
    assert dp.vowel_class_for_base("a")["label"] == "open/front"
    assert dp.vowel_class_for_base("o")["label"] == "close_mid/back"
    assert dp.vowel_class_for_base("k") is None
    assert dp.vowel_class_for_base("") is None

    kata = dp.vowel_contexts_for_ipa("kata")
    assert [(e["segment"], e["prev_vowel_label"], e["next_vowel_label"]) for e in kata] == [
        ("k", "none", "open/front"),
        ("t", "open/front", "open/front"),
    ]
    assert kata[0]["prev_vowel"] is None
    assert kata[0]["next_vowel"] == {
        "segment": "a", "base": "a", "height": "open",
        "backness": "front", "label": "open/front",
    }
    pito = dp.vowel_contexts_for_ipa("pito")
    assert [(e["segment"], e["prev_vowel_label"], e["next_vowel_label"]) for e in pito] == [
        ("p", "none", "close/front"),
        ("t", "close/front", "close_mid/back"),
    ]
    # Nearest vowel within the word: in "akta" the t's prev vowel is a
    # (skipping the k), and acluster members still find vowels each side.
    akta = {e["segment"]: e for e in dp.vowel_contexts_for_ipa("akta")}
    assert akta["k"]["prev_vowel_label"] == "open/front"
    assert akta["k"]["next_vowel_label"] == "open/front"
    assert akta["t"]["prev_vowel_label"] == "open/front"
    # Word boundaries block the search: p in the second word has no prev vowel.
    two_words = dp.vowel_contexts_for_ipa("ka pa")
    assert [(e["segment"], e["prev_vowel_label"]) for e in two_words] == [
        ("k", "none"), ("p", "none"),
    ]
    # Height/backness separate counters on the pure helper.
    ctx = dp.context_coverage_for_ipa("pito")
    assert ctx["prev_vowel_context_counts"] == {"close/front": 1, "none": 1}
    assert ctx["next_vowel_height_counts"] == {"close": 1, "close_mid": 1}
    assert ctx["consonant_token_count"] == 2
    assert ctx["vowel_token_count"] == 2


def test_phonotactic_positions_and_segment_positions(tmp_path):
    def positions(ipa):
        return {
            entry["segment"]: entry["phonotactic_position"]
            for entry in dp.phonotactic_positions_for_ipa(ipa)
            if entry["kind"] == "consonant"
        }

    assert positions("ta") == {"t": "onset"}
    assert positions("ata") == {"t": "intervocalic"}
    # k is post-vocalic pre-consonantal (coda); t is a medial cluster
    # member after a consonant before a vowel (other).
    assert positions("akta") == {"k": "coda", "t": "other"}
    # Word-final post-vocalic consonant is final (precedence over coda).
    assert positions("kat") == {"k": "onset", "t": "final"}
    # Singleton consonant word is final.
    assert positions("t") == {"t": "final"}
    # Vowels carry no phonotactic position.
    assert all(
        entry["phonotactic_position"] is None
        for entry in dp.phonotactic_positions_for_ipa("kata")
        if entry["kind"] == "vowel"
    )
    seg = dp.context_coverage_for_ipa("kata")
    assert seg["segment_position_counts"] == {
        "singleton": 0, "word_initial": 1, "word_final": 1, "medial": 2,
    }
    assert seg["phonotactic_position_counts"] == {
        "onset": 1, "intervocalic": 1, "coda": 0, "final": 0, "other": 0,
    }
    assert dp.context_coverage_for_ipa("t")["segment_position_counts"]["singleton"] == 1

    pool = write_pool(
        tmp_path,
        "phon.jsonl",
        [{"ipa": "kata akta kat", "language": "en"}],
    )
    ctx = load_profile(pool)["context_coverage"]["pooled"]
    # kata: onset+intervocalic; akta: coda+other; kat: onset+final.
    assert ctx["phonotactic_position_counts"] == {
        "onset": 2, "intervocalic": 1, "coda": 1, "final": 1, "other": 1,
    }
    assert ctx["consonant_token_count"] == 6


def test_tone_inventory_per_language(tmp_path):
    pure = dp.tone_inventory_counts("ta˥˧")
    assert pure["counts"] == {"˥": 1, "˧": 1}
    assert pure["markers"][0]["name"] == "tone_level_5"
    assert pure["markers"][0]["kind"] == "tone_letter"
    assert pure["markers"][0]["level"] == 5

    pool = write_pool(
        tmp_path,
        "tones.jsonl",
        [
            {"ipa": "ta˥˧", "language": "vi"},
            {"ipa": "ká", "language": "yo"},  # combining acute = tone_high
            {"ipa": "kata", "language": "en"},
        ],
    )
    profile = load_profile(pool)
    ctx = profile["context_coverage"]
    assert ctx["tone_inventory"]["pooled"]["counts"] == {"˥": 1, "˧": 1, "́": 1}
    assert ctx["tone_inventory"]["pooled"]["total_marker_count"] == 3
    by_lang = ctx["tone_inventory"]["by_language"]
    assert by_lang["vi"]["counts"] == {"˥": 1, "˧": 1}
    assert by_lang["en"]["counts"] == {}
    assert by_lang["en"]["distinct_marker_count"] == 0
    yo_marker = by_lang["yo"]["markers"][0]
    assert yo_marker["character"] == "́"
    assert yo_marker["name"] == "tone_high"
    assert yo_marker["kind"] == "combining_tone_mark"
    assert yo_marker["levels"] == [5]
    # Also reachable per language through phonetic_inventory.
    assert profile["phonetic_inventory"]["languages"]["vi"]["tone_inventory"]["counts"] == {
        "˥": 1, "˧": 1,
    }
    assert profile["phonetic_inventory"]["context_coverage"] is ctx
    assert ctx["by_language"]["vi"]["tone_inventory"]["counts"] == {"˥": 1, "˧": 1}
    info = dp.tone_marker_info()
    assert info["˩"]["level"] == 1
    assert info["̀"]["name"] == "tone_low"


def test_context_coverage_in_profile_per_language(tmp_path):
    pool = write_pool(
        tmp_path,
        "ctx2.jsonl",
        [
            {"ipa": "kata", "language": "en"},
            {"ipa": "pito", "language": "fr"},
        ],
    )
    profile = load_profile(pool)
    ctx = profile["context_coverage"]
    assert ctx["pooled"]["consonant_token_count"] == 4
    assert ctx["pooled"]["prev_vowel_context_counts"] == {
        "close/front": 1, "none": 2, "open/front": 1,
    }
    assert ctx["by_language"]["fr"]["next_vowel_context_counts"] == {
        "close/front": 1, "close_mid/back": 1,
    }
    en = profile["phonetic_inventory"]["languages"]["en"]
    assert en["context_coverage"]["phonotactic_position_counts"]["onset"] == 1
    assert en["tone_inventory"]["counts"] == {}
    # Additive only: pre-existing keys are untouched.
    assert profile["phonetic_inventory"]["biphones"]["distinct_count"] == 6
    assert profile["gap_vs_base"] is None
    assert profile["cumulative_scenarios"] is None
    assert profile["trait_diagnosis"] is None


# ---------------------------------------------------------------- diagnose trait

def _diagnose_fixture(tmp_path):
    return write_pool(
        tmp_path,
        "diag.jsonl",
        [
            {"ipa": "tˤa dˤa", "language": "ar"},
            {"ipa": "↹ˤa", "language": "zz"},  # unknown symbol carrying ˤ
            {"ipa": "kata", "language": "en"},
        ],
    )


def test_diagnose_trait_layers(tmp_path):
    pool = _diagnose_fixture(tmp_path)
    diag = dp.diagnose_trait_in_pool(pool, "ˤ")
    assert diag["trait"] == "ˤ"
    assert diag["scope"] == "manifest_only"
    assert "cannot see" in diag["caveat"]
    assert "G2P" in diag["caveat"]
    pooled = diag["pooled"]
    assert pooled["rows_with_ipa_and_language"] == 3
    assert pooled["raw_substring_occurrences"] == 3
    assert pooled["raw_character_occurrences"] == 3
    assert pooled["after_stress_strip_substring_occurrences"] == 3
    assert pooled["tokens_containing_trait_in_segment_key"] == 3
    assert pooled["tokens_matching_trait"] == 3
    assert pooled["tokens_surviving_as_base"] == 2
    assert pooled["tokens_unknown"] == 1
    assert pooled["tokens_non_base_other"] == 0
    assert pooled["modifier_character_tokens"] == 2
    assert pooled["summary"]["survives_as_base"] is True
    assert pooled["summary"]["present_in_raw_manifest_ipa"] is True
    by_key = {e["segment_key"]: e for e in pooled["matching_segment_keys"]}
    assert by_key["tˤ"] == {
        "segment_key": "tˤ", "count": 1,
        "surviving_as_base_count": 1, "unknown_count": 0,
    }
    assert by_key["↹ˤ"]["unknown_count"] == 1
    # Per language.
    assert diag["by_language"]["ar"]["tokens_surviving_as_base"] == 2
    assert diag["by_language"]["ar"]["tokens_unknown"] == 0
    assert diag["by_language"]["zz"]["tokens_surviving_as_base"] == 0
    assert diag["by_language"]["zz"]["tokens_unknown"] == 1
    assert diag["by_language"]["zz"]["summary"]["appears_only_as_unknown"] is True
    assert diag["by_language"]["en"]["raw_substring_occurrences"] == 0
    assert diag["by_language"]["en"]["tokens_matching_trait"] == 0

    # A base-letter trait and a modifier-name trait take the same layers.
    q_diag = dp.diagnose_trait_in_pool(pool, "q")
    assert q_diag["pooled"]["raw_substring_occurrences"] == 0
    assert q_diag["pooled"]["tokens_surviving_as_base"] == 0
    assert q_diag["pooled"]["summary"]["present_in_manifest_layers"] is False
    name_diag = dp.diagnose_trait_in_pool(pool, "pharyngealized")
    assert name_diag["pooled"]["raw_substring_occurrences"] == 0
    assert name_diag["pooled"]["raw_character_occurrences"] == 0
    assert name_diag["pooled"]["modifier_name_tokens"] == 2
    assert name_diag["pooled"]["tokens_surviving_as_base"] == 2
    assert name_diag["pooled"]["summary"]["present_in_raw_manifest_ipa"] is False
    assert name_diag["pooled"]["summary"]["present_in_manifest_layers"] is True

    # Integrated into the profile; invalid traits fail closed.
    profile = load_profile(pool, diagnose_trait="ˤ")
    assert profile["trait_diagnosis"] == diag
    with pytest.raises(ValueError):
        dp.diagnose_trait_in_pool(pool, "  ")
    with pytest.raises(ValueError):
        dp.diagnose_trait_in_pool(pool, "a b")
    with pytest.raises(ValueError):
        load_profile(pool, diagnose_trait="")


# ---------------------------------------------------------------- markdown / CLI additions

def test_markdown_sections_context_scenarios_and_diagnosis(tmp_path):
    base, pool1, pool2 = _scenario_fixture(tmp_path)
    pool = write_pool(
        tmp_path,
        "md.jsonl",
        [{"ipa": "tˤa kata˥", "language": "ar", "filename": "md.wav"}],
    )
    profile = load_profile(
        pool, base, scenarios=[pool1, pool2], diagnose_trait="ˤ",
        exposure_steps=10, batch_size=10, donor_share=1.0,
    )
    md = dp.render_markdown(profile)
    for needle in [
        "## Coverage layers",
        "Theoretically representable",
        "Annotated in this pool",
        "Expected exposure",
        "EXPECTED exposure under uniform sampling",
        "Demonstrated competence",
        "not_measured_by_this_tool",
        "Cumulative scenarios across the annotated layer",
        "final cumulative gains are 2 new segments",
        "## Cumulative scenarios",
        "New segments vs original base",
        "Duplicate filenames dropped (cum.)",
        "## Context coverage",
        "Vowel contexts for consonant tokens (pooled)",
        "Phonotactic positions (consonant tokens, pooled)",
        "| onset |",
        "## Why-absent diagnostics",
        "cannot see G2P",
        "Tokens surviving as base",
        "Tone inventory",
    ]:
        assert needle in md, needle
    assert "## Tone inventory" in md or "### Tone inventory" in md

    # Without scenarios/trait the sections are still present, honestly empty.
    plain_md = dp.render_markdown(load_profile(pool))
    assert "## Cumulative scenarios" in plain_md
    assert "No cumulative scenarios supplied" in plain_md
    assert "## Context coverage" in plain_md
    assert "## Why-absent diagnostics" in plain_md
    assert "No trait diagnosis requested" in plain_md


def test_cli_scenarios_mode_and_comma_base(tmp_path, capsys):
    base, pool1, pool2 = _scenario_fixture(tmp_path)
    out_json = tmp_path / "scenario-card.json"
    assert dp.main(
        [
            "--scenarios", str(base), str(pool1), str(pool2),
            "--diagnose-trait", "ˤ",
            "--out-json", str(out_json),
        ]
    ) == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    # Main card profiles the last scenario pool against the base pool.
    assert loaded["pool_path"] == str(pool2)
    assert loaded["base_pool_path"] == str(base)
    block = loaded["cumulative_scenarios"]
    assert [s["stage"] for s in block["stages"]] == [0, 1, 2]
    assert block["stages"][2]["incremental_new_segments"] == []
    assert loaded["trait_diagnosis"]["trait"] == "ˤ"
    assert loaded["trait_diagnosis"]["scope"] == "manifest_only"

    # --scenarios with a positional pool is rejected.
    with pytest.raises(SystemExit):
        dp.main([str(pool2), "--scenarios", str(base), str(pool1)])

    # Comma-separated --base merges BASE,POOL1,... in order after the base.
    out2 = tmp_path / "comma-card.json"
    assert dp.main(
        [
            str(pool2),
            "--base", f"{base},{pool1}",
            "--out-json", str(out2),
        ]
    ) == 0
    loaded2 = json.loads(out2.read_text(encoding="utf-8"))
    assert loaded2["base_pool_path"] == str(base)
    assert [s["stage"] for s in loaded2["cumulative_scenarios"]["stages"]] == [0, 1]
    assert loaded2["cumulative_scenarios"]["stages"][1]["added_pool_path"] == str(pool1)

    # Invalid trait fails closed with exit code 2 via the ValueError path.
    assert dp.main([str(pool2), "--diagnose-trait", " "]) == 2
    capsys.readouterr()

