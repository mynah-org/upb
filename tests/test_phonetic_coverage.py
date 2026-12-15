"""Pure tests for experiments/prosody/phonetic_coverage.py (synthetic fixtures only).

No torch, no model loads, no worker/network: the tool uses only stdlib plus
upbn.phonetics_v2 / upbn.schema_v3.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments" / "prosody" / "phonetic_coverage.py"
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("phonetic_coverage", SCRIPT)
pc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pc  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(pc)


def write_pool(tmp_path, name, rows):
    """rows: dicts (JSON-encoded) or raw strings (written verbatim)."""
    path = tmp_path / name
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_imports_without_torch():
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import importlib.util; "
        "s = importlib.util.spec_from_file_location('pc', %r); "
        "m = importlib.util.module_from_spec(s); sys.modules['pc'] = m; s.loader.exec_module(m); "
        "print('torch' in sys.modules)"
    ) % (str(ROOT), str(SCRIPT))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_segment_inventory_speakers_and_durations(tmp_path):
    pool = write_pool(
        tmp_path,
        "en.jsonl",
        [
            {"ipa": "ˈkata", "language": "en", "speaker": "s1", "duration": 1.0},
            {"ipa": "gata pola", "language": "en", "speaker": "s1", "duration": 2.0},
            {"ipa": "kata", "language": "en", "speaker": "s2", "duration": 3.0},
            {"ipa": "kata", "language": "en", "duration": 4.0},
        ],
    )
    summary = pc.analyze_pool(pool).summary()
    assert summary["rows_total"] == summary["rows_used"] == 4
    assert summary["rows_skipped"] == 0
    en = summary["languages"]["en"]
    # ASCII g canonicalizes to ɡ; stress stripped: ˈk inventory key is "k".
    assert en["segment_counts"] == {"k": 3, "a": 9, "t": 4, "ɡ": 1, "p": 1, "o": 1, "l": 1}
    assert "ˈk" not in en["segment_counts"]
    assert en["segment_inventory"] == sorted(en["segment_counts"])
    assert en["base_segments"] == ["a", "k", "l", "o", "p", "t", "ɡ"]
    assert en["base_segment_count"] == 7
    assert en["token_count"] == 20
    assert en["speaker_count"] == 2
    assert en["rows_with_speaker"] == 3
    assert en["rows_without_speaker"] == 1
    dur = en["duration"]
    assert dur["count"] == 4
    assert dur["total"] == 10.0
    assert dur["mean"] == 2.5
    assert dur["p25"] == 1.75
    assert dur["p50"] == 2.5
    assert dur["p75"] == 3.25
    assert dur["min"] == 1.0 and dur["max"] == 4.0
    assert summary["pooled"]["segment_counts"] == en["segment_counts"]


def test_no_duration_or_speaker_fields(tmp_path):
    pool = write_pool(tmp_path, "bare.jsonl", [{"ipa": "kata", "language": "fr"}])
    en = pc.analyze_pool(pool).summary()["languages"]["fr"]
    assert en["duration"] is None
    assert en["speaker_count"] == 0
    assert en["base_modifier_combos"] == []
    assert en["modifier_hosts"] == {}


def test_per_language_separation_and_pooled_speaker_union(tmp_path):
    pool = write_pool(
        tmp_path,
        "multi.jsonl",
        [
            {"ipa": "tˤa", "language": "ar", "speaker": "shared", "duration": 1.0},
            {"ipa": "tˤa dˤa", "language": "kab", "speaker": "shared", "duration": 9.0},
        ],
    )
    summary = pc.analyze_pool(pool).summary()
    ar_phar = summary["languages"]["ar"]["modifier_hosts"]["pharyngealized"]
    assert ar_phar["hosts"] == ["t"] and ar_phar["host_count"] == 1
    pooled_phar = summary["pooled"]["modifier_hosts"]["pharyngealized"]
    assert pooled_phar["hosts"] == ["d", "t"]
    assert pooled_phar["host_count"] == 2
    assert summary["pooled"]["speaker_count"] == 1  # same speaker in both languages
    assert summary["languages"]["kab"]["duration"]["p50"] == 9.0


def test_modifier_host_counting_names_characters_and_combining(tmp_path):
    pool = write_pool(
        tmp_path,
        "mods.jsonl",
        [
            {"ipa": "tˤa sˤa kˤa", "language": "ar"},
            {"ipa": "tˁa", "language": "ar"},  # second glyph, same modifier name
            {"ipa": "pʰa", "language": "ar"},
            {"ipa": "ãː t̪ʰa", "language": "ar"},  # combining nasalized + long; dental + aspirated
        ],
    )
    ar = pc.analyze_pool(pool).summary()["languages"]["ar"]
    phar = ar["modifier_hosts"]["pharyngealized"]
    assert phar["hosts"] == ["k", "s", "t"]
    assert phar["host_count"] == 3  # the >=3-hosts basis criterion is readable here
    assert phar["characters"] == ["ˁ", "ˤ"]
    assert phar["tokens"] == 4
    by_char = ar["modifier_hosts_by_character"]
    assert by_char["ˤ"]["hosts"] == ["k", "s", "t"]
    assert by_char["ˤ"]["modifier"] == "pharyngealized"
    assert by_char["ˁ"]["hosts"] == ["t"]
    assert ar["modifier_hosts"]["aspirated"]["hosts"] == ["p", "t"]
    assert ar["modifier_hosts"]["nasalized"]["hosts"] == ["a"]
    assert by_char["̃"]["modifier"] == "nasalized"  # combining tilde, by character
    assert ar["modifier_hosts"]["long"]["hosts"] == ["a"]
    assert ar["modifier_hosts"]["dental_diacritic"]["hosts"] == ["t"]
    combos = {tuple(c) for c in ar["base_modifier_combos"]}
    assert ("t", "pharyngealized") in combos
    assert ("a", "long") in combos and ("a", "nasalized") in combos
    assert ("t", "dental_diacritic") in combos and ("t", "aspirated") in combos
    assert ar["base_modifier_combo_count"] == len(combos)


def test_click_nasal_prefix_modifier_is_context_dependent(tmp_path):
    pool = write_pool(
        tmp_path,
        "clicks.jsonl",
        [{"ipa": "ᵑǀa ᵑɡa", "language": "xh"}],
    )
    xh = pc.analyze_pool(pool).summary()["languages"]["xh"]
    assert xh["modifier_hosts"]["click_nasal"]["hosts"] == ["ǀ"]
    assert xh["modifier_hosts"]["prenasalized"]["hosts"] == ["ɡ"]
    nasal_char = xh["modifier_hosts_by_character"]["ᵑ"]
    assert nasal_char["hosts"] == ["ǀ", "ɡ"]  # codepoint-sorted
    assert nasal_char["modifiers"] == ["click_nasal", "prenasalized"]
    assert nasal_char["modifier"] is None  # one glyph, two context-dependent names


def test_tied_token_is_one_base_segment(tmp_path):
    pool = write_pool(tmp_path, "aff.jsonl", [{"ipa": "t͡ʃa", "language": "en"}])
    en = pc.analyze_pool(pool).summary()["languages"]["en"]
    assert en["segment_counts"] == {"t͡ʃ": 1, "a": 1}
    assert en["base_segments"] == ["a", "t͡ʃ"]


def test_skipped_row_accounting_never_crashes(tmp_path):
    pool = write_pool(
        tmp_path,
        "bad.jsonl",
        [
            "",  # blank line: ignored, counted separately
            {"ipa": "kata", "language": "en", "duration": "soon", "speaker": 7},
            "{not json",
            '["not", "an", "object"]',
            {"language": "en"},  # missing_ipa
            {"ipa": 123, "language": "en"},  # ipa_not_string
            {"ipa": "   ", "language": "en"},  # empty_ipa
            {"ipa": "kata"},  # missing_language
            {"ipa": "kata", "language": ""},  # missing_language
            {"ipa": "…", "language": "en"},  # no_phonetic_segments
            {"ipa": "ka☃", "language": "en"},  # unknown symbol: row kept, counted
        ],
    )
    summary = pc.analyze_pool(pool).summary()
    assert summary["blank_lines"] == 1
    assert summary["rows_total"] == 10
    assert summary["rows_used"] == 2
    assert summary["rows_skipped"] == 8
    assert summary["skipped_reasons"] == {
        "empty_ipa": 1,
        "invalid_json": 1,
        "ipa_not_string": 1,
        "missing_ipa": 1,
        "missing_language": 2,
        "no_phonetic_segments": 1,
        "row_not_object": 1,
    }
    assert summary["skipped_examples"][0] == {"line": 3, "reason": "invalid_json"}
    en = summary["languages"]["en"]
    # Bad duration / int speaker on a kept row: counted, not fatal.
    assert en["invalid_duration_rows"] == 1
    assert en["duration"] is None
    assert en["speaker_count"] == 1  # int speaker 7 -> "7"
    assert en["unknown_characters"] == ["☃"]
    assert en["unknown_token_count"] == 1
    assert en["base_segments"] == ["a", "k", "t"]


def test_stress_only_token_has_no_inventory_key(tmp_path):
    pool = write_pool(tmp_path, "stress.jsonl", [{"ipa": "a ˈ", "language": "en"}])
    en = pc.analyze_pool(pool).summary()["languages"]["en"]
    assert en["token_count"] == 2  # segmented tokens, incl. the stress-only one
    assert en["segment_counts"] == {"a": 1}  # stress strips to "", not a segment
    assert en["base_segments"] == ["a"]


def test_empty_pool(tmp_path):
    pool = write_pool(tmp_path, "empty.jsonl", [])
    summary = pc.analyze_pool(pool).summary()
    assert summary["rows_total"] == summary["rows_used"] == 0
    assert summary["languages"] == {}
    assert summary["pooled"]["base_segments"] == []
    assert summary["pooled"]["duration"] is None


def test_greedy_marginal_gain_ordering(tmp_path):
    base = write_pool(tmp_path, "base.jsonl", [{"ipa": "kata", "language": "en"}])
    duplicate = write_pool(
        tmp_path, "dup.jsonl", [{"ipa": "kata", "language": "fr"}]
    )
    new_base = write_pool(tmp_path, "newbase.jsonl", [{"ipa": "pata", "language": "it"}])
    new_combo = write_pool(
        tmp_path, "newcombo.jsonl", [{"ipa": "tˤa ʃa", "language": "ar"}]
    )
    # Input order puts the duplicate first: greedy order must not follow it.
    result = pc.greedy_marginal_gain(base, [duplicate, new_base, new_combo])

    assert result["mode"] == "greedy"
    assert result["base"]["base_segment_count"] == 3  # k, a, t
    assert result["selected_order"] == [
        str(new_combo),
        str(new_base),
        str(duplicate),
    ]
    round1 = result["rounds"][0]
    # New-combo pool adds base ʃ and combo (t, pharyngealized): beats
    # new-base pool (base p, no combo) on the second criterion.
    assert round1["selected"] == str(new_combo)
    assert round1["gain"] == {
        "new_base_segments": 1,
        "new_base_modifier_combos": 1,
        "new_modifier_character_hosts": 1,
    }
    assert round1["new_base_segments"] == ["ʃ"]
    assert round1["new_base_modifier_combos"] == [["t", "pharyngealized"]]
    assert round1["new_modifier_character_hosts"] == [["ˤ", "t"]]
    assert round1["cumulative"] == {
        "base_segments": 4,
        "base_modifier_combos": 1,
        "modifier_character_hosts": 1,
    }
    # Full gain table per round, winner first.
    assert [row["pool"] for row in round1["gain_table"]] == [
        str(new_combo),
        str(new_base),
        str(duplicate),
    ]
    assert round1["gain_table"][0]["selected"] is True
    assert round1["gain_table"][1]["new_base_segments"] == 1
    assert round1["gain_table"][1]["new_base_modifier_combos"] == 0
    assert round1["gain_table"][2] == {
        "pool": str(duplicate),
        "pool_index": 0,
        "rank": 3,
        "selected": False,
        "new_base_segments": 0,
        "new_base_modifier_combos": 0,
        "new_modifier_character_hosts": 0,
    }
    # Duplicate pool, ranked last, gains nothing in its round.
    last = result["rounds"][-1]
    assert last["selected"] == str(duplicate)
    assert last["gain"] == {
        "new_base_segments": 0,
        "new_base_modifier_combos": 0,
        "new_modifier_character_hosts": 0,
    }
    assert result["final_cumulative"] == {
        "base_segments": 5,  # k a t ʃ p
        "base_modifier_combos": 1,
        "modifier_character_hosts": 1,
    }


def test_greedy_character_host_gain_distinct_from_name_combo(tmp_path):
    # ˁ is a new glyph for pharyngealized on a known host/base: no new base,
    # no new (base, name) combo, but one new (character, host) pair.
    base = write_pool(tmp_path, "base2.jsonl", [{"ipa": "tˤa", "language": "ar"}])
    cand = write_pool(tmp_path, "glyph.jsonl", [{"ipa": "tˁa", "language": "ar"}])
    result = pc.greedy_marginal_gain(base, [cand])
    assert result["rounds"][0]["gain"] == {
        "new_base_segments": 0,
        "new_base_modifier_combos": 0,
        "new_modifier_character_hosts": 1,
    }
    assert result["rounds"][0]["new_modifier_character_hosts"] == [["ˁ", "t"]]


def test_greedy_tie_break_is_label_then_input_order(tmp_path):
    base = write_pool(tmp_path, "base3.jsonl", [{"ipa": "kata", "language": "en"}])
    zzz = write_pool(tmp_path, "zzz_dup.jsonl", [{"ipa": "kata", "language": "fr"}])
    aaa = write_pool(tmp_path, "aaa_dup.jsonl", [{"ipa": "kata", "language": "fr"}])
    result = pc.greedy_marginal_gain(base, [zzz, aaa])  # input order reversed
    assert result["selected_order"] == [str(aaa), str(zzz)]


def test_stressed_variant_is_not_a_gain(tmp_path):
    base = write_pool(tmp_path, "base4.jsonl", [{"ipa": "kata", "language": "en"}])
    cand = write_pool(tmp_path, "stressed.jsonl", [{"ipa": "ˈkata", "language": "fr"}])
    result = pc.greedy_marginal_gain(base, [cand])
    assert result["rounds"][0]["gain"] == {
        "new_base_segments": 0,
        "new_base_modifier_combos": 0,
        "new_modifier_character_hosts": 0,
    }


def test_cli_summary_json_shape(tmp_path, capsys):
    pool = write_pool(
        tmp_path, "cli.jsonl", [{"ipa": "tˤa", "language": "ar", "speaker": "s", "duration": 1.5}]
    )
    assert pc.main([str(pool)]) == 0
    out = capsys.readouterr().out
    result = json.loads(out)
    assert result["schema"] == "upb-phonetic-coverage/1"
    assert result["segmenter"] == {
        "canonicalize_ascii_g": True,
        "feature_version": 2,
        "keep_punctuation": True,
        "sequential_modifiers": [],
        "stress": "attach",
    }
    assert list(result) == sorted(result)  # sorted keys
    assert len(result["pools"]) == 1
    pool_summary = result["pools"][0]
    assert pool_summary["pool"] == str(pool)
    assert set(pool_summary) >= {"languages", "pooled", "rows_used", "skipped_reasons"}
    ar = pool_summary["languages"]["ar"]
    assert ar["modifier_hosts"]["pharyngealized"]["hosts"] == ["t"]
    assert ar["duration"]["p50"] == 1.5


def test_cli_greedy_json_shape(tmp_path, capsys):
    base = write_pool(tmp_path, "cbase.jsonl", [{"ipa": "kata", "language": "en"}])
    cand = write_pool(tmp_path, "ccand.jsonl", [{"ipa": "ʃa", "language": "fr"}])
    assert pc.main(["--base", str(base), "--candidates", str(cand)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "greedy"
    assert result["selected_order"] == [str(cand)]
    assert result["rounds"][0]["new_base_segments"] == ["ʃ"]


def test_cli_rejects_mismatched_greedy_flags(tmp_path):
    pool = write_pool(tmp_path, "x.jsonl", [{"ipa": "ka", "language": "en"}])
    with pytest.raises(SystemExit):
        pc.main(["--candidates", str(pool)])
    with pytest.raises(SystemExit):
        pc.main([])
    with pytest.raises(SystemExit):
        pc.main([str(pool), "--base", str(pool), "--candidates", str(pool)])


def test_cli_missing_file_returns_2(tmp_path, capsys):
    assert pc.main([str(tmp_path / "nope.jsonl")]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_script_invocation_from_other_cwd(tmp_path):
    pool = write_pool(tmp_path, "script.jsonl", [{"ipa": "kata", "language": "en"}])
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(pool)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout)
    assert result["pools"][0]["rows_used"] == 1
