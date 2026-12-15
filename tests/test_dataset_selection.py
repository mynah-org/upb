"""Pure tests for experiments/prosody/dataset_selection.py (synthetic fixtures).

No torch, no model loads, no worker/network: the tool uses stdlib plus the
sibling phonetic_coverage tool (stdlib + upbn.phonetics_v2 / upbn.schema_v3)
and numpy for the small mpi_lite matrices.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments" / "prosody" / "dataset_selection.py"
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("dataset_selection", SCRIPT)
ds = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ds  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(ds)


def write_pool(tmp_path, name, rows):
    path = tmp_path / name
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def filenames(rows):
    return [r.filename for r in rows]


def by_filename(loaded):
    return {r.filename: r for r in loaded.rows}


def stats_of(selected, loaded, strategy=None):
    return ds.summarize_selection(
        selected, pool_rows=loaded.eligible_rows, strategy=strategy
    )


def test_imports_without_torch():
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import importlib.util; "
        "s = importlib.util.spec_from_file_location('ds', %r); "
        "m = importlib.util.module_from_spec(s); sys.modules['ds'] = m; "
        "s.loader.exec_module(m); print('torch' in sys.modules)"
    ) % (str(ROOT), str(SCRIPT))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------- loading

def test_load_precomputes_stress_stripped_structure_and_default_charges(tmp_path):
    pool = write_pool(
        tmp_path,
        "load.jsonl",
        [
            {"ipa": "ˈtˤa", "language": "ar", "speaker": "s1",
             "duration": 60, "filename": "a.wav"},
            {"ipa": "ta", "language": "ar", "duration": "soon",
             "filename": "b.wav"},  # invalid duration -> default charge
            {"ipa": "sa", "language": "ar", "filename": "c.wav"},  # missing -> default
            "{not json",
            {"ipa": "…", "language": "ar"},
        ],
    )
    loaded = ds.load_pool(pool, default_duration_seconds=120)
    assert loaded.rows_total == 5
    assert loaded.rows_skipped == 2
    assert loaded.skipped_reasons == {"invalid_json": 1, "no_phonetic_segments": 1}
    a, b, c = loaded.rows
    # Stress stripped; (base, modifier) combo/host structure precomputed.
    assert a.segments == ("tˤ", "a")
    assert a.bases == ("t", "a")
    assert a.base_segments == frozenset({"t", "a"})
    assert a.plain_bases == frozenset({"a"})
    assert a.combos == frozenset({("t", "pharyngealized")})
    assert a.modifier_hosts == frozenset({("pharyngealized", "t")})
    assert a.char_hosts == frozenset({("ˤ", "t")})
    assert a.combo_tokens == (("t", "pharyngealized"),)
    assert a.speaker == "s1"
    assert a.cost_seconds == 60.0 and a.cost_minutes == 1.0
    # Invalid and missing durations are charged the 120 s default (2 min).
    assert b.duration_seconds is None and b.duration_invalid is True
    assert b.cost_minutes == 2.0 and b.charged_default_duration
    assert c.duration_seconds is None and c.duration_invalid is False
    assert c.cost_minutes == 2.0 and c.charged_default_duration
    # Contrast scores on this eligible pool: tˤ pairs with plain t and vice versa.
    assert [r.contrast_score for r in loaded.rows] == [1, 1, 0]
    assert ds.compute_contrast_scores(loaded.eligible_rows) == {0: 1, 1: 1, 2: 0}


def test_load_synthesizes_filename_and_rejects_bad_default(tmp_path):
    pool = write_pool(tmp_path, "nofile.jsonl", [{"ipa": "kata", "language": "en"}])
    loaded = ds.load_pool(pool)
    assert loaded.rows[0].filename == "row_000001"
    with pytest.raises(ValueError):
        ds.load_pool(pool, default_duration_seconds=-1)
    with pytest.raises(ValueError):
        ds.load_pool(pool, default_duration_seconds="soon")


def test_missing_and_invalid_duration_selection_totals(tmp_path):
    pool = write_pool(
        tmp_path,
        "dur.jsonl",
        [
            {"ipa": "ta", "language": "en", "duration": 60, "filename": "a.wav"},
            {"ipa": "sa", "language": "en", "filename": "b.wav"},
            {"ipa": "ka", "language": "en", "duration": "soon", "filename": "c.wav"},
        ],
    )
    selected, report = ds.run_selection(
        pool, strategy="coverage_greedy", max_minutes=5,
        default_duration_seconds=120,
    )
    assert filenames(selected) == ["a.wav", "b.wav", "c.wav"]
    stats = report["selected"]
    assert stats["total_minutes"] == 5.0  # 1 valid minute + 2 x 2 charged minutes
    assert stats["rows_charged_default_duration"] == 2
    assert stats["rows_with_invalid_duration"] == 1
    assert report["budget"]["default_duration_seconds"] == 120.0
    assert report["pool_stats"]["rows_charged_default_duration"] == 2


# --------------------------------------------------------------------- budgets

def _budget_pool(tmp_path):
    rows = [
        {"ipa": "tˤpa", "language": "ar", "speaker": "s1", "duration": 60, "filename": "a.wav"},
        {"ipa": "sˤka", "language": "ar", "speaker": "s1", "duration": 60, "filename": "b.wav"},
        {"ipa": "kˤʃa", "language": "ar", "speaker": "s2", "duration": 60, "filename": "c.wav"},
        {"ipa": "pˤθa", "language": "ar", "speaker": "s2", "duration": 60, "filename": "d.wav"},
        {"ipa": "tˤma", "language": "ar", "speaker": "s3", "duration": 60, "filename": "e.wav"},
        {"ipa": "sˤna", "language": "ar", "speaker": "s3", "duration": 60, "filename": "f.wav"},
    ]
    return ds.load_pool(write_pool(tmp_path, "budget.jsonl", rows))


@pytest.mark.parametrize("strategy", ds.STRATEGIES)
def test_each_strategy_respects_all_budgets(tmp_path, strategy):
    loaded = _budget_pool(tmp_path)
    selected = ds.select_rows(
        loaded, strategy, max_minutes=10, max_rows=2, max_per_speaker=1, seed=0
    )
    assert len(selected) == 2
    assert len({r.filename for r in selected}) == 2
    assert sum(r.cost_minutes for r in selected) <= 10
    assert max(Counter(r.speaker for r in selected).values()) <= 1
    # Minutes-only budget: 2.5 min admits at most two of the 1-minute rows.
    selected = ds.select_rows(loaded, strategy, max_minutes=2.5, seed=0)
    assert 0 < len(selected) <= 2
    assert sum(r.cost_minutes for r in selected) <= 2.5


def test_zero_budget_and_invalid_budgets(tmp_path):
    loaded = _budget_pool(tmp_path)
    for strategy in ds.STRATEGIES:
        assert ds.select_rows(loaded, strategy, max_minutes=0) == []
        assert ds.select_rows(loaded, strategy, max_rows=0) == []
    with pytest.raises(ValueError):
        ds.select_rows(loaded, "coverage_greedy", max_minutes=-1)
    with pytest.raises(ValueError):
        ds.select_rows(loaded, "coverage_greedy", max_rows=-1)
    with pytest.raises(ValueError):
        ds.select_rows(loaded, "coverage_greedy", max_per_speaker=-1)
    with pytest.raises(ValueError):
        ds.select_rows(loaded, "no_such_strategy", max_minutes=1)


# ---------------------------------------------------------------- random_matched

def test_random_matched_hash_order_and_determinism(tmp_path):
    rows = [
        {"ipa": "kata", "language": "en", "duration": 60, "filename": f"r{i}.wav"}
        for i in range(8)
    ]
    loaded = ds.load_pool(write_pool(tmp_path, "rand.jsonl", rows))
    first = ds.select_rows(loaded, "random_matched", max_minutes=100, seed=7)
    second = ds.select_rows(loaded, "random_matched", max_minutes=100, seed=7)
    assert filenames(first) == filenames(second)  # deterministic rerun
    assert {r.filename for r in first} == {r["filename"] for r in rows}
    # The documented key: sha256("<seed>\x00<filename>"), filename as tiebreak.
    expected = sorted(
        (r["filename"] for r in rows),
        key=lambda fn: (hashlib.sha256(f"7\x00{fn}".encode("utf-8")).hexdigest(), fn),
    )
    assert filenames(first) == expected


# --------------------------------------------------------------- coverage_greedy

def _rare_cluster_pool(tmp_path):
    rows = [
        {"ipa": "kata", "language": "en", "duration": 60,
         "filename": f"common{i:02d}.wav"}
        for i in range(8)
    ]
    rows += [
        {"ipa": "ʃaʒθ", "language": "en", "duration": 60, "filename": "rare1.wav"},
        {"ipa": "ðaxɣ", "language": "en", "duration": 60, "filename": "rare2.wav"},
    ]
    return ds.load_pool(write_pool(tmp_path, "rare.jsonl", rows))


def test_coverage_greedy_beats_random_on_clustered_rare_segments(tmp_path):
    loaded = _rare_cluster_pool(tmp_path)
    greedy = ds.select_rows(loaded, "coverage_greedy", max_minutes=2)
    # Rare segments cluster in two rows: greedy spends both minutes there.
    assert filenames(greedy) == ["rare1.wav", "rare2.wav"]
    greedy_stats = stats_of(greedy, loaded, "coverage_greedy")
    assert greedy_stats["base_segment_count"] == 7  # ʃ a ʒ θ ð x ɣ
    # Seed 1 (verified against the documented hash order): random spends
    # both minutes on redundant "kata" rows covering only k/a/t.
    random_sel = ds.select_rows(loaded, "random_matched", max_minutes=2, seed=1)
    assert filenames(random_sel) == ["common02.wav", "common03.wav"]
    random_stats = stats_of(random_sel, loaded, "random_matched")
    assert random_stats["base_segment_count"] == 3
    assert greedy_stats["base_segment_count"] > random_stats["base_segment_count"]


def test_coverage_greedy_scores_per_minute_not_raw_gain(tmp_path):
    pool = write_pool(
        tmp_path,
        "permin.jsonl",
        [
            {"ipa": "ʃaʒθ", "language": "en", "duration": 120, "filename": "a_long.wav"},
            {"ipa": "pa", "language": "en", "duration": 30, "filename": "b_short.wav"},
        ],
    )
    loaded = ds.load_pool(pool)
    selected = ds.select_rows(loaded, "coverage_greedy", max_minutes=3)
    # Long row: 4 new bases / 2 min = 2/min. Short row: 2 new bases / 0.5 min
    # = 4/min, so the short row wins despite half the raw gain.
    assert filenames(selected)[0] == "b_short.wav"
    assert filenames(selected) == ["b_short.wav", "a_long.wav"]


def test_coverage_greedy_tie_breaks_by_filename(tmp_path):
    pool = write_pool(
        tmp_path,
        "tie.jsonl",
        [
            {"ipa": "kata", "language": "en", "duration": 60, "filename": "z.wav"},
            {"ipa": "kata", "language": "en", "duration": 60, "filename": "a.wav"},
        ],
    )
    loaded = ds.load_pool(pool)
    selected = ds.select_rows(loaded, "coverage_greedy", max_minutes=1)
    assert filenames(selected) == ["a.wav"]


# ---------------------------------------------------------------- host_balanced

def test_host_balanced_maximin_round_robin(tmp_path):
    pool = write_pool(
        tmp_path,
        "host.jsonl",
        [
            {"ipa": "kʰˤa", "language": "ar", "duration": 60, "filename": "a_dual.wav"},
            {"ipa": "tˤa", "language": "ar", "duration": 60, "filename": "b_t.wav"},
            {"ipa": "sˤa", "language": "ar", "duration": 60, "filename": "c_s.wav"},
            {"ipa": "pʰa", "language": "ar", "duration": 60, "filename": "d_p.wav"},
            {"ipa": "ta", "language": "ar", "duration": 60, "filename": "e_plain.wav"},
        ],
    )
    loaded = ds.load_pool(pool)
    selected = ds.select_rows(loaded, "host_balanced", max_minutes=10)
    # Dual-modifier row first: it alone raises the minimum host count (both
    # modifiers 0 -> 1) in round one. Then the aspirated-minimal modifier is
    # served (d_p) before extra pharyngealized hosts (c_s).
    assert filenames(selected) == ["a_dual.wav", "b_t.wav", "d_p.wav", "c_s.wav"]
    stats = stats_of(selected, loaded, "host_balanced")
    assert stats["coverage"]["per_modifier_host_count"] == {
        "aspirated": 2,
        "pharyngealized": 3,
    }
    assert stats["min_host_count"] == 2
    assert stats["host_count"] == 5


def test_min_host_count_distinguishes_pool_universe_from_present(tmp_path):
    pool = write_pool(
        tmp_path,
        "minhost.jsonl",
        [
            {"ipa": "tˤa", "language": "ar", "duration": 60, "filename": "a.wav"},
            {"ipa": "pʰa", "language": "ar", "duration": 60, "filename": "b.wav"},
        ],
    )
    loaded = ds.load_pool(pool)
    only_t = stats_of([loaded.rows[0]], loaded)
    assert only_t["coverage"]["per_modifier_host_count"] == {
        "aspirated": 0,
        "pharyngealized": 1,
    }
    assert only_t["min_host_count"] == 0  # over the eligible-pool universe
    assert only_t["coverage"]["min_host_count_among_present_modifiers"] == 1


# ---------------------------------------------------------------- contrast_dense

def test_contrast_dense_picks_the_paired_rows(tmp_path):
    pool = write_pool(
        tmp_path,
        "contrast.jsonl",
        [
            {"ipa": "ta", "language": "ar", "duration": 60, "filename": "a_plain_t.wav"},
            {"ipa": "tˤa", "language": "ar", "duration": 60, "filename": "b_mod_t.wav"},
            {"ipa": "kˤa", "language": "ar", "duration": 60, "filename": "c_mod_k.wav"},
            {"ipa": "pa", "language": "ar", "duration": 60, "filename": "d_plain_p.wav"},
        ],
    )
    loaded = ds.load_pool(pool)
    assert ds.compute_contrast_scores(loaded.eligible_rows) == {0: 1, 1: 1, 2: 0, 3: 0}
    selected = ds.select_rows(loaded, "contrast_dense", max_minutes=2)
    assert filenames(selected) == ["a_plain_t.wav", "b_mod_t.wav"]
    # Even with budget to spare, zero-score rows are never taken.
    selected = ds.select_rows(loaded, "contrast_dense", max_minutes=10)
    assert filenames(selected) == ["a_plain_t.wav", "b_mod_t.wav"]


# ---------------------------------------------------------------------- mpi_lite

def _mpi_pool(tmp_path, durations=None):
    durations = durations or {}
    rows = [
        {"ipa": "tˤa", "language": "ar", "duration": durations.get("t", 60),
         "filename": "a_t.wav"},
        {"ipa": "dˤa", "language": "ar", "duration": durations.get("d", 60),
         "filename": "b_d.wav"},
        {"ipa": "ðˤa", "language": "ar", "duration": durations.get("eth", 60),
         "filename": "c_eth.wav"},
        {"ipa": "sˤa", "language": "ar", "duration": durations.get("s", 60),
         "filename": "d_s.wav"},
        {"ipa": "θˤa", "language": "ar", "duration": durations.get("theta", 60),
         "filename": "e_theta.wav"},
    ]
    return ds.load_pool(write_pool(tmp_path, "mpi.jsonl", rows))


def test_mpi_lite_picks_sibilant_host_over_collinear_third_host(tmp_path):
    loaded = _mpi_pool(tmp_path)
    selected = ds.select_rows(loaded, "mpi_lite", max_minutes=3)
    # b_d / c_eth tie on the first two rounds (equal axis norms; filename
    # order), then the sibilant host d_s beats the third collinear coronal
    # non-sibilant host a_t (tˤ) -- exactly the {tˤ, dˤ, ðˤ} confound from
    # the Neon mission review, where host count 3 still leaves the
    # sibilant axis unseen.
    assert filenames(selected) == ["b_d.wav", "c_eth.wav", "d_s.wav"]
    assert "a_t.wav" not in filenames(selected)
    assert "e_theta.wav" not in filenames(selected)


def test_mpi_lite_gain_after_three_collinear_hosts_prefers_orthogonal(tmp_path):
    loaded = _mpi_pool(tmp_path)
    rows = by_filename(loaded)
    collinear = [rows["a_t.wav"], rows["b_d.wav"], rows["c_eth.wav"]]
    sibilant_gain = ds.mpi_lite_gain_breakdown(collinear, rows["d_s.wav"])
    theta_gain = ds.mpi_lite_gain_breakdown(collinear, rows["e_theta.wav"])
    # Both candidates add one new pharyngealized combo (equal log-saturation
    # gain); the sibilant host wins purely on the logdet term, because it
    # adds the unseen `sibilant` axis while θˤ only re-uses dental/fricative.
    assert sibilant_gain["combo_saturation_gain"] == pytest.approx(
        theta_gain["combo_saturation_gain"]
    )
    assert sibilant_gain["logdet_gain"] > theta_gain["logdet_gain"]
    assert sibilant_gain["total_gain"] > theta_gain["total_gain"]
    assert ds.mpi_lite_gain(collinear, rows["d_s.wav"]) == pytest.approx(
        sibilant_gain["total_gain"]
    )
    sibilant_axis = ds.axis_names().index("sibilant")
    assert ds.base_axis_vector("s")[sibilant_axis] == 1.0
    for base in ("t", "d", "ð", "θ"):
        assert ds.base_axis_vector(base)[sibilant_axis] == 0.0


def test_mpi_lite_zero_gain_on_modifier_free_pool(tmp_path):
    pool = write_pool(
        tmp_path, "plain.jsonl",
        [{"ipa": "kata pola", "language": "en", "duration": 60, "filename": "a.wav"}],
    )
    loaded = ds.load_pool(pool)
    row = loaded.rows[0]
    assert ds.mpi_lite_gain([], row) == 0.0
    assert ds.select_rows(loaded, "mpi_lite", max_minutes=10) == []
    assert ds.select_rows(loaded, "contrast_dense", max_minutes=10) == []
    assert filenames(ds.select_rows(loaded, "coverage_greedy", max_minutes=10)) == ["a.wav"]
    assert filenames(ds.select_rows(loaded, "host_balanced", max_minutes=10)) == ["a.wav"]


# ---------------------------------------------------------------------- holdout

def test_holdout_combo_excludes_rows_from_eligibility(tmp_path):
    pool = write_pool(
        tmp_path,
        "hold.jsonl",
        [
            {"ipa": "tˤa", "language": "ar", "duration": 60, "filename": "a_mod_t.wav"},
            {"ipa": "ta", "language": "ar", "duration": 60, "filename": "b_plain_t.wav"},
            {"ipa": "sˤa", "language": "ar", "duration": 60, "filename": "c_mod_s.wav"},
        ],
    )
    loaded = ds.load_pool(pool, holdout_combos=["t|pharyngealized"])
    assert filenames(loaded.held_out_rows) == ["a_mod_t.wav"]
    assert filenames(loaded.eligible_rows) == ["b_plain_t.wav", "c_mod_s.wav"]
    # Contrast counterparts are computed on the eligible pool only: with the
    # tˤ row held out, plain t no longer has a modified counterpart.
    assert by_filename(loaded)["b_plain_t.wav"].contrast_score == 0
    for strategy in ds.STRATEGIES:
        selected = ds.select_rows(loaded, strategy, max_minutes=10, seed=0)
        assert "a_mod_t.wav" not in filenames(selected)
    # The unambiguous glyph form translates to the modifier name.
    glyph_loaded = ds.load_pool(pool, holdout_combos=["t|ˤ"])
    assert filenames(glyph_loaded.eligible_rows) == filenames(loaded.eligible_rows)
    # Report records the split.
    _sel, report = ds.run_selection(
        pool, strategy="random_matched", max_minutes=10,
        holdout_combos=[("t", "pharyngealized")],
    )
    assert report["holdout_combos"] == [["t", "pharyngealized"]]
    assert report["pool_stats"]["held_out_filenames"] == ["a_mod_t.wav"]
    assert report["pool_stats"]["held_out_row_count"] == 1


def test_parse_holdout_combo_validation():
    assert ds.parse_holdout_combo("t|pharyngealized") == ("t", "pharyngealized")
    assert ds.parse_holdout_combo(("t", "pharyngealized")) == ("t", "pharyngealized")
    for bad in ["t", "t|", "|pharyngealized", "a|b|c", 42, ("t",)]:
        with pytest.raises(ValueError):
            ds.parse_holdout_combo(bad)


# ------------------------------------------------------------------------- stats

def test_empty_pool_and_zero_gain_selection(tmp_path):
    pool = write_pool(tmp_path, "empty.jsonl", [])
    loaded = ds.load_pool(pool)
    assert loaded.rows_used == 0 and loaded.eligible_rows == []
    for strategy in ds.STRATEGIES:
        assert ds.select_rows(loaded, strategy, max_minutes=10) == []
    stats = ds.summarize_selection([], pool_rows=loaded.eligible_rows)
    assert stats["row_count"] == 0
    assert stats["total_minutes"] == 0.0
    assert stats["min_host_count"] is None
    assert stats["coverage"]["per_modifier_host_count"] == {}


def test_compare_strategies_same_budget_dict(tmp_path):
    loaded = _budget_pool(tmp_path)
    comparison = ds.compare_strategies(
        loaded, max_minutes=2, max_rows=2, max_per_speaker=1, seed=0
    )
    assert set(comparison) == set(ds.STRATEGIES)
    for stats in comparison.values():
        assert stats["row_count"] <= 2
        assert stats["total_minutes"] <= 2


# --------------------------------------------------------------------------- CLI

def _cli_pool(tmp_path):
    return write_pool(
        tmp_path,
        "cli.jsonl",
        [
            {"ipa": "tˤa", "language": "ar", "speaker": "s1", "duration": 60,
             "filename": "a_t.wav"},
            {"ipa": "ta", "language": "ar", "speaker": "s2", "duration": 60,
             "filename": "b_t.wav"},
            {"ipa": "sˤa", "language": "ar", "speaker": "s1", "duration": 60,
             "filename": "c_s.wav"},
            {"ipa": "kata", "language": "en", "speaker": "s3", "duration": 60,
             "filename": "d_k.wav"},
        ],
    )


def test_cli_end_to_end_byte_identical_and_comparison(tmp_path, capsys):
    pool = _cli_pool(tmp_path)
    out1, rep1 = tmp_path / "sel1.jsonl", tmp_path / "rep1.json"
    out2, rep2 = tmp_path / "sel2.jsonl", tmp_path / "rep2.json"
    argv = [
        str(pool), "--strategy", "coverage_greedy", "--budget-minutes", "2",
    ]
    assert ds.main(argv + ["--out", str(out1), "--report", str(rep1)]) == 0
    assert capsys.readouterr().out == ""  # files requested: nothing on stdout
    assert ds.main(argv + ["--out", str(out2), "--report", str(rep2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()  # deterministic bytes
    assert rep1.read_bytes() == rep2.read_bytes()
    selected_rows = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines()]
    assert [r["filename"] for r in selected_rows] == ["d_k.wav", "c_s.wav"]
    report = json.loads(rep1.read_text(encoding="utf-8"))
    assert report["schema"] == ds.SCHEMA
    assert report["strategy"] == "coverage_greedy"
    assert report["budget"]["max_minutes"] == 2.0
    assert report["selected"]["row_count"] == 2
    assert report["selected"]["total_minutes"] == 2.0
    assert report["selected"]["speaker_count"] == 2
    assert report["total_minutes"] == report["selected"]["total_minutes"]
    assert report["coverage"]["combo_count"] == 1
    assert report["coverage"]["per_modifier_host_count"] == {"pharyngealized": 1}
    assert report["min_host_count"] == 1
    comparison = report["stats_by_strategy"]
    assert set(comparison) == set(ds.STRATEGIES)
    for stats in comparison.values():
        assert stats["total_minutes"] <= 2.0
        assert stats["row_count"] <= 2


def test_cli_aliases_holdout_and_no_compare(tmp_path, capsys):
    pool = _cli_pool(tmp_path)
    out, rep = tmp_path / "sel.jsonl", tmp_path / "rep.json"
    assert ds.main(
        [
            str(pool), "--strategy", "random_matched", "--max-minutes", "10",
            "--holdout-combo", "t|pharyngealized", "--no-compare-all",
            "--out", str(out), "--report", str(rep),
        ]
    ) == 0
    assert "a_t.wav" not in out.read_text(encoding="utf-8")
    report = json.loads(rep.read_text(encoding="utf-8"))
    assert report["budget"]["budget_minutes"] == 10.0  # --max-minutes alias
    assert report["holdout_combos"] == [["t", "pharyngealized"]]
    assert report["stats_by_strategy"] is None


def test_cli_default_duration_and_errors(tmp_path, capsys):
    pool = write_pool(
        tmp_path,
        "nodur.jsonl",
        [
            {"ipa": "ta", "language": "en", "duration": 60, "filename": "a.wav"},
            {"ipa": "sa", "language": "en", "filename": "b.wav"},
        ],
    )
    out, rep = tmp_path / "sel.jsonl", tmp_path / "rep.json"
    assert ds.main(
        [
            str(pool), "--strategy", "coverage_greedy", "--budget-minutes", "3",
            "--default-duration", "120", "--out", str(out), "--report", str(rep),
        ]
    ) == 0
    report = json.loads(rep.read_text(encoding="utf-8"))
    assert report["budget"]["default_duration_seconds"] == 120.0
    assert report["selected"]["total_minutes"] == 3.0  # 60 s valid + 120 s charged
    assert report["selected"]["rows_charged_default_duration"] == 1
    # Missing file -> 2 with an error line, no traceback.
    assert ds.main(
        [str(tmp_path / "nope.jsonl"), "--budget-minutes", "1",
         "--out", str(out), "--report", str(rep)]
    ) == 2
    assert "error" in capsys.readouterr().err
    # No budget at all -> argparse error.
    with pytest.raises(SystemExit):
        ds.main([str(pool), "--strategy", "coverage_greedy"])
    # Malformed holdout -> argparse error.
    with pytest.raises(SystemExit):
        ds.main([str(pool), "--budget-minutes", "1", "--holdout-combo", "t"])


def test_cli_stdout_report_when_no_report_file(tmp_path, capsys):
    pool = _cli_pool(tmp_path)
    out = tmp_path / "sel.jsonl"
    assert ds.main(
        [str(pool), "--strategy", "contrast_dense", "--budget-minutes", "2",
         "--out", str(out)]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["strategy"] == "contrast_dense"
    assert report["selected"]["filenames"] == ["a_t.wav", "b_t.wav"]


def test_cli_script_invocation_from_other_cwd(tmp_path):
    pool = _cli_pool(tmp_path)
    out = tmp_path / "sel.jsonl"
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT), str(pool),
            "--strategy", "coverage_greedy", "--budget-minutes", "1",
            "--out", str(out), "--no-compare-all",
        ],
        cwd=str(tmp_path), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["selected"]["filenames"] == ["d_k.wav"]
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["filename"] for line in lines] == ["d_k.wav"]
