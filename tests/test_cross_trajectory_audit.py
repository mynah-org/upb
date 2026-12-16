"""Pure tests for experiments/prosody/cross_trajectory_audit.py.

No torch and no GPU: the manifest builder, EOS summary, reading classifier,
aggregation, sidecar/resume helpers and CLI validation are tested with fakes
and synthetic traces on the dev machine.  The lazy torch loop is
SMOKE_UNVERIFIED (see the module docstring) and is not exercised here.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import cross_trajectory_audit as cta

REPO = Path(__file__).resolve().parents[1]


# --- module imports without torch ------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import cross_trajectory_audit; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/cross_trajectory_audit.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "from upbn", "import upbn")), line


def test_help_runs():
    proc = subprocess.run([sys.executable, "experiments/prosody/cross_trajectory_audit.py", "--help"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--parent", "--child", "--panel", "--parent-wavs", "--child-wavs",
                 "--out", "--weights", "--eos-threshold", "--margin"):
        assert flag in proc.stdout


# --- generated wav name parsing / scanning -----------------------------------

@pytest.mark.parametrize("name,expected", [
    ("upb_true_cfg2__x.wav__s11.wav", {"condition": "upb_true_cfg2", "filename": "x.wav", "seed": 11}),
    ("cfg2__common_voice_kab_17363562__s-3.wav",
     {"condition": "cfg2", "filename": "common_voice_kab_17363562", "seed": -3}),
    ("c__a__b.wav__s7.wav", {"condition": "c", "filename": "a__b.wav", "seed": 7}),
])
def test_parse_generated_wav_name(name, expected):
    assert cta.parse_generated_wav_name(name) == expected
    assert cta.parse_generated_wav_name(Path("some/dir") / name) == expected


@pytest.mark.parametrize("name", ["x.wav", "c__x.wav", "c__x__s11.flac", "c__x__seed11.wav", "__s1.wav"])
def test_parse_generated_wav_name_rejects(name):
    assert cta.parse_generated_wav_name(name) is None


def make_gen_dir(root: Path, dirname: str, files, *, flat=False):
    """files: list of (condition, filename, seed)."""
    base = root / dirname
    wdir = base if flat else base / "wav"
    wdir.mkdir(parents=True, exist_ok=True)
    for cond, fn, seed in files:
        (wdir / f"{cond}__{fn}__s{seed}.wav").write_bytes(b"wav-bytes")
    return base


def make_panel(tmp_path, items=("a.wav", "b.wav")):
    rows = []
    for fn in items:
        gt = tmp_path / f"gt_{fn}"
        gt.write_bytes(b"gt")
        prompt = tmp_path / f"prompt_{fn}"
        prompt.write_bytes(b"prompt")
        rows.append({"filename": fn, "language": "fr", "ipa": "i p a", "audio": str(gt),
                     "prompt_audio": str(prompt), "speaker": "spk"})
    return rows


# --- trajectory manifest ------------------------------------------------------

def test_manifest_happy_path_sorted_and_aligned(tmp_path):
    rows = make_panel(tmp_path, ("b.wav", "a.wav"))
    pdir = make_gen_dir(tmp_path, "pgen", [("cfg2", "a.wav", 11), ("cfg2", "b.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("cfg2", "a.wav", 11), ("cfg2", "b.wav", 11)])
    entries = cta.build_trajectory_manifest(rows, pdir, cdir)
    assert [(e["filename"], e["seed"]) for e in entries] == [("a.wav", 11), ("b.wav", 11)]
    e = entries[0]
    assert e["wav"]["GT"] == rows[1]["audio"]
    assert e["wav"]["parent"] == str(pdir / "wav" / "cfg2__a.wav__s11.wav")
    assert e["wav"]["child"] == str(cdir / "wav" / "cfg2__a.wav__s11.wav")
    assert e["conditions"] == {"parent": "cfg2", "child": "cfg2"}
    assert e["language"] == "fr"


def test_manifest_flat_layout_and_multiple_seeds(tmp_path):
    rows = make_panel(tmp_path, ("a.wav",))
    files = [("c", "a.wav", 11), ("c", "a.wav", 22)]
    pdir = make_gen_dir(tmp_path, "pgen", files, flat=True)
    cdir = make_gen_dir(tmp_path, "cgen", files, flat=True)
    entries = cta.build_trajectory_manifest(rows, pdir, cdir)
    assert [e["seed"] for e in entries] == [11, 22]
    only22 = cta.build_trajectory_manifest(rows, pdir, cdir, seed=22)
    assert [e["seed"] for e in only22] == [22]


@pytest.mark.parametrize("parent_files,child_files,seed,match", [
    ([], [("c", "a.wav", 11)], None, "missing trajectory set.*parent"),
    ([("c", "a.wav", 11)], [], None, "missing trajectory set.*child"),
    ([("c", "a.wav", 11)], [("c", "a.wav", 22)], None, "seed mismatch"),
    ([("c", "a.wav", 11), ("c", "a.wav", 22)], [("c", "a.wav", 11)], None, "seed mismatch"),
    ([("c", "a.wav", 11)], [("c", "a.wav", 11)], 22, "missing trajectory set.*seed 22"),
])
def test_manifest_missing_set_refusals(tmp_path, parent_files, child_files, seed, match):
    rows = make_panel(tmp_path, ("a.wav",))
    pdir = make_gen_dir(tmp_path, "pgen", parent_files)
    cdir = make_gen_dir(tmp_path, "cgen", child_files)
    with pytest.raises(ValueError, match=match):
        cta.build_trajectory_manifest(rows, pdir, cdir, seed=seed)


def test_manifest_selecting_seed_ignores_extra_seed_on_one_side(tmp_path):
    rows = make_panel(tmp_path, ("a.wav",))
    pdir = make_gen_dir(tmp_path, "pgen", [("c", "a.wav", 11), ("c", "a.wav", 22)])
    cdir = make_gen_dir(tmp_path, "cgen", [("c", "a.wav", 11)])
    entries = cta.build_trajectory_manifest(rows, pdir, cdir, seed=11)
    assert [e["seed"] for e in entries] == [11]


def test_manifest_ambiguous_conditions_refused_unless_selected(tmp_path):
    rows = make_panel(tmp_path, ("a.wav",))
    pdir = make_gen_dir(tmp_path, "pgen", [("cfg1", "a.wav", 11), ("cfg2", "a.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("cfg2", "a.wav", 11)])
    with pytest.raises(ValueError, match="ambiguous"):
        cta.build_trajectory_manifest(rows, pdir, cdir)
    entries = cta.build_trajectory_manifest(rows, pdir, cdir, parent_condition="cfg2")
    assert entries[0]["conditions"]["parent"] == "cfg2"


def test_manifest_panel_and_dir_refusals(tmp_path):
    rows = make_panel(tmp_path, ("a.wav",))
    pdir = make_gen_dir(tmp_path, "pgen", [("c", "a.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("c", "a.wav", 11)])
    with pytest.raises(ValueError, match="duplicate panel filename"):
        cta.build_trajectory_manifest(rows + [dict(rows[0])], pdir, cdir)
    with pytest.raises(ValueError, match="no non-empty 'audio'"):
        cta.build_trajectory_manifest([{**rows[0], "audio": ""}], pdir, cdir)
    with pytest.raises(ValueError, match="no non-empty 'filename'"):
        cta.build_trajectory_manifest([{k: v for k, v in rows[0].items() if k != "filename"}], pdir, cdir)
    with pytest.raises(ValueError, match="not found"):
        cta.build_trajectory_manifest(rows, tmp_path / "nope", cdir)
    (pdir / "wav" / "random.wav").write_bytes(b"x")
    with pytest.raises(ValueError, match="unparseable"):
        cta.build_trajectory_manifest(rows, pdir, cdir)


def test_load_panel_rows_refusals(tmp_path):
    good = tmp_path / "panel.jsonl"
    good.write_text('{"filename": "a", "audio": "a.wav"}\n\n{"filename": "b", "audio": "b.wav"}\n')
    assert [r["filename"] for r in cta.load_panel_rows(good)] == ["a", "b"]
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"filename": "a", "audio": "a.wav"}\n{"filename": "a", "audio": "a2.wav"}\n')
    with pytest.raises(ValueError, match="duplicate panel filename"):
        cta.load_panel_rows(dup)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"filename": "a"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        cta.load_panel_rows(bad)
    with pytest.raises(ValueError, match="not found"):
        cta.load_panel_rows(tmp_path / "missing.jsonl")


# --- EOS trace summary --------------------------------------------------------

def test_eos_summary_clean_trace():
    s = cta.summarize_eos_trace([-5.0, -4.0, -2.0, 0.5], n_frames=3)
    assert s["logit_at_end"] == 0.5 and s["end_margin"] == 1.5
    assert s["eos_at_end_clean"] is True and s["first_crossing_frame"] == 3
    assert s["crossing_before_end"] is False and s["crossing_at_end"] is True
    assert s["broken"] is False and s["clean"] is True and s["broken_reasons"] == []


def test_eos_summary_no_eos_at_end():
    s = cta.summarize_eos_trace([-5.0, -4.0, -3.0, -2.0], n_frames=3)
    assert s["first_crossing_frame"] is None and s["any_crossing_at_or_before_end"] is False
    assert s["broken"] is True and s["broken_reasons"] == ["eos_at_end_not_above_threshold_plus_margin"]


def test_eos_summary_early_crossing_is_broken_even_if_end_clean():
    s = cta.summarize_eos_trace([-5.0, 0.0, -4.0, 0.5], n_frames=3)
    assert s["first_crossing_frame"] == 1 and s["crossing_before_end"] is True
    assert s["eos_at_end_clean"] is True and s["broken"] is True
    assert s["broken_reasons"] == ["crossing_before_end"]


def test_eos_summary_margin_and_strict_threshold():
    # margin=2: end logit 0.5 crosses -1.0 at the end but is not > -1+2=1.0
    s = cta.summarize_eos_trace([-5.0, -4.0, -2.0, 0.5], n_frames=3, margin=2.0)
    assert s["first_crossing_frame"] == 3 and s["eos_at_end_clean"] is False and s["broken"] is True
    # exactly at threshold (strict >): not a crossing, not clean. Exactly at
    # threshold+margin: not clean either.
    s2 = cta.summarize_eos_trace([-5.0, -4.0, -2.0, -1.0], n_frames=3)
    assert s2["first_crossing_frame"] is None and s2["broken"] is True
    s3 = cta.summarize_eos_trace([-5.0, -4.0, -2.0, 1.0], n_frames=3, margin=2.0)
    assert s3["eos_at_end_clean"] is False


@pytest.mark.parametrize("trace,n,kw", [
    ([-5.0, 0.0], 3, {}),                       # wrong length
    ([-5.0, float("nan"), -2.0, 0.0], 3, {}),   # non-finite
    ([-5.0, -4.0], 0, {}),                      # bad n_frames
    ([-5.0, -4.0, -2.0, 0.0], 3, {"margin": -1.0}),
    ([-5.0, -4.0, -2.0, 0.0], 3, {"eos_threshold": float("inf")}),
    ("not-a-trace", 3, {}),
])
def test_eos_summary_validation(trace, n, kw):
    with pytest.raises(ValueError):
        cta.summarize_eos_trace(trace, n_frames=n, **kw)


# --- reading classifier truth table -------------------------------------------

def broken_map(child_gt=False, child_parent=False, child_child=False,
               parent_gt=False, parent_parent=False, parent_child=False):
    return {"parent": {"GT": parent_gt, "parent": parent_parent, "child": parent_child},
            "child": {"GT": child_gt, "parent": child_parent, "child": child_child}}


@pytest.mark.parametrize("broken,capped,label", [
    # H1/H2: child broken on clean acoustics (GT or Yp), parent clean on Y_c
    (broken_map(child_gt=True), None, "H1_H2"),
    (broken_map(child_parent=True), False, "H1_H2"),
    (broken_map(child_gt=True, child_child=True), None, "H1_H2"),   # precedence over H3
    # H4: child clean on GT/Yp, parent also fails on Y_c (with or without C)
    (broken_map(parent_child=True, child_child=True), None, "H4"),
    (broken_map(parent_child=True), None, "H4"),
    # pure H3: only l_c(Y_c) fails
    (broken_map(child_child=True), None, "H3"),
    (broken_map(child_child=True), True, "H3"),
    # all clean
    (broken_map(), True, "INCONSISTENT_WITH_TF"),
    (broken_map(), False, "CLEAN"),
    (broken_map(), None, "CLEAN"),
    # A and B: uncovered cell -> mixed, never forced into one label
    (broken_map(child_gt=True, parent_child=True), None, "H1_H2_AND_H4"),
    (broken_map(child_parent=True, parent_child=True, child_child=True), True, "H1_H2_AND_H4"),
    # parent broken on clean acoustics alone: table label + flag
    (broken_map(parent_gt=True), False, "CLEAN"),
    (broken_map(parent_parent=True, child_child=True), None, "H3"),
])
def test_classifier_truth_table(broken, capped, label):
    out = cta.classify_reading(broken, child_free_running_capped=capped)
    assert out["label"] == label
    assert out["reasons"]


def test_classifier_flags_and_reasons():
    out = cta.classify_reading(broken_map(parent_gt=True), child_free_running_capped=False)
    assert out["flags"]["parent_broken_on_clean_acoustics"] is True
    assert any("parent control not clean" in r for r in out["reasons"])
    out = cta.classify_reading(broken_map(), child_free_running_capped=None)
    assert out["flags"]["child_free_running_capped"] is None
    assert any("INCONSISTENT_WITH_TF cannot be asserted" in r for r in out["reasons"])
    out = cta.classify_reading(broken_map(child_child=True))
    assert out["flags"]["only_child_on_child_broken"] is True
    assert out["derived"]["child_broken_on_own_trajectory"] is True


def test_classifier_validation():
    with pytest.raises(ValueError, match="no 'GT' cell|missing"):
        cta.classify_reading({"parent": {"GT": False, "parent": False, "child": False},
                              "child": {"parent": False, "child": False}})
    with pytest.raises(ValueError, match="must be a boolean"):
        cta.classify_reading(broken_map(child_gt=1))  # type: ignore[arg-type]
    bad = broken_map()
    bad["stranger"] = {"GT": False, "parent": False, "child": False}  # type: ignore[index]
    with pytest.raises(ValueError, match="unknown evaluator"):
        cta.classify_reading(bad)
    with pytest.raises(ValueError, match="boolean or None"):
        cta.classify_reading(broken_map(), child_free_running_capped=1)  # type: ignore[arg-type]


def test_classify_from_summaries():
    def summ(broken):
        trace = [-5.0, -4.0, -2.0, -3.0] if broken else [-5.0, -4.0, -2.0, 0.5]
        return cta.summarize_eos_trace(trace, n_frames=3)
    summaries = {"parent": {t: summ(False) for t in cta.TRAJECTORIES},
                 "child": {"GT": summ(True), "parent": summ(False), "child": summ(False)}}
    assert cta.classify_from_summaries(summaries)["label"] == "H1_H2"


# --- child-capped evidence ------------------------------------------------------

def test_child_capped_load_and_lookup(tmp_path):
    p = tmp_path / "capped.jsonl"
    p.write_text("\n".join([
        json.dumps({"filename": "a.wav", "hit_max_frames": True}),
        json.dumps({"filename": "a.wav", "seed": 11, "capped": False}),
        json.dumps({"filename": "b.wav", "seed": 11, "free_running_child_capped": True}),
    ]) + "\n")
    m = cta.load_child_capped(p)
    assert cta.child_capped_for(m, "a.wav", 11) is False   # exact beats wildcard
    assert cta.child_capped_for(m, "a.wav", 22) is True    # wildcard
    assert cta.child_capped_for(m, "b.wav", 11) is True
    assert cta.child_capped_for(m, "b.wav", 22) is None
    assert cta.child_capped_for({}, "a.wav", 11) is None


def test_child_capped_refusals(tmp_path):
    conflict = tmp_path / "c.jsonl"
    conflict.write_text(json.dumps({"filename": "a", "hit_max_frames": True}) + "\n"
                        + json.dumps({"filename": "a", "hit_max_frames": False}) + "\n")
    with pytest.raises(ValueError, match="conflicting"):
        cta.load_child_capped(conflict)
    nonbool = tmp_path / "n.jsonl"
    nonbool.write_text(json.dumps({"filename": "a", "hit_max_frames": 1}) + "\n")
    with pytest.raises(ValueError, match="must be a boolean"):
        cta.load_child_capped(nonbool)
    missing = tmp_path / "m.jsonl"
    missing.write_text(json.dumps({"filename": "a"}) + "\n")
    with pytest.raises(ValueError, match="hit_max_frames"):
        cta.load_child_capped(missing)


# --- aggregation ----------------------------------------------------------------

CLEAN3 = [-5.0, -4.0, 0.5]       # n_frames=2, terminal logit clean
BROKEN3 = [-5.0, -4.0, -3.0]     # n_frames=2, no EOS at end


def combo_rec(entry, model, traj, trace, flow=1.0):
    return {"filename": entry["filename"], "seed": entry["seed"], "model": model,
            "trajectory": traj, "wav": entry["wav"][traj], "n_frames": len(trace) - 1,
            "flow_loss": flow, "eos_loss": 0.25, "eos_trace": list(trace)}


def make_entry(tmp_path):
    rows = make_panel(tmp_path, ("a.wav",))
    pdir = make_gen_dir(tmp_path, "pgen", [("c", "a.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("c", "a.wav", 11)])
    return cta.build_trajectory_manifest(rows, pdir, cdir)[0]


def all_combos(entry, child_child_trace=BROKEN3, flow=1.0):
    recs = []
    for model in cta.MODELS:
        for traj in cta.TRAJECTORIES:
            trace = child_child_trace if (model, traj) == ("child", "child") else CLEAN3
            recs.append(combo_rec(entry, model, traj, trace, flow=flow))
    return recs


def test_aggregate_h3_case(tmp_path):
    entry = make_entry(tmp_path)
    records = cta.aggregate_combo_records([entry], all_combos(entry))
    assert len(records) == 1
    rec = records[0]
    assert rec["reading"]["label"] == "H3"
    assert rec["broken"] == {"parent": {"GT": False, "parent": False, "child": False},
                             "child": {"GT": False, "parent": False, "child": True}}
    assert rec["combos"]["child"]["child"]["eos_summary"]["logit_at_end"] == -3.0
    assert rec["combos"]["parent"]["GT"]["flow_loss"] == 1.0
    assert rec["child_free_running_capped"] is None


def test_aggregate_inconsistent_with_capped_map(tmp_path):
    entry = make_entry(tmp_path)
    records = cta.aggregate_combo_records([entry], all_combos(entry, child_child_trace=CLEAN3),
                                          capped_map={("a.wav", None): True})
    assert records[0]["reading"]["label"] == "INCONSISTENT_WITH_TF"
    assert records[0]["child_free_running_capped"] is True


def test_aggregate_refusals(tmp_path):
    entry = make_entry(tmp_path)
    recs = all_combos(entry)
    with pytest.raises(ValueError, match="missing combo"):
        cta.aggregate_combo_records([entry], recs[:-1])
    with pytest.raises(ValueError, match="duplicate combo"):
        cta.aggregate_combo_records([entry], recs + [recs[0]])
    extra = combo_rec({**entry, "filename": "zzz.wav"}, "parent", "GT", CLEAN3)
    extra["wav"] = entry["wav"]["GT"]
    with pytest.raises(ValueError, match="unknown combo"):
        cta.aggregate_combo_records([entry], recs + [extra])
    bad = [dict(r) for r in recs]
    bad[0] = {**bad[0], "n_frames": 5, "eos_trace": CLEAN3 + [0.0] * 3}
    with pytest.raises(ValueError, match="n_frames disagreement"):
        cta.aggregate_combo_records([entry], bad)
    bad2 = [dict(r) for r in recs]
    bad2[0] = {**bad2[0], "eos_trace": [-5.0, 0.0]}   # != n_frames+1
    with pytest.raises(ValueError, match="eos_trace length"):
        cta.aggregate_combo_records([entry], bad2)


def test_summarize_records_by_label_x_language(tmp_path):
    # two entries, fr (H3) and en (CLEAN, not capped)
    rows = []
    for fn, lang in (("a.wav", "fr"), ("b.wav", "en")):
        gt = tmp_path / f"gt_{fn}"; gt.write_bytes(b"g")
        pr = tmp_path / f"pr_{fn}"; pr.write_bytes(b"p")
        rows.append({"filename": fn, "language": lang, "ipa": "i", "audio": str(gt), "prompt_audio": str(pr)})
    pdir = make_gen_dir(tmp_path, "pgen", [("c", "a.wav", 11), ("c", "b.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("c", "a.wav", 11), ("c", "b.wav", 11)])
    entries = cta.build_trajectory_manifest(rows, pdir, cdir)
    recs = []
    for e in entries:
        cc = BROKEN3 if e["filename"] == "a.wav" else CLEAN3
        recs.extend(all_combos(e, child_child_trace=cc, flow=2.0))
    records = cta.aggregate_combo_records(entries, recs, capped_map={("b.wav", 11): False})
    summary = cta.summarize_records(records)
    assert summary["total"] == 2
    assert summary["by_label"]["H3"] == 1 and summary["by_label"]["CLEAN"] == 1
    assert summary["by_label"]["H4"] == 0                      # zero-filled
    assert summary["by_label_x_language"]["fr"]["H3"] == 1
    assert summary["by_label_x_language"]["en"]["CLEAN"] == 1
    assert summary["by_language"] == {"en": 1, "fr": 1}
    assert summary["broken_counts"]["child"]["child"] == 1
    assert summary["flow_loss_mean"]["parent"]["GT"] == pytest.approx(2.0)


# --- sidecar / resume / injected evaluation -------------------------------------

def fake_combo(entry, model, traj):
    return combo_rec(entry, model, traj, CLEAN3)


def test_run_pending_combos_skip_done_and_emit_order(tmp_path):
    entry = make_entry(tmp_path)
    done = {cta.combo_key(entry["filename"], entry["seed"], "parent", "GT")}
    emitted = []
    recs = cta.run_pending_combos([entry], fake_combo, done=done, emit=emitted.append)
    assert emitted == recs and len(recs) == 5
    assert (recs[0]["model"], recs[0]["trajectory"]) == ("parent", "parent")  # GT skipped
    assert [r["model"] for r in recs] == ["parent", "parent", "child", "child", "child"]
    # model filter: one checkpoint phase only
    only = cta.run_pending_combos([entry], fake_combo, models=("child",))
    assert len(only) == 3 and all(r["model"] == "child" for r in only)
    # a combo_fn returning the wrong cell is refused, not silently accepted
    def wrong(e, m, t):
        r = fake_combo(e, m, t)
        r["trajectory"] = "GT"
        return r
    with pytest.raises(ValueError, match="expected"):
        cta.run_pending_combos([entry], wrong, models=("child",))


def test_sidecar_append_load_and_torn_tail(tmp_path):
    entry = make_entry(tmp_path)
    sidecar = tmp_path / "out.items.jsonl"
    recs = all_combos(entry)[:3]
    for r in recs:
        cta.append_combo_record(sidecar, r)
    loaded, torn = cta.load_combo_records_jsonl(sidecar)
    assert loaded == recs
    assert torn is False
    with sidecar.open("a") as f:
        f.write('{"filename": "torn')   # killed mid-write
    loaded2, torn2 = cta.load_combo_records_jsonl(sidecar)
    assert torn2 is True and len(loaded2) == 3
    cta.rewrite_combo_records(sidecar, loaded2)
    loaded3, torn3 = cta.load_combo_records_jsonl(sidecar)
    assert torn3 is False and len(loaded3) == 3


def test_sidecar_corrupt_middle_line_fails_closed(tmp_path):
    sidecar = tmp_path / "out.items.jsonl"
    entry = make_entry(tmp_path)
    good = json.dumps(combo_rec(entry, "parent", "GT", CLEAN3))
    sidecar.write_text(good + "\nnot json\n" + good + "\n")
    with pytest.raises(ValueError, match="invalid combo record on line 2"):
        cta.load_combo_records_jsonl(sidecar)


def test_validate_resume_records(tmp_path):
    entry = make_entry(tmp_path)
    recs = all_combos(entry)
    for r in recs:
        r["config_fingerprint"] = "fp1"
    done = cta.validate_resume_records([entry], recs, config_fingerprint_value="fp1")
    assert len(done) == 6
    with pytest.raises(ValueError, match="config fingerprint"):
        cta.validate_resume_records([entry], recs, config_fingerprint_value="fp2")
    bad = [dict(r) for r in recs]
    bad[0] = {**bad[0], "wav": "/elsewhere.wav"}
    with pytest.raises(ValueError, match="wav mismatch"):
        cta.validate_resume_records([entry], bad)
    bad2 = [dict(r) for r in recs]
    bad2.append(dict(recs[0]))
    with pytest.raises(ValueError, match="duplicate sidecar"):
        cta.validate_resume_records([entry], bad2)


def test_config_fingerprint():
    a = cta.config_fingerprint({"weights": "ema", "fbm": 4})
    b = cta.config_fingerprint({"fbm": 4, "weights": "ema"})
    c = cta.config_fingerprint({"weights": "raw", "fbm": 4})
    assert a == b and a != c


# --- CLI validation (must fail closed pre-torch) ---------------------------------

def cli_argv(tmp_path, **over):
    rows = make_panel(tmp_path, ("a.wav",))
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps(r) + "\n" for r in rows))
    parent = tmp_path / "parent.pt"; parent.write_bytes(b"p")
    child = tmp_path / "child.pt"; child.write_bytes(b"c")
    pdir = make_gen_dir(tmp_path, "pgen", [("cfg2", "a.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("cfg2", "a.wav", 11)])
    model_dir = tmp_path / "model"; model_dir.mkdir(exist_ok=True)
    pocket = tmp_path / "pocket"; pocket.mkdir(exist_ok=True)
    argv = ["--parent", str(parent), "--child", str(child), "--panel", str(panel),
            "--parent-wavs", str(pdir), "--child-wavs", str(cdir),
            "--model-dir", str(model_dir), "--pocket-root", str(pocket),
            "--out", str(tmp_path / "out.json")]
    for k, v in over.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return argv


def _assert_cli_fails(argv, tmp_path):
    with pytest.raises(SystemExit) as exc:
        cta.main(argv)
    assert exc.value.code != 0
    assert not (tmp_path / "out.json").exists()
    assert not (tmp_path / "out.items.jsonl").exists()


def test_cli_missing_required_args():
    with pytest.raises(SystemExit) as exc:
        cta.main([])
    assert exc.value.code == 2


def test_cli_bad_weights_choice(tmp_path):
    argv = cli_argv(tmp_path, weights="bogus")
    with pytest.raises(SystemExit) as exc:
        cta.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("mutation", [
    lambda argv, p: argv.extend(["--margin", "-1"]),
    lambda argv, p: argv.extend(["--eos-threshold", "inf"]),
    lambda argv, p: argv.extend(["--fbm", "0"]),
    lambda argv, p: argv.extend(["--max-seconds", "0"]),
    lambda argv, p: argv.__setitem__(argv.index("--child") + 1, argv[argv.index("--parent") + 1]),  # parent == child
    lambda argv, p: argv.__setitem__(argv.index("--panel") + 1, "/nonexistent/panel.jsonl"),
    lambda argv, p: argv.__setitem__(argv.index("--parent-wavs") + 1, "/nonexistent/wavs"),
])
def test_cli_validation_errors_fail_closed(tmp_path, mutation):
    argv = cli_argv(tmp_path)
    mutation(argv, tmp_path)
    _assert_cli_fails(argv, tmp_path)


def test_cli_refuses_existing_out(tmp_path):
    argv = cli_argv(tmp_path)
    out = tmp_path / "out.json"
    out.write_text("previous report")
    with pytest.raises(SystemExit) as exc:
        cta.main(argv)
    assert exc.value.code == 2
    assert out.read_text() == "previous report"


def test_cli_missing_child_wav_fails_closed(tmp_path):
    argv = cli_argv(tmp_path)
    (tmp_path / "cgen" / "wav" / "cfg2__a.wav__s11.wav").unlink()
    _assert_cli_fails(argv, tmp_path)


def test_cli_panel_row_missing_prompt_fails_closed(tmp_path):
    argv = cli_argv(tmp_path)
    # remove prompt_audio from the panel row the CLI reads
    panel = Path(argv[argv.index("--panel") + 1])
    row = json.loads(panel.read_text().splitlines()[0])
    del row["prompt_audio"]
    panel.write_text(json.dumps(row) + "\n")
    _assert_cli_fails(argv, tmp_path)


def test_cli_bad_child_capped_fails_closed(tmp_path):
    bad = tmp_path / "capped.jsonl"
    bad.write_text(json.dumps({"filename": "a.wav", "hit_max_frames": "yes"}) + "\n")
    argv = cli_argv(tmp_path, child_capped=bad)
    _assert_cli_fails(argv, tmp_path)


# --- guided-logit mode (--guided-cfg; pure core, GPU loop SMOKE_UNVERIFIED) ---

UNCOND3 = [-6.0, -5.0, -4.0]     # n_frames=2, unconditioned trace never crosses


def guided_combo_rec(entry, model, traj, cond_trace, uncond_trace, cfg=2.0):
    rec = combo_rec(entry, model, traj, cond_trace)
    rec["eos_trace_uncond"] = list(uncond_trace)
    rec["eos_trace_guided"] = cta.blend_guided_trace(cond_trace, uncond_trace, cfg)
    rec["guided_cfg"] = cfg
    return rec


def all_guided_combos(entry, cond_trace=CLEAN3, uncond_trace=UNCOND3, cfg=2.0):
    return [guided_combo_rec(entry, m, t, cond_trace, uncond_trace, cfg)
            for m in cta.MODELS for t in cta.TRAJECTORIES]


def test_blend_guided_trace_values_and_mutations():
    guided = cta.blend_guided_trace(CLEAN3, UNCOND3, 2.0)
    # l_uncond + 2*(l_cond - l_uncond), elementwise
    assert guided == [-4.0, -3.0, 5.0]
    # Sign/scale: cond above uncond at the end -> cfg=2 extrapolates ABOVE cond
    # there (serving z-blend direction); a sign-flipped blend would land at -8.5.
    assert guided[-1] > CLEAN3[-1] > UNCOND3[-1]
    # Mutation: swapping cond/uncond must change the guided trace.
    swapped = cta.blend_guided_trace(UNCOND3, CLEAN3, 2.0)
    assert swapped == [-7.0, -6.0, -8.5]
    assert swapped != guided
    # cfg=0 is exactly the unconditional trace; cfg=1 is the conditional one.
    assert cta.blend_guided_trace(CLEAN3, UNCOND3, 0.0) == UNCOND3
    assert cta.blend_guided_trace(CLEAN3, UNCOND3, 1.0) == pytest.approx(CLEAN3)


def test_blend_guided_trace_validation():
    with pytest.raises(ValueError, match="length"):
        cta.blend_guided_trace(CLEAN3, UNCOND3[:2], 2.0)
    with pytest.raises(ValueError, match="non-empty"):
        cta.blend_guided_trace([], [], 2.0)
    with pytest.raises(ValueError, match="guided_cfg"):
        cta.blend_guided_trace(CLEAN3, UNCOND3, float("inf"))
    with pytest.raises(ValueError, match="guided_cfg"):
        cta.blend_guided_trace(CLEAN3, UNCOND3, float("nan"))
    with pytest.raises(ValueError, match="guided_cfg"):
        cta.blend_guided_trace(CLEAN3, UNCOND3, True)
    with pytest.raises(ValueError, match="finite"):
        cta.blend_guided_trace(CLEAN3, [-6.0, float("nan"), -4.0], 2.0)


def test_branch_eos_summaries_per_branch():
    b = cta.branch_eos_summaries(CLEAN3, UNCOND3, 2.0, n_frames=2)
    assert b["guided_cfg"] == 2.0
    assert b["cond"]["clean"] is True and b["cond"]["end_margin"] == 1.5
    assert b["cond"]["first_crossing_frame"] == 2
    assert b["uncond"]["broken"] is True and b["uncond"]["logit_at_end"] == -4.0
    assert b["uncond"]["end_margin"] == -3.0 and b["uncond"]["first_crossing_frame"] is None
    assert b["guided"]["clean"] is True and b["guided"]["logit_at_end"] == 5.0
    assert b["guided"]["end_margin"] == 6.0 and b["guided"]["first_crossing_frame"] == 2
    # the serving threshold applies to the guided branch exactly as to cond
    b2 = cta.branch_eos_summaries(CLEAN3, UNCOND3, 2.0, n_frames=2, eos_threshold=6.0)
    assert b2["guided"]["broken"] is True and b2["guided"]["end_margin"] == -1.0
    with pytest.raises(ValueError, match="n_frames"):
        cta.branch_eos_summaries(CLEAN3, UNCOND3, 2.0, n_frames=3)


def test_guided_combo_record_validation_and_tamper_refusals(tmp_path):
    entry = make_entry(tmp_path)
    rec = guided_combo_rec(entry, "parent", "GT", CLEAN3, UNCOND3, cfg=2.0)
    out = cta.validate_combo_record(rec)
    assert out["eos_trace_uncond"] == UNCOND3 and out["guided_cfg"] == 2.0
    assert out["eos_trace_guided"] == [-4.0, -3.0, 5.0]
    # unguided records keep their exact legacy shape (no guided keys appear)
    plain = cta.validate_combo_record(combo_rec(entry, "parent", "GT", CLEAN3))
    assert not any(k in plain for k in ("eos_trace_uncond", "eos_trace_guided", "guided_cfg"))
    # tampered guided logit fails closed
    bad = dict(rec); bad["eos_trace_guided"] = [-4.0, -3.0, 6.0]
    with pytest.raises(ValueError, match="does not match"):
        cta.validate_combo_record(bad)
    # mutation: guided trace built with cond/uncond swapped fails closed
    bad2 = dict(rec); bad2["eos_trace_guided"] = cta.blend_guided_trace(UNCOND3, CLEAN3, 2.0)
    with pytest.raises(ValueError, match="does not match"):
        cta.validate_combo_record(bad2)
    # guided fields are all-or-none
    bad3 = dict(rec); del bad3["eos_trace_uncond"]
    with pytest.raises(ValueError, match="all-or-none"):
        cta.validate_combo_record(bad3)
    # wrong-length unconditioned trace fails closed
    bad4 = dict(rec); bad4["eos_trace_uncond"] = UNCOND3[:2]
    with pytest.raises(ValueError, match="eos_trace_uncond.*length"):
        cta.validate_combo_record(bad4)
    bad5 = dict(rec); bad5["guided_cfg"] = float("inf")
    with pytest.raises(ValueError, match="guided_cfg"):
        cta.validate_combo_record(bad5)


def test_aggregate_guided_cells_and_branch_summaries(tmp_path):
    entry = make_entry(tmp_path)
    records = cta.aggregate_combo_records([entry], all_guided_combos(entry))
    cell = records[0]["combos"]["parent"]["GT"]
    assert cell["guided_cfg"] == 2.0
    assert cell["eos_trace_uncond"] == UNCOND3 and cell["eos_trace_guided"] == [-4.0, -3.0, 5.0]
    assert cell["eos_summary"]["logit_at_end"] == 0.5            # cond, as before
    branches = cell["branch_eos_summaries"]
    assert branches["cond"] == cell["eos_summary"]
    assert branches["guided"]["end_margin"] == 6.0 and branches["guided"]["first_crossing_frame"] == 2
    assert branches["uncond"]["first_crossing_frame"] is None and branches["uncond"]["broken"] is True
    # the conditional reading label is unchanged by guided fields
    assert records[0]["reading"]["label"] == "CLEAN"
    assert records[0]["broken"] == {"parent": {"GT": False, "parent": False, "child": False},
                                     "child": {"GT": False, "parent": False, "child": False}}


def test_aggregate_guided_mixed_refusals(tmp_path):
    entry = make_entry(tmp_path)
    recs = all_guided_combos(entry)
    mixed = [dict(r) for r in recs]
    for k in ("eos_trace_uncond", "eos_trace_guided", "guided_cfg"):
        del mixed[0][k]
    with pytest.raises(ValueError, match="only some combo records"):
        cta.aggregate_combo_records([entry], mixed)
    mixed_cfg = [dict(r) for r in recs]
    mixed_cfg[0] = guided_combo_rec(entry, "parent", "GT", CLEAN3, UNCOND3, cfg=3.0)
    with pytest.raises(ValueError, match="multiple guided_cfg"):
        cta.aggregate_combo_records([entry], mixed_cfg)


def test_summarize_records_guided_capped_strata(tmp_path):
    rows = []
    for fn, lang in (("a.wav", "fr"), ("b.wav", "en")):
        gt = tmp_path / f"gt_{fn}"; gt.write_bytes(b"g")
        pr = tmp_path / f"pr_{fn}"; pr.write_bytes(b"p")
        rows.append({"filename": fn, "language": lang, "ipa": "i", "audio": str(gt), "prompt_audio": str(pr)})
    pdir = make_gen_dir(tmp_path, "pgen", [("c", "a.wav", 11), ("c", "b.wav", 11)])
    cdir = make_gen_dir(tmp_path, "cgen", [("c", "a.wav", 11), ("c", "b.wav", 11)])
    entries = cta.build_trajectory_manifest(rows, pdir, cdir)
    recs = []
    for e in entries:
        if e["filename"] == "a.wav":
            # cond clean, guided clean (cfg=2 lifts the end logit to 5.0)
            recs.extend(all_guided_combos(e, CLEAN3, UNCOND3, cfg=2.0))
        else:
            # cond broken at end; guided end = -4 + 2*(-3 - -4) = -2 still broken
            recs.extend(all_guided_combos(e, BROKEN3, UNCOND3, cfg=2.0))
    records = cta.aggregate_combo_records(
        entries, recs, capped_map={("a.wav", 11): True, ("b.wav", 11): False})
    summary = cta.summarize_records(records)
    strata = summary["by_child_capped"]
    assert strata["capped"]["total"] == 1 and strata["capped"]["guided_n"] == 1
    assert strata["capped"]["by_label"]["INCONSISTENT_WITH_TF"] == 1
    assert strata["capped"]["guided_broken_counts"]["child"]["child"] == 0
    assert strata["uncapped"]["total"] == 1 and strata["uncapped"]["guided_n"] == 1
    assert strata["uncapped"]["by_label"]["H1_H2_AND_H4"] == 1  # cond broken on GT and on Y_c
    assert strata["uncapped"]["broken_counts"]["child"]["GT"] == 1
    assert strata["uncapped"]["guided_broken_counts"]["child"]["GT"] == 1
    assert strata["uncapped"]["guided_broken_counts"]["parent"]["child"] == 1
    assert strata["unknown"]["total"] == 0 and strata["unknown"]["guided_n"] == 0
    assert strata["unknown"]["guided_broken_counts"] is None


def test_summarize_records_unguided_has_no_strata_key(tmp_path):
    entry = make_entry(tmp_path)
    records = cta.aggregate_combo_records([entry], all_combos(entry))
    assert cta.summarize_capped_strata(records) is None
    assert "by_child_capped" not in cta.summarize_records(records)


def test_capped_strata_unknown_when_no_cap_evidence(tmp_path):
    entry = make_entry(tmp_path)
    records = cta.aggregate_combo_records([entry], all_guided_combos(entry))
    strata = cta.summarize_capped_strata(records)
    assert strata["unknown"]["total"] == 1 and strata["unknown"]["guided_n"] == 1
    assert strata["capped"]["total"] == 0 and strata["uncapped"]["total"] == 0


def test_config_with_guided_cfg_fingerprint():
    base = {"weights": "ema", "fbm": 4}
    off = cta.config_with_guided_cfg(base, None)
    assert off == base and "guided_cfg" not in off
    assert cta.config_fingerprint(off) == cta.config_fingerprint(base)  # legacy fp preserved
    on = cta.config_with_guided_cfg(base, 2.0)
    assert on["guided_cfg"] == 2.0
    assert cta.config_fingerprint(on) != cta.config_fingerprint(base)
    assert cta.config_fingerprint(cta.config_with_guided_cfg(base, 2.0)) == cta.config_fingerprint(on)
    assert cta.config_fingerprint(cta.config_with_guided_cfg(base, 0.0)) != cta.config_fingerprint(base)
    with pytest.raises(ValueError, match="guided_cfg"):
        cta.config_with_guided_cfg(base, float("nan"))


def test_sidecar_guided_roundtrip(tmp_path):
    entry = make_entry(tmp_path)
    sidecar = tmp_path / "out.items.jsonl"
    recs = all_guided_combos(entry)[:2]
    for r in recs:
        cta.append_combo_record(sidecar, r)
    loaded, torn = cta.load_combo_records_jsonl(sidecar)
    assert torn is False and loaded == recs


def test_help_shows_guided_cfg_flag():
    proc = subprocess.run([sys.executable, "experiments/prosody/cross_trajectory_audit.py", "--help"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "--guided-cfg" in proc.stdout


def test_cli_guided_cfg_default_off_and_parsed(tmp_path):
    argv = cli_argv(tmp_path)
    assert cta.build_parser().parse_args(argv).guided_cfg is None
    parsed = cta.build_parser().parse_args(argv + ["--guided-cfg", "2.0"])
    assert parsed.guided_cfg == 2.0


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_cli_guided_cfg_nonfinite_fails_closed(tmp_path, value):
    argv = cli_argv(tmp_path) + ["--guided-cfg", value]
    _assert_cli_fails(argv, tmp_path)


def test_cli_guided_cfg_bad_value_fails_closed(tmp_path):
    argv = cli_argv(tmp_path) + ["--guided-cfg", "bogus"]
    _assert_cli_fails(argv, tmp_path)
