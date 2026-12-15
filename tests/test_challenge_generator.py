"""Pure-CPU tests for experiments/prosody/challenge_generator.py (no torch, no I/O off tmp)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def load(name, path):
    import sys
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


cg = load("challenge_generator_under_test", "experiments/prosody/challenge_generator.py")


def _write_jsonl(path: Path, rows) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _base_rows():
    return [
        {"filename": "a.wav", "language": "fr", "ipa": "kata", "text": "kata", "speaker": "s1", "duration": 1.0},
        {"filename": "b.wav", "language": "fr", "ipa": "kada", "text": "kada", "speaker": "s1", "duration": 1.0},
        {"filename": "c.wav", "language": "fr", "ipa": "pasa", "text": "pasa", "speaker": "s2", "duration": 1.0},
        {"filename": "d.wav", "language": "fr", "ipa": "katʃa", "text": "x", "speaker": "s2", "duration": 1.0},
        {"filename": "e.wav", "language": "it", "ipa": "kat͡ʃa", "text": "x", "speaker": "s3", "duration": 1.0},
        {"filename": "f.wav", "language": "it", "ipa": "pat͡ʃa", "text": "x", "speaker": "s3", "duration": 1.0},
        {"filename": "g.wav", "language": "fr", "ipa": "ˈkata tˤa.", "text": "x", "speaker": "s1", "duration": 2.0},
    ]


@pytest.fixture
def base_manifest(tmp_path):
    return _write_jsonl(tmp_path / "base.jsonl", _base_rows())


def _read_jsonl(path: Path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------- minimal pairs

def _pair_of(real, name_a, name_b):
    """The two emitted rows of the (name_a, name_b) minimal pair (a row may pair twice)."""
    members = [r for r in real if r["filename"] in (name_a, name_b)
               and r["challenge"]["partner_filename"] in (name_a, name_b)
               and r["challenge"]["partner_filename"] != r["filename"]]
    assert len(members) == 2, f"expected one {name_a}/{name_b} pair, got {members}"
    assert members[0]["pair_id"] == members[1]["pair_id"]
    return members


def test_minimal_pair_exactly_one_segment_differs(base_manifest):
    real, _synth, report = cg.build_panel([base_manifest], modes=("minimal_pairs",))
    pairs = {}
    for r in real:
        assert r["reliability"] == cg.REAL_ROW
        assert r["stratum"] == "minimal_pairs"
        pairs.setdefault(r["pair_id"], []).append(r)
    assert report["counts_by_stratum"]["minimal_pairs"]["available"] == len(pairs) >= 1
    # kata/kada differ in exactly one segment (t/d at flat position 2)
    kata, kada = _pair_of(real, "a.wav", "b.wav")
    mine, other = (kata, kada) if kata["filename"] == "a.wav" else (kada, kata)
    assert mine["challenge"]["diff_position"] == 2
    assert mine["challenge"]["segment"] == "t"
    assert mine["challenge"]["partner_segment"] == "d"
    # kata/pasa differ in TWO segments (k/p and t/s): never paired together
    for members in pairs.values():
        names = {m["filename"] for m in members}
        assert not {"a.wav", "c.wav"} <= names


def test_minimal_pairs_ignore_stress_attachment(base_manifest, tmp_path):
    # stress-stripped sequences: ˈkata pairs with kada exactly like kata does
    rows = _base_rows()[:2] + [{"filename": "h.wav", "language": "fr", "ipa": "ˈkata", "text": "x"}]
    manifest = _write_jsonl(tmp_path / "stress.jsonl", rows)
    real, _s, _r = cg.build_panel([manifest], modes=("minimal_pairs",))
    stressed, _partner = _pair_of(real, "h.wav", "b.wav")
    assert stressed["filename"] == "h.wav" or stressed["challenge"]["partner_filename"] == "h.wav"


def test_affricate_is_one_segment_when_tied(base_manifest):
    real, _s, _r = cg.build_panel([base_manifest], modes=("minimal_pairs",))
    names = {r["filename"] for r in real}
    # tied affricates: kat͡ʃa (k a t͡ʃ a) vs pat͡ʃa (p a t͡ʃ a) differ in one segment
    assert {"e.wav", "f.wav"} <= names
    affricate_rows = _pair_of(real, "e.wav", "f.wav")
    e_row = next(r for r in affricate_rows if r["filename"] == "e.wav")
    assert e_row["challenge"]["diff_position"] == 0
    assert e_row["segment_count"] == 4
    # kata (k a t a) vs kat͡ʃa (k a t͡ʃ a): the tied token is ONE segment, so this
    # is a one-segment pair whose differing segments are t vs t͡ʃ
    pair_rows = _pair_of(real, "a.wav", "e.wav")
    by_filename = {r["filename"]: r for r in pair_rows}
    assert by_filename["a.wav"]["challenge"]["segment"] == "t"
    assert by_filename["e.wav"]["challenge"]["segment"] == "t͡ʃ"
    # untied tʃ is TWO segments: katʃa (5 segs) never pairs with the tied rows (4 segs)
    assert "d.wav" not in names


def test_identical_rows_do_not_form_a_pair(tmp_path):
    rows = [
        {"filename": "a.wav", "language": "fr", "ipa": "kata", "text": "x"},
        {"filename": "b.wav", "language": "fr", "ipa": "kata", "text": "x"},
    ]
    manifest = _write_jsonl(tmp_path / "dup.jsonl", rows)
    real, _s, report = cg.build_panel([manifest], modes=("minimal_pairs",))
    assert real == []
    assert report["counts_by_stratum"]["minimal_pairs"]["available"] == 0


# ---------------------------------------------------------------- unseen combos

def test_unseen_combos_selects_matching_real_rows(base_manifest, tmp_path):
    excl = _write_jsonl(tmp_path / "excl.jsonl",
                        [{"filename": "x.wav", "language": "fr", "ipa": "kata", "text": "x"}])
    real, _s, report = cg.build_panel(
        [base_manifest], modes=("unseen_combos",),
        holdout_combos=["t|pharyngealized"], exclude_manifest=excl)
    assert [r["filename"] for r in real] == ["g.wav"]
    assert real[0]["challenge"]["matched_combos"] == [["t", "pharyngealized"]]
    assert report["exclude_manifest"]["sha256"] == hashlib.sha256(excl.read_bytes()).hexdigest()
    assert report["holdout_combos"] == [["t", "pharyngealized"]]


def test_unseen_combos_glyph_is_translated_to_name(base_manifest, tmp_path):
    excl = _write_jsonl(tmp_path / "excl.jsonl",
                        [{"filename": "x.wav", "language": "fr", "ipa": "kata", "text": "x"}])
    _real, _s, report = cg.build_panel(
        [base_manifest], modes=("unseen_combos",),
        holdout_combos=["t|ˤ"], exclude_manifest=excl)
    assert report["holdout_combos"] == [["t", "pharyngealized"]]


def test_unseen_combos_refuses_combo_present_in_exclusion(base_manifest, tmp_path):
    excl = _write_jsonl(tmp_path / "excl.jsonl",
                        [{"filename": "x.wav", "language": "fr", "ipa": "tˤa", "text": "x"}])
    with pytest.raises(cg.ChallengeError, match="fail closed"):
        cg.build_panel([base_manifest], modes=("unseen_combos",),
                       holdout_combos=["t|pharyngealized"], exclude_manifest=excl)
    # CLI: exit 3 and NO output files written
    out = tmp_path / "panel.jsonl"
    rep = tmp_path / "report.json"
    code = cg.main([str(base_manifest), "--mode", "unseen_combos",
                    "--holdout-combo", "t|pharyngealized",
                    "--exclude-manifest", str(excl),
                    "--out", str(out), "--report", str(rep)])
    assert code == 3
    assert not out.exists() and not rep.exists()


def test_unseen_combos_requires_exclusion_manifest(base_manifest):
    with pytest.raises(cg.ChallengeError, match="exclude-manifest"):
        cg.build_panel([base_manifest], modes=("unseen_combos",),
                       holdout_combos=["t|pharyngealized"])


# --------------------------------------------------------------- synthetic IPA

def test_synthetic_rows_are_labelled_and_partitioned(base_manifest, tmp_path):
    out = tmp_path / "panel.jsonl"
    report_path = tmp_path / "report.json"
    code = cg.main([str(base_manifest), "--mode", "synthetic_ipa",
                    "--mode", "minimal_pairs", "--max-per-stratum", "4", "--seed", "3",
                    "--out", str(out), "--report", str(report_path)])
    assert code == 0
    real = _read_jsonl(out)
    synthetic = _read_jsonl(Path(str(out) + ".synthetic.jsonl"))
    assert all(r["reliability"] == cg.REAL_ROW for r in real)
    assert synthetic
    assert all(r["reliability"] == cg.SYNTHETIC_IPA_DIAGNOSTIC_ONLY for r in synthetic)
    assert all(r["reliability"] != cg.REAL_ROW for r in synthetic)
    # synthetic rows carry no audio/text masquerade fields
    for r in synthetic:
        for key in ("audio", "file", "wav_file", "path", "prompt_audio", "text"):
            assert key not in r
        assert r["filename"].startswith("synthetic::")
    report = json.loads(report_path.read_text())
    assert report["reliability_counts_emitted"][cg.SYNTHETIC_IPA_DIAGNOSTIC_ONLY] == len(synthetic)
    assert report["outputs"]["synthetic"]["rows"] == len(synthetic)
    assert report["outputs"]["panel"]["rows"] == len(real)


def test_synthetic_unseen_combo_graft_creates_the_combo(base_manifest, tmp_path):
    _real, synthetic, _report = cg.build_panel(
        [base_manifest], modes=("synthetic_ipa",), max_per_stratum=50, seed=1)
    grafts = [r for r in synthetic if r["stratum"] == "synthetic_unseen_combo"]
    assert grafts
    rows, _meta = cg.load_manifest(base_manifest)
    base_combos = set()
    for r in rows:
        base_combos.update(r.combos)
    for n, r in enumerate(grafts):
        combo = tuple(r["challenge"]["grafted_combo"])
        assert combo not in base_combos
        # the grafted IPA really segments to a token carrying that combo
        probe = _write_jsonl(tmp_path / f"probe_{n}.jsonl", [r])
        found, _m = cg.load_manifest(probe)
        assert any(combo in row.combos for row in found)


def test_synthetic_ood_breaks_base_biphone_set(base_manifest):
    _real, synthetic, report = cg.build_panel(
        [base_manifest], modes=("synthetic_ipa",), max_per_stratum=50, seed=2)
    ood = [r for r in synthetic if r["stratum"] == "synthetic_ood"]
    assert ood
    rows, _m = cg.load_manifest(base_manifest)
    biphones = cg._base_stats(rows)["biphones"]
    assert report["base"]["biphone_count"] == len(biphones)
    for r in ood:
        assert tuple(r["challenge"]["broken_biphone"]) not in biphones


def test_synthetic_stress_insertion_is_labelled(base_manifest):
    _real, synthetic, _report = cg.build_panel(
        [base_manifest], modes=("synthetic_ipa",), max_per_stratum=200, seed=5)
    insertions = [r for r in synthetic if r["stratum"] == "synthetic_stress_pause"]
    assert insertions
    for r in insertions:
        assert r["challenge"]["inserted_marks"]
        assert r["challenge"]["insertion_kind"] in ("stress", "pause")
        if r["challenge"]["insertion_kind"] == "stress":
            assert "ˈ" in r["ipa"] or "ˌ" in r["ipa"]


# ------------------------------------------------------------ caps / determinism

def test_max_per_stratum_caps_and_determinism(base_manifest, tmp_path):
    outs = []
    for tag in ("one", "two"):
        out = tmp_path / f"panel_{tag}.jsonl"
        code = cg.main([str(base_manifest), "--mode", "synthetic_ipa", "--mode", "minimal_pairs",
                        "--max-per-stratum", "2", "--seed", "42",
                        "--out", str(out), "--report", str(tmp_path / f"rep_{tag}.json")])
        assert code == 0
        outs.append(out.read_bytes())
        syn = Path(str(out) + ".synthetic.jsonl").read_bytes()
        outs.append(syn)
    assert outs[0] == outs[2] and outs[1] == outs[3]  # same seed: byte-identical
    synthetic = _read_jsonl(Path(str(tmp_path / "panel_one.jsonl") + ".synthetic.jsonl"))
    per_stratum = {}
    for r in synthetic:
        per_stratum[r["stratum"]] = per_stratum.get(r["stratum"], 0) + 1
    assert all(n <= 2 for n in per_stratum.values())


def test_refuse_overwrite(base_manifest, tmp_path):
    out = tmp_path / "panel.jsonl"
    out.write_text("{}\n")
    code = cg.main([str(base_manifest), "--mode", "minimal_pairs", "--out", str(out)])
    assert code == 6
    # report path existing also refuses
    report_path = tmp_path / "report.json"
    report_path.write_text("{}")
    code = cg.main([str(base_manifest), "--mode", "minimal_pairs",
                    "--out", str(tmp_path / "fresh.jsonl"), "--report", str(report_path)])
    assert code == 6
    assert not (tmp_path / "fresh.jsonl").exists()


# ---------------------------------------------------------------- tags / loader

def test_length_buckets_custom_and_stress_stratum_filter(base_manifest, tmp_path):
    assert cg._parse_length_buckets("5,10") == (5, 10)
    with pytest.raises(cg.ChallengeError):
        cg._parse_length_buckets("10,5")
    real, _s, _r = cg.build_panel([base_manifest], modes=("minimal_pairs",),
                                  length_edges=(4, 6))
    assert all(r["length_bucket"] in ("le4", "le6", "gt6") for r in real)
    # --stress-stratum keeps only marked real rows (g.wav is the marked row carrying tˤ)
    excl = _write_jsonl(tmp_path / "excl.jsonl",
                        [{"filename": "x.wav", "language": "fr", "ipa": "kata", "text": "x"}])
    real2, _s2, _r2 = cg.build_panel(
        [base_manifest], modes=("unseen_combos",), holdout_combos=["t|pharyngealized"],
        exclude_manifest=excl, stress_stratum_only=True)
    assert [r["filename"] for r in real2] == ["g.wav"]
    assert real2[0]["stress_stratum"] == "stress+pause"


def test_bad_manifest_rows_are_skipped_with_reasons(tmp_path):
    path = tmp_path / "messy.jsonl"
    path.write_text("\n".join([
        json.dumps({"filename": "ok.wav", "language": "fr", "ipa": "kata"}),
        "not json",
        json.dumps({"filename": "noipa.wav", "language": "fr"}),
        json.dumps({"filename": "empty.wav", "language": "fr", "ipa": "  "}),
        "",
    ]) + "\n")
    rows, meta = cg.load_manifest(path)
    assert [r.filename for r in rows] == ["ok.wav"]
    assert meta["rows_skipped"] == 3
    assert meta["skipped_reasons"] == {"empty_ipa": 1, "invalid_json": 1, "missing_ipa": 1}


def test_decompose_segment_combo_conventions():
    parts = cg.decompose_segment("tˤ")
    assert parts.base_key == "t"
    assert parts.modifiers == ("pharyngealized",)
    affricate = cg.decompose_segment("t͡ʃ")
    assert affricate.base_key == "t͡ʃ"  # one tied base segment


# ------------------------------------------------------------------ prompt pairs
# Conventions: build_prompt_variants.load_rows (filename/language/prompt_audio/audio/
# ipa/speaker) and eval_upb_native.select_prompt guards (prompt != target recording,
# prompt_ipa != target ipa). Fixtures follow those field names exactly.

def _prompt_fixtures(tmp_path):
    contrast = _write_jsonl(tmp_path / "contrast.jsonl", [
        {"filename": "c1.wav", "language": "fr", "audio": "/data/c1.wav",
         "prompt_audio": "/data/p_c1.wav", "ipa": "kata", "speaker": "spk_a",
         "split": {"prompt_s": 0.0, "target_start_s": 5.0}, "self_prompt": True},
        {"filename": "c2.wav", "language": "fr", "audio": "/data/c2.wav",
         "prompt_audio": "/data/p_c2.wav", "ipa": "tˤa", "speaker": "spk_b"},
        {"filename": "c3.wav", "language": "it", "audio": "/data/c3.wav",
         "prompt_audio": "/data/p_c3.wav", "ipa": "pasta", "speaker": "spk_a"},
    ])
    donor = _write_jsonl(tmp_path / "donor.jsonl", [
        {"filename": "d_fr.wav", "language": "fr", "audio": "/data/d.wav",
         "prompt_audio": "/prompts/d_fr.wav", "ipa": "bonjour", "speaker": "spk_donor",
         "prompt_ipa": "bɔ̃ʒuʁ"},
        {"filename": "d_it.wav", "language": "it", "audio": "/data/d2.wav",
         "prompt_audio": "/prompts/d_it.wav", "ipa": "ciao", "speaker": "spk_donor2"},
    ])
    parent = _write_jsonl(tmp_path / "parent.jsonl", [
        {"filename": "p_fr.wav", "language": "fr", "audio": "/data/p.wav",
         "prompt_audio": "/prompts/p_fr.wav", "ipa": "merci", "speaker": "spk_parent"},
        {"filename": "p_it.wav", "language": "it", "audio": "/data/p2.wav",
         "prompt_audio": "/prompts/p_it.wav", "ipa": "grazie", "speaker": "spk_parent2"},
    ])
    unseen = _write_jsonl(tmp_path / "unseen.jsonl", [
        {"filename": "u_fr.wav", "language": "fr", "audio": "/data/u.wav",
         "prompt_audio": "/prompts/u_fr.wav", "ipa": "oui", "speaker": "spk_unseen"},
        {"filename": "u_it.wav", "language": "it", "audio": "/data/u2.wav",
         "prompt_audio": "/prompts/u_it.wav", "ipa": "sì", "speaker": "spk_unseen2"},
    ])
    pools = {"donor": donor, "parent": parent, "unseen_speaker": unseen}
    return contrast, pools


def test_prompt_pairs_emits_three_conditions_per_contrast_row(tmp_path):
    contrast, pools = _prompt_fixtures(tmp_path)
    real, _synth, report = cg.build_panel(
        [contrast], modes=("prompt_pairs",), prompt_pools=pools, seed=0)
    assert len(real) == 9  # 3 contrast rows x 3 conditions, language-matched donors exist
    assert report["counts_by_stratum"]["prompt_pair"] == {"available": 9, "emitted": 9}
    assert report["prompt_pairs"]["emitted_per_condition"] == {
        "donor": 3, "parent": 3, "unseen_speaker": 3}
    assert report["prompt_pairs"]["unseen_disjoint"] is True
    for r in real:
        assert r["reliability"] == cg.REAL_ROW
        assert r["stratum"] == "prompt_pair"
        cond = r["challenge"]["prompt_condition"]
        assert r["prompt_variant"] == f"prompt_pair_{cond}"
        assert r["self_prompt"] is False
        assert "split" not in r and "prompt_policy" not in r and "prompt_duration" not in r
        assert r["prompt_donor_filename"] and r["prompt_donor_speaker"]
        assert r["challenge"]["donor"]["prompt_audio"] == r["prompt_audio"]
        # donor/unseen prompts are language-matched; parent prompts are
        # cross-language by design (parent voice on a foreign target).
        expected_lang = {"c3.wav": "it"}.get(r["challenge"]["original_filename"], "fr")
        assert r["prompt_audio"].startswith("/prompts/")
        if cond == "parent":
            assert ("_it" in r["prompt_audio"]) == (expected_lang == "fr")
        else:
            assert ("_it" in r["prompt_audio"]) == (expected_lang == "it")
        # donor prompt_ipa (when copied) never equals the target ipa (select_prompt guard)
        if "prompt_ipa" in r:
            assert r["prompt_ipa"].strip() != r["ipa"].strip()
    # target audio/IPA invariant across conditions (voice-prompt invariance design)
    by_file = {}
    for r in real:
        by_file.setdefault(r["challenge"]["original_filename"], set()).add((r["audio"], r["ipa"]))
    assert all(len(v) == 1 for v in by_file.values())
    # original prompt recorded for provenance; filenames unique per condition
    assert len({r["filename"] for r in real}) == len(real)
    c1 = next(r for r in real if r["filename"].startswith("c1.wav__pp_"))
    assert c1["prompt_original_audio"] == "/data/p_c1.wav"
    assert c1["challenge"]["original_filename"] == "c1.wav"


def test_prompt_pairs_unseen_speaker_overlap_fails_closed(tmp_path):
    contrast, pools = _prompt_fixtures(tmp_path)
    bad_unseen = _write_jsonl(tmp_path / "unseen_bad.jsonl", [
        {"filename": "u.wav", "language": "fr", "audio": "/data/u.wav",
         "prompt_audio": "/prompts/u.wav", "ipa": "oui", "speaker": "spk_a"},  # contrast speaker!
    ])
    pools_bad = {**pools, "unseen_speaker": bad_unseen}
    with pytest.raises(cg.ChallengeError, match="fail closed"):
        cg.build_panel([contrast], modes=("prompt_pairs",), prompt_pools=pools_bad)
    out = tmp_path / "panel.jsonl"
    code = cg.main([str(contrast), "--mode", "prompt_pairs",
                    "--prompt-pool", f"donor={pools['donor']}",
                    "--prompt-pool", f"parent={pools['parent']}",
                    "--prompt-pool", f"unseen={bad_unseen}",
                    "--out", str(out)])
    assert code == 3
    assert not out.exists()


def test_prompt_pairs_skips_condition_without_donor_and_counts_it(tmp_path):
    contrast, pools = _prompt_fixtures(tmp_path)
    donor_fr_only = _write_jsonl(tmp_path / "donor_fr.jsonl", [
        {"filename": "d_fr.wav", "language": "fr", "audio": "/data/d.wav",
         "prompt_audio": "/prompts/d_fr.wav", "ipa": "bonjour", "speaker": "spk_donor"},
    ])
    pools2 = {**pools, "donor": donor_fr_only}
    real, _synth, report = cg.build_panel(
        [contrast], modes=("prompt_pairs",), prompt_pools=pools2, seed=0)
    # the it contrast row has no donor candidate: donor condition skipped+counted
    assert report["prompt_pairs"]["skipped_no_candidate"]["donor"] == 1
    assert report["prompt_pairs"]["emitted_per_condition"]["donor"] == 2
    assert not any(r["filename"] == "c3.wav" and r["challenge"]["prompt_condition"] == "donor"
                   for r in real)


def test_prompt_pairs_requires_pools_and_mode_requires_pools(tmp_path):
    contrast, pools = _prompt_fixtures(tmp_path)
    with pytest.raises(cg.ChallengeError, match="prompt-pool"):
        cg.build_panel([contrast], modes=("prompt_pairs",))
    with pytest.raises(cg.ChallengeError, match="prompt_pairs"):
        cg.build_panel([contrast], modes=("minimal_pairs",), prompt_pools=pools)
    # CLI space-separated single-value form parses identically
    parsed = cg.parse_prompt_pool_args(
        [f"donor={pools['donor']} parent={pools['parent']} unseen={pools['unseen_speaker']}"])
    assert set(parsed) == {"donor", "parent", "unseen_speaker"}


def test_prompt_pairs_deterministic_and_cap(tmp_path):
    contrast, pools = _prompt_fixtures(tmp_path)
    bodies = []
    for tag in ("a", "b"):
        out = tmp_path / f"pp_{tag}.jsonl"
        code = cg.main([str(contrast), "--mode", "prompt_pairs",
                        "--prompt-pool", f"donor={pools['donor']}",
                        "--prompt-pool", f"parent={pools['parent']}",
                        "--prompt-pool", f"unseen={pools['unseen_speaker']}",
                        "--seed", "5", "--max-per-stratum", "4",
                        "--out", str(out), "--report", str(tmp_path / f"pp_{tag}.json")])
        assert code == 0
        bodies.append(out.read_bytes())
    assert bodies[0] == bodies[1]
    assert len(_read_jsonl(tmp_path / "pp_a.jsonl")) == 4


def test_synthetic_mode_warns_experimental_on_stderr(base_manifest, tmp_path, capsys):
    out = tmp_path / "panel.jsonl"
    code = cg.main([str(base_manifest), "--mode", "synthetic_ipa",
                    "--max-per-stratum", "1", "--out", str(out)])
    assert code == 0
    assert "Experimental" in capsys.readouterr().err
    # real-row modes stay quiet
    code = cg.main([str(base_manifest), "--mode", "minimal_pairs",
                    "--out", str(tmp_path / "panel2.jsonl")])
    assert code == 0
    assert "Experimental" not in capsys.readouterr().err
