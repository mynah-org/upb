"""experiments/prosody/replay_allocator.py: greedy minima, caps, fail-closed exits.

Hand-counted fixtures. Default config steps=100, batch=8, donor_share=.25
-> 2 donor + 6 replay rows/step -> D = 600 replay draws (the 6000-draw law
at 1000 steps). Expected draws recomputed in-test from the pool file via
exposure_audit2.scan_row, independently of the allocator's report.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ra = _load("replay_allocator", "experiments/prosody/replay_allocator.py")
ea = _load("exposure_audit2_for_allocator_tests", "experiments/r9/next/exposure_audit2.py")

Z = "zˤ"  # pharyngealised z (marked segment, single encoder key)


def _row(fn, lang, spk, ipa, ctx="x"):
    return {"filename": fn, "audio": f"{fn}.wav", "language": lang, "speaker": spk,
            "duration": 3.0, "ipa": ipa, "context": ctx}


def _world(tmp_path, rows, vuln, cons=None, config=None, tag="w"):
    cand = tmp_path / f"cand_{tag}.jsonl"
    cand.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    vp = tmp_path / f"vuln_{tag}.json"
    vp.write_text(json.dumps(vuln, ensure_ascii=False), encoding="utf-8")
    cp = tmp_path / f"config_{tag}.json"
    cp.write_text(json.dumps(config or {"steps": 100, "batch_size": 8, "donor_share": 0.25}),
                  encoding="utf-8")
    kp = None
    if cons is not None:
        kp = tmp_path / f"cons_{tag}.json"
        kp.write_text(json.dumps(cons), encoding="utf-8")
    return str(cand), str(vp), str(cp), (str(kp) if kp else None)


def _run(tmp_path, rows, vuln, cons=None, config=None, tag="w", out_tag=""):
    cand, vp, cp, kp = _world(tmp_path, rows, vuln, cons, config, tag)
    pool = tmp_path / f"pool_{tag}{out_tag}.jsonl"
    rep = tmp_path / f"report_{tag}{out_tag}.json"
    argv = ["--candidates", cand, "--config", cp, "--vulnerability", vp,
            "--out-pool", str(pool), "--out-report", str(rep)]
    if kp:
        argv += ["--constraints", kp]
    code = ra.main(argv)
    report = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else None
    pool_rows = None
    if pool.exists():
        pool_rows = [json.loads(x) for x in pool.read_text(encoding="utf-8").splitlines() if x.strip()]
    return code, report, pool_rows, pool, rep


def _fixture_a():
    rows = [
        _row("ar0", "ar", "s1", f"{Z}a", "initial"),
        _row("ar1", "ar", "s2", f"a{Z}", "final"),
        _row("ar2", "ar", "s1", f"{Z}ata", "medial"),
        _row("en0", "en", "e1", "ata"),
        _row("en1", "en", "e2", "ta", "y"),
        _row("en2", "en", "e1", "aa"),
        _row("de0", "de", "d1", "ka"),
        _row("de1", "de", "d2", "ma", "y"),
        _row("de2", "de", "d1", "na"),
    ]
    vuln = {
        "a": {"vuln": 1.0, "min_draws": 100, "source": "fixture: common-segment floor"},
        Z: {"vuln": 3.0, "min_draws": 150, "source": "fixture: marked-segment protection, cf. REPLAY_DESIGN §2"},
    }
    cons = {"speaker_min_per_language": 2, "context_classes_min": 2}
    return rows, vuln, cons


def _expected_draws(pool_rows, cap, draws):
    holders = sum(1 for r in pool_rows if ea.scan_row(r, [cap], {}).get(cap))
    return draws * holders / len(pool_rows) if pool_rows else 0.0


def test_minima_greedy_pool_and_report(tmp_path):
    rows, vuln, cons = _fixture_a()
    code, rep, pool, pool_path, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0
    assert rep["schema"] == "upb-replay-allocation/1"
    assert rep["feasible"] is True and rep["deficits"] == []
    # greedy: marked-segment rows first (vuln 3.0), tie -> smallest index
    assert [r["filename"] for r in pool] == ["ar0", "ar1"]
    assert rep["greedy_trace"][0]["candidate_index"] == 0
    assert rep["greedy_trace"][0]["filename"] == "ar0"
    # pool rows verbatim, original candidate order
    assert pool == [rows[0], rows[1]]
    # draws law: steps=100, batch=8, share=.25 -> D=600
    cfg = rep["config_summary"]
    assert (cfg["donor_rows_per_step"], cfg["replay_rows_per_step"], cfg["replay_draws_total"]) == (2, 6, 600)
    # minima met, recomputed independently from the pool file
    assert _expected_draws(pool, "a", 600) >= 100
    assert _expected_draws(pool, Z, 600) >= 150
    caps = {c["capability"]: c for c in rep["capabilities"]}
    assert caps[Z]["expected_draws"] == {"value": 600.0, "label": "EXPECTED"}
    assert caps[Z]["satisfied"] is True and caps["a"]["satisfied"] is True
    assert rep["assumed_minima"][Z]["source"].startswith("fixture:")
    assert rep["assumed_minima"][Z]["min_draws"] == 150
    # speaker constraint: only ar represented, both speakers present
    assert set(rep["per_language"]) == {"ar"}
    assert rep["per_language"]["ar"]["speakers"] == ["s1", "s2"]
    assert rep["per_language"]["ar"]["speaker_min_satisfied"] is True
    assert rep["pool"]["pool_written"] is True and len(rep["pool"]["pool_sha256"]) == 64
    assert rep["candidates"]["rows_after_filter"] == 9


def test_draws_law_kaej_scale(tmp_path):
    rows, vuln, cons = _fixture_a()
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons,
                                 config={"steps": 1000, "batch_size": 8, "donor_share": 0.25})
    assert code == 0
    assert rep["config_summary"]["replay_draws_total"] == 6000  # the 6000-draw law
    caps = {c["capability"]: c for c in rep["capabilities"]}
    assert caps[Z]["expected_draws"]["value"] == 6000.0


def test_determinism_byte_identical(tmp_path):
    rows, vuln, cons = _fixture_a()
    code1, rep1, pool1, pool_p1, rep_p1 = _run(tmp_path, rows, vuln, cons, out_tag="1")
    code2, rep2, pool2, pool_p2, rep_p2 = _run(tmp_path, rows, vuln, cons, out_tag="2")
    assert code1 == code2 == 0
    assert pool_p1.read_bytes() == pool_p2.read_bytes()
    assert rep_p1.read_bytes() == rep_p2.read_bytes()


def test_budget_cap_from_constraints(tmp_path):
    rows, vuln, cons = _fixture_a()
    cons = dict(cons, max_pool_rows=1)
    code, rep, pool, pool_path, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 1                      # 1 row cannot give ar 2 speakers
    assert rep["feasible"] is False
    assert rep["constraints"]["max_pool_rows_effective"] == 1
    assert rep["constraints"]["max_pool_rows_sources"] == ["constraints.max_pool_rows=1"]
    assert rep["pool"]["pool_rows"] == 1 and rep["pool"]["pool_written"] is False
    assert pool is None and not pool_path.exists()
    assert any("speaker" in d for d in rep["deficits"])


def test_budget_cap_from_config(tmp_path):
    rows, vuln, cons = _fixture_a()
    code, rep, pool, pool_path, _ = _run(
        tmp_path, rows, vuln, cons,
        config={"steps": 100, "batch_size": 8, "donor_share": 0.25, "max_replay_rows": 1})
    assert code == 1
    assert rep["constraints"]["max_pool_rows_effective"] == 1
    assert rep["constraints"]["max_pool_rows_sources"] == ["config.max_replay_rows=1"]
    assert pool is None and not pool_path.exists()


def test_speaker_minimum_drives_second_row(tmp_path):
    rows = [_row("en0", "en", "e1", "ata"), _row("en1", "en", "e2", "ata"),
            _row("en2", "en", "e1", "ta"), _row("de0", "de", "d1", "ka")]
    vuln = {"a": {"vuln": 1.0, "min_draws": 100, "source": "fixture"}}
    cons = {"speaker_min_per_language": 2, "context_classes_min": 1}
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0
    # one en row meets draws but not the 2-speaker minimum; a de row cannot help en
    assert [r["filename"] for r in pool] == ["en0", "en1"]
    assert set(rep["per_language"]) == {"en"}
    assert rep["per_language"]["en"]["speaker_count"] == 2


def test_context_minimum_drives_second_row(tmp_path):
    rows = [_row("r0", "en", "e1", "ata", "alpha"), _row("r1", "en", "e1", "aa", "alpha"),
            _row("r2", "en", "e2", "ta", "beta")]
    vuln = {"a": {"vuln": 1.0, "min_draws": 100, "source": "fixture"}}
    cons = {"speaker_min_per_language": 1, "context_classes_min": 2}
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0
    assert [r["filename"] for r in pool] == ["r0", "r2"]
    caps = {c["capability"]: c for c in rep["capabilities"]}
    assert caps["a"]["context_classes_in_pool"] == ["alpha", "beta"]


def test_constraint_defaults_echoed(tmp_path):
    rows = [_row("r0", "en", "s1", "ata", "x"), _row("r1", "en", "s2", "ata", "x"),
            _row("r2", "en", "s3", "ata", "y"), _row("r3", "en", "s4", "ata", "y")]
    vuln = {"a": {"vuln": 1.0, "min_draws": 100, "source": "fixture"}}
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons={})
    assert code == 0
    assert rep["constraints"]["speaker_min_per_language"] == 4   # §5 defaults
    assert rep["constraints"]["context_classes_min"] == 2
    assert rep["per_language"]["en"]["speaker_count"] == 4
    assert len(pool) == 4


def test_min_hits_floor(tmp_path):
    rows = [_row("r0", "en", "e1", "aa"), _row("r1", "en", "e2", "ta")]
    vuln = {"a": {"vuln": 1.0, "min_draws": 0, "min_hits": 1000, "source": "fixture"}}
    cons = {"speaker_min_per_language": 1, "context_classes_min": 1}
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0
    assert [r["filename"] for r in pool] == ["r0"]   # E[hits] = 600*2/1 = 1200 >= 1000
    caps = {c["capability"]: c for c in rep["capabilities"]}
    assert caps["a"]["expected_hits"] == {"value": 1200.0, "label": "EXPECTED"}
    assert rep["assumed_minima"]["a"]["min_hits"] == 1000


def test_missing_provenance_refused(tmp_path):
    rows, vuln, cons = _fixture_a()
    bad = {"a": {"vuln": 1.0, "min_draws": 100}}   # no source
    code, rep, pool, pool_path, rep_path = _run(tmp_path, rows, bad, cons, tag="p1")
    assert code == 2 and rep is None and pool is None
    assert not pool_path.exists() and not rep_path.exists()
    bad2 = {"a": {"vuln": 1.0, "min_draws": 100, "source": "  "}}   # blank provenance
    code2, rep2, _, _, _ = _run(tmp_path, rows, bad2, cons, tag="p2")
    assert code2 == 2 and rep2 is None
    bad3 = {"a": {"min_draws": 100, "source": "fixture"}}           # no vuln
    code3, rep3, _, _, _ = _run(tmp_path, rows, bad3, cons, tag="p3")
    assert code3 == 2 and rep3 is None
    with pytest.raises(ValueError, match="provenance"):
        ra.load_vulnerability(_world(tmp_path, rows, bad, cons, tag="p4")[1])


def test_unknown_capability_infeasible(tmp_path):
    rows, vuln, cons = _fixture_a()
    vuln = dict(vuln, q={"vuln": 1.0, "min_draws": 10, "source": "fixture: absent segment"})
    code, rep, pool, pool_path, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 1
    assert rep["feasible"] is False
    assert rep["unknown_capabilities"] == ["q"]
    assert any("unknown capability" in d for d in rep["deficits"])
    assert pool is None and not pool_path.exists()


def test_unsatisfiable_minimum_infeasible(tmp_path):
    rows, vuln, cons = _fixture_a()
    vuln = {"a": {"vuln": 1.0, "min_draws": 10000, "source": "fixture: impossible floor"}}
    code, rep, pool, pool_path, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 1 and rep["feasible"] is False
    assert rep["sum_min_draws_exceeds_budget"] is True   # max E[draws] is D=600
    assert any(d.startswith("a:") for d in rep["deficits"])
    assert pool is None and not pool_path.exists()


def test_sum_exceeds_budget_but_overlap_feasible(tmp_path):
    # §3.3's sum identity assumes disjoint draws; co-occurring capabilities can
    # jointly exceed D and still be feasible (documented deviation, warning only).
    rows, vuln, cons = _fixture_a()
    vuln = {"a": {"vuln": 1.0, "min_draws": 500, "source": "fixture"},
            Z: {"vuln": 3.0, "min_draws": 500, "source": "fixture"}}
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0
    assert rep["sum_min_draws"] == 1000 > rep["draws_budget"] == 600
    assert rep["sum_min_draws_exceeds_budget"] is True
    assert any("exceeds total replay draws" in w for w in rep["warnings"])
    assert [r["filename"] for r in pool] == ["ar0", "ar1"]


def test_replay_languages_filter_can_starve_capability(tmp_path):
    # SEQ46-01 shape: filtering candidates by replay_languages removes every
    # z-marked row -> the capability must surface as unknown, never silently pass.
    rows, vuln, cons = _fixture_a()
    code, rep, pool, pool_path, _ = _run(
        tmp_path, rows, vuln, cons,
        config={"steps": 100, "batch_size": 8, "donor_share": 0.25, "replay_languages": "en"})
    assert code == 1
    assert rep["candidates"]["rows_after_filter"] == 3
    assert rep["unknown_capabilities"] == [Z]
    assert pool is None and not pool_path.exists()


def test_missing_config_fields_refused(tmp_path):
    rows, vuln, cons = _fixture_a()
    code, rep, pool, pool_path, rep_path = _run(
        tmp_path, rows, vuln, cons, config={"batch_size": 8, "donor_share": 0.25})
    assert code == 2 and rep is None and pool is None
    assert not pool_path.exists() and not rep_path.exists()


def test_speaker_entry_does_not_block_coverage(tmp_path):
    # Regression (simulation finding 2026-12-27): "q" is carried only by zz
    # rows and is low-vulnerability (v=0.1); under a unified gain the
    # speaker-entry cost of zz (speaker_min=4) outweighs q's total possible
    # gain (0.1 draws + 0.5 context = 0.6 < 0.75 entry) and coverage stalls
    # before zz is ever entered. Phased greedy must enter zz in phase A.
    rows = [_row("en0", "en", "e1", "ata", "x"), _row("en1", "en", "e2", "ata", "y"),
            _row("en2", "en", "e3", "ata", "x"), _row("en3", "en", "e4", "ata", "y"),
            _row("zz0", "zz", "b1", "qq", "x"), _row("zz1", "zz", "b2", "qq", "y"),
            _row("zz2", "zz", "b3", "qq", "x"), _row("zz3", "zz", "b4", "qq", "y")]
    vuln = {"a": {"vuln": 1.0, "min_draws": 10, "source": "fixture"},
            "q": {"vuln": 0.1, "min_draws": 10, "source": "fixture: zz-only low-vuln cap"}}
    cons = {"speaker_min_per_language": 4, "context_classes_min": 2}
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0 and rep["feasible"] is True
    assert [r["filename"] for r in pool] == [f"en{i}" for i in range(4)] + [f"zz{i}" for i in range(4)]
    assert set(rep["per_language"]) == {"en", "zz"}


def test_context_classes_secondary_field():
    # Neon 2026-12-27: hits come from ALL phone fields; contexts must too.
    # Cap only in secondary field "phones" -> class from that field, and a
    # hit with no determinable class contributes NO class (never "unknown").
    row = {"filename": "x", "ipa": "ata", "phones": f"a{Z}"}
    assert ra.context_classes(row, Z, ea) == {"word_final"}
    row2 = {"filename": "x", "ipa": f"{Z}a {Z}", "context": ""}
    assert ra.context_classes(row2, Z, ea) == {"word_initial", "sole"}


def test_unknown_context_never_satisfies_minimum(tmp_path):
    # evaluate_pool must never count a literal "unknown" context member
    # toward context_classes_min (defense in depth; precompute_rows now
    # emits empty class sets instead of the sentinel).
    rows = [_row("en0", "en", "e1", "ata"), _row("en1", "en", "e2", "ata")]
    vuln = {Z: {"vuln": 1.0, "min_draws": 10, "min_hits": None, "source": "fixture"}}
    hits = [{Z: 1}, {Z: 1}]
    ctx = [{Z: frozenset({"unknown"})}, {Z: frozenset({"unknown"})}]
    er = ra.load_exposure_replay()
    ev = ra.evaluate_pool([0, 1], rows, hits, ctx, vuln, 600, 0, 2, er)
    cap = ev["per_capability"][0]
    assert cap["context_classes_in_pool"] == [] and cap["context_satisfied"] is False


def test_duplicate_candidates(tmp_path):
    rows, vuln, cons = _fixture_a()
    # identical duplicate (same file passed twice) -> dropped, counted
    cand, vp, cp, kp = _world(tmp_path, rows, vuln, cons)
    pool = tmp_path / "pool_dup.jsonl"; rep = tmp_path / "rep_dup.json"
    code = ra.main(["--candidates", cand, "--candidates", cand, "--config", cp,
                    "--vulnerability", vp, "--constraints", kp,
                    "--out-pool", str(pool), "--out-report", str(rep)])
    repj = json.loads(rep.read_text(encoding="utf-8"))
    assert code == 0 and repj["candidates"]["duplicates_dropped"] == len(rows)
    # conflicting duplicate under one filename -> fail closed (exit 2)
    bad = [dict(rows[0]), dict(rows[0], speaker="OTHER")]
    cand2, vp2, cp2, kp2 = _world(tmp_path, bad, vuln, cons, tag="conf")
    code2 = ra.main(["--candidates", cand2, "--config", cp2, "--vulnerability", vp2,
                     "--constraints", kp2, "--out-pool", str(tmp_path / "p2.jsonl"),
                     "--out-report", str(tmp_path / "r2.json")])
    assert code2 == 2


def test_stratified_config_refused(tmp_path):
    rows, vuln, cons = _fixture_a()
    code, rep, pool, _, _ = _run(
        tmp_path, rows, vuln, cons,
        config={"steps": 100, "batch_size": 8, "donor_share": 0.25,
                "replay_stratified": True})
    assert code == 2 and rep is None


def test_missing_language_rows_dropped(tmp_path):
    rows, vuln, cons = _fixture_a()
    rows = rows + [{"filename": "nolang", "audio": "nolang.wav", "speaker": "s9",
                    "duration": 3.0, "ipa": Z, "context": "x"}]
    code, rep, pool, _, _ = _run(tmp_path, rows, vuln, cons)
    assert code == 0
    assert rep["candidates"]["dropped_missing_language_or_speaker"] == 1
    assert all(r["filename"] != "nolang" for r in pool)
    assert rep["constraints"]["constraints_not_enforced"] == [
        "duration_quantiles", "eos_bearing_rows"]


def test_speaker_repair_not_masked_by_context_shortfall():
    # Regression (real-manifest audit 2026-12-26): Phase B speaker repair
    # must run even when a context-class shortfall remains unsatisfiable.
    # Cap x exists in one context class only; de enters the pool via x.
    rows = [
        {"language": "de", "speaker": "s1"},
        {"language": "de", "speaker": "s2"},
        {"language": "de", "speaker": "s3"},
        {"language": "de", "speaker": "s4"},
        {"language": "en", "speaker": "e1"},
        {"language": "en", "speaker": "e2"},
    ]
    hits = [{"x": 1}, {}, {}, {}, {"y": 1}, {"y": 1}]
    ctx = [{"x": frozenset({"only"})}, {}, {}, {},
           {"y": frozenset({"a"})}, {"y": frozenset({"b"})}]
    vuln = {"x": {"vuln": 1.0, "min_draws": 10, "min_hits": None, "source": "regression fixture"},
            "y": {"vuln": 1.0, "min_draws": 10, "min_hits": None, "source": "regression fixture"}}
    er = ra.load_exposure_replay()
    out = ra.allocate(rows, hits, ctx, vuln, 6000, 4, 2, 100, er)
    defs = " | ".join(out["deficits"])
    assert out["feasible"] is False
    assert "de: 1 distinct speakers" not in defs  # de repaired to 4 speakers
    assert "x: context classes" in defs          # x ctx unsatisfiable: named
    assert "en:" in defs and "speakers" in defs  # en has only 2 rows: named


def test_per_capability_context_override():
    # Per-capability context_classes_min override wins over the global
    # constraint (real-manifest audit: click holders exist in one class only).
    rows = [{"language": "xh", "speaker": f"s{i}"} for i in range(4)]
    hits = [{"ǃ": 1}] * 4
    ctx = [{"ǃ": frozenset({"word_medial"})}] * 4
    er = ra.load_exposure_replay()
    base = {"ǃ": {"vuln": 1.0, "min_draws": 10, "min_hits": None,
                  "source": "override fixture"}}
    out = ra.allocate(rows, hits, ctx, base, 6000, 4, 2, 100, er)
    assert out["feasible"] is False  # global ctx_min=2 unsatisfiable
    ov = {"ǃ": dict(base["ǃ"], context_classes_min=1)}
    out2 = ra.allocate(rows, hits, ctx, ov, 6000, 4, 2, 100, er)
    assert out2["feasible"] is True
    cap = out2["evaluation"]["per_capability"][0]
    assert cap["context_classes_required"] == 1 and cap["context_satisfied"] is True


def test_empty_candidates_infeasible(tmp_path):
    code, rep, pool, pool_path, _ = _run(
        tmp_path, [], {"a": {"vuln": 1.0, "min_draws": 10, "source": "fixture"}},
        {"speaker_min_per_language": 1, "context_classes_min": 1})
    assert code == 1 and rep["feasible"] is False
    assert any("empty" in d for d in rep["deficits"])
    assert pool is None and not pool_path.exists()
