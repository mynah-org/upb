"""The audit ledger's consistency rules and release gate (tools/r9/v3/audit_ledger.py): the gate must refuse a
stage while a blocking finding is unresolved, while the ledger is inconsistent, or while the evidence on disk is
missing, failing or produced by another code revision."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_ledger", ROOT / "tools" / "r9" / "v3" / "audit_ledger.py")
al = importlib.util.module_from_spec(spec)
spec.loader.exec_module(al)
T = "tests/test_x.py::test_it"


def world(tmp_path):
    """A deployed tree with one source file, passing test evidence and one run, and a ledger that points at it."""
    v3 = tmp_path / "v3"; (v3 / "upbn").mkdir(parents=True)
    (v3 / "upbn" / "acquire3.py").write_text("code 1\n")
    file_digest = hashlib.sha256(b"code 1\n").hexdigest()
    (v3 / "SOURCES.sha256").write_text(f"{file_digest}  upbn/acquire3.py\n")
    digest = al.sha256(str(v3 / "SOURCES.sha256"))
    ev = tmp_path / "runs" / "E"; (ev / "train").mkdir(parents=True)
    (ev / "tests_worker.json").write_text(json.dumps({"status": "COMPLETE", "sources_digest": digest, "passed": [T], "mutations": {"m": "DETECTED"}}))
    (ev / "tests_repo.json").write_text(json.dumps({"status": "COMPLETE", "git_commit": "abc", "tree_digest": "tree1", "passed": ["tests/test_y.py::test_ops"]}))
    (ev / "fact.json").write_text(json.dumps({"status": "COMPLETE", "generated_at": "t", "sources_digest": digest}))
    (ev / "smoke.json").write_text(json.dumps({"status": "COMPLETE"}))
    (ev / "train" / "config.json").write_text(json.dumps({"sources": {"upbn/acquire3.py": file_digest}}))
    base = {"source": "review", "source_ref": "D-1", "severity": "HIGH", "class": "trainer", "description": "d", "verification": "v", "patch": "c1"}
    ledger = {"final_revision": {"sources_digest": digest, "sources_file": "v3/SOURCES.sha256", "repo_commit": "abc", "repo_tree_digest": "tree1"}, "stages": ["R10", "LATER"],
              "stage_evidence": {"R10": ["TW", "TR", "SMOKE", "FACT"]},
              "evidence": {"TW": {"kind": "tests", "where": "worker", "path": "runs/E/tests_worker.json"}, "TR": {"kind": "tests", "where": "repo", "path": "runs/E/tests_repo.json"},
                           "SMOKE": {"kind": "run", "path": "runs/E/smoke.json", "config": "runs/E/train/config.json"},
                           "FACT": {"kind": "record", "sources_bound": True, "path": "runs/E/fact.json"}},
              "findings": [{**base, "id": "A", "status": "VERIFIED", "blocks": ["R10"], "regression_tests": [T], "mutation_tests": ["mutation:m"], "execution_evidence": ["SMOKE"], "validated_revision": digest},
                           {**base, "id": "B", "status": "REJECTED", "blocks": ["R10"], "rationale": "not a defect"},
                           {**base, "id": "C", "status": "DEFERRED", "blocks": [], "rationale": "later", "mitigation": "guard"},
                           {**base, "id": "D", "status": "OPEN", "blocks": ["LATER"], "verification": ""}]}
    return ledger, str(tmp_path)


def run(ledger, root, stage="R10"):
    return al.gate(ledger, stage, root, "sha", "now")


def test_gate_passes_when_every_blocking_finding_is_verified_on_the_final_revision(tmp_path):
    ledger, root = world(tmp_path)
    assert al.check(ledger) == []
    res = run(ledger, root)
    assert res["status"] == "COMPLETE" and res["deferred_non_blocking"] == [{"id": "C", "rationale": "later", "mitigation": "guard"}]
    assert run(ledger, root, "LATER")["status"] == "FAILED"            # the open finding blocks its own stage, not this one
    assert run(ledger, None)["status"] == "FAILED"                     # without the evidence on disk the gate never passes
    tw = Path(root) / "runs" / "E" / "tests_worker.json"            # a parametrised test is named by its base id
    tw.write_text(json.dumps({"status": "COMPLETE", "sources_digest": ledger["final_revision"]["sources_digest"], "passed": [T + "[a]", T + "[b]"], "mutations": {"m": "DETECTED"}}))
    assert run(ledger, root)["status"] == "COMPLETE"


def test_gate_refuses_an_unresolved_blocking_finding(tmp_path):
    for status in ("OPEN", "CONFIRMED", "PATCHED", "DEFERRED"):
        ledger, root = world(tmp_path / status)
        f = ledger["findings"][0]
        f.update(status=status, rationale="r", mitigation="m")
        res = run(ledger, root)
        assert res["status"] == "FAILED" and [b["id"] for b in res["blocking_unresolved"]] == ["A"], status


def test_patched_is_not_verified_and_verified_needs_proof_on_the_final_revision(tmp_path):
    ledger, root = world(tmp_path)
    f = ledger["findings"][0]
    for change in ({"regression_tests": [], "mutation_tests": [], "execution_evidence": []}, {"validated_revision": "0" * 64}, {"verification": ""}, {"patch": ""}):
        broken = copy.deepcopy(ledger); broken["findings"][0].update(change)
        assert al.check(broken) and run(broken, root)["status"] == "FAILED", change
    assert al.check(ledger) == [] and f["status"] == "VERIFIED"


def test_ledger_consistency_rules(tmp_path):
    ledger, _ = world(tmp_path)
    cases = [lambda L: L["findings"].append(copy.deepcopy(L["findings"][0])),                       # duplicate id
             lambda L: L["findings"][1].update(rationale=""),                                         # rejected without rationale
             lambda L: L["findings"][2].update(mitigation=""),                                        # deferred without mitigation
             lambda L: L["findings"][0].update(overlaps=["NOPE"]),                                    # dangling reference
             lambda L: L["findings"][0].update(regression_of=["NOPE"]),
             lambda L: L["findings"][0].update(execution_evidence=["NOPE"]),
             lambda L: L["findings"][0].update(blocks=["NOPE"]),
             lambda L: L["findings"][0].update(status="DONE"),
             lambda L: L["findings"][0].update(regression_tests=["just a name"]),
             lambda L: L["findings"][0].pop("severity")]
    for i, mutate in enumerate(cases):
        L = copy.deepcopy(ledger); mutate(L)
        assert al.check(L), i


def test_gate_refuses_evidence_from_another_revision(tmp_path):
    ledger, root = world(tmp_path)
    # the deployed file changes after the evidence was produced (a deployment across a gate run)
    (Path(root) / "v3" / "upbn" / "acquire3.py").write_text("code 2\n")
    assert any("differs from the final revision" in p for p in run(ledger, root)["evidence_problems"])
    ledger, root = world(tmp_path / "b")
    cfg = Path(root) / "runs" / "E" / "train" / "config.json"
    cfg.write_text(json.dumps({"sources": {"upbn/acquire3.py": "0" * 64}}))                         # the run used another file
    assert any("produced with another" in p for p in run(ledger, root)["evidence_problems"])
    ledger, root = world(tmp_path / "c")
    tw = Path(root) / "runs" / "E" / "tests_worker.json"
    tw.write_text(json.dumps({"status": "COMPLETE", "sources_digest": "0" * 64, "passed": [T], "mutations": {"m": "DETECTED"}}))
    assert any("not the final revision" in p for p in run(ledger, root)["evidence_problems"])
    ledger, root = world(tmp_path / "d")
    (Path(root) / "v3" / "SOURCES.sha256").write_text("changed\n")                                  # the source list itself
    assert run(ledger, root)["status"] == "FAILED"


def test_gate_refuses_missing_failing_or_incomplete_evidence(tmp_path):
    ledger, root = world(tmp_path)
    (Path(root) / "runs" / "E" / "smoke.json").write_text(json.dumps({"status": "FAILED"}))
    assert run(ledger, root)["status"] == "FAILED"
    ledger, root = world(tmp_path / "b")
    (Path(root) / "runs" / "E" / "smoke.json").unlink()
    assert run(ledger, root)["status"] == "FAILED"
    ledger, root = world(tmp_path / "c")
    tw = Path(root) / "runs" / "E" / "tests_worker.json"
    tw.write_text(json.dumps({"status": "COMPLETE", "sources_digest": ledger["final_revision"]["sources_digest"], "passed": [], "mutations": {"m": "DETECTED"}}))
    assert any("not in the passed list" in p for p in run(ledger, root)["evidence_problems"])        # the named test did not run
    ledger, root = world(tmp_path / "d")
    tw = Path(root) / "runs" / "E" / "tests_worker.json"
    tw.write_text(json.dumps({"status": "COMPLETE", "sources_digest": ledger["final_revision"]["sources_digest"], "passed": [T], "mutations": {"m": "NOT_DETECTED"}}))
    assert any("mutation:m" in p for p in run(ledger, root)["evidence_problems"])
    ledger, root = world(tmp_path / "e")
    (Path(root) / "runs" / "E" / "tests_repo.json").write_text(json.dumps({"status": "COMPLETE", "git_commit": "other", "passed": []}))
    assert run(ledger, root)["status"] == "FAILED"
    for body in ({"status": "COMPLETE", "git_commit": "abc", "tree_digest": "other tree", "passed": []},      # LO-13: same commit string, other files
                 {"status": "COMPLETE", "git_commit": "abc", "passed": []}):
        ledger, root = world(tmp_path / ("t" + str(len(body))))
        (Path(root) / "runs" / "E" / "tests_repo.json").write_text(json.dumps(body))
        assert any("tree" in p for p in run(ledger, root)["evidence_problems"]), body
    for body in ({"status": "COMPLETE", "sources_digest": ledger["final_revision"]["sources_digest"]},              # a record without a date
                 {"status": "COMPLETE", "generated_at": "t", "sources_digest": "0" * 64},                            # from another revision
                 {"status": "COMPLETE", "generated_at": "t"}):
        ledger, root = world(tmp_path / ("r" + str(len(str(body)))))
        (Path(root) / "runs" / "E" / "fact.json").write_text(json.dumps(body))
        assert run(ledger, root)["status"] == "FAILED", body


def test_the_real_ledger_is_consistent_and_rendered():
    path = ROOT / "reviews" / "20261210_neon_r3_audit" / "AUDIT_LEDGER.json"
    if not path.exists():
        pytest.skip("local-only ledger records absent in public checkout")
    ledger = json.load(open(path, encoding="utf-8"))
    assert al.check(ledger) == []
    assert (path.parent / "AUDIT_LEDGER.md").read_text(encoding="utf-8") == al.render(ledger)       # the rendered copy is current
    ids = [f["id"] for f in ledger["findings"]]
    assert len(ids) == len(set(ids)) >= 100
    for f in ledger["findings"]:                                                                    # a regression carries its origin
        if "regression" in f["source_ref"]:
            assert f["regression_of"], f["id"]


def test_a_stage_inherits_the_blocking_findings_and_evidence_of_the_stages_it_includes(tmp_path):
    ledger, root = world(tmp_path)
    ledger["stages"].append("C1"); ledger["stage_includes"] = {"C1": ["R10", "LATER"]}
    assert [f["id"] for f in al.unresolved(ledger, "C1")] == ["D"]                    # the open finding of LATER blocks C1
    assert run(ledger, root, "C1")["status"] == "FAILED"
    ledger["findings"][3].update(status="REJECTED", verification="v", rationale="r")
    assert run(ledger, root, "C1")["status"] == "COMPLETE"
    (Path(root) / "runs" / "E" / "smoke.json").write_text(json.dumps({"status": "FAILED"}))   # evidence required by R10
    assert run(ledger, root, "C1")["status"] == "FAILED"
    bad = copy.deepcopy(ledger); bad["stage_includes"] = {"C1": ["NOPE"]}
    assert al.check(bad)
    bad = copy.deepcopy(ledger); bad["stage_evidence"]["C1"] = ["NOPE"]
    assert al.check(bad)


def test_no_finding_ever_disappears_from_the_ledger():
    """Every id that was ever committed must still be there (an edit of the ledger source dropped one on 2026-12-10)."""
    import subprocess
    path = "reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json"
    if not (ROOT / path).exists():
        pytest.skip("local-only ledger records absent in public checkout")
    now = {f["id"] for f in json.load(open(ROOT / path, encoding="utf-8"))["findings"]}
    revs = subprocess.run(["git", "log", "--format=%h", "--", path], cwd=ROOT, capture_output=True, text=True).stdout.split()
    for rev in revs:
        shown = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True)
        if shown.returncode != 0:
            continue  # absent at this revision (e.g. the 2026-12-29 local-only untrack)
        old = shown.stdout
        lost = {f["id"] for f in json.loads(old)["findings"]} - now
        assert not lost, (rev, sorted(lost))


def test_a_patched_finding_can_be_resolved_for_the_gate_only_by_its_named_evidence(tmp_path):
    ledger, root = world(tmp_path)
    f = ledger["findings"][0]
    f.update(status="PATCHED", regression_tests=[], mutation_tests=[], execution_evidence=[], auto_verify=["SMOKE"])
    f.pop("validated_revision")
    assert al.check(ledger) == []
    res = run(ledger, root)
    assert res["status"] == "COMPLETE" and res["resolved_by_evidence_only"] == ["A"] and res["counts"]["PATCHED"] == 1    # still PATCHED in the ledger
    (Path(root) / "runs" / "E" / "smoke.json").write_text(json.dumps({"status": "FAILED"}))
    assert run(ledger, root)["status"] == "FAILED"
    (Path(root) / "runs" / "E" / "smoke.json").unlink()
    assert run(ledger, root)["status"] == "FAILED"
    ledger, root = world(tmp_path / "b")
    ledger["findings"][0].update(status="PATCHED", auto_verify=[])                     # PATCHED without named evidence still blocks
    assert run(ledger, root)["status"] == "FAILED"
    bad, _ = world(tmp_path / "c")
    bad["findings"][0]["auto_verify"] = ["SMOKE"]                                      # not allowed on a VERIFIED finding
    assert al.check(bad)
    bad["findings"][0].update(status="PATCHED", auto_verify=["NOPE"])
    assert al.check(bad)


def test_worker_overrides_point_the_same_evidence_at_other_paths(tmp_path):
    ledger, root = world(tmp_path)
    assert al.gate(ledger, "R10", root, "sha", "now", "w2")["status"] == "FAILED"      # no paths defined for that worker
    other = Path(root) / "peer" / "runs" / "E"; (other / "train").mkdir(parents=True)
    (other / "smoke.json").write_text((Path(root) / "runs" / "E" / "smoke.json").read_text())
    (other / "train" / "config.json").write_text((Path(root) / "runs" / "E" / "train" / "config.json").read_text())
    (Path(root) / "runs" / "E" / "smoke.json").unlink()                               # on this worker it only exists under peer/
    ledger["evidence_by_worker"] = {"w2": {"SMOKE": {"path": "peer/runs/E/smoke.json", "config": "peer/runs/E/train/config.json"}}}
    assert run(ledger, root)["status"] == "FAILED"
    res = al.gate(ledger, "R10", root, "sha", "now", "w2")
    assert res["status"] == "COMPLETE" and res["worker"] == "w2"
    (other / "train" / "config.json").write_text(json.dumps({"sources": {"upbn/acquire3.py": "0" * 64}}))    # still checked against the deployed sources
    assert al.gate(ledger, "R10", root, "sha", "now", "w2")["status"] == "FAILED"


def test_a_later_revision_beside_the_final_one_binds_its_own_stage_and_evidence(tmp_path):
    """Revision 4 lives in its own directory; revision 3 stays deployed and pinned. A stage bound to the later revision
    needs BOTH deployed intact, its own evidence produced on the later sources, and a finding verified on the later
    revision resolves only stages that train with it."""
    ledger, root = world(tmp_path)
    v4 = Path(root) / "v4"; (v4 / "upbn").mkdir(parents=True)
    (v4 / "upbn" / "acquire3.py").write_text("code 4\n")
    fd4 = hashlib.sha256(b"code 4\n").hexdigest()
    (v4 / "SOURCES.sha256").write_text(f"{fd4}  upbn/acquire3.py\n")
    d4 = al.sha256(str(v4 / "SOURCES.sha256"))
    ev = Path(root) / "runs" / "E4"; (ev / "train").mkdir(parents=True)
    (ev / "tests_worker.json").write_text(json.dumps({"status": "COMPLETE", "sources_digest": d4, "passed": [T + "_r4"], "mutations": {}}))
    (ev / "smoke.json").write_text(json.dumps({"status": "COMPLETE", "sources": {"upbn/acquire3.py": fd4}}))
    (ev / "fact.json").write_text(json.dumps({"status": "COMPLETE", "generated_at": "t", "sources_digest": d4}))
    ledger["revisions"] = {"r4": {"sources_digest": d4, "sources_file": "v4/SOURCES.sha256"}}
    ledger["stages"] += ["NEW"]; ledger["stage_revision"] = {"NEW": "r4"}; ledger["stage_includes"] = {"NEW": ["R10"]}
    ledger["evidence"].update({"TW4": {"kind": "tests", "where": "worker", "revision": "r4", "path": "runs/E4/tests_worker.json"},
                               "SMOKE4": {"kind": "peer_run", "revision": "r4", "path": "runs/E4/smoke.json"},
                               "FACT4": {"kind": "record", "sources_bound": True, "revision": "r4", "path": "runs/E4/fact.json"}})
    ledger["stage_evidence"]["NEW"] = ["TW4", "SMOKE4", "FACT4"]
    base = {k: ledger["findings"][0][k] for k in ("source", "source_ref", "severity", "class", "description", "verification", "patch")}
    ledger["findings"].append({**base, "id": "N", "status": "VERIFIED", "blocks": ["NEW"], "regression_tests": [T + "_r4"], "execution_evidence": ["SMOKE4"], "validated_revision": d4})
    assert al.check(ledger) == []
    assert run(ledger, root, "NEW")["status"] == "COMPLETE", run(ledger, root, "NEW")
    assert run(ledger, root)["status"] == "COMPLETE"                    # the base stage does not need the later revision's evidence
    for breakage, needle in ((lambda: (v4 / "upbn" / "acquire3.py").write_text("edited\n"), "differs from revision r4"),
                             (lambda: (ev / "tests_worker.json").write_text(json.dumps({"status": "COMPLETE", "sources_digest": ledger["final_revision"]["sources_digest"], "passed": [T + "_r4"]})), "not the final revision"),
                             (lambda: (ev / "smoke.json").write_text(json.dumps({"status": "COMPLETE", "sources": {"upbn/acquire3.py": "0" * 64}})), "produced with another"),
                             (lambda: (ev / "fact.json").write_text(json.dumps({"status": "COMPLETE", "generated_at": "t", "sources_digest": ledger["final_revision"]["sources_digest"]})), "not the final revision"),
                             (lambda: (Path(root) / "v3" / "upbn" / "acquire3.py").write_text("edited\n"), "differs from the final revision")):
        saved = {p: p.read_text() for p in (v4 / "upbn" / "acquire3.py", ev / "tests_worker.json", ev / "smoke.json", ev / "fact.json", Path(root) / "v3" / "upbn" / "acquire3.py")}
        breakage()
        res = run(ledger, root, "NEW")
        assert res["status"] == "FAILED" and any(needle in p for p in res["evidence_problems"]), (needle, res["evidence_problems"])
        for p, text in saved.items():
            p.write_text(text)
    assert run(ledger, root, "NEW")["status"] == "COMPLETE"
    # evidence of the later revision cannot serve a stage that trains with the final one
    other = copy.deepcopy(ledger); other["stage_evidence"]["R10"] = other["stage_evidence"]["R10"] + ["SMOKE4"]
    assert any("not the revision of stage R10" in p for p in run(other, root)["evidence_problems"])
    # a finding verified on the later revision must block only stages bound to it
    wrong = copy.deepcopy(ledger); wrong["findings"][-1]["blocks"] = ["NEW", "R10"]
    assert any("does not train with that revision" in p for p in al.check(wrong))
    unknown = copy.deepcopy(ledger); unknown["stage_revision"] = {"NEW": "r9"}
    assert al.check(unknown) != []


def test_on_demand_test_evidence_is_needed_only_by_the_stages_whose_findings_name_it(tmp_path):
    """Linux-only test evidence (recovery, control groups) must not become a requirement of every stage: a missing or
    stale file there would stop unrelated, validated work. It is checked when a blocking finding of the stage names it."""
    ledger, root = world(tmp_path)
    ledger["evidence"]["TL"] = {"kind": "tests", "where": "repo", "on_demand": True, "path": "runs/E/tests_linux.json"}
    assert run(ledger, root)["status"] == "COMPLETE"                                  # absent, and nobody needs it
    base = {k: ledger["findings"][0][k] for k in ("source", "source_ref", "severity", "class", "description", "verification", "patch")}
    ledger["stages"] += ["DEPLOY"]
    ledger["findings"].append({**base, "id": "L", "status": "VERIFIED", "blocks": ["DEPLOY"], "regression_tests": ["tests/test_l.py::test_linux_only"], "execution_evidence": ["TL"],
                               "validated_revision": ledger["final_revision"]["sources_digest"]})
    assert run(ledger, root, "DEPLOY")["status"] == "FAILED" and run(ledger, root)["status"] == "COMPLETE"
    (Path(root) / "runs" / "E" / "tests_linux.json").write_text(json.dumps({"status": "COMPLETE", "git_commit": "abc", "tree_digest": "tree1", "passed": ["tests/test_l.py::test_linux_only"]}))
    assert run(ledger, root, "DEPLOY")["status"] == "COMPLETE"
    (Path(root) / "runs" / "E" / "tests_linux.json").write_text(json.dumps({"status": "COMPLETE", "git_commit": "abc", "tree_digest": "OLD", "passed": ["tests/test_l.py::test_linux_only"]}))
    assert run(ledger, root, "DEPLOY")["status"] == "FAILED"                          # produced on another tree


def test_linux_evidence_uses_the_ledgers_tree_digest_formula():
    spec2 = importlib.util.spec_from_file_location("ml", ROOT / "tools" / "r9" / "v3" / "make_linux_test_evidence.py")
    ml = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ml)
    import subprocess
    names = sorted(set(subprocess.run(["git", "ls-files", "--", *ml.TESTED], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")) - {""})
    assert ml.digest_of({n: ml.sha(ROOT / n) for n in names}) == al.tree_digest(str(ROOT), ml.TESTED)
