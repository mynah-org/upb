"""Destructive step of the storage lifecycle on an isolated tree: an approved group is removed file by file, and every
condition that must stop a removal does (pure; nothing outside tmp_path is touched)."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "storage" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


L, M = load("lifecycle"), load("family_manifest")
PROT = ["*/protected/*"]
NOT_OPEN = lambda: set()   # noqa: E731


def setup(tmp_path, extra=None):
    fam = tmp_path / "fam"
    for run, steps in (("a", (500, 1000, 1500)), ("b", (1000, 2000))):
        for s in steps:
            for kind in ("checkpoint", "optim"):
                p = fam / run / "run" / f"{kind}_{s:08d}.pt"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(f"{run}{kind}{s}".encode() * 50)
    (fam / "a" / "run" / "best_checkpoint.pt").write_bytes(b"best" * 50)
    if extra:
        extra(fam)
    man = tmp_path / "manifest.json"
    assert M.main([str(man), "--family", f"fam={fam}", "--refs", str(tmp_path / "records"), "--min-mb", "0"]) == 0
    q = tmp_path / "queue.json"; q.write_text("[]")
    auth = {"manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(), "mode": "delete", "authorised": "owner, test", "families": ["fam"], "reasons": ["intermediate", "optimizer_intermediate"]}
    return fam, man, q, auth


def names(fam):
    return sorted(str(p.relative_to(fam)) for p in fam.rglob("*.pt"))


def test_dry_run_removes_nothing_and_execute_removes_exactly_the_authorised_classes(tmp_path):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    before = names(fam)
    rep = L.prune_manifest(str(man), auth, PROT, [str(q)], execute=False, is_open=NOT_OPEN)
    assert names(fam) == before and not rep["executed"] and rep["freed_bytes"] == 0 and len(rep["would_remove"]) == 6 and rep["would_free_bytes"] > 0
    rep = L.prune_manifest(str(man), auth, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    left = names(fam)
    assert left == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00001500.pt", "a/run/optim_00001500.pt", "b/run/checkpoint_00002000.pt", "b/run/optim_00002000.pt"]
    assert len(rep["removed"]) == 6 and all(len(r["sha256"]) == 64 and r["run_kept_checkpoint"].endswith(("checkpoint_00001500.pt", "checkpoint_00002000.pt")) for r in rep["removed"])
    again = L.prune_manifest(str(man), auth, PROT, [str(q)], execute=True, is_open=NOT_OPEN)          # a second run finds nothing left to remove
    assert not again["removed"] and {s["why"] for s in again["skipped"]} == {"no longer there"} and names(fam) == left


def test_the_optimizer_of_the_last_step_needs_its_own_authorisation(tmp_path):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    L.prune_manifest(str(man), {**auth, "reasons": ["optimizer_last"]}, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    assert "a/run/optim_00001500.pt" not in names(fam) and "a/run/optim_00000500.pt" in names(fam) and "a/run/checkpoint_00000500.pt" in names(fam)


@pytest.mark.parametrize("case", ["changed", "relinked", "protected", "live", "open", "anchor_gone", "anchor_replaced", "queue_unreadable", "open_unknown"])
def test_every_stop_condition_stops_the_removal(tmp_path, case):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    prot, is_open, queues, why = PROT, NOT_OPEN, [str(q)], None
    if case == "changed":
        target.write_bytes(b"other content of another size"); why = "changed since the manifest"
    elif case == "relinked":
        os.link(target, tmp_path / "milestone.pt"); why = "has another name now"
    elif case == "protected":
        prot = [str(fam / "a") + "/*"]; why = "protected path"
    elif case == "live":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": f"eval {target}"}, {"id": "y", "status": "PASS", "command": "old"}])); why = "named by a live queue entry"
    elif case == "open":
        st = target.stat(); is_open = lambda: {(st.st_dev, st.st_ino)}; why = "open by a process"   # noqa: E731
    elif case == "anchor_gone":
        (fam / "a" / "run" / "checkpoint_00001500.pt").unlink(); why = "the run's kept last checkpoint is missing or changed"
    elif case == "anchor_replaced":
        a = fam / "a" / "run" / "checkpoint_00001500.pt"; a.unlink(); a.write_bytes(b"rewritten"); why = "the run's kept last checkpoint is missing or changed"
    elif case == "queue_unreadable":
        q.write_text("{not json"); why = "a queue file cannot be read"
    elif case == "open_unknown":
        is_open = lambda: None; why = "open files cannot be listed on this system"   # noqa: E731
    rep = L.prune_manifest(str(man), auth, prot, queues, execute=True, is_open=is_open)
    assert target.exists() or case == "changed"
    assert any(s["path"] == str(target) and s["why"] == why for s in rep["skipped"]), rep["skipped"][:3]
    if case in ("anchor_gone", "anchor_replaced", "protected"):                                # the whole run a is left alone, run b is still pruned
        assert (fam / "a" / "run" / "optim_00000500.pt").exists() and not (fam / "b" / "run" / "checkpoint_00001000.pt").exists()
    if case in ("queue_unreadable", "open_unknown"):
        assert not rep["removed"]


def test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched(tmp_path):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    before = names(fam)
    for bad in ({**auth, "manifest_sha256": "0" * 64}, {**auth, "mode": "dry"}, {**auth, "authorised": " "}, {**auth, "families": ["other"]}, {**auth, "families": []},
                {**auth, "reasons": ["last"]}, {**auth, "reasons": []}):
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), bad, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), auth, [], [str(q)], execute=True, is_open=NOT_OPEN)
    man.write_text(man.read_text() + " ")                                                       # the manifest was edited after the approval
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), auth, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    assert names(fam) == before


def test_kept_files_are_never_removed_whatever_the_authorisation_says(tmp_path):
    """References, hardlinks, best and last stay even with every reason authorised."""
    (tmp_path / "records").mkdir()

    def extra(fam):
        (tmp_path / "records" / "child.sh").write_text(f"cp {fam}/a/run/checkpoint_00000500.pt somewhere\n")
        os.link(fam / "b" / "run" / "checkpoint_00001000.pt", tmp_path / "frozen.pt")
    fam, man, q, auth = setup(tmp_path, extra)
    L.prune_manifest(str(man), {**auth, "reasons": list(L.GROUP_REASONS)}, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    assert names(fam) == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00000500.pt", "a/run/checkpoint_00001500.pt", "b/run/checkpoint_00001000.pt", "b/run/checkpoint_00002000.pt"]
