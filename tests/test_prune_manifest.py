"""Destructive step of the storage lifecycle on an isolated tree: an approved group is removed file by file, and every
condition that must stop a removal does — before the hash, and again after it (pure; nothing outside tmp_path is
touched). The cases follow the independent review of 2026-12-12."""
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


def setup(tmp_path, extra=None, reasons=("intermediate", "optimizer_intermediate")):
    tmp_path = Path(os.path.realpath(tmp_path))
    (tmp_path / "records").mkdir(exist_ok=True)
    fam = tmp_path / "fam"
    for run, steps in (("a", (500, 1000, 1500)), ("b", (1000, 2000))):
        for s in steps:
            for kind in ("checkpoint", "optim"):
                p = fam / run / "run" / f"{kind}_{s:08d}.pt"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(f"{run}{kind}{s}".encode() * 50)
    (fam / "a" / "run" / "best_checkpoint.pt").write_bytes(b"best" * 50)
    if extra:
        extra(fam, tmp_path)
    man = tmp_path / "manifest.json"
    assert M.main([str(man), "--family", f"fam={fam}", "--refs", str(tmp_path / "records"), "--min-mb", "0"]) == 0
    q = tmp_path / "queue.json"; q.write_text("[]")
    auth = {"manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(), "mode": "delete", "authorised": "owner, test", "families": ["fam"], "reasons": list(reasons)}
    return fam, man, q, auth, tmp_path


def approve(man, auth, q, prot=PROT, is_open=NOT_OPEN):
    """The dry run, and the authorisation completed with what it reported (what an owner would sign)."""
    dry = L.prune_manifest(str(man), auth, prot, [str(q)], execute=False, is_open=is_open)
    return dry, {**auth, "expected_files": dry["would_remove_files"], "expected_bytes": dry["would_free_bytes"], "expected_set_sha256": dry["would_remove_set_sha256"], "accepted_omissions_sha256": dry["omissions_sha256"]}


def names(fam):
    return sorted(str(p.relative_to(fam)) for p in fam.rglob("*.pt"))


def test_dry_run_removes_nothing_and_execute_removes_exactly_what_the_dry_run_showed(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    before = names(fam)
    dry, signed = approve(man, auth, q)
    assert names(fam) == before and not dry["executed"] and dry["freed_bytes"] == 0 and dry["would_remove_files"] == 6 and len(dry["would_remove"]) == 6
    j = tmp / "journal.jsonl"
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(j))
    left = names(fam)
    assert left == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00001500.pt", "a/run/optim_00001500.pt", "b/run/checkpoint_00002000.pt", "b/run/optim_00002000.pt"]
    assert len(rep["removed"]) == 6 and all(len(r["sha256"]) == 64 and r["run_kept_checkpoint"].endswith(("checkpoint_00001500.pt", "checkpoint_00002000.pt")) for r in rep["removed"])
    events = [json.loads(x) for x in j.read_text().splitlines()]
    assert [e["event"] for e in events] == ["start"] + ["removing", "removed"] * 6 + ["end"] and all(len(e["sha256"]) == 64 for e in events if e["event"] == "removing")
    with pytest.raises(SystemExit):                                           # the same signature no longer fits: nothing is left of that set
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j2.jsonl"))
    assert names(fam) == left


def test_the_optimizer_of_the_last_step_needs_its_own_authorisation(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path, reasons=("optimizer_last",))
    _, signed = approve(man, auth, q)
    L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert "a/run/optim_00001500.pt" not in names(fam) and "a/run/optim_00000500.pt" in names(fam) and "a/run/checkpoint_00000500.pt" in names(fam)


CASES = ["live_run_dir_no_slash", "live_two_components", "live_failed_entry", "live_unknown_status", "same_size_rewrite", "other_size", "relinked", "protected", "protected_home", "live", "live_tilde", "live_run_dir", "live_running", "open", "anchor_gone", "anchor_replaced",
         "queue_unreadable", "queue_is_a_dict", "open_unknown", "symlink_instead", "symlinked_parent"]


@pytest.mark.parametrize("case", CASES)
def test_every_stop_condition_stops_the_removal(tmp_path, case, monkeypatch):
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    content = target.read_bytes()
    prot, is_open, why = PROT, NOT_OPEN, None
    if case == "same_size_rewrite":
        target.write_bytes(bytes(len(content))); why = "changed since the manifest"                        # same size, same inode: only the time tells
    elif case == "other_size":
        target.write_bytes(b"short"); why = "changed since the manifest"
    elif case == "relinked":
        os.link(target, tmp / "milestone.pt"); why = "has another name now"
    elif case == "protected":
        prot = [str(fam / "a") + "/*"]; why = "protected path"
    elif case == "protected_home":
        monkeypatch.setenv("HOME", str(tmp)); prot = ["~/fam/a/*"]; why = "protected path"
    elif case == "live":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": f"eval {target}"}, {"id": "y", "status": "PASS", "command": "old"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "live_tilde":
        monkeypatch.setenv("HOME", str(tmp)); q.write_text(json.dumps([{"id": "x", "status": "HELD", "command": "eval ~/fam/a/run/checkpoint_00000500.pt"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "live_run_dir":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": "train --run-dir a/run/ --step 500"}])); why = "named by a live queue entry (the file or its run)"
    elif case == "live_run_dir_no_slash":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": "python eval.py --run-dir a/run --step 500"}])); why = "named by a live queue entry (the file or its run)"
    elif case == "live_two_components":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "cwd": "x/a/run"}])); why = "named by a live queue entry (the file or its run)"
    elif case == "live_failed_entry":
        q.write_text(json.dumps([{"id": "x", "status": "FAILED", "command": f"eval {target}"}])); why = "the family's tree is in use by queue entries that have not passed"       # a failed entry can be retried
    elif case == "live_unknown_status":
        q.write_text(json.dumps([{"id": "x", "status": "queued", "command": f"eval {target}"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "live_running":
        q.write_text(json.dumps([{"id": "x", "status": "RUNNING", "command": f"eval {fam}/a/run/checkpoint_00001500.pt"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "open":
        st = target.stat(); is_open = lambda: {(st.st_dev, st.st_ino)}; why = "open by a process"   # noqa: E731
    elif case == "anchor_gone":
        (fam / "a" / "run" / "checkpoint_00001500.pt").unlink(); why = "the run's kept last checkpoint is missing or changed"
    elif case == "anchor_replaced":
        a = fam / "a" / "run" / "checkpoint_00001500.pt"; a.unlink(); a.write_bytes(b"rewritten"); why = "the run's kept last checkpoint is missing or changed"
    elif case == "queue_unreadable":
        q.write_text("{not json"); why = "a queue file cannot be read, or is not a list of entries"
    elif case == "queue_is_a_dict":
        q.write_text(json.dumps({"schema": "x", "entries": [{"id": "x", "status": "PENDING", "command": f"eval {target}"}]})); why = "a queue file cannot be read, or is not a list of entries"
    elif case == "open_unknown":
        is_open = lambda: None; why = "open files cannot be listed on this system"   # noqa: E731
    elif case == "symlink_instead":
        target.unlink(); os.symlink(fam / "a" / "run" / "checkpoint_00001500.pt", target); why = "not a regular file"
    elif case == "symlinked_parent":
        os.rename(fam / "a", tmp / "elsewhere"); os.symlink(tmp / "elsewhere", fam / "a"); why = "a symbolic link in its path"
    dry, signed = approve(man, auth, q, prot, is_open)
    assert any(s["path"] == str(target) and s["why"] == why for s in dry["skipped"]), dry["skipped"][:3]
    if case in ("same_size_rewrite", "other_size"):
        # a rewritten checkpoint changes what its run's end is (it is now the newest, or a stub): the recomputed
        # decisions differ from the approved ones and the WHOLE run is refused — a new manifest is needed
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), signed, prot, [str(q)], execute=True, is_open=is_open, journal=str(tmp / "j.jsonl"))
        assert target.read_bytes() != content and len(names(fam)) == 11
        return
    if case in ("queue_unreadable", "queue_is_a_dict", "live_running"):
        # an execution needs a QUIET machine and readable queues: refused as a whole, nothing touched
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), signed, prot, [str(q)], execute=True, is_open=is_open, journal=str(tmp / "j.jsonl"))
        assert len(names(fam)) == 11
        return
    rep = L.prune_manifest(str(man), signed, prot, [str(q)], execute=True, is_open=is_open, journal=str(tmp / "j.jsonl"))
    assert os.path.lexists(target) and str(target) not in [r["path"] for r in rep["removed"]]
    if case in ("same_size_rewrite", "other_size"):
        assert target.read_bytes() != content                                 # the rewritten file is what stayed
    if case in ("anchor_gone", "anchor_replaced", "protected", "live_run_dir", "live_run_dir_no_slash", "live_two_components"):   # the whole run a is left alone, run b is still pruned
        assert (fam / "a" / "run" / "optim_00000500.pt").exists() and not (fam / "b" / "run" / "checkpoint_00001000.pt").exists()
    if case in ("queue_unreadable", "queue_is_a_dict", "open_unknown", "live", "live_tilde", "live_failed_entry", "live_unknown_status", "live_running"):
        assert not rep["removed"]                                             # fail closed, or the whole tree is in use


@pytest.mark.parametrize("during", ["modified", "opened", "hardlinked", "anchor_removed", "anchor_touched", "queued", "vanished"])
def test_whatever_happens_while_a_file_is_hashed_is_seen_before_it_is_removed(tmp_path, during):
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    opened = set()

    def hasher(p):
        if p == str(target):
            if during == "modified":
                target.write_bytes(bytes(target.stat().st_size))
            elif during == "opened":
                st = target.stat(); opened.add((st.st_dev, st.st_ino))
            elif during == "hardlinked":
                os.link(target, tmp / "frozen.pt")
            elif during == "anchor_removed":
                (fam / "a" / "run" / "checkpoint_00001500.pt").unlink()
            elif during == "anchor_touched":
                os.utime(fam / "a" / "run" / "checkpoint_00001500.pt", ns=(1, 1))
            elif during == "queued":
                q.write_text(json.dumps([{"id": "n", "status": "PENDING", "command": f"eval {target}"}]))
            elif during == "vanished":
                target.unlink()
        return "0" * 64
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=lambda: set(opened), hasher=hasher, journal=str(tmp / "j.jsonl"))
    assert str(target) not in [r["path"] for r in rep["removed"]] and any(s["path"] == str(target) for s in rep["skipped"])
    assert target.exists() or during == "vanished"
    if during != "queued":                                                    # a new live entry in the tree stops the rest of the tree too
        assert not (fam / "b" / "run" / "checkpoint_00001000.pt").exists()    # otherwise the other files of the approved set went on


def test_a_campaign_tree_that_queue_entries_still_work_in_is_left_whole(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": f"train --out {fam}/c/run"}, {"id": "y", "status": "PASS", "command": "old"}]))
    dry, signed = approve(man, auth, q)
    assert dry["would_remove_files"] == 0 and {s["why"] for s in dry["skipped"]} == {"the family's tree is in use by queue entries that have not passed"}
    q.write_text(json.dumps([{"id": "x", "status": "PASS", "command": f"train --out {fam}/c/run"}]))
    assert approve(man, auth, q)[0]["would_remove_files"] == 6                 # once everything has passed the tree is prunable


def test_a_different_set_of_the_same_count_and_size_is_not_the_approved_set(tmp_path):
    """Review round 2: run a is busy at the dry run and free at the execution, run b the other way round — equal sizes."""
    def extra(fam, tmp):
        for run in ("p", "r"):
            for s in (100, 200):
                x = fam / run / "run" / f"checkpoint_{s:08d}.pt"; x.parent.mkdir(parents=True, exist_ok=True); x.write_bytes(b"z" * 777)
    fam, man, q, auth, tmp = setup(tmp_path, extra, reasons=("intermediate",))
    busy = lambda run: json.dumps([{"id": "x", "status": "RUNNING", "command": f"eval --run-dir {run}/run"}] + [{"id": n, "status": "RUNNING", "command": f"x {n}/run"} for n in ("a", "b")])   # noqa: E731
    q.write_text(busy("p"))
    dry, signed = approve(man, auth, q)
    assert [os.path.relpath(r["path"], fam) for r in dry["would_remove"]] == ["r/run/checkpoint_00000100.pt"]
    q.write_text(busy("r"))
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert (fam / "p" / "run" / "checkpoint_00000100.pt").exists() and (fam / "r" / "run" / "checkpoint_00000100.pt").exists()


@pytest.mark.parametrize("entry", ["cd $STAGE/TREE && python train.py", '{"cwd": "$HOME/x/TREE"}', "bash $STAGE/TREE/v3/run.sh R10-X", "python eval.py ROOT/c/run/checkpoint_1.pt", "eval ROOT"])
def test_a_tree_named_through_a_variable_a_working_directory_or_without_a_slash_is_in_use(tmp_path, entry):
    fam, man, q, auth, tmp = setup(tmp_path)
    tree = "/".join(str(fam).split("/")[-2:])
    q.write_text(json.dumps([{"id": "x", "status": "HELD", "command": entry.replace("TREE", tree).replace("ROOT", str(fam))}]))
    dry, _ = approve(man, auth, q)
    assert dry["would_remove_files"] == 0 and {s["why"] for s in dry["skipped"]} == {"the family's tree is in use by queue entries that have not passed"}
    q.write_text(json.dumps([{"id": "x", "status": "HELD", "command": f"bash $STAGE/{tree}_old/run.sh; ls {fam}2"}]))          # a longer name is another tree
    assert approve(man, auth, q)[0]["would_remove_files"] == 6


@pytest.mark.parametrize("name,entry,hit", [("weekend", "python eval.py --run-dir $STAGE/weekend/r2/run", True), ("weekend", '{"cwd": "/somewhere", "command": "python eval.py weekend/r2/run"}', True),
                                             ("weekend", "ls /data/weekend", True), ("weekend", "python x.py ${STAGE}/weekend", True), ("checkpoints", "cp $STAGE/checkpoints/a.pt /tmp", True),
                                             ("weekend", "bash $STAGE/weekend_old/run.sh; echo weekend2; echo the weekend run", False), ("checkpoints", "python train.py --out other/checkpoints/x", False)])
def test_a_tree_one_level_under_a_variable_is_recognised_by_its_name(name, entry, hit):
    assert L.tree_in_use(f"/home/u/stage/{name}", entry) is hit


def test_a_run_named_by_two_components_is_live(tmp_path):
    """Review round 4: `$AFR/a6/run` names the run .../recipe_africa/a6/run."""
    p = "/home/u/lab/phon/recipe_africa/a6/run/checkpoint_00001000.pt"
    assert L.named_live(p, 'python eval.py --run-dir $AFR/a6/run') and L.named_live(p, '{"run_dir": "a6/run"}') and L.named_live(p, "x $R/a6/run/checkpoint_00001000.pt")
    assert not L.named_live(p, "python eval.py --run-dir $AFR/a60/run") and not L.named_live(p, "x $AFR/b6/run")
    assert L.named_live("/home/u/stage/r9/runs/W2-foo/checkpoint_000500.pt", "bash go.sh $STAGE/runs/W2-foo") and not L.named_live("/home/u/stage/r9/runs/W2-foo/checkpoint_000500.pt", "bash go.sh $STAGE/runs/W2-foo2")


# sync calls: 1 start; then per file: tombstone, directory, "removed" line. 2 = the first tombstone, 4 = the first "removed" line, 5 = the second tombstone, 6 = the second directory sync
@pytest.mark.parametrize("fail_at,removed", [(1, 0), (2, 0), (4, 1), (5, 1), (6, 2)])
def test_a_journal_that_cannot_be_written_stops_the_run_and_the_report_still_says_what_went(tmp_path, monkeypatch, fail_at, removed):
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    real_fsync, n = os.fsync, {"calls": 0}

    def fsync(fd):
        n["calls"] += 1
        if n["calls"] >= fail_at:
            raise OSError(28, "No space left on device")
        return real_fsync(fd)
    monkeypatch.setattr(L.os, "fsync", fsync)
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    monkeypatch.undo()
    assert rep["journal_failed"] and len(rep["removed"]) == removed and len(names(fam)) == 11 - removed   # nothing is removed without its tombstone, and the run stopped at once
    assert all(not os.path.exists(r["path"]) for r in rep["removed"])


@pytest.mark.parametrize("late", ["record", "symlink", "milestone", "hardlink_elsewhere"])
def test_a_dependency_that_appears_after_the_dry_run_refuses_the_whole_execution(tmp_path, late):
    """Final review: the approved set is checked against the records, links and milestones AS THEY ARE at execution."""
    ms = None

    def extra(fam, tmp):
        nonlocal ms
        ms = tmp / "milestones.json"; ms.write_text(json.dumps({"milestones": []}))
    fam, man, q, auth, tmp = setup(tmp_path, extra)
    body = json.loads(man.read_text()); body["milestones_file"] = str(ms); man.write_text(json.dumps(body))
    auth = {**auth, "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest()}
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    if late == "record":
        (tmp / "records" / "child.yaml").write_text(f"init: {target}\n")
    elif late == "symlink":
        os.symlink(target, tmp / "records" / "selected.pt")
    elif late == "milestone":
        ms.write_text(json.dumps({"milestones": [{"path": "a/run/checkpoint_00000500.pt", "why": "found in the training record"}]}))
    elif late == "hardlink_elsewhere":
        os.link(target, tmp / "frozen.pt")
    before = names(fam)
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert names(fam) == before and not os.path.exists(tmp / "j.jsonl")


def _swap_before_move(monkeypatch, target, then=None):
    """Just before the tool moves `target` aside, another process puts a different file under its name."""
    real, done = L._move_noreplace, {"n": 0}

    def move(dfd, src, dst):
        if src == target.name and not done["n"]:
            done["n"] = 1
            target.unlink(); target.write_bytes(b"a new, precious file under the old name")
            real(dfd, src, dst)
            if then:
                then()
            return
        return real(dfd, src, dst)
    monkeypatch.setattr(L, "_move_noreplace", move)


def test_a_file_put_under_the_name_at_the_last_instant_is_restored_not_removed(tmp_path, monkeypatch):
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    _swap_before_move(monkeypatch, target)
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert target.read_bytes() == b"a new, precious file under the old name"
    assert str(target) not in [r["path"] for r in rep["removed"]] and any(s["path"] == str(target) and "restored" in s["why"] for s in rep["skipped"])
    assert not list(fam.rglob("*.removing")) and len(rep["removed"]) == 5


def test_a_restore_never_overwrites_a_file_that_took_the_name_again(tmp_path, monkeypatch):
    """Final review: after the wrong file was moved aside, yet another file appears under the name: nothing is overwritten."""
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    _swap_before_move(monkeypatch, target, then=lambda: target.write_bytes(b"a third file"))
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    left = list((fam / "a" / "run").glob("*.removing"))
    assert target.read_bytes() == b"a third file" and len(left) == 1 and left[0].read_bytes() == b"a new, precious file under the old name"
    assert any(s["path"] == str(target) and "nothing overwritten" in s["why"] for s in rep["skipped"]) and str(target) not in [r["path"] for r in rep["removed"]]


def test_an_existing_private_name_is_never_replaced(tmp_path, monkeypatch):
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    private = target.parent / f".upb-prune-{os.getpid()}-{'7' * 16}.removing"
    private.write_bytes(b"somebody else's file")
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, hasher=lambda p: "7" * 64, journal=str(tmp / "j.jsonl"))
    assert private.read_bytes() == b"somebody else's file" and target.exists()
    assert any(s["path"] == str(target) and "private name exists" in s["why"] for s in rep["skipped"])


def test_the_no_replace_rename_refuses_an_existing_destination(tmp_path):
    (tmp_path / "a").write_text("A"); (tmp_path / "b").write_text("B")
    dfd = os.open(tmp_path, os.O_RDONLY)
    try:
        with pytest.raises(FileExistsError):
            L._move_noreplace(dfd, "a", "b")
        L._move_noreplace(dfd, "a", "c")
    finally:
        os.close(dfd)
    assert (tmp_path / "b").read_text() == "B" and (tmp_path / "c").read_text() == "A" and not (tmp_path / "a").exists()


def test_a_dependency_written_during_the_run_is_reported_after_it(tmp_path):
    """What cannot be prevented without every writer honouring a lock is at least seen."""
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)

    def hasher(p):
        if p == str(fam / "b" / "run" / "checkpoint_00001000.pt"):     # while a LATER file is hashed, a record naming an already removed one is written
            (tmp / "records" / "late.yaml").write_text(f"init: {target}\n")
        return "3" * 64
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, hasher=hasher, journal=str(tmp / "j.jsonl"))
    assert not target.exists() and rep["named_during_the_run"] == [str(target)]
    assert json.loads((tmp / "j.jsonl").read_text().splitlines()[-1])["named_during_the_run"] == [str(target)]


def test_the_queue_locks_are_held_for_the_whole_execution_and_a_busy_lock_refuses_it(tmp_path):
    import fcntl
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    held = os.open(str(q) + ".lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)
    orig = L._QueueLocks.__init__
    L._QueueLocks.__init__ = lambda self, qf, wait_s=30.0: orig(self, qf, 0.3)
    try:
        with pytest.raises(SystemExit, match="queue lock busy"):
            L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    finally:
        L._QueueLocks.__init__ = orig; os.close(held)
    assert len(names(fam)) == 11
    # and while an execution runs, nobody else gets the lock: a worker cannot start an entry in the middle
    seen = []

    def hasher(p):
        fd = os.open(str(q) + ".lock", os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); seen.append("free")
        except OSError:
            seen.append("held")
        finally:
            os.close(fd)
        return "0" * 64
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, hasher=hasher, journal=str(tmp / "j2.jsonl"))
    assert rep["removed"] and set(seen) == {"held"}
    fd = os.open(str(q) + ".lock", os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); os.close(fd)      # released at the end


def test_an_execution_needs_the_omissions_accepted_and_refuses_when_they_change(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    dry, signed = approve(man, auth, q)
    assert dry["omissions_sha256"] == json.loads(man.read_text())["omissions_sha256"]
    for bad in ({k: v for k, v in signed.items() if k != "accepted_omissions_sha256"}, {**signed, "accepted_omissions_sha256": "0" * 64}):
        with pytest.raises(SystemExit, match="did not read"):
            L.prune_manifest(str(man), bad, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    (tmp / "records" / "audio").mkdir()                                       # a directory the scan skips appears after the approval
    with pytest.raises(SystemExit, match="leaves out other"):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert len(names(fam)) == 11
    (tmp / "records" / "audio").rmdir()
    assert L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))["removed"]


def test_a_record_written_under_an_accepted_skipped_directory_refuses_the_execution(tmp_path):
    def extra(fam, tmp):
        (tmp / "records" / "audio").mkdir(); (tmp / "records" / "audio" / "notes.txt").write_text("x")
    fam, man, q, auth, tmp = setup(tmp_path, extra)
    _, signed = approve(man, auth, q)
    (tmp / "records" / "audio" / "late.json").write_text(f"{fam}/a/run/checkpoint_00000500.pt")       # the path list is unchanged; the state is not
    with pytest.raises(SystemExit, match="leaves out other"):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    (tmp / "records" / "audio" / "late.json").unlink()
    (tmp / "records" / "audio" / "notes.txt").write_text("rewritten, longer")
    with pytest.raises(SystemExit, match="leaves out other"):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert len(names(fam)) == 11


def test_a_scan_error_is_never_waived_by_an_authorisation(tmp_path):
    def extra(fam, tmp):
        os.symlink(tmp / "records" / "loop", tmp / "records" / "loop")        # a link that cannot be followed: its records are unknown
    fam, man, q, auth, tmp = setup(tmp_path, extra)
    body = json.loads(man.read_text())
    assert body["scan_errors"] == [str(tmp / "records" / "loop")]
    dry, signed = approve(man, auth, q)
    assert dry["not_read_by_the_reference_scan"]["scan_errors"] == body["scan_errors"]
    with pytest.raises(SystemExit, match="no authorisation waives"):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert len(names(fam)) == 11


def test_a_scan_error_that_appears_after_the_approval_refuses_and_two_names_of_a_queue_are_one_lock(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    os.symlink(tmp / "records" / "loop", tmp / "records" / "loop")
    with pytest.raises(SystemExit, match="cannot read"):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    os.unlink(tmp / "records" / "loop")
    os.symlink(q, tmp / "alias.json")
    assert L._QueueLocks([str(q), str(tmp / "alias.json")]).paths == [str(q) + ".lock"]
    assert L.prune_manifest(str(man), signed, PROT, [str(q), str(tmp / "alias.json")], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))["removed"]


def test_a_lock_set_that_cannot_be_completed_leaves_nothing_locked(tmp_path):
    import fcntl
    a, b = tmp_path / "a.json", tmp_path / "nodir" / "b.json"
    with pytest.raises(OSError):
        L._QueueLocks([str(a), str(b)], 0.2).__enter__()
    fd = os.open(str(a) + ".lock", os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); os.close(fd)


def test_writing_a_report_never_overwrites_a_file(tmp_path):
    out = tmp_path / "o.json"; stale = tmp_path / "o.json.tmp"; stale.write_text("evidence")
    L.write_json(str(out), {"a": 1})
    assert stale.read_text() == "evidence" and json.loads(out.read_text()) == {"a": 1} and sorted(p.name for p in tmp_path.iterdir()) == ["o.json", "o.json.tmp"]
    with pytest.raises(SystemExit):
        L.write_json(str(out), {"a": 2})


def test_an_error_on_one_file_is_recorded_and_the_journal_keeps_what_was_removed_before_it(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    calls = []

    def hasher(p):
        calls.append(p)
        if len(calls) == 3:
            raise PermissionError("no read access")
        return "1" * 64
    j = tmp / "j.jsonl"
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, hasher=hasher, journal=str(j))
    events = [json.loads(x) for x in j.read_text().splitlines()]
    assert len(rep["removed"]) == 5 and sum(e["event"] == "error" for e in events) == 1 and sum(e["event"] == "removed" for e in events) == 5 and events[-1]["event"] == "end"
    assert os.path.exists(calls[2]) and any(s["why"].startswith("error: PermissionError") for s in rep["skipped"])


def test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched(tmp_path, monkeypatch):
    fam, man, q, auth, tmp = setup(tmp_path)
    before = names(fam)
    _, signed = approve(man, auth, q)
    j = str(tmp / "j.jsonl")
    for bad in ({**signed, "manifest_sha256": "0" * 64}, {**signed, "mode": "dry"}, {**signed, "authorised": " "}, {**signed, "families": ["other"]}, {**signed, "families": []},
                {**signed, "reasons": ["last"]}, {**signed, "reasons": []}, {**signed, "expected_files": signed["expected_files"] + 1}, {**signed, "expected_bytes": 1},
                {k: v for k, v in signed.items() if k != "expected_files"}, {**signed, "expected_set_sha256": "0" * 64}, {k: v for k, v in signed.items() if k != "expected_set_sha256"}):
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), bad, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    for kwargs in ({"policy_protected": [], "queue_files": [str(q)]}, {"policy_protected": PROT, "queue_files": []}):
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), signed, kwargs["policy_protected"], kwargs["queue_files"], execute=True, is_open=NOT_OPEN, journal=j)
    with pytest.raises(SystemExit):                                           # executing without a journal
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    monkeypatch.setattr(L.os, "geteuid", lambda: 0, raising=False)
    with pytest.raises(SystemExit):                                           # as root
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    monkeypatch.undo()
    other = json.loads(man.read_text()); other["host"] = "another-machine"; (tmp / "other.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit):                                           # a manifest made on another machine
        L.prune_manifest(str(tmp / "other.json"), {**signed, "manifest_sha256": hashlib.sha256((tmp / "other.json").read_bytes()).hexdigest()}, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    old = json.loads(man.read_text()); old["generated_at"] = "2026-01-01T00:00:00Z"; (tmp / "old.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit):                                           # a manifest made long ago: records written since are not in it
        L.prune_manifest(str(tmp / "old.json"), {**signed, "manifest_sha256": hashlib.sha256((tmp / "old.json").read_bytes()).hexdigest()}, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    man.write_text(man.read_text() + " ")                                     # the manifest was edited after the approval
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    assert names(fam) == before and not os.path.exists(j)


def test_kept_files_are_never_removed_whatever_the_authorisation_says(tmp_path):
    """References, hardlinks, symbolic-link targets, best and last stay even with every reason authorised."""
    def extra(fam, tmp):
        (tmp / "records" / "child.sh").write_text(f"cp {fam}/a/run/checkpoint_00000500.pt somewhere\n")
        os.link(fam / "b" / "run" / "checkpoint_00001000.pt", tmp / "frozen.pt")
        os.symlink(fam / "a" / "run" / "checkpoint_00001000.pt", fam / "a" / "run" / "selected.pt")
    fam, man, q, auth, tmp = setup(tmp_path, extra, reasons=L.GROUP_REASONS)
    _, signed = approve(man, auth, q)
    L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert names(fam) == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00000500.pt", "a/run/checkpoint_00001000.pt", "a/run/checkpoint_00001500.pt", "a/run/selected.pt",
                          "b/run/checkpoint_00001000.pt", "b/run/checkpoint_00002000.pt"]


def test_the_real_open_file_listing_sees_a_file_this_process_holds_open(tmp_path):
    if not os.path.isdir("/proc"):
        pytest.skip("no /proc on this system (the prune refuses to remove anything there)")
    p = tmp_path / "held.pt"; p.write_bytes(b"x")
    with open(p, "rb"):
        st = p.stat()
        assert (st.st_dev, st.st_ino) in L.open_files()


def test_command_line_dry_run_then_execute(tmp_path):
    if not os.path.isdir("/proc"):
        pytest.skip("no /proc on this system: the command line uses the real open-file listing and refuses everything")
    fam, man, q, auth, tmp = setup(tmp_path)
    pol = tmp / "policy.json"; pol.write_text(json.dumps({"protected": PROT}))
    a = tmp / "auth.json"; a.write_text(json.dumps(auth))
    assert L.main(["prune-manifest", str(man), str(a), str(pol), str(tmp / "dry.json"), str(q)]) == 0
    dry = json.loads((tmp / "dry.json").read_text())
    assert not dry["executed"] and len(names(fam)) == 11 and not os.path.exists(str(tmp / "dry.json") + ".journal.jsonl")
    a.write_text(json.dumps({**auth, "expected_files": dry["would_remove_files"], "expected_bytes": dry["would_free_bytes"], "expected_set_sha256": dry["would_remove_set_sha256"], "accepted_omissions_sha256": dry["omissions_sha256"]}))
    with pytest.raises(SystemExit):
        L.main(["prune-manifest", str(man), str(a), str(pol), str(tmp / "dry.json"), str(q), "--execute"])       # the output exists
    assert L.main(["prune-manifest", str(man), str(a), str(pol), str(tmp / "run.json"), str(q), "--execute"]) == 0
    assert len(names(fam)) == 5 and os.path.exists(str(tmp / "run.json") + ".journal.jsonl") and json.loads((tmp / "run.json").read_text())["executed"]
