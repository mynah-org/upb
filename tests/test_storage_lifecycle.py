"""Storage lifecycle tool on synthetic directories: what may be proposed, what the prune refuses, archive
verification. Destructive paths are exercised only under pytest's temporary directory (pure Python + tar/zstd)."""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lifecycle", ROOT / "tools" / "storage" / "lifecycle.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)


def world(tmp):
    """runs/A (a parent, protected), runs/B (its exact copy elsewhere), cache/x (rebuildable), smoke/s (rebuildable
    but still named by a pending entry), misc/u (no rule), runs/C hardlinked to A."""
    for d in ("runs/A", "runs/B", "cache", "smoke", "misc", "runs/C", "q"):
        (tmp / d).mkdir(parents=True)
    (tmp / "runs/A/ck.pt").write_bytes(b"P" * 5000)
    (tmp / "runs/B/ck.pt").write_bytes(b"P" * 5000)
    os.link(tmp / "runs/A/ck.pt", tmp / "runs/C/ck.pt")
    (tmp / "cache/x.bin").write_bytes(b"c" * 3000)
    (tmp / "smoke/s.pt").write_bytes(b"s" * 2000)
    (tmp / "misc/u.dat").write_bytes(b"u" * 1000)
    queue = [{"id": "E1", "status": "PENDING", "command": f"run --parent {tmp}/smoke/s.pt"}, {"id": "E0", "status": "PASS", "command": f"x {tmp}/misc/u.dat"}]
    (tmp / "q/queue.json").write_text(json.dumps(queue))
    policy = {"protected": [f"{tmp}/runs/A/*"],
              "rules": [{"class": "REDUNDANT", "glob": [f"{tmp}/runs/B/*"], "reason": "copy of a parent"},
                        {"class": "REBUILDABLE", "glob": [f"{tmp}/cache/*", f"{tmp}/smoke/*"], "reason": "cache"},
                        {"class": "RECENT", "glob": [f"{tmp}/runs/*"], "reason": "campaign"}]}
    L.inventory(str(tmp), str(tmp / "inv.jsonl"), min_mb=0)
    recs = [r for r in L.read_inventory(str(tmp / "inv.jsonl")) if "/inv.jsonl" not in r["path"] and "/q/" not in r["path"]]
    refs = L.collect_refs([str(tmp / "q")])
    return recs, policy, refs


def by(classified):
    return {os.path.relpath(r["path"], os.path.commonpath([x["path"] for x in classified])): r for r in classified}


def test_classes_fail_closed(tmp_path):
    recs, policy, refs = world(tmp_path)
    c = by(L.classify(recs, policy, refs))
    assert c["runs/A/ck.pt"]["class"] == "PROTECTED" and c["runs/B/ck.pt"]["class"] == "REDUNDANT" and c["cache/x.bin"]["class"] == "REBUILDABLE"
    assert c["smoke/s.pt"]["class"] == "ACTIVE"                      # a pending entry names it, whatever the rule says
    assert c["misc/u.dat"]["class"] == "UNKNOWN" and c["runs/C/ck.pt"]["class"] == "RECENT"
    with pytest.raises(SystemExit):
        L.classify(recs, {"rules": [{"class": "OLD", "glob": ["*"]}]}, refs)


def test_duplicates_are_by_content_and_hardlinks_are_one_file(tmp_path):
    recs, _, _ = world(tmp_path)
    (tmp_path / "runs/B/other.pt").write_bytes(b"Q" * 5000)          # same size, other content
    L.inventory(str(tmp_path / "runs"), str(tmp_path / "inv2.jsonl"), min_mb=0)
    g = L.duplicates(L.read_inventory(str(tmp_path / "inv2.jsonl")), 1)
    assert len(g) == 1 and g[0]["sha256"] == hashlib.sha256(b"P" * 5000).hexdigest()
    assert sorted(len(c) for c in g[0]["copies"]) == [1, 2]          # the hardlinked pair is ONE copy with two names


def proposal(tmp, extra_refs=None):
    recs, policy, refs = world(tmp)
    refs = {**refs, **(extra_refs or {})}
    cl = L.classify(recs, policy, refs)
    items = L.propose(cl, L.duplicates(recs, 1))
    p = tmp / "proposal.json"
    p.write_text(json.dumps({"items": items}))
    auth = {"proposal_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "classes": ["REBUILDABLE", "REDUNDANT"], "authorised": "test", "mode": "delete"}
    return items, p, auth, refs, policy


def test_only_rebuildable_and_verified_redundant_files_are_proposed(tmp_path):
    items, *_ = proposal(tmp_path)
    got = {os.path.relpath(i["path"], tmp_path): i for i in items}
    assert set(got) == {"cache/x.bin", "runs/B/ck.pt"}
    assert got["runs/B/ck.pt"]["retained"].endswith(("runs/A/ck.pt", "runs/C/ck.pt")) and got["runs/B/ck.pt"]["sha256"]


def test_prune_needs_the_authorisation_of_this_exact_proposal(tmp_path):
    items, p, auth, refs, policy = proposal(tmp_path)
    for bad in ({**auth, "proposal_sha256": "0" * 64}, {**auth, "mode": "quarantine"}, {**auth, "authorised": " "}, {**auth, "classes": ["UNKNOWN"]}):
        with pytest.raises(SystemExit):
            L.prune(str(p), bad, refs, policy["protected"], is_open=set())
    assert (tmp_path / "cache/x.bin").exists() and (tmp_path / "runs/B/ck.pt").exists()
    rep = L.prune(str(p), auth, refs, policy["protected"], is_open=set())
    assert len(rep["removed"]) == 2 and not rep["skipped"] and not (tmp_path / "cache/x.bin").exists() and not (tmp_path / "runs/B/ck.pt").exists()
    assert (tmp_path / "runs/A/ck.pt").read_bytes() == b"P" * 5000 and (tmp_path / "smoke/s.pt").exists() and (tmp_path / "misc/u.dat").exists()


@pytest.mark.parametrize("case", ["changed", "referenced", "open", "copy_gone", "copy_differs", "protected", "class"])
def test_prune_rechecks_every_item_just_before_removing_it(tmp_path, case):
    items, p, auth, refs, policy = proposal(tmp_path)
    dup, cache = str(tmp_path / "runs/B/ck.pt"), str(tmp_path / "cache/x.bin")
    busy, protected = set(), list(policy["protected"])
    keep = next(i["retained"] for i in items if i["path"] == dup)
    if case == "changed":
        Path(cache).write_bytes(b"d" * 3000); os.utime(cache, (1, 1))
    elif case == "referenced":
        refs = {**refs, cache: "named", dup: "named"}
    elif case == "open":
        busy = {cache, dup}
    elif case == "copy_gone":
        for q in (tmp_path / "runs/A/ck.pt", tmp_path / "runs/C/ck.pt"):
            q.unlink()
    elif case == "copy_differs":
        Path(keep).write_bytes(b"X" * 5000)                           # written through the hardlink: both names of the kept copy change
    elif case == "protected":
        protected += [f"{tmp_path}/cache/*", f"{tmp_path}/runs/B/*"]
    elif case == "class":
        auth = {**auth, "classes": []}
    rep = L.prune(str(p), auth, refs, protected, is_open=busy)
    survivors = {"changed": [cache], "copy_gone": [dup], "copy_differs": [dup]}.get(case, [cache, dup])
    for s in survivors:
        assert os.path.exists(s), (case, s)
    assert {x["path"] for x in rep["skipped"]} == set(survivors)


def test_an_archive_is_verified_member_by_member_and_a_damaged_one_fails(tmp_path):
    if not shutil.which("zstd"):
        pytest.skip("zstd not installed")
    src = tmp_path / "exp"; (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("alpha\n" * 500); (src / "sub" / "b.bin").write_bytes(os.urandom(4096))
    rep = L.archive(str(src), str(tmp_path / "exp.tar.zst"))
    assert rep["status"] == "COMPLETE" and rep["files"] == 2 and (src / "a.txt").exists()          # the source is never touched
    man = tmp_path / "exp.tar.zst.manifest.json"
    body = json.loads(man.read_text()); body["files"][0]["sha256"] = "0" * 64
    man.write_text(json.dumps(body))
    assert L.verify(str(tmp_path / "exp.tar.zst"))["status"] == "FAILED"
    body["files"].append({"path": "never/there", "bytes": 1, "sha256": "1" * 64}); body["files"][0]["sha256"] = rep and L.sha256_file(str(src / body["files"][0]["path"]))
    man.write_text(json.dumps(body))
    assert L.verify(str(tmp_path / "exp.tar.zst"))["missing"] == ["never/there"]


def test_the_disk_guard_refuses_below_the_reserve(tmp_path):
    free = L.guard(str(tmp_path), 0, 0, 0)["free_gib"]
    assert L.guard(str(tmp_path), 0, free + 1, free + 2)["status"] == "FAILED"
    assert L.guard(str(tmp_path), 0, 0, free + 1)["status"] == "WARNING" and L.guard(str(tmp_path), 0, 0, 0)["status"] == "COMPLETE"
