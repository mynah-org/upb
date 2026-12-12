"""family_manifest.py: what a historical run keeps and what it offers for removal, on synthetic trees (pure).
Each case of the independent review of 2026-12-12 that could turn a file to keep into a file to remove has a test."""
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("family_manifest", ROOT / "tools" / "storage" / "family_manifest.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def put(p: Path, n=3000):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x" * n)


def decide(fam, refs_root, milestones=None, comps=2):
    files, t1 = M.weights_under(str(fam), 1)
    refs, notes = M.references([str(refs_root)])
    out = M.decide(files, refs, milestones, set(notes["link_targets"]) | t1)
    return {"/".join(f["path"].split("/")[-comps:]): (f["decision"], f["reason"]) for f in out}


def tree(tmp_path):
    fam = tmp_path / "fam"
    for s in (1000, 2000, 3000):
        put(fam / "s4" / f"checkpoint_{s:06d}.pt"); put(fam / "s4" / f"optim_{s:06d}.pt")
    put(fam / "s4" / "best_checkpoint.pt"); put(fam / "s4" / "model.safetensors"); put(fam / "s4" / "strange_weights.pt")
    for s in (500, 1000):
        put(fam / "s5" / f"checkpoint_{s:06d}.pt"); put(fam / "s5" / f"optim_{s:06d}.pt")
    (fam / "s5" / "config.yaml").write_text("init: ../s4/checkpoint_002000.pt\nnote: own file checkpoint_000500.pt\n")
    (fam / "s4" / "train.log").write_text(f"[20-11 15:12:58 INFO training.checkpointing] saved {fam}/s4/checkpoint_001000.pt\n")   # the run's own log: not a reference
    os.makedirs(tmp_path / "frozen"); os.link(fam / "s5" / "checkpoint_000500.pt", tmp_path / "frozen" / "m.pt")
    put(fam / "exports" / "model.safetensors")
    return fam


def test_decisions_per_file(tmp_path):
    d = decide(tree(tmp_path), tmp_path)
    assert d["s4/checkpoint_003000.pt"] == ("KEEP", "last") and d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    assert d["s4/checkpoint_002000.pt"] == ("KEEP", "referenced")                       # the parent of s5
    assert d["s4/optim_001000.pt"] == ("REMOVE", "optimizer_intermediate") and d["s4/optim_002000.pt"] == ("REMOVE", "optimizer_intermediate")
    assert d["s4/optim_003000.pt"] == ("REMOVE", "optimizer_last")
    assert d["s4/best_checkpoint.pt"] == ("KEEP", "best") and d["s4/model.safetensors"] == ("KEEP", "export") and d["s4/strange_weights.pt"] == ("KEEP", "unknown")
    assert d["s5/checkpoint_000500.pt"] == ("KEEP", "hardlinked") and d["s5/checkpoint_001000.pt"] == ("KEEP", "last")
    assert d["exports/model.safetensors"] == ("KEEP", "export")


def test_what_is_not_a_reference_and_what_is(tmp_path):
    fam = tree(tmp_path)
    (tmp_path / "note.md").write_text("we looked at checkpoint_001000.pt once\n")                                   # a bare name
    (tmp_path / "other.log").write_text(f"[20-11 15:12:53 INFO training.checkpointing] saved {fam}/s4/checkpoint_001000.pt\n"
                                        f"[20-11 15:12:53 INFO training.checkpointing] new best loss=0.37 at step 500: saved {fam}/s4/checkpoint_001000.pt\n")
    (tmp_path / "audit_inventory_m1.json").write_text(f"{fam}/s4/checkpoint_001000.pt\n")                          # a storage listing, by name
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    (tmp_path / "child.log").write_text(f"[INFO] resumed from {fam}/s4/checkpoint_001000.pt (step 1000)\n")        # a child states its parent in its log
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "child.log").unlink()
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"note": "saved raw+ema eval", "ckpt": f"{fam}/s4/checkpoint_001000.pt"}) + "\n")   # "saved" outside a log file
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "ledger.jsonl").unlink()
    (tmp_path / "eval.log").write_text(f"evaluated {fam}/s4/checkpoint_001000.pt; saved report to out.json\n")      # "saved" in a log line that is not the trainer's
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "eval.log").unlink()
    (fam / "s4" / "eval_1000.json").write_text(json.dumps({"checkpoint": f"{fam}/s4/checkpoint_001000.pt"}))        # an evaluation file put in the run directory
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (fam / "s4" / "eval_1000.json").unlink()
    (tmp_path / "elsewhere").mkdir(); (tmp_path / "elsewhere" / "eval.json").write_text(json.dumps({"checkpoint": f"{fam}/s4/checkpoint_001000.pt"}))
    (tmp_path / "records2").mkdir(); os.symlink(tmp_path / "elsewhere" / "eval.json", tmp_path / "records2" / "current_eval.json")   # a record reached through a link
    files, t1 = M.weights_under(str(fam), 1); refs, notes = M.references([str(tmp_path / "records2")])
    assert {os.path.basename(f["path"]): f["reason"] for f in M.decide(files, refs, None, t1) if "s4" in f["path"]}["checkpoint_001000.pt"] == "referenced"
    (tmp_path / "elsewhere" / "eval.json").unlink()
    (tmp_path / "model_inventory.md").write_text(f"selected: {fam}/s4/checkpoint_001000.pt\n")                      # not a storage listing despite its name
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "model_inventory.md").unlink()
    (tmp_path / "queue.json").write_text(json.dumps([{"id": i, "command": f"eval /other/r{i}/train/checkpoint_000001.pt"} for i in range(90)] + [{"id": "x", "command": f"eval {fam}/s4/checkpoint_001000.pt"}]))
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")                               # a long queue file is not an inventory


def test_names_written_with_another_prefix_a_template_or_relative_to_a_working_directory_still_match(tmp_path):
    fam = tmp_path / "fam"
    for run in ("s4", "s6"):
        for s in (7000, 8000):
            put(fam / run / "run" / f"checkpoint_{s:08d}.pt")
    for text in ("cp /home/someone_else/lab/fam/s4/run/checkpoint_00007000.pt x.pt\n", 'load("${ROOT}/s4/run/checkpoint_00007000.pt")\n', "python eval.py s4/run/checkpoint_00007000.pt\n"):
        (tmp_path / "rec.sh").write_text(text)
        d = decide(fam, tmp_path, comps=3)
        assert d["s4/run/checkpoint_00007000.pt"] == ("KEEP", "referenced"), text
        assert d["s6/run/checkpoint_00007000.pt"] == ("REMOVE", "intermediate"), text          # the other run with the same file name is not kept by it
    (tmp_path / "rec.sh").unlink()
    (fam / "s4" / "eval.sh").write_text("python eval.py run/checkpoint_00007000.pt\n")           # run from the run's parent directory
    d = decide(fam, tmp_path, comps=3)
    assert d["s4/run/checkpoint_00007000.pt"] == ("KEEP", "referenced") and d["s6/run/checkpoint_00007000.pt"] == ("REMOVE", "intermediate")
    (fam / "s4" / "eval.sh").unlink()
    (fam / "s4" / "run" / "eval_7000").mkdir(); (fam / "s4" / "run" / "eval_7000" / "metrics.json").write_text(json.dumps({"checkpoint": "../checkpoint_00007000.pt"}))
    assert decide(fam, tmp_path, comps=3)["s4/run/checkpoint_00007000.pt"] == ("KEEP", "referenced")   # an evaluation stored under the run is a reference
    (fam / "s4" / "run" / "logs").mkdir(); (fam / "s6" / "run" / "logs").mkdir()
    (fam / "s6" / "run" / "logs" / "train.log").write_text(f"saved {fam}/s6/run/checkpoint_00007000.pt\n")
    (fam / "s6" / "run" / "progress.jsonl").write_text(json.dumps({"checkpoint": f"{fam}/s6/run/checkpoint_00007000.pt"}) + "\n")
    assert decide(fam, tmp_path, comps=3)["s6/run/checkpoint_00007000.pt"] == ("REMOVE", "intermediate")   # the run's own progress and logs are not


def test_prefixed_names_symbolic_links_and_restarted_runs_are_kept(tmp_path):
    fam = tmp_path / "fam"
    for s in (5000, 7000, 15000):
        put(fam / "a" / "run" / f"checkpoint_{s:08d}.pt")
    put(fam / "a" / "run" / "best_checkpoint_00007000.pt"); put(fam / "a" / "run" / "ema_checkpoint_00005000.pt"); put(fam / "a" / "run" / "optim_extra_00005000.pt")
    os.symlink(fam / "a" / "run" / "checkpoint_00007000.pt", fam / "a" / "run" / "best_checkpoint.pt")
    d = decide(fam, tmp_path)
    assert d["run/best_checkpoint_00007000.pt"][0] == "KEEP" and d["run/ema_checkpoint_00005000.pt"] == ("KEEP", "unknown") and d["run/optim_extra_00005000.pt"] == ("KEEP", "unknown")
    assert d["run/checkpoint_00007000.pt"] == ("KEEP", "symlink_target") and d["run/checkpoint_00005000.pt"] == ("REMOVE", "intermediate")
    (tmp_path / "milestones").mkdir(); os.symlink(fam / "a" / "run", tmp_path / "milestones" / "a_run")            # a link to the directory keeps all of it
    assert decide(fam, tmp_path)["run/checkpoint_00005000.pt"] == ("KEEP", "symlink_target")
    fam2 = tmp_path / "fam2"
    put(fam2 / "r" / "checkpoint_00005000.pt"); put(fam2 / "r" / "checkpoint_00001000.pt"); put(fam2 / "r" / "checkpoint_00002000.pt")
    now = time.time(); os.utime(fam2 / "r" / "checkpoint_00005000.pt", (now - 500, now - 500)); os.utime(fam2 / "r" / "checkpoint_00001000.pt", (now - 100, now - 100))
    d = decide(fam2, fam2)
    assert d["r/checkpoint_00005000.pt"] == ("KEEP", "last") and d["r/checkpoint_00002000.pt"] == ("KEEP", "newest") and d["r/checkpoint_00001000.pt"] == ("REMOVE", "intermediate")


def test_a_partly_written_checkpoint_and_several_stubs_do_not_define_the_end(tmp_path):
    """Review round 3: a 60 % partial write, and one good checkpoint beside two tiny stubs."""
    fam = tmp_path / "fam"
    put(fam / "r" / "checkpoint_00001000.pt", 1_000_000); put(fam / "r" / "checkpoint_00002000.pt", 1_000_000); put(fam / "r" / "optim_00002000.pt", 1_000_000)
    put(fam / "r" / "checkpoint_00003000.pt", 600_000)
    put(fam / "q" / "checkpoint_00000500.pt", 500_000); put(fam / "q" / "checkpoint_00001000.pt", 0); put(fam / "q" / "checkpoint_00001500.pt", 4096)
    files, _ = M.weights_under(str(fam), 1)
    d = {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in M.decide(files, {})}
    assert all(v == ("KEEP", "unknown") for v in d.values()), d                # a run with an incomplete checkpoint is left whole, optimizers included


def test_records_in_the_run_directory_that_are_not_the_trainers_bookkeeping_are_references(tmp_path):
    """Review round 3: best.json, results.json and an evaluation log under logs/ name checkpoints that must stay."""
    for name, text in (("best.json", '{"best": "checkpoint_00001000.pt"}'), ("best.json", '{"best": "FAM/a/run/checkpoint_00001000.pt"}'), ("results.json", '{"evaluated": "FAM/a/run/checkpoint_00001000.pt"}'), ("logs/eval_1000.log", "evaluated FAM/a/run/checkpoint_00001000.pt"),
                       ("logs/eval.json", '{"ckpt": "FAM/a/run/checkpoint_00001000.pt"}')):
        fam = tmp_path / (name.replace("/", "_") + str(len(text))) / "fam"
        for s in (1000, 2000, 3000):
            put(fam / "a" / "run" / f"checkpoint_{s:08d}.pt")
        rec = fam / "a" / "run" / name; rec.parent.mkdir(exist_ok=True); rec.write_text(text.replace("FAM", str(fam)))
        (fam / "a" / "run" / "logs").mkdir(exist_ok=True)
        (fam / "a" / "run" / "logs" / "train_1.log").write_text(f"[x INFO training.checkpointing] saved {fam}/a/run/checkpoint_00002000.pt\nstep 2000 loss 1 {fam}/a/run/checkpoint_00002000.pt\n")
        (fam / "a" / "run" / "progress.jsonl").write_text(json.dumps({"ckpt": f"{fam}/a/run/checkpoint_00002000.pt"}))
        d = decide(fam, fam)
        assert d["run/checkpoint_00001000.pt"] == ("KEEP", "referenced"), name
        assert d["run/checkpoint_00002000.pt"] == ("REMOVE", "intermediate"), name            # the trainer's own log and progress file keep nothing


def test_a_linked_directory_of_records_is_named_as_not_walked_and_ordinary_names_are_not_listings(tmp_path):
    fam = tree(tmp_path)
    (tmp_path / "reports").mkdir(); (tmp_path / "recs").mkdir(); os.symlink(tmp_path / "reports", tmp_path / "recs" / "eval_reports")
    for n in ("weights.json", "refs.json", "groups.json", "group_afr.tsv", "classified.json"):
        (tmp_path / "recs" / n).write_text(f"{fam}/s4/checkpoint_001000.pt\n")
        refs, notes = M.references([str(tmp_path / "recs")])
        assert not notes["inventories"] and any(k.endswith("s4/checkpoint_001000.pt") for k in refs), n
        (tmp_path / "recs" / n).unlink()
    assert notes["linked_directories_not_walked"] == []
    # a linked directory of records is READ at its real place; a data directory is skipped and NAMED
    (tmp_path / "reports" / "late.json").write_text(f"{fam}/s4/checkpoint_000500.pt\n"); (tmp_path / "recs" / "audio").mkdir(); (tmp_path / "recs" / "audio" / "x.json").write_text(f"{fam}/s4/checkpoint_000250.pt\n")
    refs, notes = M.references([str(tmp_path / "recs")])
    assert any(k.endswith("s4/checkpoint_000500.pt") for k in refs) and not any(k.endswith("s4/checkpoint_000250.pt") for k in refs)
    assert notes["skipped_directories"] == [str(tmp_path / "recs" / "audio")] and M.omissions_sha256(notes) != M.omissions_sha256({})
    os.symlink(tmp_path / "recs", tmp_path / "reports" / "loop")              # a loop of links ends
    os.symlink(tmp_path / "nowhere", tmp_path / "recs" / "dangling"); os.symlink(tmp_path / "recs" / "self", tmp_path / "recs" / "self")
    notes = M.references([str(tmp_path / "recs")])[1]
    assert notes["linked_directories_not_walked"] == [str(tmp_path / "recs" / "self")] and notes["broken_links"] == [str(tmp_path / "recs" / "dangling")]
    assert M.scan_errors(notes) == [str(tmp_path / "recs" / "self")] and M.scan_errors({"broken_links": ["x"], "skipped_directories": ["y"]}) == []
    os.unlink(tmp_path / "recs" / "dangling"); os.unlink(tmp_path / "recs" / "self")
    (tmp_path / "reports" / "late.json").unlink(); os.unlink(tmp_path / "reports" / "loop"); (tmp_path / "recs" / "audio" / "x.json").unlink(); (tmp_path / "recs" / "audio").rmdir()
    (tmp_path / "reports" / "evaluation.json").write_text(f"{fam}/s4/checkpoint_001000.pt\n"); os.symlink(tmp_path / "reports" / "evaluation.json", tmp_path / "recs" / "current")
    assert any(k.endswith("s4/checkpoint_001000.pt") for k in M.references([str(tmp_path / "recs")])[0])          # a link without an extension to a text record is read
    locked = tmp_path / "recs" / "locked"; locked.mkdir(); (locked / "x.json").write_text("y"); os.chmod(locked, 0)
    try:
        if os.geteuid() != 0:
            assert M.references([str(tmp_path / "recs")])[1]["unreadable_directories"] == [str(locked)]
    finally:
        os.chmod(locked, 0o700)
    (tmp_path / "storage_audit_20261212").mkdir(); (tmp_path / "storage_audit_20261212" / "weights.json").write_text(f"{fam}/s4/checkpoint_001000.pt\n")
    refs, notes = M.references([str(tmp_path / "storage_audit_20261212")])
    assert len(notes["inventories"]) == 1 and not refs


def test_a_stub_left_by_a_crash_does_not_make_the_last_good_checkpoint_removable(tmp_path):
    """Review round 2: an empty or short highest-step file is not the run's end."""
    fam = tmp_path / "fam"
    put(fam / "r" / "checkpoint_00001000.pt", 500_000); put(fam / "r" / "checkpoint_00002000.pt", 500_000); put(fam / "r" / "optim_00002000.pt", 500_000)
    put(fam / "r" / "checkpoint_00003000.pt", 0); put(fam / "q" / "checkpoint_00000500.pt", 400_000); put(fam / "q" / "checkpoint_00001000.pt", 4_000)
    files, _ = M.weights_under(str(fam), 100_000)
    d = {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in M.decide(files, {})}
    assert all(v == ("KEEP", "unknown") for v in d.values()), d


def test_the_optimizer_of_a_restarted_runs_newest_checkpoint_is_not_an_intermediate_one(tmp_path):
    fam = tmp_path / "fam"
    for s in (5000, 2000, 1000):
        put(fam / "r" / f"checkpoint_{s:08d}.pt"); put(fam / "r" / f"optim_{s:08d}.pt")
    now = time.time()
    for s, age in ((5000, 500), (1000, 100), (2000, 0)):
        os.utime(fam / "r" / f"checkpoint_{s:08d}.pt", (now - age, now - age))
    d = decide(fam, fam)
    assert d["r/optim_00002000.pt"] == ("REMOVE", "optimizer_last") and d["r/optim_00005000.pt"] == ("REMOVE", "optimizer_last") and d["r/optim_00001000.pt"] == ("REMOVE", "optimizer_intermediate")


def test_a_documented_milestone_is_kept_and_an_unmatched_one_is_reported(tmp_path):
    """The published checkpoint of a run whose training went on after it (a6@11000, last step 11500) must not be offered."""
    fam = tmp_path / "recipe_africa"
    for s in (10500, 11000, 11500):
        put(fam / "a6" / "run" / f"checkpoint_{s:08d}.pt"); put(fam / "a6" / "run" / f"optim_{s:08d}.pt")
    d = decide(fam, tmp_path / "none", ["recipe_africa/a6/run/checkpoint_00011000.pt"])
    assert d["run/checkpoint_00011000.pt"] == ("KEEP", "milestone") and d["run/checkpoint_00010500.pt"] == ("REMOVE", "intermediate") and d["run/checkpoint_00011500.pt"] == ("KEEP", "last")
    assert d["run/optim_00011000.pt"] == ("REMOVE", "optimizer_intermediate")
    ms = tmp_path / "ms.json"
    ms.write_text(json.dumps({"milestones": [{"path": "recipe_africa/a6/run/checkpoint_00011000.pt", "why": "published"}, {"path": "recipe_eu/s9/run/checkpoint_00015000.pt", "why": "elsewhere"}]}))
    out = tmp_path / "o.json"; (tmp_path / "recs").mkdir()
    args = [str(out), "--family", f"f={fam}", "--refs", str(tmp_path / "recs"), "--milestones", str(ms), "--min-mb", "0"]
    assert M.main(args) == 0 and M.main(args) == 2                                           # the output is never overwritten
    body = json.loads(out.read_text())
    assert body["families"]["f"]["summary"]["by_decision"]["KEEP:milestone"]["files"] == 1 and body["milestones_without_a_file"] == ["recipe_eu/s9/run/checkpoint_00015000.pt"]
    assert body["schema"] == "upb-family-manifest/5" and body["milestones_file"] == str(ms) and body["host"] and all("mtime_ns" in f for f in body["families"]["f"]["files"])
    assert M.main([str(tmp_path / "x.json")]) == 2


def test_a_record_of_any_size_is_read(tmp_path):
    fam = tree(tmp_path)
    big = tmp_path / "big.jsonl"
    with open(big, "w") as f:
        for i in range(200000):
            f.write('{"audio": "/data/x/%d.flac", "latent": "/data/l/%d.pt"}\n' % (i, i))
        f.write(f'{{"parent": "{fam}/s4/checkpoint_001000.pt"}}\n')
    refs, notes = M.references([str(tmp_path)])
    assert big.stat().st_size > 10 << 20 and not notes["too_large"] and any(k.endswith("s4/checkpoint_001000.pt") for k in refs)


def test_records_that_were_not_read_are_named(tmp_path):
    tree(tmp_path)
    (tmp_path / "prune_manifest_w1.json").write_text("x")
    refs, notes = M.references([str(tmp_path)], max_bytes=10)
    assert any(p.endswith("prune_manifest_w1.json") for p in notes["inventories"]) and any(p.endswith("config.yaml") for p in notes["too_large"])
