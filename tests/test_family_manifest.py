"""family_manifest.py: what a historical run keeps and what it offers for removal, on a synthetic tree (pure)."""
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("family_manifest", ROOT / "tools" / "storage" / "family_manifest.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def put(p: Path, n=3000):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x" * n)


def tree(tmp_path):
    fam = tmp_path / "fam"
    for s in (1000, 2000, 3000):
        put(fam / "s4" / f"checkpoint_{s:06d}.pt"); put(fam / "s4" / f"optim_{s:06d}.pt")
    put(fam / "s4" / "best_checkpoint.pt"); put(fam / "s4" / "model.safetensors"); put(fam / "s4" / "strange_weights.pt")
    for s in (500, 1000):
        put(fam / "s5" / f"checkpoint_{s:06d}.pt"); put(fam / "s5" / f"optim_{s:06d}.pt")
    (fam / "s5" / "config.yaml").write_text("init: ../s4/checkpoint_002000.pt\nnote: own file checkpoint_000500.pt\n")
    (fam / "s4" / "progress.log").write_text("saved s4/checkpoint_001000.pt\n")                 # the run's own record: not a reference
    os.makedirs(tmp_path / "frozen"); os.link(fam / "s5" / "checkpoint_000500.pt", tmp_path / "frozen" / "m.pt")
    put(fam / "exports" / "model.safetensors")
    return fam


def by_name(files):
    return {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in files}


def test_decisions_per_file(tmp_path):
    fam = tree(tmp_path)
    d = by_name(M.decide(M.weights_under(str(fam), 1), M.references([str(tmp_path)])[0]))
    assert d["s4/checkpoint_003000.pt"] == ("KEEP", "last") and d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    assert d["s4/checkpoint_002000.pt"] == ("KEEP", "referenced")                       # the parent of s5
    assert d["s4/optim_001000.pt"] == ("REMOVE", "optimizer_intermediate") and d["s4/optim_002000.pt"] == ("REMOVE", "optimizer_intermediate")
    assert d["s4/optim_003000.pt"] == ("REMOVE", "optimizer_last")
    assert d["s4/best_checkpoint.pt"] == ("KEEP", "best") and d["s4/model.safetensors"] == ("KEEP", "export") and d["s4/strange_weights.pt"] == ("KEEP", "unknown")
    assert d["s5/checkpoint_000500.pt"] == ("KEEP", "hardlinked") and d["s5/checkpoint_001000.pt"] == ("KEEP", "last")
    assert d["exports/model.safetensors"] == ("KEEP", "export")


def test_a_bare_file_name_is_not_a_reference_and_the_output_is_never_overwritten(tmp_path):
    fam = tree(tmp_path)
    (tmp_path / "note.md").write_text("we looked at checkpoint_001000.pt once\n")
    (tmp_path / "other.log").write_text(f"[INFO] saved {fam}/s4/checkpoint_001000.pt\n[INFO] resumed from {fam}/s4/checkpoint_001000.pt (step 1000)\n")     # a trainer's own lines
    (tmp_path / "inventory.json").write_text("\n".join(f"{fam}/s4/checkpoint_001000.pt and /x/r{i}/checkpoint_000001.pt" for i in range(70)))
    d = by_name(M.decide(M.weights_under(str(fam), 1), M.references([str(tmp_path)])[0]))
    assert d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    out = tmp_path / "m.json"
    args = [str(out), "--family", f"fam={fam}", "--refs", str(tmp_path), "--min-mb", "0"]
    assert M.main(args) == 0 and M.main(args) == 2
    body = json.loads(out.read_text())
    s = body["families"]["fam"]["summary"]
    assert s["runs"] == 2 and s["by_decision"]["REMOVE:optimizer_intermediate"]["files"] == 3 and s["by_decision"]["KEEP:referenced"]["files"] == 1
    assert str(tmp_path / "inventory.json") in body["records_treated_as_inventories"]
    assert M.main([str(tmp_path / "x.json")]) == 2


def test_generic_run_directories_do_not_make_every_run_depend_on_every_log(tmp_path):
    """Phoneme runs all live in <name>/run/: a relative mention `run/checkpoint_…` in one run's recipe must not keep the others."""
    for name in ("a", "b"):
        for s in (500, 1000):
            put(tmp_path / "fam" / name / "run" / f"checkpoint_{s:08d}.pt")
    (tmp_path / "fam" / "b" / "recipe.sh").write_text("cp ../a/run/checkpoint_00000500.pt run/start.pt\npython eval.py run/checkpoint_00000500.pt\n")
    d = {"/".join(f["path"].split("/")[-3:]): (f["decision"], f["reason"]) for f in M.decide(M.weights_under(str(tmp_path / "fam"), 1), M.references([str(tmp_path)])[0])}
    assert d["a/run/checkpoint_00000500.pt"] == ("KEEP", "referenced")              # the parent that b copies
    assert d["b/run/checkpoint_00000500.pt"] == ("KEEP", "referenced")              # b's own recipe evaluates it (the recipe sits outside b/run)
    (tmp_path / "fam" / "b" / "recipe.sh").write_text("cp ../a/run/checkpoint_00000500.pt run/start.pt\n")
    d = {"/".join(f["path"].split("/")[-3:]): (f["decision"], f["reason"]) for f in M.decide(M.weights_under(str(tmp_path / "fam"), 1), M.references([str(tmp_path)])[0])}
    assert d["b/run/checkpoint_00000500.pt"] == ("REMOVE", "intermediate") and d["a/run/checkpoint_00000500.pt"] == ("KEEP", "referenced")


def test_a_documented_milestone_is_kept_even_when_it_looks_intermediate(tmp_path):
    """The published checkpoint of a run whose training went on after it (a6@11000, last step 11500) must not be offered."""
    fam = tmp_path / "recipe_africa"
    for s in (10500, 11000, 11500):
        put(fam / "a6" / "run" / f"checkpoint_{s:08d}.pt"); put(fam / "a6" / "run" / f"optim_{s:08d}.pt")
    d = by3 = {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in M.decide(M.weights_under(str(fam), 1), {}, ["recipe_africa/a6/run/checkpoint_00011000.pt"])}
    assert d["run/checkpoint_00011000.pt"] == ("KEEP", "milestone") and d["run/checkpoint_00010500.pt"] == ("REMOVE", "intermediate") and d["run/checkpoint_00011500.pt"] == ("KEEP", "last")
    assert d["run/optim_00011000.pt"] == ("REMOVE", "optimizer_intermediate")
    ms = tmp_path / "ms.json"; ms.write_text(json.dumps({"milestones": [{"path": "recipe_africa/a6/run/checkpoint_00011000.pt", "why": "published"}]}))
    out = tmp_path / "o.json"
    assert M.main([str(out), "--family", f"f={fam}", "--refs", str(tmp_path), "--milestones", str(ms), "--min-mb", "0"]) == 0
    assert json.loads(out.read_text())["families"]["f"]["summary"]["by_decision"]["KEEP:milestone"]["files"] == 1
