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
    d = by_name(M.decide(M.weights_under(str(fam), 1), M.references([str(tmp_path)])))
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
    d = by_name(M.decide(M.weights_under(str(fam), 1), M.references([str(tmp_path)])))
    assert d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    out = tmp_path / "m.json"
    args = [str(out), "--family", f"fam={fam}", "--refs", str(tmp_path), "--min-mb", "0"]
    assert M.main(args) == 0 and M.main(args) == 2
    body = json.loads(out.read_text())
    s = body["families"]["fam"]["summary"]
    assert s["runs"] == 2 and s["by_decision"]["REMOVE:optimizer_intermediate"]["files"] == 3 and s["by_decision"]["KEEP:referenced"]["files"] == 1
    assert M.main([str(tmp_path / "x.json")]) == 2
