"""Pure tests for experiments/prosody/split_loss_eval.py (Neon Q6 discriminator).

No torch: the loss is faked through the aggregation layer's injected
``batch_loss_fn``, and CLI validation must fail closed before any torch import.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import split_loss_eval as sle

REPO = Path(__file__).resolve().parents[1]


def rows(*names, language="fr"):
    return [{"filename": n, "language": language, "audio": f"{n}.wav", "ipa": "i", "v": float(i)}
            for i, n in enumerate(names)]


def write_manifest(path, data):
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    return path


# --- module imports without torch ----------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import split_loss_eval; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/split_loss_eval.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "from upbn", "import upbn")), line


# --- slice loading / selection --------------------------------------------

def test_load_manifest_dedup_keeps_first_and_skips_blanks(tmp_path):
    p = write_manifest(tmp_path / "m.jsonl", [
        {"filename": "a", "language": "fr", "tag": "first"},
        {"filename": "b", "language": "fr"},
        {"filename": "a", "language": "fr", "tag": "second"},
    ])
    p.write_text(p.read_text() + "\n\n")
    loaded = sle.load_manifest_rows(p)
    assert [r["filename"] for r in loaded] == ["a", "b"]
    assert loaded[0]["tag"] == "first"


def test_load_manifest_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        sle.load_manifest_rows(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"filename": "a"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        sle.load_manifest_rows(bad)
    nonobj = tmp_path / "nonobj.jsonl"
    nonobj.write_text('[1, 2]\n')
    with pytest.raises(ValueError, match="not a JSON object"):
        sle.load_manifest_rows(nonobj)
    noname = tmp_path / "noname.jsonl"
    noname.write_text('{"language": "fr"}\n')
    with pytest.raises(ValueError, match="filename"):
        sle.load_manifest_rows(noname)


def test_selection_is_hash_deterministic_regardless_of_input_order():
    data = rows(*[f"r{i:02d}" for i in range(30)])
    forward = sle.select_rows(data, max_rows=7)
    shuffled = sle.select_rows(list(reversed(data)), max_rows=7)
    assert [r["filename"] for r in forward] == [r["filename"] for r in shuffled]
    assert len(forward) == 7
    # Full order is the filename-hash order; input list is not mutated.
    full = sle.select_rows(data)
    expected = sorted(data, key=lambda r: sle.order_key(r))
    assert [r["filename"] for r in full] == [r["filename"] for r in expected]
    assert [r["filename"] for r in data] == [f"r{i:02d}" for i in range(30)]


def test_selection_language_filter_and_empty_fails_closed():
    data = rows("a", "b", language="fr") + rows("c", "d", language="en")
    fr = sle.select_rows(data, language="fr")
    assert {r["filename"] for r in fr} == {"a", "b"}
    with pytest.raises(ValueError, match="empty slice"):
        sle.select_rows(data, language="de")
    with pytest.raises(ValueError, match="empty slice"):
        sle.select_rows([], max_rows=0)
    with pytest.raises(ValueError, match="max_rows"):
        sle.select_rows(data, max_rows=-1)


def test_parent_grouping_and_per_language_cap(tmp_path):
    data = ([{"filename": f"fr{i}", "language": "fr"} for i in range(5)]
            + [{"filename": f"en{i}", "language": "en"} for i in range(3)])
    groups = sle.select_parent_groups(data, max_rows=2)
    assert list(groups) == ["en", "fr"]           # sorted language keys
    assert len(groups["fr"]) == 2 and len(groups["en"]) == 2   # cap is per language
    assert [r["filename"] for r in groups["fr"]] == sorted(
        (r["filename"] for r in data if r["language"] == "fr"), key=lambda n: sle.order_key({"filename": n}))[:2]
    with pytest.raises(ValueError, match="no 'language'"):
        sle.group_by_language([{"filename": "x"}])
    with pytest.raises(ValueError, match="empty parent"):
        sle.group_by_language([])


def test_parse_slice_specs():
    assert sle.parse_slice_specs(["train=a.jsonl", "dev=b.jsonl"]) == [("train", Path("a.jsonl")), ("dev", Path("b.jsonl"))]
    assert sle.parse_slice_specs(["train=a.jsonl,dev=b.jsonl"]) == [("train", Path("a.jsonl")), ("dev", Path("b.jsonl"))]
    for bad in (["train"], ["=a.jsonl"], ["train="], ["train=a.jsonl", "train=b.jsonl"],
                ["bad name=a.jsonl"], []):
        with pytest.raises(ValueError):
            sle.parse_slice_specs(bad)


def test_parse_slice_language_specs():
    assert sle.parse_slice_language_specs(["train=fr"], ["train", "dev"]) == {"train": "fr"}
    assert sle.parse_slice_language_specs([], ["train"]) == {}
    with pytest.raises(ValueError, match="unknown slice"):
        sle.parse_slice_language_specs(["nope=fr"], ["train"])
    with pytest.raises(ValueError, match="duplicate"):
        sle.parse_slice_language_specs(["train=fr", "train=en"], ["train"])


# --- aggregation through a faked loss function ------------------------------

def fake_loss(chunk):
    """Fake batch loss: flow = mean(row v), eos = flow/2, frames/tokens from rows."""
    flow = sum(r["v"] for r in chunk) / len(chunk)
    return {"flow": flow, "eos": flow / 2.0, "flow_diag": flow, "flow_distill": None,
            "frames": sum(r.get("f", 10) for r in chunk), "tokens": sum(r.get("t", 3) for r in chunk)}


def test_aggregation_row_weighted_math():
    data = [{"v": 1.0}, {"v": 3.0}, {"v": 10.0}]
    agg = sle.evaluate_rows(data, fake_loss, batch_size=2)
    # batches: [1,3]->2.0 (2 rows), [10]->10.0 (1 row): row-weighted (2*2+10)/3
    assert agg["flow"] == pytest.approx(14.0 / 3.0)
    assert agg["eos"] == pytest.approx(7.0 / 3.0)
    assert agg["flow_diag"] == pytest.approx(14.0 / 3.0)
    assert agg["flow_distill"] is None          # None on any record -> None overall
    assert agg["rows"] == 3 and agg["batches"] == 2
    assert agg["frames"] == 30 and agg["tokens"] == 9


def test_aggregation_rejects_bad_records():
    with pytest.raises(ValueError, match="empty"):
        sle.aggregate_records([])
    with pytest.raises(ValueError, match="finite"):
        sle.aggregate_records([{"flow": float("nan"), "eos": 1.0, "rows": 1}])
    with pytest.raises(ValueError, match=">="):
        sle.aggregate_records([{"flow": 1.0, "eos": 1.0, "rows": 0}])
    with pytest.raises(ValueError, match="positive"):
        sle.evaluate_rows([{"v": 1.0}], fake_loss, batch_size=0)
    with pytest.raises(ValueError, match="empty"):
        sle.evaluate_rows([], fake_loss, batch_size=2)
    with pytest.raises(ValueError, match="metrics dict"):
        sle.evaluate_rows([{"v": 1.0}], lambda chunk: 1.0, batch_size=1)


def test_evaluate_groups_per_language():
    groups = {"fr": [{"v": 2.0}], "en": [{"v": 4.0}, {"v": 6.0}]}
    out = sle.evaluate_groups(groups, fake_loss, batch_size=8)
    assert out["fr"]["flow"] == pytest.approx(2.0)
    assert out["en"]["flow"] == pytest.approx(5.0)
    macro = sle.parent_macro(out)
    assert macro["flow"] == pytest.approx(3.5)   # equal language weight, NOT row-pooled (14/3)
    assert macro["rows"] == 3 and macro["languages"] == 2


# --- deltas + verdict classifier ---------------------------------------------

def slice_agg(flow, eos, n):
    return {"flow": flow, "eos": eos, "flow_diag": flow, "rows": n, "frames": 10 * n, "tokens": 3 * n}


def result(train=(1.0, 0.5, 50), dev=(1.0, 0.5, 50), parent=None):
    parent = parent or {"fr": (1.0, 0.5, 30), "en": (1.0, 0.5, 30)}
    return {"schema": sle.SCHEMA,
            "slices": {"train": slice_agg(*train), "dev": slice_agg(*dev)},
            "per_language_parent": {k: slice_agg(*v) for k, v in parent.items()}}


def classify(cand, base=None):
    deltas = sle.compute_deltas(result(**cand) if isinstance(cand, dict) else cand,
                                base if base is not None else result())
    return sle.classify_deltas(deltas), deltas


def test_compute_deltas_math_and_macro():
    cand = result(train=(0.8, 0.4, 50), dev=(1.1, 0.6, 50),
                  parent={"fr": (1.2, 0.5, 10), "en": (0.9, 0.5, 90)})
    base = result(parent={"fr": (1.0, 0.5, 10), "en": (1.0, 0.5, 90)})
    deltas = sle.compute_deltas(cand, base)
    assert deltas["train"]["delta_flow"] == pytest.approx(-0.2)
    assert deltas["dev"]["delta_eos"] == pytest.approx(0.1)
    # macro parent: mean of language means (1.2+0.9)/2 - 1.0 = 0.05 (pooled would be ~-0.07)
    assert deltas["parent"]["delta_flow"] == pytest.approx(0.05)
    assert deltas["parent"]["base_flow"] == pytest.approx(1.0)
    assert deltas["counts"] == {"train": 50, "dev": 50, "parent": 100}
    assert deltas["per_language_parent"]["fr"]["delta_flow"] == pytest.approx(0.2)


def test_compute_deltas_fails_closed_on_mismatch():
    cand = result(parent={"fr": (1.0, 0.5, 30)})
    with pytest.raises(ValueError, match="language sets differ"):
        sle.compute_deltas(cand, result())
    cand2 = result(train=(0.9, 0.5, 40))   # parent train has 50 rows
    with pytest.raises(ValueError, match="row counts differ"):
        sle.compute_deltas(cand2, result())
    cand3 = {"slices": {"train": slice_agg(1.0, 0.5, 50)}, "per_language_parent": {}}
    with pytest.raises(ValueError, match="dev"):
        sle.compute_deltas(cand3, result())


@pytest.mark.parametrize("cand,expected", [
    # Neon memorisation: train DOWN, dev UP
    ({"train": (0.8, 0.5, 50), "dev": (1.2, 0.5, 50)}, "DONOR_MEMORISATION"),
    # Neon generation drift: train AND dev flow DOWN
    ({"train": (0.8, 0.5, 50), "dev": (0.85, 0.5, 50)}, "GENERATION_DRIFT_PATTERN"),
    # Replay did not protect: parent UP, dev flat
    ({"train": (0.8, 0.5, 50), "dev": (1.0, 0.5, 50),
      "parent": {"fr": (1.3, 0.5, 30), "en": (1.3, 0.5, 30)}}, "PARENT_RETENTION_LOSS"),
    # Replay protected: train DOWN, dev flat, parent flat
    ({"train": (0.8, 0.5, 50), "dev": (1.02, 0.5, 50)}, "RETENTION_PRESERVED_ACQUISITION"),
    # Nothing moved beyond the 5% band
    ({"train": (1.01, 0.5, 50), "dev": (0.99, 0.5, 50)}, "NO_CLEAR_PATTERN"),
])
def test_classifier_three_neon_patterns(cand, expected):
    verdict, _ = classify(cand)
    assert verdict["verdict"] == expected


def test_classifier_flags_and_eos_evidence():
    verdict, _ = classify({"train": (0.8, 0.4, 50), "dev": (1.2, 0.9, 50)})
    assert verdict["verdict"] == "DONOR_MEMORISATION"
    assert verdict["flow_classes"] == {"train": "down", "dev": "up", "parent": "flat"}
    assert verdict["eos_classes"]["dev"] == "up"
    assert verdict["flags"]["eos_dev_up"] is True
    assert verdict["flags"]["parent_retention_preserved"] is True


def test_classifier_inconclusive_on_small_slices_and_missing():
    small, _ = classify({"train": (0.5, 0.5, 10), "dev": (1.5, 0.5, 50)},
                        base=result(train=(1.0, 0.5, 10)))
    assert small["verdict"] == "INCONCLUSIVE" and "min_rows" in small["reason"]
    assert sle.classify_deltas({})["verdict"] == "INCONCLUSIVE"
    bad = sle.compute_deltas(result(train=(0.8, 0.5, 50)), result())
    bad["dev"]["delta_flow"] = float("inf")
    assert sle.classify_deltas(bad)["verdict"] == "INCONCLUSIVE"


def test_classifier_band_is_relative_to_parent_loss():
    # base_flow=10 -> band=max(0.005, 0.5)=0.5; delta -0.4 is FLAT, -0.6 is DOWN.
    def mk(delta):
        return {"train": {"delta_flow": delta, "delta_eos": 0.0, "base_flow": 10.0, "base_eos": 1.0},
                "dev": {"delta_flow": 0.0, "delta_eos": 0.0, "base_flow": 1.0, "base_eos": 1.0},
                "parent": {"delta_flow": 0.0, "delta_eos": 0.0, "base_flow": 1.0, "base_eos": 1.0},
                "counts": {"train": 50, "dev": 50, "parent": 50}}
    assert sle.classify_deltas(mk(-0.4))["verdict"] == "NO_CLEAR_PATTERN"
    assert sle.classify_deltas(mk(-0.6))["verdict"] == "RETENTION_PRESERVED_ACQUISITION"


# --- CLI validation (must fail closed pre-torch) --------------------------------

def cli_argv(tmp_path, **over):
    train = write_manifest(tmp_path / "train.jsonl", rows("a", "b"))
    dev = write_manifest(tmp_path / "dev.jsonl", rows("c", "d"))
    parent = write_manifest(tmp_path / "parent.jsonl",
                            rows("p1", language="fr") + rows("p2", language="en"))
    ckpt = tmp_path / "ckpt.pt"; ckpt.write_bytes(b"x")
    model_dir = tmp_path / "model"; model_dir.mkdir(exist_ok=True)
    pocket = tmp_path / "pocket"; pocket.mkdir(exist_ok=True)
    argv = ["--checkpoint", str(ckpt), "--weights", "ema",
            "--slices", f"train={train}", "--slices", f"dev={dev}",
            "--per-language-parent", str(parent),
            "--model-dir", str(model_dir), "--pocket-root", str(pocket),
            "--out", str(tmp_path / "out.json")]
    for k, v in over.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return argv


def test_cli_missing_required_args():
    with pytest.raises(SystemExit) as exc:
        sle.main([])
    assert exc.value.code == 2


def test_cli_bad_weights_choice(tmp_path):
    argv = cli_argv(tmp_path)
    argv[argv.index("ema")] = "bogus"
    with pytest.raises(SystemExit) as exc:
        sle.main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("mutation", [
    lambda argv, p: argv.extend(["--max-rows", "-1"]),
    lambda argv, p: argv.extend(["--batch-size", "0"]),
    lambda argv, p: argv.extend(["--fbm", "0"]),
    lambda argv, p: argv.extend(["--slices", "train=/nonexistent/x.jsonl"]),
    lambda argv, p: argv.extend(["--slice-language", "nope=fr"]),
    lambda argv, p: argv.extend(["--checkpoint", "/nonexistent/ckpt.pt"]),
])
def test_cli_validation_errors_fail_closed(tmp_path, mutation):
    argv = cli_argv(tmp_path)
    mutation(argv, tmp_path)
    with pytest.raises(SystemExit) as exc:
        sle.main(argv)
    assert exc.value.code != 0
    assert not (tmp_path / "out.json").exists()   # no partial output on failure


def test_cli_empty_slice_fails_closed(tmp_path):
    empty = tmp_path / "empty.jsonl"; empty.write_text("")
    argv = cli_argv(tmp_path)
    i = argv.index("--slices")
    argv[i + 1] = f"train={empty}"
    with pytest.raises(SystemExit) as exc:
        sle.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "out.json").exists()


def test_cli_parent_manifest_without_language_fails_closed(tmp_path):
    nolang = write_manifest(tmp_path / "nolang.jsonl", [{"filename": "x", "audio": "x.wav"}])
    argv = cli_argv(tmp_path)
    argv[argv.index("--per-language-parent") + 1] = str(nolang)
    with pytest.raises(SystemExit) as exc:
        sle.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "out.json").exists()


def test_cli_bad_parent_results_fails_closed(tmp_path):
    bad = tmp_path / "parent_out.json"
    bad.write_text(json.dumps({"schema": "something-else", "slices": {}}))
    argv = cli_argv(tmp_path, parent_results=bad)
    with pytest.raises(SystemExit) as exc:
        sle.main(argv)
    assert exc.value.code == 2
