"""Pure tests for experiments/prosody/dataset_registry.py.

Synthetic fixtures only: no network, no workers, no torch, no model or
audio loads. The tool is stdlib-only.
"""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments" / "prosody" / "dataset_registry.py"
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("dataset_registry", SCRIPT)
reg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = reg
_spec.loader.exec_module(reg)


def make_record(**overrides):
    record = {
        "id": "synth_pool",
        "name": "Synthetic Pool",
        "status": "candidate",
        "source_url": "https://example.invalid/synth",
        "revision": None,
        "licence_exact": "cc-by-4.0",
        "commercial_use": "compatible",
        "commercial_use_basis": "CC BY permits commercial use with attribution.",
        "sha256": None,
        "split": ["train"],
        "transforms": [],
        "languages": ["fr"],
        "hours_or_rows": "10 rows (synthetic)",
        "speakers": None,
        "restrictions_notes": "Synthetic fixture only.",
        "gaps_filled": ["6:nasal-vowels"],
        "gaps": ["speaker count not stated"],
        "local_locations": [{"worker": "dgx", "path": "synth_pool"}],
    }
    record.update(overrides)
    return record


def make_sources(*records):
    return {"schema": reg.SCHEMA_SOURCES, "datasets": list(records)}


# ---------------------------------------------------------------- validation

def test_valid_candidate_and_verified_pass():
    candidate = make_record()
    verified = make_record(
        id="synth_verified",
        status="verified",
        sha256="a" * 64,
        licence_exact="CC0",
        commercial_use="compatible",
        local_locations=[
            {"worker": "dgx", "path": "synth_pool"},
            {"worker": "dgx2", "path": "synth_pool"},
        ],
    )
    registry = reg.build_registry([candidate, verified])
    assert registry["counts_per_status"] == {
        "verified": 1,
        "candidate": 1,
        "excluded": 0,
    }
    assert registry["total"] == 2
    assert [d["id"] for d in registry["datasets"]] == ["synth_pool", "synth_verified"]


def test_verified_requires_licence():
    record = make_record(
        status="verified",
        licence_exact=None,
        commercial_use="unknown",
    )
    with pytest.raises(ValueError, match="verified requires licence_exact"):
        reg.validate_sources(make_sources(record))


def test_verified_rejects_unknown_or_incompatible_commercial():
    for commercial in ("unknown", "incompatible"):
        record = make_record(status="verified", commercial_use=commercial)
        with pytest.raises(ValueError, match="verified requires commercial_use"):
            reg.validate_sources(make_sources(record))


def test_verified_conditional_requires_basis():
    record = make_record(
        status="verified",
        commercial_use="conditional",
        commercial_use_basis="   ",
    )
    with pytest.raises(ValueError, match="commercial_use_basis"):
        reg.validate_sources(make_sources(record))
    ok = make_record(
        status="verified",
        commercial_use="conditional",
        commercial_use_basis="ShareAlike quarantine applies.",
    )
    reg.validate_sources(make_sources(ok))


def test_bad_status_rejected():
    record = make_record(status="maybe")
    with pytest.raises(ValueError, match="status must be one of"):
        reg.validate_sources(make_sources(record))


def test_bad_commercial_use_rejected():
    record = make_record(commercial_use="free-ish")
    with pytest.raises(ValueError, match="commercial_use must be one of"):
        reg.validate_sources(make_sources(record))


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="duplicate dataset id"):
        reg.validate_sources(make_sources(make_record(), make_record()))


def test_missing_and_unknown_fields_rejected():
    record = make_record()
    del record["licence_exact"]
    with pytest.raises(ValueError, match="missing required field"):
        reg.validate_sources(make_sources(record))

    record = make_record(invented_field="x")
    with pytest.raises(ValueError, match="unknown field"):
        reg.validate_sources(make_sources(record))


def test_bad_sha_and_bad_id_rejected():
    with pytest.raises(ValueError, match="sha256 must be"):
        reg.validate_sources(make_sources(make_record(sha256="XYZ")))
    with pytest.raises(ValueError, match="id must match"):
        reg.validate_sources(make_sources(make_record(id="Bad ID")))


def test_candidate_cannot_be_incompatible_and_compatible_needs_licence():
    with pytest.raises(ValueError, match="candidate cannot have"):
        reg.validate_sources(make_sources(make_record(commercial_use="incompatible")))
    with pytest.raises(ValueError, match="requires licence_exact"):
        reg.validate_sources(
            make_sources(make_record(licence_exact=None, commercial_use="compatible"))
        )


def test_bad_document_envelope_rejected():
    with pytest.raises(ValueError, match="exactly the keys"):
        reg.validate_sources({"schema": reg.SCHEMA_SOURCES, "datasets": [make_record()], "x": 1})
    with pytest.raises(ValueError, match="schema must be"):
        reg.validate_sources({"schema": "other/1", "datasets": [make_record()]})
    with pytest.raises(ValueError, match="non-empty list"):
        reg.validate_sources({"schema": reg.SCHEMA_SOURCES, "datasets": []})


def test_bad_local_location_rejected():
    record = make_record(local_locations=[{"worker": "worker9", "path": "x"}])
    with pytest.raises(ValueError, match="worker must be one of"):
        reg.validate_sources(make_sources(record))
    record = make_record(local_locations=[{"worker": "dgx"}])
    with pytest.raises(ValueError, match="worker and path"):
        reg.validate_sources(make_sources(record))


# ------------------------------------------------------------------- profiles

def test_profiles_merge_and_unknown_id_fails(tmp_path):
    registry = reg.build_registry(
        [make_record()], profiles={"synth_pool": {"rows": 10}}
    )
    assert registry["datasets"][0]["profile"] == {
        "file": "synth_pool.json",
        "data": {"rows": 10},
    }
    assert "`null`" not in reg.render_markdown(registry).split("synth_pool.json")[0].split("| profile |")[-1]

    with pytest.raises(ValueError, match="unknown dataset id"):
        reg.build_registry([make_record()], profiles={"nope": {}})

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "synth_pool.json").write_text(json.dumps({"rows": 3}), encoding="utf-8")
    loaded = reg.load_profiles(profiles_dir)
    assert loaded == {"synth_pool": {"file": "synth_pool.json", "data": {"rows": 3}}}
    assert reg.load_profiles(None) == {}
    with pytest.raises(ValueError, match="not a directory"):
        reg.load_profiles(tmp_path / "missing")


def test_build_registry_does_not_mutate_input():
    record = make_record(languages=["fr", "de"])
    snapshot = copy.deepcopy(record)
    registry = reg.build_registry([record])
    assert record == snapshot
    assert registry["datasets"][0]["languages"] == ["de", "fr"]


# ---------------------------------------------------------------- determinism

def test_deterministic_output_run_twice_byte_identical(tmp_path):
    records = [
        make_record(
            languages=["fr", "de"],
            gaps=["z gap", "a gap"],
            local_locations=[
                {"worker": "dgx2", "path": "synth_pool"},
                {"worker": "dgx", "path": "synth_pool"},
            ],
        ),
        make_record(
            id="aaa_excluded",
            status="excluded",
            commercial_use="incompatible",
            licence_exact="cc-by-nc-4.0",
            commercial_use_basis="Non-commercial licence.",
            local_locations=[],
        ),
    ]
    first = reg.build_registry(records)
    second = reg.build_registry(copy.deepcopy(records))
    assert reg.registry_to_json(first) == reg.registry_to_json(second)
    assert reg.render_markdown(first) == reg.render_markdown(second)

    sources_path = tmp_path / "sources.json"
    sources_path.write_text(json.dumps(make_sources(*records)), encoding="utf-8")
    for run in ("one", "two"):
        out_json = tmp_path / run / "registry.json"
        out_md = tmp_path / run / "REGISTRY.md"
        assert (
            reg.main(
                [
                    "--sources", str(sources_path),
                    "--out-json", str(out_json),
                    "--out-md", str(out_md),
                ]
            )
            == 0
        )
    assert (tmp_path / "one" / "registry.json").read_bytes() == (
        tmp_path / "two" / "registry.json"
    ).read_bytes()
    assert (tmp_path / "one" / "REGISTRY.md").read_bytes() == (
        tmp_path / "two" / "REGISTRY.md"
    ).read_bytes()
    # No host-specific absolute paths baked into the outputs.
    assert str(tmp_path) not in (tmp_path / "one" / "registry.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in (tmp_path / "one" / "REGISTRY.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ markdown

def test_markdown_status_sections_and_asymmetry_listing():
    single = make_record()  # dgx only
    both = make_record(
        id="both_workers",
        status="verified",
        local_locations=[
            {"worker": "dgx", "path": "both_pool"},
            {"worker": "dgx2", "path": "both_pool"},
        ],
    )
    excluded = make_record(
        id="zzz_excluded",
        status="excluded",
        commercial_use="incompatible",
        licence_exact="cc-by-nc-4.0",
        commercial_use_basis="Non-commercial licence.",
        local_locations=[],
    )
    registry = reg.build_registry([single, both, excluded])
    md = reg.render_markdown(registry)
    for heading in ("## Verified datasets", "## Candidate datasets", "## Excluded datasets"):
        assert heading in md
    assert "## Worker asymmetries" in md
    assert "`synth_pool`" in md.split("## Worker asymmetries")[1]
    assert "| dgx | synth_pool |" in md.split("## Worker asymmetries")[1]
    # The symmetric dataset is not listed as an asymmetry.
    assert "`both_workers`" not in md.split("## Worker asymmetries")[1]
    # Single-worker detection in the JSON registry.
    assert [a["id"] for a in registry["worker_asymmetries"]] == ["synth_pool"]
    # Tables per dataset.
    assert "### `synth_pool`" in md
    assert "| licence_exact | cc-by-4.0 |" in md


def test_no_asymmetry_when_all_symmetric_or_unlocated():
    registry = reg.build_registry(
        [
            make_record(
                local_locations=[
                    {"worker": "dgx", "path": "p"},
                    {"worker": "dgx2", "path": "p"},
                ]
            ),
            make_record(id="unlocated", local_locations=[]),
        ]
    )
    assert registry["worker_asymmetries"] == []
    assert "No single-worker datasets recorded." in reg.render_markdown(registry)


# ----------------------------------------------------------------------- CLI

def test_cli_missing_sources_returns_2(tmp_path, capsys):
    assert reg.main(["--sources", str(tmp_path / "nope.json")]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_script_invocation_from_other_cwd(tmp_path):
    sources_path = ROOT / "data" / "datasets" / "sources.json"
    if not sources_path.is_file():
        pytest.skip("checked-in sources.json not present in this checkout state")
    out_json = tmp_path / "registry.json"
    out_md = tmp_path / "REGISTRY.md"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--sources", str(sources_path),
         "--out-json", str(out_json), "--out-md", str(out_md)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema"] == reg.SCHEMA_REGISTRY
    assert loaded["total"] == sum(loaded["counts_per_status"].values())
    md = out_md.read_text(encoding="utf-8")
    for heading in ("## Verified datasets", "## Candidate datasets", "## Excluded datasets",
                    "## Worker asymmetries"):
        assert heading in md


def test_checked_in_sources_validate_and_expose_known_asymmetries():
    sources_path = ROOT / "data" / "datasets" / "sources.json"
    if not sources_path.is_file():
        pytest.skip("checked-in sources.json not present in this checkout state")
    datasets = reg.load_sources(sources_path)
    registry = reg.build_registry(datasets)
    ids = {d["id"] for d in registry["datasets"]}
    # Coordinator-inventory worker-only items must surface as asymmetries.
    for expected in ("eval_clean_pool", "eval_open_pool", "r9pool7s_xhbal_pool",
                     "kab_realign_pool", "mixed23_data_n_mit_relabels"):
        assert expected in ids
    asymmetry_ids = {a["id"] for a in registry["worker_asymmetries"]}
    assert {"eval_clean_pool", "eval_open_pool", "r9pool7s_xhbal_pool",
            "kab_realign_pool", "mixed23_data_n_mit_relabels"} <= asymmetry_ids
    md = reg.render_markdown(registry)
    assert "## Worker asymmetries" in md
    assert "eval_clean_pool" in md.split("## Worker asymmetries")[1]
