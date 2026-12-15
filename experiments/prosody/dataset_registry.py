#!/usr/bin/env python3
"""Reproducible UPB dataset registry (pure stdlib, offline).

Reads a hand-curated sources file (default ``data/datasets/sources.json``),
validates it fail-closed, optionally merges worker-produced phonetic
profile JSON files, and writes a deterministic registry JSON plus a
Markdown rendering grouped by status.

Sources schema (``upb-dataset-sources/1``)::

    {"schema": "upb-dataset-sources/1", "datasets": [record, ...]}

Each record must carry exactly these fields (values may be ``null`` only
where the validation rules below allow it; unknown facts are recorded as
``null`` plus an entry in ``gaps`` -- never invented):

    id, name, status, source_url, revision, licence_exact,
    commercial_use, commercial_use_basis, sha256, split, transforms,
    languages, hours_or_rows, speakers, restrictions_notes,
    gaps_filled, gaps, local_locations

Validation (fail-closed):

* ``status`` is one of ``verified`` / ``candidate`` / ``excluded`` and
  ``commercial_use`` is one of ``compatible`` / ``conditional`` /
  ``incompatible`` / ``unknown``; ``commercial_use_basis`` (one line) is
  required for every record.
* ``status=verified`` requires a non-empty ``licence_exact`` and
  ``commercial_use`` in {``compatible``, ``conditional``} (conditional
  only with an explanatory basis, which is always required).
* ``compatible`` / ``conditional`` / ``incompatible`` all require a
  ``licence_exact``; a ``candidate`` may not be ``incompatible``.
* ``sha256`` is the stated checksum: a 64-char SHA-256 (manifest or
  archive) where the source states one, or the 40-char HF revision
  ``sha`` where that git object id is the only checksum stated. It is
  never extended or invented to reach 64 chars.
* Duplicate ``id`` values are rejected; unknown/missing fields, bad
  list items, and malformed ``local_locations`` are rejected.
* ``local_locations`` workers must be ``dgx`` or ``dgx2``.

Profiles: ``--profiles DIR`` merges ``DIR/<dataset-id>.json`` files
(worker-produced phonetic-profile outputs). The tool works without
them. A profile for an unknown dataset id, a non-directory, invalid
JSON, or a non-object JSON document fails closed.

Outputs are deterministic: datasets sorted by ``id``, JSON written
with sorted keys, no timestamps or host paths, fixed Markdown order
(verified, candidate, excluded, then worker asymmetries).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_SOURCES = "upb-dataset-sources/1"
SCHEMA_REGISTRY = "upb-dataset-registry/1"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCES = REPO_ROOT / "data" / "datasets" / "sources.json"
DEFAULT_OUT_JSON = REPO_ROOT / "data" / "datasets" / "registry.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "datasets" / "REGISTRY.md"

VALID_STATUSES = ("verified", "candidate", "excluded")
VALID_COMMERCIAL = ("compatible", "conditional", "incompatible", "unknown")
VALID_WORKERS = ("dgx", "dgx2")

REQUIRED_FIELDS = (
    "id",
    "name",
    "status",
    "source_url",
    "revision",
    "licence_exact",
    "commercial_use",
    "commercial_use_basis",
    "sha256",
    "split",
    "transforms",
    "languages",
    "hours_or_rows",
    "speakers",
    "restrictions_notes",
    "gaps_filled",
    "gaps",
    "local_locations",
)

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
# 64-char SHA-256, or a 40-char HF revision sha where that is the stated checksum.
_SHA256_RE = re.compile(r"^(?:[0-9a-f]{64}|[0-9a-f]{40})$")


def _fail(record_id: Any, message: str) -> ValueError:
    return ValueError(f"dataset {record_id!r}: {message}")


def _require_str_or_none(value: Any, record_id: Any, field: str) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise _fail(record_id, f"{field} must be null or a non-empty string")


def _require_str_list(value: Any, record_id: Any, field: str, *, allow_empty: bool = True) -> None:
    if not isinstance(value, list):
        raise _fail(record_id, f"{field} must be a list of strings")
    if not allow_empty and not value:
        raise _fail(record_id, f"{field} must be a non-empty list")
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise _fail(record_id, f"{field} items must be non-empty strings")
        if item in seen:
            raise _fail(record_id, f"{field} contains duplicate item {item!r}")
        seen.add(item)


def validate_record(record: Any) -> None:
    """Validate one source record; raise ValueError on any defect."""
    if not isinstance(record, dict):
        raise ValueError(f"dataset record must be an object, got {type(record).__name__}")
    record_id = record.get("id")
    unknown = sorted(set(record) - set(REQUIRED_FIELDS))
    if unknown:
        raise _fail(record_id, f"unknown field(s): {unknown}")
    missing = sorted(set(REQUIRED_FIELDS) - set(record))
    if missing:
        raise _fail(record_id, f"missing required field(s): {missing}")

    if not isinstance(record_id, str) or not _ID_RE.match(record_id):
        raise _fail(record_id, "id must match ^[a-z0-9][a-z0-9_]*$")
    if not isinstance(record["name"], str) or not record["name"].strip():
        raise _fail(record_id, "name must be a non-empty string")

    status = record["status"]
    if status not in VALID_STATUSES:
        raise _fail(record_id, f"status must be one of {list(VALID_STATUSES)}, got {status!r}")

    commercial = record["commercial_use"]
    if commercial not in VALID_COMMERCIAL:
        raise _fail(
            record_id,
            f"commercial_use must be one of {list(VALID_COMMERCIAL)}, got {commercial!r}",
        )
    basis = record["commercial_use_basis"]
    if not isinstance(basis, str) or not basis.strip():
        raise _fail(record_id, "commercial_use_basis must be a non-empty one-line string")

    licence = record["licence_exact"]
    _require_str_or_none(licence, record_id, "licence_exact")
    _require_str_or_none(record["source_url"], record_id, "source_url")
    _require_str_or_none(record["revision"], record_id, "revision")

    sha = record["sha256"]
    if sha is not None and (not isinstance(sha, str) or not _SHA256_RE.match(sha)):
        raise _fail(record_id, "sha256 must be null or 40/64 lowercase hex characters")

    if commercial in ("compatible", "conditional", "incompatible") and licence is None:
        raise _fail(record_id, f"commercial_use={commercial!r} requires licence_exact")

    if status == "verified":
        if licence is None:
            raise _fail(record_id, "status=verified requires licence_exact")
        if commercial not in ("compatible", "conditional"):
            raise _fail(
                record_id,
                "status=verified requires commercial_use compatible/conditional-explained, "
                f"got {commercial!r}",
            )
    if status == "candidate" and commercial == "incompatible":
        raise _fail(record_id, "status=candidate cannot have commercial_use=incompatible")

    split = record["split"]
    if split is not None:
        _require_str_list(split, record_id, "split", allow_empty=False)
    _require_str_list(record["transforms"], record_id, "transforms")
    _require_str_list(record["languages"], record_id, "languages")
    _require_str_list(record["gaps_filled"], record_id, "gaps_filled")
    _require_str_list(record["gaps"], record_id, "gaps")

    hours = record["hours_or_rows"]
    if hours is not None and (
        isinstance(hours, bool) or not isinstance(hours, (str, int, float)) or (isinstance(hours, str) and not hours.strip())
    ):
        raise _fail(record_id, "hours_or_rows must be null, a non-empty string, or a number")

    speakers = record["speakers"]
    if speakers is not None and (
        isinstance(speakers, bool) or not isinstance(speakers, (str, int)) or (isinstance(speakers, str) and not speakers.strip())
    ):
        raise _fail(record_id, "speakers must be null, a non-empty string, or an int")

    notes = record["restrictions_notes"]
    if not isinstance(notes, str) or not notes.strip():
        raise _fail(record_id, "restrictions_notes must be a non-empty string")

    locations = record["local_locations"]
    if not isinstance(locations, list):
        raise _fail(record_id, "local_locations must be a list")
    seen_loc: set[tuple[str, str]] = set()
    for loc in locations:
        if not isinstance(loc, dict) or set(loc) != {"worker", "path"}:
            raise _fail(record_id, "local_locations items must be objects with exactly worker and path")
        worker, path = loc["worker"], loc["path"]
        if worker not in VALID_WORKERS:
            raise _fail(record_id, f"local_locations worker must be one of {list(VALID_WORKERS)}, got {worker!r}")
        if not isinstance(path, str) or not path.strip():
            raise _fail(record_id, "local_locations path must be a non-empty string")
        key = (worker, path)
        if key in seen_loc:
            raise _fail(record_id, f"duplicate local_location {key!r}")
        seen_loc.add(key)


def validate_sources(data: Any) -> list[dict[str, Any]]:
    """Validate a parsed sources document; return its dataset list."""
    if not isinstance(data, dict):
        raise ValueError("sources document must be a JSON object")
    if set(data) != {"schema", "datasets"}:
        raise ValueError("sources document must have exactly the keys 'schema' and 'datasets'")
    if data["schema"] != SCHEMA_SOURCES:
        raise ValueError(f"sources schema must be {SCHEMA_SOURCES!r}, got {data['schema']!r}")
    datasets = data["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("sources datasets must be a non-empty list")
    seen: set[str] = set()
    for record in datasets:
        validate_record(record)
        rid = record["id"]
        if rid in seen:
            raise ValueError(f"duplicate dataset id {rid!r}")
        seen.add(rid)
    return datasets


def load_sources(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return validate_sources(json.load(handle))


def load_profiles(profiles_dir: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load ``<id>.json`` profile objects from a directory ({} if None)."""
    if profiles_dir is None:
        return {}
    directory = Path(profiles_dir)
    if not directory.is_dir():
        raise ValueError(f"profiles path is not a directory: {directory}")
    profiles: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"profile {path.name!r} must be a JSON object")
        profiles[path.stem] = {"file": path.name, "data": data}
    return profiles


def _normalize_record(record: dict[str, Any], profile: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in REQUIRED_FIELDS:
        value = record[field]
        if field in ("languages", "gaps_filled", "gaps") and isinstance(value, list):
            value = sorted(value)
        elif field == "split" and isinstance(value, list):
            value = sorted(value)
        elif field == "local_locations":
            value = [
                {"worker": loc["worker"], "path": loc["path"]}
                for loc in sorted(value, key=lambda loc: (loc["worker"], loc["path"]))
            ]
        out[field] = value
    out["profile"] = profile
    return out


def build_registry(
    datasets: list[dict[str, Any]],
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate, merge optional profiles, and build the registry dict.

    ``profiles`` maps dataset id -> profile object, or -> a
    ``{"file": ..., "data": ...}`` wrapper as returned by
    :func:`load_profiles`. Unknown profile ids fail closed.
    """
    # Re-validate through the document-level rules (duplicates included).
    validate_sources({"schema": SCHEMA_SOURCES, "datasets": datasets})
    profiles = profiles or {}
    known = {rec["id"] for rec in datasets}
    unknown_profiles = sorted(set(profiles) - known)
    if unknown_profiles:
        raise ValueError(f"profile(s) for unknown dataset id(s): {unknown_profiles}")

    normalized: list[dict[str, Any]] = []
    for record in sorted(datasets, key=lambda rec: rec["id"]):
        raw = profiles.get(record["id"])
        if raw is None:
            profile = None
        elif isinstance(raw, dict) and set(raw) == {"file", "data"}:
            if not isinstance(raw["data"], dict):
                raise ValueError(f"profile for {record['id']!r}: data must be an object")
            profile = {"file": raw["file"], "data": raw["data"]}
        elif isinstance(raw, dict):
            profile = {"file": f"{record['id']}.json", "data": raw}
        else:
            raise ValueError(f"profile for {record['id']!r}: must be an object")
        normalized.append(_normalize_record(record, profile))

    counts = {status: 0 for status in VALID_STATUSES}
    for rec in normalized:
        counts[rec["status"]] += 1

    asymmetries: list[dict[str, Any]] = []
    for rec in normalized:
        workers = sorted({loc["worker"] for loc in rec["local_locations"]})
        if len(workers) == 1:
            asymmetries.append(
                {
                    "id": rec["id"],
                    "name": rec["name"],
                    "status": rec["status"],
                    "workers": workers,
                    "locations": rec["local_locations"],
                }
            )

    return {
        "schema": SCHEMA_REGISTRY,
        "sources_schema": SCHEMA_SOURCES,
        "counts_per_status": counts,
        "total": len(normalized),
        "datasets": normalized,
        "worker_asymmetries": asymmetries,
    }


def _md_cell(value: Any) -> str:
    if value is None:
        return "`null`"
    if isinstance(value, list):
        if not value:
            return "none recorded"
        return ", ".join(_md_cell_item(item) for item in value)
    return _md_cell_item(value)


def _md_cell_item(value: Any) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _locations_cell(locations: list[dict[str, str]]) -> str:
    if not locations:
        return "none recorded"
    return "; ".join(f"{loc['worker']}: {_md_cell_item(loc['path'])}" for loc in locations)


def render_markdown(registry: dict[str, Any]) -> str:
    counts = registry["counts_per_status"]
    lines: list[str] = []
    lines.append("# UPB dataset registry")
    lines.append("")
    lines.append(
        "Generated by `experiments/prosody/dataset_registry.py` from "
        "`data/datasets/sources.json`. Unknown facts are `null` with the "
        "gap recorded under `gaps`; nothing is invented. Status meanings: "
        "`verified` = licence and commercial-use assessment verified in an "
        "in-repo receipt for the recorded slice/pool; `candidate` = "
        "licence-clean or locally held but a receipt/access/audit step is "
        "still open; `excluded` = rejected with the reason in "
        "`restrictions_notes`. The `sha256` field holds the stated "
        "checksum (64-char SHA-256 of a manifest/archive, or the 40-char "
        "HF revision `sha` where that is the only checksum stated)."
    )
    lines.append("")
    lines.append("## Counts by status")
    lines.append("")
    lines.append("| Status | Count |")
    lines.append("| --- | --- |")
    for status in VALID_STATUSES:
        lines.append(f"| {status} | {counts[status]} |")
    lines.append(f"| total | {registry['total']} |")
    lines.append("")

    for status in VALID_STATUSES:
        lines.append(f"## {status.capitalize()} datasets")
        lines.append("")
        group = [rec for rec in registry["datasets"] if rec["status"] == status]
        if not group:
            lines.append("None recorded.")
            lines.append("")
            continue
        for rec in group:
            lines.append(f"### `{rec['id']}` — {_md_cell_item(rec['name'])}")
            lines.append("")
            lines.append("| Field | Value |")
            lines.append("| --- | --- |")
            for field in REQUIRED_FIELDS:
                if field == "local_locations":
                    value = _locations_cell(rec[field])
                elif field == "id":
                    value = f"`{_md_cell_item(rec[field])}`"
                else:
                    value = _md_cell(rec[field])
                lines.append(f"| {field} | {value} |")
            profile = rec.get("profile")
            profile_value = "`null`" if profile is None else _md_cell_item(profile["file"])
            lines.append(f"| profile | {profile_value} |")
            lines.append("")

    lines.append("## Worker asymmetries")
    lines.append("")
    lines.append(
        "Datasets whose recorded local locations are on exactly one "
        "worker. Symmetric deployment is the goal; every entry below is "
        "an asymmetry to close or to keep explicit, not a hidden gap."
    )
    lines.append("")
    asymmetries = registry["worker_asymmetries"]
    if not asymmetries:
        lines.append("No single-worker datasets recorded.")
        lines.append("")
    else:
        lines.append("| Dataset | Status | Worker | Path |")
        lines.append("| --- | --- | --- | --- |")
        for entry in asymmetries:
            for loc in entry["locations"]:
                lines.append(
                    f"| `{entry['id']}` | {entry['status']} | {loc['worker']} | {_md_cell_item(loc['path'])} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def registry_to_json(registry: dict[str, Any]) -> str:
    return json.dumps(registry, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def write_outputs(registry: dict[str, Any], out_json: str | Path, out_md: str | Path) -> tuple[Path, Path]:
    json_path = Path(out_json)
    md_path = Path(out_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(registry_to_json(registry), encoding="utf-8")
    md_path.write_text(render_markdown(registry), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the UPB dataset registry.")
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument(
        "--profiles",
        type=Path,
        default=None,
        help="Optional directory of <dataset-id>.json phonetic profiles to merge.",
    )
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args(argv)
    try:
        datasets = load_sources(args.sources)
        profiles = load_profiles(args.profiles)
        registry = build_registry(datasets, profiles)
        write_outputs(registry, args.out_json, args.out_md)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
