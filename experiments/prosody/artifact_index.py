#!/usr/bin/env python3
"""Read-only indexer over evaluation-artifact trees (discovery only; no verdict).

Purpose
-------
A runtime root (e.g. ``~/upb-runtime`` on a worker, or the ``exp/nc1/`` subtree
of it) accumulates generation runs, recognition readouts, checkpoints and
queue records under several naming conventions. Before anyone reads results
they need a cheap, deterministic answer to "what is here, what is scored,
what has provenance" -- without hashing audio, without a database or
platform, and without ever modifying the tree.

This tool is a pure *indexer*: it lists, stats and (for small JSON only)
parses/hashes what it finds. It never copies, moves, edits or deletes
anything under the scanned roots; the only files it writes are the explicit
``--out`` / ``--summary`` destinations. It makes no validity judgement: a
recognition file is reported with the ``status`` it recorded, whether that
status is ``COMPLETE``, ``PARTIAL`` or anything else; whether a readout is
usable is the consumer's pre-registration (see
``experiments/nc1/paired_recognition.py``, which refuses non-COMPLETE /
non-PARTIAL readouts and is stricter than this index on purpose).

Discovery (one ``os.walk`` per root, symlinked directories not followed --
``os.walk`` default -- so a symlink loop cannot hang the scan):

* *run dirs*: every directory whose basename starts with ``gen_``
  (``*/gen_*``), plus the parent directory of every recognition file (the
  ``<ARM>_preserve/`` / ``preserve/`` shapes of ``docs/STANDALONE.md``).
  A recognition file nested inside a ``gen_*`` dir therefore yields two
  runs (the ``gen_*`` dir and its own parent), and the file is attached to
  the *nearest* (deepest) ancestor run.
* *recognition files*: basenames containing ``recognition`` and ending in
  ``.json`` (``recognition.json``, ``recognition_input.json``, ...).
* *checkpoint files*: basenames ending in ``.pt``, anywhere under the
  roots. A ``.pt`` under a run dir is embedded in that run's record (again
  nearest ancestor); any other ``.pt`` (e.g. ``<ARM>/train/checkpoint_*.pt``)
  is a standalone ``kind="checkpoint"`` record with ``"run": null``.
* *provenance*: ``provenance*.json`` files that are *direct children* of a
  run dir. Provenance elsewhere (queue-worker run dirs, ``*.txt`` receipts
  such as ``standalone_provenance.txt``) is out of scope and not indexed.
* *run classification* (mirrors ``standard_readout_guard`` in
  ``experiments/r9/next/intervene.py`` -- same names, opposite mechanics):
  the guard *raises* when any of ``INTERVENED.json`` (its ``MARKER``),
  ``results.intervened.json``, ``EOS_DUMP.json``, ``eos_dump.json`` or
  ``evaluator_output.unlabelled.json`` (its ``QUARANTINE``) exists in a
  directory. This index never raises; it records per run
  ``classification`` (``"intervened"`` when any of those five direct-child
  names is present in the run dir, else ``"standard"``),
  ``guard_markers_found`` (the exact names found, sorted) and
  ``quarantined`` (true iff the ``QUARANTINE`` name is present). The
  quarantine file is itself written only by intervened runs
  (``intervene.quarantine`` moves the evaluator result there) and is one
  of the guard's five names, so ``quarantined=True`` always implies
  ``classification="intervened"`` -- an intervened/quarantined run is
  never classified (or counted) as standard here either.
* *scored-run companion files*: every run record carries booleans
  ``recognition_complete_present`` (a direct-child ``recognition.complete``
  file exists) and ``source_hashes_present`` (a direct-child
  ``source_hashes.sha256`` file exists) -- the companion files the
  preserve-score ``expect`` stages name (see
  ``reviews/20261215_research/R0_RETRY_*_ENTRIES_*.json``). Presence only;
  contents are not read. They are reported on unscored runs too (usually
  false), so the schema is uniform.

Per-file records (missing pieces are ``null`` and named in ``missing`` --
never guessed, never silently defaulted):

* recognition: ``status`` (the recorded string, else null), ``valid_languages``
  (the *sorted keys* of the recorded dict, else null -- the true/false
  calibration values are not interpreted here), ``conditions`` (sorted unique
  ``condition`` values of ``items`` where present and not null; null when no
  item carries one), ``n_items`` (``len(items)`` when ``items`` is a list),
  plus ``sha256`` (always, streamed in 1 MiB chunks), ``size_bytes``,
  ``mtime`` (epoch seconds) and ``mtime_iso`` (UTC). ``error`` is null on
  success or a string describing an unreadable/unparseable/too-large file;
  parsing is skipped (fields null) when the file exceeds
  ``--max-json-bytes`` although the hash is still taken.
* provenance: the allowlisted fields *as recorded* (see below), the sorted
  ``present_keys`` of the top-level object, and sha256/size/mtime like
  recognition. Values are copied verbatim; nothing is validated or renamed.
* checkpoint: ``path``/``size_bytes``/``mtime``/``mtime_iso`` always;
  ``sha256`` only with ``--hash-checkpoints`` (streamed chunked reads --
  never a whole-file ``read_bytes``; the cost is one full read of every
  ``.pt``, i.e. seconds-to-minutes per GiB-scale checkpoint, which is why
  it is off by default). Without the flag ``sha256`` is null,
  ``sha256_computed`` is false and ``"sha256"`` appears in ``missing`` so
  "not asked" is distinguishable from a hash failure (``error`` set).

Provenance allowlist
--------------------
Only allowlisted keys are captured from a provenance file (plus the
``present_keys`` inventory, so a caller can see what else was recorded).
An entry may be a dotted path (``evaluator.commit``) traversing nested
objects; a dotted path that does not resolve records null + missing.

``--provenance-keys`` (comma-separated) *replaces* the default when given.
The default (``DEFAULT_PROVENANCE_KEYS``) covers the field names actual
UPB receipts use: ``checkpoint``, ``checkpoint_path``, ``checkpoint_sha256``,
``checkpoint_sha``, ``parent_checkpoint``, ``evaluator``,
``evaluator_commit``, ``evaluator_sha256``, ``evaluator_revision``,
``commit``, ``canonical_commit`` (the queue-worker's recorded commit),
``seed``, ``cfg``, ``cfg_flow``, ``cfg_eos``, ``eos_threshold``,
``eos_countdown``, ``weights``, ``weight_kind``, ``ema`` (top-level weight
basis as recorded, e.g. ``"ema"``/``"raw"``). It is a capture list, not a
schema: provenance files in
the wild (queue-worker ``provenance.json``) carry most of their identity
under other names (``id``, ``run_id``, ``command``, ``result_sha256`` ...),
which is why ``present_keys`` is always reported -- pass
``--provenance-keys id,run_id,command,result_sha256,...`` to capture those.

Queue indexing (``--queue FILE``)
---------------------------------
Queue files are a list of entries or an object with ``entries``
(``scripts/queue_worker.py: entries_of``). One ``kind="queue_entry"`` record
per entry: ``id``, ``status``, ``gpu_h`` (numeric, as recorded),
``artifact_state`` and ``expected_artifacts`` -- every path-like string
(containing ``/``) found anywhere inside the entry's ``expect`` spec,
sorted unique. That generic walk covers the inline ``expect`` objects
(``results``/``nonempty``/``glob`` stage paths in
``reviews/20261215_research/*_ENTRIES_*.json``) and a string ``expect``
(a spec path); ``{run_dir}`` templates are recorded as written, not
interpolated. Missing/non-conforming pieces are null + ``missing``; a
non-dict entry or an unparseable queue file yields an error record rather
than aborting the index. A missing queue *file* likewise records a
``kind="queue_error"`` record and the index still succeeds -- check the
summary's ``queue_errors`` count before trusting an empty queue section.

Output
------
JSONL, one compact object per line, ``sort_keys``, sorted by
``(path, kind, entry_index, id)``; two runs over an unchanged tree are
byte-identical (no timestamps of the indexing run are emitted; ``mtime``
values are filesystem metadata of the indexed files). ``--out`` is written
atomically (tmp + ``os.replace``); without ``--out`` the JSONL goes to
stdout. ``--summary PATH`` writes a JSON summary (schema
``upb-artifact-index-summary/1``) whose ``counts`` are defined as:

* ``runs`` -- run records; ``gen_runs`` -- those with a ``gen_*`` basename;
* ``scored_runs`` -- runs with >= 1 recognition file whose recorded
  ``status`` parsed to a string (a corrupt or oversized recognition file
  does not make its run scored); ``unscored_runs`` -- the rest;
* ``missing_provenance_runs`` -- runs with zero provenance files;
* ``runs_by_classification`` -- ``{"standard": n, "intervened": n}`` over
  run records (see *run classification* above), plus ``quarantined_runs``
  (the intervened subset whose run dir holds the quarantine file) and
  ``runs_with_recognition_complete`` / ``runs_with_source_hashes``;
* ``recognition_files`` / ``recognition_files_with_status`` and
  ``recognition_status_counts`` (plus ``"<null>"`` for status-less files);
* ``provenance_files``; ``checkpoints`` (embedded + standalone) and
  ``checkpoints_hashed`` (sha256 actually computed);
* ``queue_entries``, ``queue_errors``, and ``errors`` (top-level records
  carrying an ``error``: missing roots, queue problems).

Performance/limits: non-matching files are never touched -- directory
listing only; audio is never read or hashed; JSON
parsing is capped by ``--max-json-bytes`` (default 32 MiB, sha256 still
streamed). Point ROOTS at run trees (``exp/nc1/...``): pointing at a whole
runtime root that also holds a Python environment costs a full listing
(still no hashing) but also indexes every ``.pt`` the listing finds.
Paths are recorded as constructed from the caller's ROOT arguments (not
resolved), so the same tree addressed relatively vs absolutely indexes
with correspondingly different path strings.

usage:
    artifact_index.py ROOT [ROOT ...] [--out INDEX.jsonl]
                      [--summary SUMMARY.json] [--queue QUEUE.json]
                      [--hash-checkpoints]
                      [--provenance-keys a,b.c,...]
                      [--max-json-bytes N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "upb-artifact-index/1"
SUMMARY_SCHEMA = "upb-artifact-index-summary/1"
MAX_JSON_BYTES_DEFAULT = 32 * 1024 * 1024
_HASH_CHUNK = 1 << 20

DEFAULT_PROVENANCE_KEYS = (
    "checkpoint",
    "checkpoint_path",
    "checkpoint_sha256",
    "checkpoint_sha",
    "parent_checkpoint",
    "evaluator",
    "evaluator_commit",
    "evaluator_sha256",
    "evaluator_revision",
    "commit",
    "canonical_commit",
    "seed",
    "cfg",
    "cfg_flow",
    "cfg_eos",
    "eos_threshold",
    "eos_countdown",
    "weights",
    "weight_kind",
    "ema",
)

# Marker names of intervened runs, mirrored from intervene.py
# (MARKER / QUARANTINE constants and standard_readout_guard's name tuple).
# The guard raises on any of these in a directory; this indexer only
# records them (classification) -- it never treats such a run as standard.
INTERVENED_MARKER = "INTERVENED.json"
QUARANTINE_MARKER = "evaluator_output.unlabelled.json"
STANDARD_READOUT_GUARD_NAMES = (
    "INTERVENED.json",
    "results.intervened.json",
    "EOS_DUMP.json",
    "eos_dump.json",
    "evaluator_output.unlabelled.json",
)

__all__ = [
    "SCHEMA",
    "SUMMARY_SCHEMA",
    "MAX_JSON_BYTES_DEFAULT",
    "DEFAULT_PROVENANCE_KEYS",
    "INTERVENED_MARKER",
    "QUARANTINE_MARKER",
    "STANDARD_READOUT_GUARD_NAMES",
    "sha256_file",
    "parse_provenance_keys",
    "scan_recognition_file",
    "scan_provenance_file",
    "scan_checkpoint_file",
    "scan_queue_file",
    "build_index",
    "main",
]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def sha256_file(path, chunk_size: int = _HASH_CHUNK) -> str:
    """SHA-256 of a file, streamed in chunks (never a whole-file read)."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def _stat_fields(path: Path) -> dict:
    st = path.stat()
    return {"size_bytes": int(st.st_size), "mtime": float(st.st_mtime),
            "mtime_iso": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()}


def _load_small_json(path: Path, size_bytes: int, max_json_bytes: int):
    """(data|None, error|None) for a JSON file subject to the parse cap."""
    if size_bytes > max_json_bytes:
        return None, (f"not parsed: size {size_bytes} bytes exceeds "
                      f"--max-json-bytes {max_json_bytes} (sha256 still recorded)")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        return None, f"unparseable JSON: {exc}"
    if not isinstance(data, dict):
        return None, f"top level is {type(data).__name__}, expected a JSON object"
    return data, None


def _lookup_dotted(data: dict, dotted: str):
    """(found, value) for a possibly dotted key path in nested dicts."""
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def parse_provenance_keys(value) -> tuple:
    """Parse a ``--provenance-keys`` comma list into a tuple of key paths."""
    if value is None:
        return DEFAULT_PROVENANCE_KEYS
    if isinstance(value, (str, bytes)):
        parts = [p.strip() for p in value.split(",")]
    else:
        if any(not isinstance(p, str) for p in value):
            raise ValueError("--provenance-keys entries must be strings")
        parts = [p.strip() for p in value]
    if not parts or any(not p for p in parts):
        raise ValueError("--provenance-keys must be a non-empty comma-separated list of key paths")
    if len(set(parts)) != len(parts):
        raise ValueError(f"--provenance-keys: duplicate entries in {value!r}")
    return tuple(parts)


# --------------------------------------------------------------------------
# per-file scans (defensive: IO/parse problems are recorded, never raised)
# --------------------------------------------------------------------------

def scan_recognition_file(path, *, max_json_bytes: int = MAX_JSON_BYTES_DEFAULT) -> dict:
    """Index one ``*recognition*.json`` file. See the module docstring."""
    p = Path(path)
    rec: dict = {"kind": "recognition", "path": str(p), "status": None,
                 "valid_languages": None, "conditions": None, "n_items": None,
                 "sha256": None, "size_bytes": None, "mtime": None, "mtime_iso": None,
                 "error": None, "missing": []}
    missing: list[str] = []
    try:
        rec.update(_stat_fields(p))
    except OSError as exc:
        rec["error"] = f"stat failed: {exc}"
        rec["missing"] = ["status", "valid_languages", "conditions", "n_items", "sha256"]
        return rec
    try:
        rec["sha256"] = sha256_file(p)
    except OSError as exc:
        rec["error"] = f"sha256 failed: {exc}"
        missing.append("sha256")
    data, error = _load_small_json(p, rec["size_bytes"], max_json_bytes)
    if error is not None:
        if rec["error"] is None:
            rec["error"] = error
        missing += ["status", "valid_languages", "conditions", "n_items"]
        rec["missing"] = sorted(missing)
        return rec
    status = data.get("status")
    if isinstance(status, str):
        rec["status"] = status
    else:
        missing.append("status")
    valid = data.get("valid_languages")
    if isinstance(valid, dict):
        rec["valid_languages"] = sorted(valid)
    else:
        missing.append("valid_languages")
    items = data.get("items")
    if isinstance(items, list):
        rec["n_items"] = len(items)
        conds = sorted({str(i["condition"]) for i in items
                        if isinstance(i, dict) and i.get("condition") is not None})
        if conds:
            rec["conditions"] = conds
        else:
            missing.append("conditions")
    else:
        missing += ["conditions", "n_items"]
    rec["missing"] = sorted(missing)
    return rec


def scan_provenance_file(path, keys=DEFAULT_PROVENANCE_KEYS, *,
                         max_json_bytes: int = MAX_JSON_BYTES_DEFAULT) -> dict:
    """Index one ``provenance*.json`` file, capturing allowlisted keys verbatim."""
    p = Path(path)
    keys = tuple(keys)
    rec: dict = {"kind": "provenance", "path": str(p), "fields": {},
                 "present_keys": None, "sha256": None, "size_bytes": None,
                 "mtime": None, "mtime_iso": None, "error": None, "missing": []}
    try:
        rec.update(_stat_fields(p))
    except OSError as exc:
        rec["error"] = f"stat failed: {exc}"
        rec["fields"] = {k: None for k in sorted(keys)}
        rec["missing"] = sorted(keys) + ["sha256"]
        return rec
    missing: list[str] = []
    try:
        rec["sha256"] = sha256_file(p)
    except OSError as exc:
        rec["error"] = f"sha256 failed: {exc}"
        missing.append("sha256")
    data, error = _load_small_json(p, rec["size_bytes"], max_json_bytes)
    if error is not None:
        if rec["error"] is None:
            rec["error"] = error
        rec["fields"] = {k: None for k in sorted(keys)}
        rec["missing"] = sorted(set(missing) | set(keys))
        return rec
    rec["present_keys"] = sorted(data)
    fields: dict = {}
    for k in sorted(keys):
        found, value = _lookup_dotted(data, k)
        fields[k] = value if found else None
        if not found:
            missing.append(k)
    rec["fields"] = fields
    rec["missing"] = sorted(missing)
    return rec


def scan_checkpoint_file(path, *, hash_it: bool = False) -> dict:
    """Index one ``.pt`` file: stat always, sha256 only when ``hash_it``."""
    p = Path(path)
    rec: dict = {"schema": SCHEMA, "kind": "checkpoint", "path": str(p), "run": None,
                 "sha256": None, "sha256_computed": False, "size_bytes": None,
                 "mtime": None, "mtime_iso": None, "error": None, "missing": []}
    try:
        rec.update(_stat_fields(p))
    except OSError as exc:
        rec["error"] = f"stat failed: {exc}"
        rec["missing"] = ["sha256"]
        return rec
    if hash_it:
        try:
            rec["sha256"] = sha256_file(p)
            rec["sha256_computed"] = True
        except OSError as exc:
            rec["error"] = f"sha256 failed: {exc}"
            rec["missing"] = ["sha256"]
    else:
        rec["missing"] = ["sha256"]  # not requested (--hash-checkpoints off), not a failure
    return rec


# --------------------------------------------------------------------------
# queue indexing
# --------------------------------------------------------------------------

def _expected_artifacts(expect) -> list[str]:
    """Every path-like string (containing ``/``) anywhere inside an expect spec."""
    out: set[str] = set()

    def walk(v):
        if isinstance(v, str):
            if "/" in v:
                out.add(v)
        elif isinstance(v, dict):
            for val in v.values():
                walk(val)
        elif isinstance(v, (list, tuple)):
            for val in v:
                walk(val)

    walk(expect)
    return sorted(out)


def _queue_error_record(path: Path, error: str, missing: list[str]) -> dict:
    return {"schema": SCHEMA, "kind": "queue_error", "path": str(path), "entry_index": None,
            "id": None, "status": None, "gpu_h": None, "artifact_state": None,
            "expected_artifacts": [], "error": error, "missing": sorted(missing)}


def scan_queue_file(path) -> list[dict]:
    """Index a queue file (list, or dict with ``entries``) into entry records."""
    p = Path(path)
    try:
        with open(p, encoding="utf-8") as f:
            container = json.load(f)
    except OSError as exc:
        return [_queue_error_record(p, f"queue unreadable: {exc}", ["entries"])]
    except ValueError as exc:
        return [_queue_error_record(p, f"queue unparseable JSON: {exc}", ["entries"])]
    if isinstance(container, dict) and isinstance(container.get("entries"), list):
        entries = container["entries"]
    elif isinstance(container, list):
        entries = container
    else:
        return [_queue_error_record(
            p, f"queue top level is {type(container).__name__} without an 'entries' list", ["entries"])]
    records: list[dict] = []
    for i, entry in enumerate(entries):
        rec: dict = {"schema": SCHEMA, "kind": "queue_entry", "path": str(p), "entry_index": i,
                     "id": None, "status": None, "gpu_h": None, "artifact_state": None,
                     "expected_artifacts": [], "error": None, "missing": []}
        if not isinstance(entry, dict):
            rec["error"] = f"entry is {type(entry).__name__}, expected an object"
            rec["missing"] = ["artifact_state", "expect", "gpu_h", "id", "status"]
            records.append(rec)
            continue
        missing: list[str] = []
        for field in ("id", "status", "artifact_state"):
            value = entry.get(field)
            if isinstance(value, str):
                rec[field] = value
            else:
                missing.append(field)
        gpu_h = entry.get("gpu_h")
        if isinstance(gpu_h, (int, float)) and not isinstance(gpu_h, bool):
            rec["gpu_h"] = gpu_h
        else:
            missing.append("gpu_h")
        if "expect" in entry:
            rec["expected_artifacts"] = _expected_artifacts(entry.get("expect"))
        else:
            missing.append("expect")
        rec["missing"] = sorted(missing)
        records.append(rec)
    return records


# --------------------------------------------------------------------------
# tree scan
# --------------------------------------------------------------------------

def _nearest_ancestor_run(path: Path, run_dirs: set) -> Path | None:
    for anc in path.parents:
        if anc in run_dirs:
            return anc
    return None


def _is_recognition_name(name: str) -> bool:
    return "recognition" in name and name.endswith(".json")


def _summarize(roots, queue, hash_checkpoints, provenance_keys, max_json_bytes, records) -> dict:
    runs = [r for r in records if r["kind"] == "run"]
    scored = sum(1 for r in runs if any(f.get("status") is not None for f in r["recognition_files"]))
    rec_files = [f for r in runs for f in r["recognition_files"]]
    status_counts: dict[str, int] = {}
    for f in rec_files:
        key = f["status"] if f.get("status") is not None else "<null>"
        status_counts[key] = status_counts.get(key, 0) + 1
    checkpoints = [r for r in records if r["kind"] == "checkpoint"]
    checkpoints += [c for r in runs for c in r["checkpoints"]]
    counts = {
        "records": len(records),
        "runs": len(runs),
        "runs_by_classification": {
            "standard": sum(1 for r in runs if r["classification"] == "standard"),
            "intervened": sum(1 for r in runs if r["classification"] == "intervened"),
        },
        "quarantined_runs": sum(1 for r in runs if r["quarantined"]),
        "runs_with_recognition_complete": sum(1 for r in runs if r["recognition_complete_present"]),
        "runs_with_source_hashes": sum(1 for r in runs if r["source_hashes_present"]),
        "gen_runs": sum(1 for r in runs if r["is_gen_dir"]),
        "scored_runs": scored,
        "unscored_runs": len(runs) - scored,
        "missing_provenance_runs": sum(1 for r in runs if not r["provenance_files"]),
        "recognition_files": len(rec_files),
        "recognition_files_with_status": sum(1 for f in rec_files if f.get("status") is not None),
        "recognition_status_counts": status_counts,
        "provenance_files": sum(len(r["provenance_files"]) for r in runs),
        "checkpoints": len(checkpoints),
        "checkpoints_hashed": sum(1 for c in checkpoints if c.get("sha256") is not None),
        "queue_entries": sum(1 for r in records if r["kind"] == "queue_entry"),
        "queue_errors": sum(1 for r in records if r["kind"] == "queue_error"),
        "errors": sum(1 for r in records if r.get("error")),
    }
    return {"schema": SUMMARY_SCHEMA, "roots": [str(r) for r in roots],
            "queue": str(queue) if queue is not None else None,
            "hash_checkpoints": bool(hash_checkpoints),
            "provenance_keys": list(provenance_keys), "max_json_bytes": int(max_json_bytes),
            "counts": counts}


def build_index(roots, *, queue=None, hash_checkpoints: bool = False, provenance_keys=None,
                max_json_bytes: int = MAX_JSON_BYTES_DEFAULT):
    """Scan ``roots`` -> (records, summary). Pure listing/parsing; writes nothing.

    Records are sorted by ``(path, kind, entry_index, id)`` and the summary
    counts are defined in the module docstring. Raises ``ValueError`` only
    for invalid *arguments* (no roots, bad key list, bad size cap);
    per-file problems are recorded in the records themselves.
    """
    if isinstance(roots, (str, bytes)) or not roots:
        raise ValueError("roots must be a non-empty sequence of root paths")
    if isinstance(max_json_bytes, bool) or not isinstance(max_json_bytes, int) or max_json_bytes <= 0:
        raise ValueError(f"max_json_bytes must be a positive int, got {max_json_bytes!r}")
    keys = parse_provenance_keys(provenance_keys)  # None -> documented default

    run_dirs: set[Path] = set()
    recognition_files: dict[str, Path] = {}
    checkpoint_files: dict[str, Path] = {}
    records: list[dict] = []

    for root in roots:
        rp = Path(root)
        if not rp.is_dir():
            records.append({"schema": SCHEMA, "kind": "error", "path": str(rp),
                            "error": "root is not an existing directory",
                            "missing": ["root"]})
            continue
        for dirpath, dirnames, filenames in os.walk(rp):
            dirnames.sort()
            dp = Path(dirpath)
            if dp.name.startswith("gen_"):
                run_dirs.add(dp)
            for fn in sorted(filenames):
                fp = dp / fn
                if _is_recognition_name(fn):
                    recognition_files[str(fp)] = fp
                    run_dirs.add(dp)
                elif fn.endswith(".pt"):
                    checkpoint_files[str(fp)] = fp

    rec_by_run: dict[Path, list[Path]] = {}
    for fp in recognition_files.values():
        run = _nearest_ancestor_run(fp, run_dirs)
        if run is not None:  # always: the parent dir was added above
            rec_by_run.setdefault(run, []).append(fp)
    ck_by_run: dict[Path, list[Path]] = {}
    standalone_ck: list[Path] = []
    for fp in checkpoint_files.values():
        run = _nearest_ancestor_run(fp, run_dirs)
        if run is None:
            standalone_ck.append(fp)
        else:
            ck_by_run.setdefault(run, []).append(fp)

    for run in sorted(run_dirs, key=str):
        recs = [scan_recognition_file(p, max_json_bytes=max_json_bytes)
                for p in sorted(rec_by_run.get(run, []), key=str)]
        try:
            entries = list(run.iterdir())
        except OSError:
            entries = []
        child_names = {c.name for c in entries}
        # standard_readout_guard semantics, recorded not raised (see docstring):
        # any guard name as a direct child -> intervened; the quarantine file
        # is itself a guard name, so quarantined runs are intervened too.
        guard_found = sorted(child_names & set(STANDARD_READOUT_GUARD_NAMES))
        children = sorted((c for c in entries
                           if c.is_file() and c.name.startswith("provenance") and c.name.endswith(".json")),
                          key=str)
        provs = [scan_provenance_file(p, keys, max_json_bytes=max_json_bytes) for p in children]
        cks = []
        for p in sorted(ck_by_run.get(run, []), key=str):
            ck = scan_checkpoint_file(p, hash_it=hash_checkpoints)
            ck["run"] = str(run)
            cks.append(ck)
        missing: list[str] = []
        if not recs:
            missing.append("recognition")
        if not provs:
            missing.append("provenance")
        records.append({"schema": SCHEMA, "kind": "run", "path": str(run), "run_name": run.name,
                        "is_gen_dir": run.name.startswith("gen_"),
                        "classification": "intervened" if guard_found else "standard",
                        "quarantined": QUARANTINE_MARKER in child_names,
                        "guard_markers_found": guard_found,
                        "recognition_complete_present": any(
                            c.name == "recognition.complete" and c.is_file() for c in entries),
                        "source_hashes_present": any(
                            c.name == "source_hashes.sha256" and c.is_file() for c in entries),
                        "recognition_files": recs, "provenance_files": provs, "checkpoints": cks,
                        "error": None, "missing": sorted(missing)})

    for p in sorted(standalone_ck, key=str):
        records.append(scan_checkpoint_file(p, hash_it=hash_checkpoints))

    if queue is not None:
        records.extend(scan_queue_file(queue))

    records.sort(key=lambda r: (r["path"], r["kind"],
                                r.get("entry_index") if isinstance(r.get("entry_index"), int) else -1,
                                r.get("id") or ""))
    summary = _summarize(list(roots), queue, hash_checkpoints, keys, max_json_bytes, records)
    return records, summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_args(argv, parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("roots", nargs="+", type=Path,
                        help="runtime/run trees to index (read-only)")
    parser.add_argument("--out", type=Path, default=None,
                        help="JSONL index output path (default: stdout; written atomically)")
    parser.add_argument("--summary", type=Path, default=None,
                        help="write the JSON summary to this path")
    parser.add_argument("--queue", type=Path, default=None,
                        help="queue JSON file to index alongside the trees")
    parser.add_argument("--hash-checkpoints", action="store_true",
                        help="also sha256 every .pt file (one full streamed read per "
                             "checkpoint; off by default)")
    parser.add_argument("--provenance-keys", default=None, metavar="K1,K2,...",
                        help="comma-separated provenance keys (dotted paths allowed) to "
                             "capture; replaces the documented default list")
    parser.add_argument("--max-json-bytes", type=int, default=MAX_JSON_BYTES_DEFAULT,
                        help="files larger than this are hashed but not parsed for JSON fields")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """CLI entry point. Returns 0 on success (per-file problems are recorded
    in the index, not raised), 1 on invalid arguments / unwritable output;
    argparse errors exit with code 2."""
    parser = argparse.ArgumentParser(prog="artifact_index",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     description="read-only deterministic index of evaluation artifacts (see module docstring)")
    args = _parse_args(argv, parser)
    try:
        keys = parse_provenance_keys(args.provenance_keys) if args.provenance_keys is not None else None
        records, summary = build_index(args.roots, queue=args.queue,
                                       hash_checkpoints=args.hash_checkpoints,
                                       provenance_keys=keys,
                                       max_json_bytes=args.max_json_bytes)
    except ValueError as exc:
        parser.error(str(exc))  # exits 2
        return 2  # pragma: no cover - parser.error raises SystemExit
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in records)
    try:
        if args.out is not None:
            _write_text_atomic(args.out, text)
        else:
            sys.stdout.write(text)
        if args.summary is not None:
            _write_text_atomic(args.summary,
                               json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
