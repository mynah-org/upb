#!/usr/bin/env python3
"""Verify the source and imports declared by a queue admission manifest.

This is deliberately a small preflight helper, not a second execution system.
Queue entries can run it before a command so an operational label such as
SOURCE_COMMIT is never the only source-of-truth for a future result.

Manifest schema (source-identity/1):
{
  "python": "/absolute/path/to/python",
  "pythonpath": ["/absolute/source/root"],
  "imports": [{"module": "stit", "origin": "/.../stit/__init__.py",
               "sha256": "..."}],
  "files": [{"path": "/.../module.py", "sha256": "..."}],
  "dependencies": {"numpy": "2.5.4"}
}
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(message: str, failures: list[str]) -> None:
    failures.append(message)


def imported_origins(python: Path, modules: list[str], pythonpath: list[str]) -> dict[str, str]:
    probe = (
        "import importlib.util, json, sys; "
        "out={}; "
        "mods=json.loads(sys.argv[1]); "
        "\nfor m in mods:\n"
        " s=importlib.util.find_spec(m); out[m]=None if s is None else s.origin\n"
        "print(json.dumps(out, sort_keys=True))"
    )
    env = os.environ.copy()
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(pythonpath + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    result = subprocess.run(
        [str(python), "-c", probe, json.dumps(modules)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(f"import probe failed rc={result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--json", action="store_true", help="emit a machine-readable result")
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    failures: list[str] = []
    if spec.get("schema") not in (None, "source-identity/1"):
        fail(f"unsupported schema: {spec.get('schema')}", failures)

    python = Path(spec.get("python", sys.executable)).resolve()
    if not python.is_file() or not os.access(python, os.X_OK):
        fail(f"python is not executable: {python}", failures)
    elif python != Path(sys.executable).resolve():
        fail(f"admission interpreter mismatch: expected {python}, running {Path(sys.executable).resolve()}", failures)
    expected_python_version = spec.get("python_version")
    if expected_python_version and platform.python_version() != expected_python_version:
        fail(f"python version mismatch: {platform.python_version()} != {expected_python_version}", failures)

    files = list(spec.get("files", []))
    for item in files:
        path = Path(item["path"]).resolve()
        expected = item["sha256"]
        if not path.is_file():
            fail(f"missing file: {path}", failures)
        elif sha256(path) != expected:
            fail(f"file hash mismatch: {path}", failures)

    imports = list(spec.get("imports", []))
    modules = [item["module"] for item in imports]
    origins: dict[str, str | None] = {}
    if python.is_file() and os.access(python, os.X_OK):
        try:
            origins = imported_origins(python, modules, [str(Path(p).resolve()) for p in spec.get("pythonpath", [])])
        except Exception as exc:  # admission must fail closed
            fail(str(exc), failures)
    for item in imports:
        module = item["module"]
        origin = origins.get(module)
        expected_origin = str(Path(item["origin"]).resolve())
        if origin is None:
            fail(f"module not importable: {module}", failures)
            continue
        if Path(origin).resolve() != Path(expected_origin):
            fail(f"import origin mismatch: {module}: {origin} != {expected_origin}", failures)
            continue
        expected_hash = item.get("sha256")
        if expected_hash and sha256(Path(origin)) != expected_hash:
            fail(f"import hash mismatch: {module}: {origin}", failures)

    versions = {}
    for package, expected in spec.get("dependencies", {}).items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        versions[package] = actual
        if actual != expected:
            fail(f"dependency version mismatch: {package}: {actual} != {expected}", failures)

    report = {
        "schema": "source-identity/1",
        "python": str(python),
        "python_version": platform.python_version(),
        "imports": origins,
        "dependencies": versions,
        "failures": failures,
        "verdict": "PASS" if not failures else "FAIL",
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True) if args.json else report["verdict"])
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
