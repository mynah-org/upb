#!/usr/bin/env python3
"""Verify the public, metadata-only G1 reproducibility companion."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
RAW_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus"}
PRIVATE_MARKERS = (b"/home/", b"/Users/", b"spark-950f", b"edgexpert-944a")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def main() -> int:
    sums_path = ROOT / "SHA256SUMS"
    if not sums_path.is_file():
        fail("SHA256SUMS is missing")

    listed = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        listed[name] = digest
    for name, expected in listed.items():
        path = ROOT / name
        if not path.is_file():
            fail(f"checksum entry is missing: {name}")
        actual = sha256(path)
        if actual != expected:
            fail(f"checksum mismatch: {name}: {actual} != {expected}")

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path == Path(__file__).resolve():
            continue
        if path.suffix.lower() in RAW_AUDIO_SUFFIXES:
            fail(f"raw audio is present: {path.relative_to(ROOT)}")
        data = path.read_bytes()
        for marker in PRIVATE_MARKERS:
            if marker in data:
                fail(f"private path/host marker is present in {path.relative_to(ROOT)}")

    train = ROOT / "train" / "sidecar.jsonl"
    dev = ROOT / "dev" / "sidecar.jsonl"
    if sum(1 for _ in train.open(encoding="utf-8")) != 11412:
        fail("train sidecar row count is not 11,412")
    if sum(1 for _ in dev.open(encoding="utf-8")) != 464:
        fail("dev sidecar row count is not 464")

    try:
        from stit import receipt
    except Exception as exc:  # pragma: no cover - depends on the clean environment
        print("CHECKSUMS_AND_BOUNDARY_SCAN_PASS")
        print(f"STIT_NOT_INSTALLED: {exc}")
        print("Install STIT 8b9631f, set PYTHONPATH to its src directory, and rerun.")
        return 2

    train_a = receipt.check(ROOT / "train" / "RECEIPT.json", sources_root=ROOT / "train")
    train_b = receipt.check(ROOT / "train" / "RECEIPT_REBUILD2.json", sources_root=ROOT / "train")
    dev_a = receipt.check(ROOT / "dev" / "RECEIPT.json", sources_root=ROOT / "dev")
    dev_b = receipt.check(ROOT / "dev" / "RECEIPT_REBUILD2.json", sources_root=ROOT / "dev")
    if not all((train_a, train_b, dev_a, dev_b)):
        fail("STIT receipt.check returned false")
    if receipt.same_build(
        json.loads((ROOT / "train" / "RECEIPT.json").read_text()),
        json.loads((ROOT / "train" / "RECEIPT_REBUILD2.json").read_text()),
    ):
        fail("train rebuild receipts differ")
    if receipt.same_build(
        json.loads((ROOT / "dev" / "RECEIPT.json").read_text()),
        json.loads((ROOT / "dev" / "RECEIPT_REBUILD2.json").read_text()),
    ):
        fail("dev rebuild receipts differ")
    print("PASS: checksums, public-boundary scan, row counts and STIT receipts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
