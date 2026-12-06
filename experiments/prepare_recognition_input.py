#!/usr/bin/env python3
"""Adapt an existing UPB free-running result for the calibrated phone scorer.

This only rewrites metadata. It never regenerates or edits WAVs, and it keeps the
original free-running result as the authoritative artifact.
"""
from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_recognition_input.py RESULTS.json OUT.json")
    src, dst = map(Path, sys.argv[1:])
    run = json.loads(src.read_text(encoding="utf-8"))
    manifest = src.parent / "eval_manifest.jsonl"
    rows = {
        str(row["filename"]): row
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }
    references = []
    for filename in sorted(rows):
        row = rows[filename]
        references.append({
            "filename": row["filename"],
            "language": row["language"],
            "speaker": row.get("speaker"),
            "ipa": row["ipa"],
            "audio": row["audio"],
        })
    records = []
    for record in run["records"]:
        if record["filename"] not in rows:
            raise SystemExit(f"record missing from evaluation manifest: {record['filename']}")
        records.append({**record, "file": str((src.parent / record["wav_file"]).resolve())})
    out = {
        "schema": "upb-native-free-running-recognition-input/1",
        "source": str(src),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "references": references,
        "records": records,
        "effective_config": run.get("effective_config"),
    }
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "references": len(references), "records": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
