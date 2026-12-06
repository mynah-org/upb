#!/usr/bin/env python3
"""Create a STIT-compatible manifest for already generated UPB WAVs."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_stit_generated_manifest.py RESULTS.json OUT.jsonl")
    src, dst = map(Path, sys.argv[1:])
    run = json.loads(src.read_text(encoding="utf-8"))
    with dst.open("w", encoding="utf-8") as f:
        for record in run["records"]:
            path = (src.parent / record["wav_file"]).resolve()
            f.write(json.dumps({
                "path": str(path),
                "duration": float(record["duration_s"]),
                "transcript": record["ipa"],
                "language": record["language"],
                "corpus": record["condition"],
                "filename": record["filename"],
                "seed": record["seed"],
            }, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "COMPLETE", "rows": len(run["records"]), "manifest": str(dst)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
