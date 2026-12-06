#!/usr/bin/env python3
"""Build a STIT generation manifest from saved UPB free-running results.

This is deliberately a manifest adapter, not an evaluator.  It reads the saved
results/evaluation manifests and points STIT at the existing WAV files; it never
invokes inference or rewrites an audio artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def one_run(entry: dict):
    root = Path(entry["run_dir"])
    result = load_json(root / "results.json")
    eval_rows = {r["filename"]: r for r in load_jsonl(root / "eval_manifest.jsonl")}
    settings = dict(result.get("effective_config") or {})
    settings.update({
        "base_model_sha256": result.get("base_model_sha256"),
        "arm": result.get("arm"),
        "run_id": entry.get("run_id") or root.name,
        "source_result_sha256": entry.get("result_sha256"),
    })
    out = []
    for rec in result.get("records", []):
        ev = eval_rows.get(rec.get("filename"))
        if ev is None:
            raise SystemExit(f"missing eval row for {rec.get('filename')} in {root}")
        audio = root / rec["wav_file"]
        row = {
            "item": f"{rec['filename']}|{rec['condition']}",
            "system": entry["system"],
            "audio": str(audio),
            "seed": rec.get("seed"),
            "lang": rec.get("language") or ev.get("language"),
            "ipa": rec.get("ipa") or ev.get("ipa"),
            "target_ipa": rec.get("ipa") or ev.get("ipa"),
            "condition": rec.get("condition"),
            "kind": "sentence",
            "settings": settings,
            "voice_prompt": ev.get("prompt_audio"),
            "hit_cap": rec.get("hit_max_frames"),
            "frames": rec.get("frames"),
            "source_filename": rec.get("filename"),
            "source_duration_s": ev.get("duration"),
        }
        out.append(row)
    return out, eval_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-map", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--include-reference", action="store_true")
    args = ap.parse_args()
    entries = load_json(args.run_map)
    rows = []
    first_eval = None
    for entry in entries:
        run_rows, eval_rows = one_run(entry)
        rows.extend(run_rows)
        first_eval = first_eval or eval_rows
    if args.include_reference and first_eval:
        for r in first_eval.values():
            rows.append({
                "item": f"{r['filename']}|reference",
                "system": "real_reference",
                "audio": r["audio"],
                "seed": 0,
                "lang": r.get("language"),
                "ipa": r.get("ipa"),
                "target_ipa": r.get("ipa"),
                "condition": "reference",
                "kind": "reference",
                "settings": {"manifest": "mls23clean/test.jsonl"},
                "hit_cap": False,
                "source_filename": r.get("filename"),
                "source_duration_s": r.get("duration"),
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                        encoding="utf-8")
    print(json.dumps({"rows": len(rows), "systems": sorted({r['system'] for r in rows}),
                      "run_count": len(entries), "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
