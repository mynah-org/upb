#!/usr/bin/env python3
"""Build a generated-only dose listening pack from saved C1 audio."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path


STRENGTHS = (("M000", "0.00"), ("M050", "0.50"), ("M075", "0.75"),
             ("M100", "1.00"), ("M125", "1.25"), ("M150", "1.50"))


def load_records(path: Path, model: str, kind: str):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model") != model or row.get("rec") != kind:
            continue
        key = (row["filename"], int(row["j"])) if kind == "token" else row["filename"]
        if key in out:
            raise SystemExit(f"duplicate {kind} key {key}")
        out[key] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "wav").mkdir()
    pack_rows = []
    for seed in ("PXZS2", "PXZS3", "PXZS4"):
        arms = {}
        for suffix, _strength in STRENGTHS:
            arm = seed + ("-" + suffix if suffix != "M100" else "")
            path = args.root / arm / "gen_zx_tokens.jsonl"
            arms[suffix] = {"name": arm, "path": path,
                            "files": load_records(path, arm, "file"),
                            "tokens": load_records(path, arm, "token")}
        base = arms["M000"]
        choices = []
        for filename, row in sorted(base["files"].items()):
            phones = {str(x).replace("ː", "") for x in (row.get("phones") or [])}
            if {"z", "zˤ"}.issubset(phones):
                choices.append((filename, row))
            if len(choices) == 2:
                break
        if len(choices) < 2:
            raise SystemExit(f"fewer than two z/zˤ files for {seed}")
        for index, (filename, base_file) in enumerate(choices):
            safe = f"{seed}__{index:02d}__{filename}"
            variants = {}
            for suffix, strength in STRENGTHS:
                info = arms[suffix]
                target_file = info["files"].get(filename)
                if target_file is None or target_file.get("file") != base_file.get("file"):
                    raise SystemExit(f"unpaired file {seed}/{suffix}/{filename}")
                source = args.root / info["name"] / "gen_zx" / "wav" / target_file["file"]
                out_name = f"{suffix}__{safe}.wav"
                shutil.copyfile(source, args.output / "wav" / out_name)
                variants[suffix] = out_name
            tokens = [r for (fn, _), r in base["tokens"].items() if fn == filename and r.get("sym") in ("z", "zˤ")]
            pack_rows.append({"seed": seed, "filename": filename, "phones": base_file.get("phones"),
                              "token_centres_m000": [{"j": r.get("j"), "sym": r.get("sym"), "centre_s": r.get("centre_s")} for r in tokens],
                              "variants": variants})
    header = "<tr><th>seed / utterance</th>" + "".join(f"<th>M{s}</th>" for s, _ in STRENGTHS) + "</tr>"
    body = []
    for row in pack_rows:
        cells = "".join(f"<td><audio controls preload='none' src='wav/{html.escape(row['variants'][s])}'></audio></td>" for s, _ in STRENGTHS)
        body.append(f"<tr><td><b>{html.escape(row['seed'])}</b><br><small>{html.escape(row['filename'])}</small><br>"
                    f"<code>{html.escape(' '.join(row['phones'] or []))}</code></td>{cells}</tr>")
    page = ("<!doctype html><meta charset='utf-8'><title>UPB dose exploratory pack</title>"
            "<style>body{font-family:system-ui;max-width:1400px;margin:2rem auto}table{border-collapse:collapse}"
            "td,th{border:1px solid #999;padding:6px;vertical-align:top}audio{width:180px}code{font-family:monospace}small{color:#555}</style>"
            "<h1>UPB C1 dose exploratory listening pack</h1>"
            "<p><b>EXPLORATORY only.</b> Generated-only saved audio at six dose strengths, two paired utterances per seed. "
            "There is no real-reference or identity judgement in this pack. Use it to inspect timing, sibilance and voice quality."
            "</p><table>" + header + "".join(body) + "</table>\n")
    (args.output / "index.html").write_text(page, encoding="utf-8")
    (args.output / "pack.json").write_text(json.dumps({"schema": "upb-dose-exploratory-listening/1", "status": "EXPLORATORY",
                                                          "strengths": STRENGTHS, "rows": pack_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(pack_rows), "clips": len(pack_rows) * len(STRENGTHS), "status": "EXPLORATORY"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
