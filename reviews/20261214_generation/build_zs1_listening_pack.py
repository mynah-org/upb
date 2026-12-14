#!/usr/bin/env python3
"""Build a small, worker-local, exploratory ZS1 listening pack.

The pack reuses saved ZS1 audio only. It is not a measurement and contains no
new generation. One row has the real target, the independent prompt, and the
three saved parents at seed 11.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path


ARMS = {"HYB-G1": "ZS1H-EMA", "HYB-G2": "ZS1H2-EMA", "FLAT": "ZS1F-EMA"}
CORE = ("y", "ø", "ɨ", "ɯ", "β")
PREFERRED = {"y": ("de", "fr", "et", "nl", "tr"),
             "ø": ("de", "fr", "et", "tr"),
             "ɨ": ("pl", "am", "pt", "ru"),
             "ɯ": ("tr", "ko"),
             "β": ("am", "es", "rw")}
CONTROL_LANGS = ("zu", "lg", "ha", "es", "rw")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def copy_audio(src: Path, dst: Path):
    if not src.is_file():
        raise FileNotFoundError(src)
    shutil.copyfile(src, dst)


def cell(name: str | None):
    if not name:
        return "-"
    return f"<audio controls preload='none' src='wav/{html.escape(name)}'></audio>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="worker UPB runtime root")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    manifest_path = args.root / ARMS["HYB-G1"] / "gen_zs1r" / "eval_manifest.jsonl"
    manifest = rows(manifest_path)
    by_name = {r["filename"]: r for r in manifest}
    if len(by_name) != len(manifest):
        raise SystemExit("duplicate manifest filename")

    candidates = {}
    for typ in CORE:
        candidates[typ] = [r for r in manifest
                           if any(x[0] == typ and x[1] == "C" for x in r["zs_classes"])]
        rank = {lang: i for i, lang in enumerate(PREFERRED[typ])}
        candidates[typ].sort(key=lambda r: (rank.get(r["language"], 99), r["filename"]))

    selected = []
    selected_names = set()
    selected_targets = {}
    for typ in CORE:
        added = 0
        for row in candidates[typ]:
            if row["filename"] in selected_names:
                continue
            selected.append(row)
            selected_names.add(row["filename"])
            selected_targets[row["filename"]] = [x for x in CORE
                                                   if any(y[0] == x and y[1] == "C" for y in row["zs_classes"])]
            added += 1
            if added == 2:
                break

    for lang in CONTROL_LANGS:
        for row in manifest:
            if row["language"] == lang and all(x[1] == "S" for x in row["zs_classes"]):
                if row["filename"] not in selected_names:
                    selected.append(row)
                    selected_names.add(row["filename"])
                    selected_targets[row["filename"]] = []
                break

    if len(selected) < 10:
        raise SystemExit(f"selection too small: {len(selected)}")
    args.output.mkdir(parents=True)
    (args.output / "wav").mkdir()
    pack_rows = []
    for i, row in enumerate(selected):
        fn = row["filename"]
        safe = f"{i:02d}__{fn}"
        real_name = f"REAL__{safe}.wav"
        prompt_name = f"PROMPT__{safe}.wav"
        copy_audio(Path(row["audio"]), args.output / "wav" / real_name)
        copy_audio(Path(row["prompt_audio"]), args.output / "wav" / prompt_name)
        variants = {}
        for label, arm in ARMS.items():
            d = args.root / arm / "gen_zs1r"
            matches = sorted((d / "wav").glob(f"*__{fn}__s11.wav"))
            if len(matches) != 1:
                raise SystemExit(f"expected one seed-11 wav for {label}/{fn}, found {len(matches)}")
            out_name = f"{label}__{safe}.wav"
            copy_audio(matches[0], args.output / "wav" / out_name)
            variants[label] = out_name
        pack_rows.append({"filename": fn, "language": row["language"], "ipa": row["ipa"],
                          "targets": selected_targets[fn], "real": real_name,
                          "prompt": prompt_name, "variants": variants})

    header = "<tr><th>row / target</th><th>REAL</th><th>PROMPT</th>" + "".join(
        f"<th>{html.escape(label)}</th>" for label in ARMS) + "</tr>"
    body = []
    for row in pack_rows:
        targets = ", ".join(row["targets"]) if row["targets"] else "unseen-language S control"
        cells = "".join(f"<td>{cell(row['variants'][label])}</td>" for label in ARMS)
        body.append(f"<tr><td><b>{html.escape(row['language'])}</b> · {html.escape(targets)}<br>"
                    f"<code>{html.escape(row['ipa'])}</code><br><small>{html.escape(row['filename'])}</small></td>"
                    f"<td>{cell(row['real'])}</td><td>{cell(row['prompt'])}</td>{cells}</tr>")
    page = ("<!doctype html><meta charset='utf-8'><title>UPB ZS1 exploratory pack</title>"
            "<style>body{font-family:system-ui;max-width:1400px;margin:2rem auto}table{border-collapse:collapse}"
            "td,th{border:1px solid #999;padding:6px;vertical-align:top}audio{width:180px}code{font-family:monospace}"
            "small{color:#555}</style><h1>UPB ZS1 exploratory listening pack</h1>"
            "<p><b>EXPLORATORY only.</b> Saved seed-11 audio; no new generation. "
            "REAL is the target recording, PROMPT is the independent voice prompt. "
            "C-core rows are grouped by target type; S rows are unseen-language controls. "
            "Listening is supplementary and is not a scientific verdict.</p>"
            f"<table>{header}{''.join(body)}</table>\n")
    (args.output / "index.html").write_text(page, encoding="utf-8")
    pack = {"schema": "upb-zs1-exploratory-listening/1", "status": "EXPLORATORY",
            "seed": 11, "arms": ARMS, "rows": pack_rows,
            "provenance": {"manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path)}}
    (args.output / "pack.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(pack_rows), "output": str(args.output), "status": "EXPLORATORY"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
