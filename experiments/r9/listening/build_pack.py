#!/usr/bin/env python3
"""Compact listening pack: one row per utterance, one column per system, same text, prompt and seed in a row.
Copies only the needed WAVs. usage: build_pack.py ROWS.json OUT_DIR TITLE LABEL=GEN_DIR:CONDITION [...]
(GEN_DIR holds results.json with records carrying condition / filename / seed / wav_file; seed 11 is used.)"""
import html
import json
import shutil
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out, title = Path(sys.argv[2]), sys.argv[3]
systems = []
for spec in sys.argv[4:]:
    label, rest = spec.split("=", 1)
    d, cond = rest.rsplit(":", 1)
    systems.append((label, Path(d), cond))
(out / "wav").mkdir(parents=True, exist_ok=True)
table, prompts, missing = {}, {}, []
for label, d, cond in systems:
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    recs = {r["filename"]: r for r in res["records"] if r["condition"] == cond and r["seed"] == 11}
    man = d / "eval_manifest.jsonl"
    if man.exists():
        for r in map(json.loads, man.read_text(encoding="utf-8").splitlines()):
            prompts.setdefault(r["filename"], r["prompt_audio"])
    for row in rows:
        r = recs.get(row["filename"])
        if r is None:
            missing.append([label, row["filename"]])
            continue
        dst = out / "wav" / f"{label}__{row['filename']}.wav"
        shutil.copyfile(d / r["wav_file"], dst)
        table[(label, row["filename"])] = dst.name
for row in rows:
    shutil.copyfile(row["audio"], out / "wav" / f"REAL__{row['filename']}.wav")
    if row["filename"] in prompts:
        shutil.copyfile(prompts[row["filename"]], out / "wav" / f"PROMPT__{row['filename']}.wav")
cell = lambda f: f'<audio controls preload="none" src="wav/{html.escape(f)}"></audio>' if f else "-"  # noqa: E731
head = "".join(f"<th>{html.escape(l)}</th>" for l, _, _ in systems)
body = []
for row in rows:
    fn = row["filename"]
    cells = "".join(f"<td>{cell(table.get((l, fn)))}</td>" for l, _, _ in systems)
    text = html.escape(row.get("text") or "")
    body.append(f"<tr><td><b>{row['language']}</b><br><small>{html.escape(row['ipa'])}<br>{text}</small></td>"
                f"<td>{cell('REAL__' + fn + '.wav')}</td><td>{cell('PROMPT__' + fn + '.wav' if fn in prompts else None)}</td>{cells}</tr>")
page = (f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
        "<style>body{font-family:sans-serif}table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px;vertical-align:top}"
        "audio{width:170px;height:28px}small{color:#333}</style>"
        f"<h2>{html.escape(title)}</h2><p>Same text, voice prompt and seed (11) within a row. REAL = the target recording "
        "(a mid-sentence fragment); PROMPT = the voice prompt (never the target recording).</p>"
        f"<table><tr><th>text</th><th>REAL</th><th>PROMPT</th>{head}</tr>{''.join(body)}</table>")
(out / "index.html").write_text(page, encoding="utf-8")
(out / "pack.json").write_text(json.dumps({"title": title, "systems": [[l, str(d), c] for l, d, c in systems],
                                           "rows": rows, "missing": missing}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({"rows": len(rows), "systems": len(systems), "missing": len(missing)}))
