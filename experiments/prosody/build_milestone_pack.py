#!/usr/bin/env python3
"""Build a self-contained offline listening pack from worker-local audio paths."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import zipfile
from pathlib import Path


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_audio(src: Path, pack: Path, key: str) -> dict:
    if not src.is_file():
        raise FileNotFoundError(src)
    rel = Path("audio") / (key + src.suffix.lower())
    dst = pack / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {"path": rel.as_posix(), "sha256": sha256(dst), "bytes": dst.stat().st_size}


def audio_row(rel: str, label: str) -> str:
    return (
        '<div class="audio-row"><span class="audio-label">'
        + esc(label)
        + '</span><audio controls preload="none" src="'
        + esc(rel)
        + '"></audio></div>'
    )


def metric_table(metrics: dict) -> str:
    if not metrics:
        return '<p class="muted">No independent metric recorded for this arm.</p>'
    rows = []
    for key, value in metrics.items():
        rows.append("<tr><th>" + esc(key) + "</th><td><code>" + esc(value) + "</code></td></tr>")
    return '<table class="metrics">' + "".join(rows) + "</table>"


def render(spec: dict, copied: dict, pack_name: str) -> str:
    cards = []
    blinds = []
    for sample in spec["samples"]:
        sid = sample["id"]
        variant_rows = []
        for variant in sample.get("variants", []):
            rel = copied[sid]["variants"][variant["id"]]["path"]
            suffix = " — cap hit" if variant.get("hit_cap") else ""
            variant_rows.append(audio_row(rel, variant["label"] + suffix))
        reference = copied[sid]["reference"]["path"]
        prompt = copied[sid]["prompt"]["path"]
        metadata = sample.get("metadata", {})
        text = metadata.get("text")
        text_html = esc(text) if text else '<span class="muted">not available in the verified evaluation manifest</span>'
        cards.append(
            '<section class="card" data-lang="' + esc(sample.get("lang")) + '"><h2>'
            + esc(sample.get("lang")) + " · " + esc(sample.get("category"))
            + '</h2><dl class="meta"><dt>Source row</dt><dd><code>'
            + esc(sample.get("filename")) + "</code></dd><dt>Text</dt><dd>" + text_html
            + '</dd><dt>IPA target</dt><dd><code class="ipa">' + esc(sample.get("ipa"))
            + "</code></dd><dt>Protocol</dt><dd>" + esc(metadata.get("protocol", "matched seed and decoder where available"))
            + "</dd></dl>" + audio_row(reference, "Real target reference")
            + audio_row(prompt, "Voice prompt (shared row)") + "<h3>Named variants</h3>"
            + "".join(variant_rows) + "<h3>Available measurements</h3>"
            + metric_table(metadata.get("metrics", {})) + "</section>"
        )
        blind = sample.get("blind")
        if blind:
            a = copied[sid]["variants"][blind["a"]]["path"]
            b = copied[sid]["variants"][blind["b"]]["path"]
            blinds.append(
                '<section class="blind-card"><h3>' + esc(sample.get("lang")) + " · "
                + esc(sample.get("category")) + '</h3><p><code>' + esc(sample.get("filename"))
                + '</code> · same text, prompt and seed. Play A and B before revealing.</p>'
                + '<div class="blind-grid"><div><b>Sample A</b>'
                + audio_row(a, "A") + '</div><div><b>Sample B</b>'
                + audio_row(b, "B") + '</div></div><button class="reveal" data-a="'
                + esc(blind["a_label"]) + '" data-b="' + esc(blind["b_label"])
                + '">Reveal models</button><span class="reveal-text"></span></section>'
            )
    overview = spec.get("overview", {})
    panel_metrics = "".join(
        "<tr><th>" + esc(k) + "</th><td><code>" + esc(v) + "</code></td></tr>"
        for k, v in overview.get("panel_metrics", {}).items()
    )
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + esc(pack_name) + """</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;background:#0b1220;color:#e5e7eb;line-height:1.45}
h1{font-size:1.9rem}h2{margin-top:.2rem}h3{margin-bottom:.4rem}.notice{background:#172554;border-left:4px solid #60a5fa;padding:1rem;margin:1rem 0 2rem}.hold{background:#3f1d1d;border-left:4px solid #f87171;padding:1rem;margin:1rem 0}.card,.blind-card{background:#111c30;border:1px solid #334155;border-radius:10px;padding:1rem;margin:1rem 0 1.4rem}.audio-row{display:grid;grid-template-columns:230px 1fr;gap:1rem;align-items:center;margin:.55rem 0}.audio-label{font-weight:600;color:#cbd5e1}audio{width:100%}code,.ipa{font-family:ui-monospace,SFMono-Regular,monospace;color:#bfdbfe;white-space:pre-wrap;word-break:break-word}.muted{color:#94a3b8}dl.meta{display:grid;grid-template-columns:150px 1fr;gap:.3rem 1rem}dt{font-weight:700;color:#cbd5e1}dd{margin:0}table{border-collapse:collapse;width:100%;margin:.5rem 0}th,td{border-bottom:1px solid #334155;padding:.35rem;text-align:left}th{width:30%;color:#cbd5e1}.blind-grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}button{background:#2563eb;border:0;border-radius:6px;color:white;padding:.5rem .8rem;cursor:pointer}.reveal-text{margin-left:1rem;color:#fde68a}@media(max-width:720px){.audio-row,.blind-grid,dl.meta{grid-template-columns:1fr}}
</style></head><body>
<h1>""" + esc(pack_name) + """</h1>
<div class="notice"><b>Scope.</b> """ + esc(overview.get("scope", "Matched offline research pack; not a public release.")) + """</div>
<div class="hold"><b>G1.1 status.</b> """ + esc(overview.get("g11_status", "G1.1 is held; no G1.1 audio is represented as available.")) + """</div>
<p>""" + esc(overview.get("selection", "Selection rule is recorded in manifest.json.")) + """</p>
<h2>Panel measurements</h2><table class="metrics">""" + panel_metrics + """</table>
<h2>Blind A/B — A0 versus A1</h2><p>Blind cards are a listening aid, not a statistical claim. Reveal labels are stored in the pack manifest.</p>
""" + "".join(blinds) + """
<h2>Named matched examples</h2>
""" + "".join(cards) + """
<script>document.querySelectorAll('.reveal').forEach(function(b){b.addEventListener('click',function(){b.nextElementSibling.textContent='A = '+b.dataset.a+'; B = '+b.dataset.b;});});</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--zip", dest="zip_path", type=Path)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    args.pack.mkdir(parents=True, exist_ok=True)
    copied = {}
    for sample in spec["samples"]:
        sid = sample["id"]
        copied[sid] = {
            "reference": copy_audio(Path(sample["reference"]), args.pack, sid + "__reference"),
            "prompt": copy_audio(Path(sample["prompt"]), args.pack, sid + "__prompt"),
            "variants": {},
        }
        for variant in sample.get("variants", []):
            copied[sid]["variants"][variant["id"]] = copy_audio(
                Path(variant["source"]), args.pack, sid + "__" + variant["id"]
            )
    # Do not publish worker-local source paths in the offline pack.  Preserve
    # the provenance labels and hashes, but make every artifact reference
    # resolve within the pack itself.
    safe_spec = json.loads(json.dumps(spec))
    for sample in safe_spec["samples"]:
        sid = sample["id"]
        sample["reference"] = copied[sid]["reference"]
        sample["prompt"] = copied[sid]["prompt"]
        for variant in sample.get("variants", []):
            variant["pack_audio"] = copied[sid]["variants"][variant["id"]]
            variant.pop("source", None)
    manifest = {"schema": "upb.prosody.listening-pack/1", "spec": safe_spec, "copied": copied}
    (args.pack / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.pack / "index.html").write_text(render(spec, copied, args.pack.name), encoding="utf-8")
    refs = [p for p in (args.pack / "index.html").read_text(encoding="utf-8").split('src="')[1:]]
    refs = [x.split('"', 1)[0] for x in refs]
    missing = [x for x in refs if not (args.pack / x).is_file()]
    if missing:
        raise SystemExit("missing HTML audio references: " + ", ".join(missing))
    checks = {str(p.relative_to(args.pack)): sha256(p) for p in sorted(args.pack.rglob("*")) if p.is_file()}
    (args.pack / "SHA256SUMS.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    if args.zip_path:
        args.zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(args.pack.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(args.pack).as_posix())
    print(args.pack)
    if args.zip_path:
        print(args.zip_path, sha256(args.zip_path))


if __name__ == "__main__":
    main()

