#!/usr/bin/env python3
"""Render the bounded UPB-native listening pack as a local HTML file."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def esc(x):
    return html.escape("" if x is None else str(x))


def audio(rel, label):
    return f"<div class='audio'><span>{esc(label)}</span><audio controls preload='none' src='{esc(rel)}'></audio></div>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--pack", required=True, type=Path)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    cards = []
    for s in spec["samples"]:
        variants = [audio(s["reference"], "Real reference")]
        variants.append(audio(s["prompt"], "Voice prompt (shared)"))
        for v in s["variants"]:
            suffix = " — cap hit" if v.get("hit_cap") else ""
            variants.append(audio(v["audio"], v["label"] + suffix))
        cards.append(f"""
        <section class='card'>
          <h2>{esc(s['lang'])} · {esc(s['category'])}</h2>
          <p><b>Source row:</b> <code>{esc(s['filename'])}</code><br>
          <b>IPA:</b> <code class='ipa'>{esc(s.get('ipa'))}</code><br>
          <b>Orthographic text:</b> unavailable in the released evaluation manifest (not reconstructed from ASR).<br>
          <b>Protocol:</b> same target row, prompt and seed where the variant exists; seed 11 for matched checkpoint cards.</p>
          {''.join(variants)}
        </section>""")
    out = args.pack / "index.html"
    out.write_text("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UPB-native morning matched listening pack</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;background:#111827;color:#e5e7eb;line-height:1.45}
h1{font-size:1.7rem} .notice{background:#1f2937;border-left:4px solid #60a5fa;padding:1rem;margin:1rem 0 2rem}
.card{background:#182235;border:1px solid #334155;border-radius:10px;padding:1rem;margin:1rem 0 1.5rem}
.ipa,code{font-family:ui-monospace,SFMono-Regular,monospace;white-space:pre-wrap;word-break:break-word;color:#bfdbfe}
.audio{display:grid;grid-template-columns:220px 1fr;gap:1rem;align-items:center;margin:.55rem 0}.audio span{font-weight:600;color:#cbd5e1}.audio audio{width:100%}
small{color:#94a3b8}
</style></head><body>
<h1>UPB-native morning matched listening pack</h1>
<div class="notice"><b>Scope.</b> This is a compact local review pack built from saved free-running WAVs. It contains real references, atomic B, UPB-native C and reduced-LR cumulative 4K samples, plus one explicit original-8K failure case per the current artifacts. It is not a release artifact and does not promote acoustic superiority. Italian is a separate prompt-complete 4K probe because the overnight single Italian row lacked an independent prompt.</div>
<p><small>Audio-only STIT observations and the scientific readout are stored in the local research review. No private PDFs or public publication files are included here.</small></p>
""" + "\n".join(cards) + "\n</body></html>\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
