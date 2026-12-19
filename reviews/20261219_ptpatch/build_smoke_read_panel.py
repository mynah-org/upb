#!/usr/bin/env python3
"""Tiny 3-row panel for §57 smoke readout: clean host, clean mod, patched a05.
usage: build_smoke_read_panel.py PAIRS_PANEL CAPTURE_DIR PATCH_DIR OUT.jsonl"""
import json, sys
from pathlib import Path
pairs = [json.loads(l) for l in open(sys.argv[1])]
base = "pt__2959_2564_000020"
host = next(r for r in pairs if r["filename"] == base + "__base")
mod = next(r for r in pairs if r["filename"] == base + "__replace_nasal")
cap, pat = Path(sys.argv[2]), Path(sys.argv[3])
def wav(d, pat_):
    hits = sorted(d.glob(pat_))
    assert len(hits) == 1, (d, pat_, hits)
    return str(hits[0])
rows = [
    {"filename": host["filename"], "audio": wav(cap / "evaluator/wav", f"*__{base}__base__s11.wav"),
     "ipa": host["ipa"], "language": "pt", "speaker": host.get("speaker", "pt-smoke")},
    {"filename": mod["filename"], "audio": wav(cap / "evaluator/wav", f"*__{base}__replace_nasal__s11.wav"),
     "ipa": mod["ipa"], "language": "pt", "speaker": mod.get("speaker", "pt-smoke")},
    {"filename": host["filename"] + "_patched", "audio": wav(pat / "evaluator/wav", f"*__{base}__base__s11.wav"),
     "ipa": host["ipa"], "language": "pt", "speaker": host.get("speaker", "pt-smoke")},
]
Path(sys.argv[4]).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print("wrote", sys.argv[4], [r["audio"] for r in rows])
