#!/usr/bin/env python3
"""§58 Track C v2 funnel panel: ALL pt eval rows with >=1 ɐ̃ (host twin replaces
every ɐ̃ with ɐ). Multi-token pairs included; exporter meta kind=marked defines
target tokens per pair. Verifies with activation_capture.select_pairs.
usage: build_pairs_all.py EVAL_MANIFEST OUT_PANEL"""
import json
import sys
from pathlib import Path

src, outp = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
sel = [r for r in rows if r["ipa"].count("ɐ̃") >= 1]
out = []
for r in sel:
    h = dict(r); h["filename"] = r["filename"] + "__base"; h["ipa"] = r["ipa"].replace("ɐ̃", "ɐ")
    m = dict(r); m["filename"] = r["filename"] + "__replace_nasal"
    out += [h, m]
outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")
sys.path.insert(0, str(Path.home() / "upb/experiments/prosody"))
import activation_capture as ac  # noqa: E402
pairs, unpaired = ac.select_pairs(out)
print(f"rows={len(out)} pairs={len(pairs)} unpaired={len(unpaired)}")
assert not unpaired
print("SELECT_PAIRS_OK")
