#!/usr/bin/env python3
"""Build R1 probe-scoring manifests (section 58 pattern, fail-closed).

usage: build_r1_probe_manifests.py TEMPLATE PANEL WAVDIR OUT
Asserts: filename order == panel order, 60 rows, every wav exists.
Prints output sha256. Run on dgx via cpu.sh (paths are worker-local).
"""
import hashlib
import json
import sys
from pathlib import Path

template_p, panel_p, wavdir, out_p = map(Path, sys.argv[1:5])
panel = [json.loads(l) for l in open(panel_p)]
man = [json.loads(l) for l in open(template_p)]
assert [r["filename"] for r in panel] == [r["filename"] for r in man], "panel/template order mismatch"
assert len(man) == 60, len(man)
rows = []
for r in man:
    wav = wavdir / ("upb_true_cfg2__" + r["filename"] + "__s11.wav")
    assert wav.exists(), wav
    r2 = dict(r)
    r2["audio"] = str(wav)
    rows.append(r2)
out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print(out_p, len(rows), hashlib.sha256(out_p.read_bytes()).hexdigest())
