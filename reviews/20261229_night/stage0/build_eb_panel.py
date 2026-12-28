#!/usr/bin/env python3
"""E-B end_on_pause panel: battery manifest with prompt tails trimmed.

For each row of the D3BAR battery eval_manifest, measure prompt_audio with
STIT speech_bounds (pinned worker tree) and write a trimmed copy ending at
speech_end + 0.08 s (upstream end_on_pause pad). Rows without detected
speech keep the original prompt and are counted. Output panel + log JSON.
usage (worker, cpu.sh): build_eb_panel.py MANIFEST OUT_PANEL OUT_DIR LOG.json
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import soundfile as sf

SB_PATH = "/home/gabriele/upb-runtime/stit/current/src/stit/speech_bounds.py"
spec = importlib.util.spec_from_file_location("stit_sb_eb", SB_PATH)
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)

man_path, out_panel, out_dir, log_path = sys.argv[1:5]
out_dir = Path(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(man_path) if l.strip()]
log = {"n_rows": len(rows), "trimmed": 0, "kept_original_no_speech": 0,
       "kept_original_missing": 0, "sb_sha256": hashlib.sha256(Path(SB_PATH).read_bytes()).hexdigest(),
       "pad_s": 0.08, "manifest": man_path}
out_rows = []
for r in rows:
    p = r.get("prompt_audio")
    new = dict(r)
    if not p or not Path(p).exists():
        log["kept_original_missing"] += 1
        out_rows.append(new)
        continue
    x, sr = sf.read(str(p), dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    m = sb.measure(x, sr)
    if not m.get("speech_found") or m.get("speech_end_s_est") is None:
        log["kept_original_no_speech"] += 1
        out_rows.append(new)
        continue
    cut = min(len(x), int(round((float(m["speech_end_s_est"]) + 0.08) * sr)))
    dest = out_dir / (Path(r.get("filename") or Path(p).stem).name + ".wav")
    sf.write(str(dest), x[:cut], sr)
    new["prompt_audio"] = str(dest)
    new["prompt_trimmed_s"] = round(cut / sr, 3)
    log["trimmed"] += 1
    out_rows.append(new)
with open(out_panel, "w") as f:
    for r in out_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
log["panel_sha256"] = hashlib.sha256(Path(out_panel).read_bytes()).hexdigest()
json.dump(log, open(log_path, "w"), indent=1, sort_keys=True)
print(json.dumps(log, indent=1, sort_keys=True))
