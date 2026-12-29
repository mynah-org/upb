#!/usr/bin/env python3
"""Plan of the tail-temperature diagnostic and of the wider single-draw intervention (EOS investigation, oracle).

ORACLE DIAGNOSTIC, not a stopping mechanism: the noise scale is changed only from the item's VERIFIED
content-completion frame `c` on (two independent estimates in agreement, content_frames.py), on the baseline
stream's own draws (matched noise vectors: the same draw times a factor). Before `c` every condition is the
baseline frame for frame, so the content is the baseline's content. Pairs without a verified frame run unchanged
and are flagged `unanchored` in their recording; they are not read.

  91xx  stream A (11), tail scale 0, 0.5, 1.0 (identity), 1.5, 2.0   ->  9100 9105 9110 9115 9120
  92xx  stream B (29), same scales                                   ->  9200 9205 9210 9215 9220
  9008 / 9012   single draw before the stop: A with draw w-1 from C; B with A's draw w-1   (more items than before)
  9308 / 9312   the same with stream 23 as the stopping stream
  9408 / 9412   the same with stream 5

Predictions written before the run. If the stop is triggered by rare deviating draws on a silence the model holds
after its content: scale 0 gives no stop at all after `c` (caps everywhere, including items that stop in the
baseline); larger scales stop earlier and more often; the post-content latents sit closer together at small
scales. If instead scale 0 still stops, the trigger is not the draw. Content-dependent eligibility is NOT tested
here (the scale changes only after the content); it was tested by the early-block condition of the first plan.

usage: build_temp_plan.py ITEMS.json CONTENT.json PANEL OUT_DIR
"""
import json
import sys
from pathlib import Path

items = json.loads(Path(sys.argv[1]).read_text())
content = json.loads(Path(sys.argv[2]).read_text())["content"]
panel = {}
for line in Path(sys.argv[3]).read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        panel[r["filename"]] = r
out = Path(sys.argv[4])
A, B, C, END = 11, 29, 97, 100000
cond = {}
for base, hundred in ((A, 9100), (B, 9200)):
    for s in (0.0, 0.5, 1.0, 1.5, 2.0):
        cond[hundred + int(s * 10)] = {"base": base, "ops": [], "scale_ops": [{"from": "c", "to": END, "scale": s}]}
for stream, k in ((A, 9000), (23, 9300), (5, 9400)):
    cond[k + 8] = {"base": stream, "ops": [{"from": "w-1", "to": "w", "source": C}]}
    cond[k + 12] = {"base": B, "anchor_stream": stream, "ops": [{"from": "w-1", "to": "w", "source": stream}]}
chosen = [f for g in items["items"].values() for f in g]
out.mkdir(parents=True, exist_ok=True)
(out / "manifest.jsonl").write_text("".join(json.dumps(panel[f], ensure_ascii=False) + "\n" for f in chosen), encoding="utf-8")
plan = {"streams": {"A": A, "B": B, "C": C}, "conditions": {str(k): v for k, v in sorted(cond.items())},
        "baseline": {f: items["frames"][f] for f in chosen}, "content": content, "items": items["items"],
        "oracle": "noise scale changes only after a verified content-completion frame; diagnostic, not deployable"}
(out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({"items": len(chosen), "conditions": len(cond), "verified_pairs": sum(len(v) for v in content.values()),
                  "seed_args": " ".join(f"--seed {s}" for s in [A, B] + sorted(cond))}))
