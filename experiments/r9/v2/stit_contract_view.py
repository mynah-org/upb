#!/usr/bin/env python3
"""Flat view of a UPB manifest for `stit training-contract`: self-split rows become (source recording, prompt
interval, target interval), rows with another recording as prompt keep their files and get the prompt speaker.
usage: stit_contract_view.py IN.jsonl OUT.jsonl [--role NAME]"""
import json
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
role = sys.argv[sys.argv.index("--role") + 1] if "--role" in sys.argv else "train"
rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
by_audio = {r["audio"]: r for r in rows}
out = []
for r in rows:
    sp = r.get("split")
    base = {"id": r["filename"], "language": r["language"], "speaker": str(r["speaker"]), "transcript": r["ipa"], "role": role}
    if sp and r.get("self_prompt"):
        out.append({**base, "target": sp["source_audio"], "prompt": sp["source_audio"], "prompt_speaker": str(r["speaker"]),
                    "prompt_start": 0.0, "prompt_end": sp["prompt_s"], "target_start": sp["target_start_s"],
                    "target_end": sp["source_duration"], "duration": sp["source_duration"]})
    elif r.get("prompt_audio"):
        mate = by_audio.get(r["prompt_audio"])
        out.append({**base, "target": r["audio"], "prompt": r["prompt_audio"], "duration": r.get("duration"),
                    "prompt_speaker": str(mate["speaker"]) if mate else str(r.get("prompt_speaker", r["speaker"])),
                    "prompt_transcript": mate["ipa"] if mate else None})
    else:
        out.append({**base, "target": r["audio"], "duration": r.get("duration")})
dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
print(json.dumps({"rows": len(out), "with_prompt": sum("prompt" in r for r in out)}))
