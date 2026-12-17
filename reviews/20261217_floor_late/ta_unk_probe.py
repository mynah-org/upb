#!/usr/bin/env python3
"""Diagnostic replicate of score_recognition.py's transcribe() counting dropped tokens.

Copies the scorer's greedy CTC decode exactly (same model snapshot, extractor,
resampling, consecutive dedup, blank=<pad>), except it also counts the collapsed
token events the scorer discards (token.startswith("<") or "|", incl. <unk>).
This is NOT a scorer output and does not change any PER; it measures the raw
unknown/special token rate that recognition.json cannot retain.
Usage: ta_unk_probe.py CTC_DIR MANIFEST.jsonl OUT.json
"""
import json, sys
from pathlib import Path

ctc_dir, manifest, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
vocab = json.loads((ctc_dir / "vocab.json").read_text(encoding="utf-8"))
id_to_token = {int(v): k for k, v in vocab.items()}
blank = int(vocab["<pad>"])
model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).to("cpu").eval()
import soundfile as sf
from scipy.signal import resample_poly

rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
tot_events = tot_unk = tot_special = tot_frames = 0
per_file = []
for r in rows:
    x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype("float32")
    if x.size < 400:
        per_file.append({"filename": r["filename"], "too_short": True}); continue
    with torch.no_grad():
        inp = extractor(x, sampling_rate=16000, return_tensors="pt").input_values.to("cpu")
        ids = model(inp).logits[0].argmax(-1).tolist()
    events = unk = special = 0
    prev = blank
    for i in ids:
        if i != prev and i != blank:
            events += 1
            tok = id_to_token[i]
            if tok == "<unk>":
                unk += 1
            elif tok.startswith("<") or tok == "|":
                special += 1
        prev = i
    tot_events += events; tot_unk += unk; tot_special += special; tot_frames += len(ids)
    per_file.append({"filename": r["filename"], "events_nonblank_collapsed": events,
                     "unk_events": unk, "special_events": special, "frames": len(ids)})
out = {"diagnostic_only": True, "ctc_model_dir": str(ctc_dir), "manifest": str(manifest),
       "n": len(rows), "events_nonblank_collapsed_total": tot_events,
       "unk_events_total": tot_unk, "special_events_total": tot_special,
       "frames_total": tot_frames,
       "unk_rate_per_nonblank_event": tot_unk/tot_events if tot_events else None,
       "special_rate_per_nonblank_event": tot_special/tot_events if tot_events else None,
       "unk_rate_per_frame": tot_unk/tot_frames if tot_frames else None,
       "files_with_any_unk_event": sum(1 for f in per_file if f.get("unk_events", 0) > 0),
       "per_file": per_file}
out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({k: out[k] for k in ("n","events_nonblank_collapsed_total","unk_events_total","special_events_total","unk_rate_per_nonblank_event","files_with_any_unk_event")}))
