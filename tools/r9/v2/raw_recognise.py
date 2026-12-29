#!/usr/bin/env python3
"""Recogniser output as the recogniser's own phone tokens (no re-segmentation), for STIT's phonetics module.

`score_recognition.py` re-segments the decoded string with the campaign's phone splitter: affricates become two
phones and the length mark its own token, so STIT's feature predicates (length, affricate, ...) cannot fire on
its lists. This keeps the vocabulary tokens of the same recogniser with the same greedy CTC decoding, and the
expected IPA as a string, so `stit.phonetics.segment` segments both sides its own way.

usage: [DEVICE=cpu] raw_recognise.py OUT.jsonl CTC_MODEL_DIR (--manifest M [M ...] | --eval-dir EVAL_DIR)
  --manifest: real recordings (rows: filename, audio, ipa, language)         -> key = filename
  --eval-dir: generations of one readout (recognition_input.json `records`) -> key = condition|filename|seed
"""
import json
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

out, ctc, mode, rest = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")
device = os.environ.get("DEVICE", "cuda")
extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
id_to_token, blank = {int(v): k for k, v in vocab.items()}, int(vocab["<pad>"])
model = Wav2Vec2ForCTC.from_pretrained(ctc).to(device).eval()


def tokens(path: Path) -> list:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype("float32")
    if x.size < 400:
        return []
    with torch.no_grad():
        ids = model(extractor(x, sampling_rate=16000, return_tensors="pt").input_values.to(device)).logits[0].argmax(-1).tolist()
    res, prev = [], blank
    for i in ids:
        if i != prev and i != blank:
            t = id_to_token[i]
            if not t.startswith("<") and t != "|":
                res.append(t)
        prev = i
    return res


todo = []
if mode == "--manifest":
    seen = set()
    for m in rest:
        for line in Path(m).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["filename"] not in seen:
                seen.add(r["filename"])
                todo.append({"key": r["filename"], "lang": r["language"], "ipa": r["ipa"], "audio": r["audio"], "source": Path(m).name})
elif mode == "--eval-dir":
    for r in json.loads((Path(rest[0]) / "recognition_input.json").read_text())["records"]:
        todo.append({"key": f"{r['condition']}|{r['filename']}|{r['seed']}", "lang": r["language"], "ipa": r["ipa"], "audio": r["file"]})
else:
    raise SystemExit("mode must be --manifest or --eval-dir")
tmp = out.with_suffix(".tmp")
out.parent.mkdir(parents=True, exist_ok=True)
with tmp.open("w", encoding="utf-8") as f:
    for r in todo:
        audio = Path(r.pop("audio"))
        if not audio.is_file():
            raise SystemExit(f"missing audio {audio}")
        r["hyp"] = tokens(audio)
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
tmp.rename(out)
print(json.dumps({"status": "COMPLETE", "rows": len(todo), "inventory": len(vocab), "out": str(out)}))
