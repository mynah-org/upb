"""Mimi roundtrip for ES pool rows: wav -> encode_to_latent -> decode -> wav.

Produces the COMPLETE_MIMI_RT battery leg inputs (codec-domain-matched
real speech). usage: es_mimi_rt.py POCKET_ROOT MODEL_YAML POOL_JSONL OUT_DIR
Writes OUT_DIR/<filename>.wav per ES row + OUT_DIR/manifest.jsonl (rows as-is).
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

pocket_root, model_yaml, pool_path, out_dir = sys.argv[1:5]
sys.path.insert(0, pocket_root)

from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from pocket_tts.models.tts_model import TTSModel  # noqa: E402
from pocket_tts.modules.stateful_module import init_states  # noqa: E402

os.makedirs(out_dir, exist_ok=True)
tts = TTSModel.load_model(config=model_yaml)
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = tts.to(device).eval()
pool_dir = os.path.dirname(os.path.abspath(pool_path))
rows, seen = [], set()
for line in open(pool_path):
    r = json.loads(line)
    if r.get("language") != "es" or not r.get("filename") or r["filename"] in seen:
        continue
    seen.add(r["filename"])
    rows.append(r)
n_ok = n_skip = 0
with open(os.path.join(out_dir, "manifest.jsonl"), "w") as mf:
    for r in rows:
        mf.write(json.dumps(r) + "\n")
        p = str(r.get("audio") or "")
        wav = p if os.path.isabs(p) and os.path.exists(p) else os.path.join(pool_dir, p)
        if not os.path.exists(wav):
            n_skip += 1
            continue
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        t = torch.from_numpy(np.ascontiguousarray(x.T.copy()))
        wav_t = convert_audio(t.mean(0, keepdim=True) if t.dim() == 2 else t[None], sr, tts.sample_rate, 1)
        with torch.no_grad():
            latent = tts.mimi.encode_to_latent(wav_t[None].to(device).float())
            state = init_states(tts.mimi, batch_size=1, sequence_length=10000)
            audio = tts.mimi.decode_from_latent(latent, state)
        y = audio[0, 0].detach().cpu().numpy().astype(np.float32)
        sf.write(os.path.join(out_dir, str(r["filename"]) + ".wav"), y, tts.sample_rate)
        n_ok += 1
print(json.dumps({"rows": len(rows), "written": n_ok, "skipped_missing": n_skip,
                  "sample_rate": tts.sample_rate, "device": device}))
