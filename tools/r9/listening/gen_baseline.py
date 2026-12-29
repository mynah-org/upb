#!/usr/bin/env python3
"""Historical baseline for the listening pack: the released Mixed23 backbone reading the same IPA through its own
tokenizer, with the SAME prompt recordings and seed as an evaluator run (prompts are read from that run's
eval_manifest.jsonl). GPU, generation only. usage: gen_baseline.py MODEL_DIR EVAL_GEN_DIR ROWS.json OUT_DIR [SEED] [CFG]"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts")]
from hybrid.tts.phonemes import batch as serving  # noqa: E402

model, gen, rows_p, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 11
cfg = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
want = {r["filename"] for r in json.loads(rows_p.read_text(encoding="utf-8"))}
man = {r["filename"]: r for r in map(json.loads, (gen / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines()) if r["filename"] in want}
(out / "wav").mkdir(parents=True, exist_ok=True)
tts = serving.PhonemeBatchTTS.load(model, device="cuda", temp=0.3, cfg=cfg, eos_threshold=-1.0, eos_countdown=1, n_steps=1,
                                   max_frames=240, voice_sec=5.0)
records = []
for name in sorted(man):
    r = man[name]
    w = tts.generate([(r["ipa"], tts.voice_latents(r["prompt_audio"]))], seed=seed)[0]
    rel = f"wav/mixed23_cfg{cfg:g}__{name}__s{seed}.wav"
    sf.write(out / rel, np.asarray(w, dtype="float32"), tts.sr)
    records.append({"condition": f"mixed23_cfg{cfg:g}", "filename": name, "language": r["language"], "seed": seed,
                    "wav_file": rel, "ipa": r["ipa"], "prompt_audio": r["prompt_audio"], "duration_s": len(w) / tts.sr})
(out / "results.json").write_text(json.dumps({"status": "COMPLETE", "model": str(model), "info": tts.info, "records": records},
                                             ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({"status": "COMPLETE", "records": len(records)}))
