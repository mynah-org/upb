#!/usr/bin/env python3
"""Direct-IPA Mixed23 baseline on the existing Spanish/Italian microcorpus.

This is an inference/reference collection, not a phonetic promotion test:
FLEURS rows have transcript-derived IPA but no phone boundaries. Every attempt
and failure is retained, together with the native reference metadata.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import scipy.io.wavfile
import torch

from pocket_tts import TTSModel

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
MODEL = Path(os.environ.get("UPB_MODEL_DIR", str(ROOT / "hf_v3")))
DATA = ROOT / "datasets/microcorpus/selection.json"
OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "artifacts/dual_dgx_microcorpus_baseline")))
VOICE = ROOT / "voices/alba-mackenna/casual.wav"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(DATA.read_text())["rows"]
    selected = []
    for language, predicate in (("es", lambda r: r.get("n_r", 0) > 0 or r.get("n_tap", 0) > 0), ("it", lambda r: "ː" in r.get("ipa", ""))):
        pool = [r for r in rows if r["language"] == language and predicate(r)]
        selected.extend(pool[:10])
    os.chdir(MODEL)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    state = model.get_state_for_audio_prompt(str(VOICE))
    records = []
    for idx, row in enumerate(selected):
        real_path = Path(str(row["audio"]).replace("/root/upb-remote", str(ROOT)))
        for seed in (11, 29):
            rec = {"index": idx, "language": row["language"], "speaker": row["speaker"], "filename": row["filename"], "ipa": row["ipa"], "transcript": row["transcript_original"], "kind": row["kind"], "real_audio": str(real_path), "real_duration_s": row["samples"] / 16000, "seed": seed}
            out = OUT / f"{idx:03d}_{row['language']}_{seed}.wav"
            try:
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                started = time.time()
                audio = model.generate_audio(state, row["ipa"], frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
                scipy.io.wavfile.write(str(out), model.sample_rate, audio.numpy())
                rec.update({"status": "OK", "synthetic_audio": str(out), "synthetic_duration_s": audio.numel() / model.sample_rate, "elapsed_s": time.time() - started})
            except Exception as exc:
                rec.update({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)})
            records.append(rec)
    (OUT / "results.json").write_text(json.dumps({"status": "COMPLETE", "selected_items": len(selected), "attempts": len(records), "model_sha256": sha256(MODEL / "model.safetensors"), "tokenizer_sha256": sha256(MODEL / "tokenizer.json"), "voice_sha256": sha256(VOICE), "records": records, "interpretation": "Matched direct-IPA Spanish/Italian reference collection; no phone boundaries and no phonetic correctness claim."}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"selected": len(selected), "attempts": len(records), "ok": sum(r["status"] == "OK" for r in records)}, indent=2))


if __name__ == "__main__":
    main()
