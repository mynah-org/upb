#!/usr/bin/env python3
"""Calibrate English /ɪ/ vs /iː/ on DoReCo and Mimi reconstruction."""
from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import sys
sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.modules.stateful_module import init_states  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_quantity"
OUT = ROOT / "artifacts/phase5_doreco_quantity"
SR = 24000


def dprime(a: list[float], b: list[float]) -> float:
    va = statistics.variance(a); vb = statistics.variance(b)
    return (statistics.mean(a) - statistics.mean(b)) / math.sqrt((va + vb) / 2)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (DATA / "metadata.jsonl").read_text().splitlines()]
    targets = []
    for row in rows:
        for target in row["targets"]:
            targets.append({**row, "target": target})
    # Balanced, speaker-stratified audit; all selected boundaries remain from
    # DoReCo, and the remainder is retained in metadata for later expansion.
    selected = []
    for speaker in ("kent02", "kent03"):
        for typ in ("short", "long"):
            pool = [t for t in targets if t["speaker"] == speaker and t["target"]["type"] == typ]
            selected.extend(pool[:60])
    os.chdir(MODEL_DIR)
    model = TTSModel.load_model(config="model.yaml").to("cuda").eval()
    model.mimi.eval()
    records = []
    with torch.no_grad():
        for idx, item in enumerate(selected):
            source, sr = sf.read(item["audio"], dtype="float32")
            if source.ndim == 2: source = source.mean(axis=1)
            lo = max(0, int(item["target"]["start_s"] * sr)); hi = min(len(source), int(item["target"]["end_s"] * sr))
            seg = source[lo:hi].astype(np.float64)
            x = torch.from_numpy(source.astype(np.float32))[None, None].cuda()
            latent = model.mimi.encode_to_latent(x).float()
            steps = int(model.mimi.encoder_frame_rate / model.mimi.frame_rate)
            state = init_states(model.mimi, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
            restored = model.mimi.decode_from_latent(latent, state).detach().float().cpu().numpy().reshape(-1)[: len(source)]
            recon = restored[lo:min(hi, len(restored))].astype(np.float64)
            n = min(len(seg), len(recon)); seg = seg[:n]; recon = recon[:n]
            err = seg - recon
            snr = 10 * np.log10((np.sum(seg * seg) + 1e-12) / (np.sum(err * err) + 1e-12))
            corr = float(np.corrcoef(seg, recon)[0, 1]) if n > 1 and np.std(seg) > 1e-8 and np.std(recon) > 1e-8 else 0.0
            records.append({"speaker": item["speaker"], "type": item["target"]["type"], "phone": item["target"]["ipa"], "duration_s": item["target"]["duration_s"], "source_segment_samples": n, "codec_snr_db": float(snr), "codec_corr": corr, "file_id": item["file_id"], "example_id": item["id"]})
    short = [r["duration_s"] for r in records if r["type"] == "short"]
    long = [r["duration_s"] for r in records if r["type"] == "long"]
    summary = {"status": "COMPLETE", "selected_targets": len(records), "speakers": sorted({r["speaker"] for r in records}), "short_n": len(short), "long_n": len(long), "short_mean_s": statistics.mean(short), "long_mean_s": statistics.mean(long), "short_median_s": statistics.median(short), "long_median_s": statistics.median(long), "duration_dprime": dprime(short, long), "codec_snr_mean_db": statistics.mean(r["codec_snr_db"] for r in records), "codec_corr_mean": statistics.mean(r["codec_corr"] for r in records), "codec_snr_by_type": {k: statistics.mean(r["codec_snr_db"] for r in records if r["type"] == k) for k in ("short", "long")}, "interpretation": "DoReCo phone boundaries are the calibration reference; Mimi metrics are paired reconstruction diagnostics, not a synthetic phone detector", "records": records}
    (OUT / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
