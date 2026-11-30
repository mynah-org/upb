#!/usr/bin/env python3
"""Calibrate and audit an independent stop-voicing measurement.

Natural labels come from DoReCo phone annotations.  Generated target spans are
found only with a transcript-forced CTC alignment and therefore remain
diagnostic; a short span fails the locality gate rather than being promoted.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SR = 24_000
WINDOW_S = 0.024


def resolve_audio(reference: str, dataset_root: Path) -> Path:
    path = Path(reference)
    if path.is_file():
        return path
    parts = path.parts
    if "doreco_beja_quantity" in parts:
        candidate = dataset_root.joinpath(*parts[parts.index("doreco_beja_quantity") + 1 :])
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(reference)


def read_24k(path: Path) -> np.ndarray:
    wave, sample_rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sample_rate != SR:
        wave = resample_poly(wave, SR, sample_rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def stop_features(wave: np.ndarray, start_s: float, end_s: float) -> np.ndarray | None:
    center = 0.5 * (float(start_s) + float(end_s))
    half = WINDOW_S / 2
    lo = max(0, int(round((center - half) * SR)))
    hi = min(len(wave), max(lo + 32, int(round((center + half) * SR))))
    if hi - lo < 32:
        return None
    x = wave[lo:hi].astype("float64")
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    autocorr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    autocorr /= float(autocorr[0] + 1e-12)
    low_lag = max(1, int(0.002 * SR))
    high_lag = min(len(autocorr) - 1, int(0.015 * SR))
    periodicity = float(np.max(autocorr[low_lag : high_lag + 1])) if high_lag > low_lag else 0.0
    frequencies, power = welch(x, fs=SR, nperseg=min(256, len(x)), noverlap=0)
    total = float(np.trapezoid(power[(frequencies >= 100) & (frequencies <= 6000)], frequencies[(frequencies >= 100) & (frequencies <= 6000)]) + 1e-12)
    low = (frequencies >= 200) & (frequencies <= 1200)
    low_ratio = float(np.trapezoid(power[low], frequencies[low]) / total)
    return np.asarray([np.log(rms), periodicity, low_ratio], dtype="float32")


def forced_align(logits: torch.Tensor, token_ids: list[int], blank: int, frame_s: float) -> dict:
    logp = torch.log_softmax(logits, dim=-1)
    extended = [blank]
    for token_id in token_ids:
        extended.extend([token_id, blank])
    time_steps, _ = logp.shape
    states = len(extended)
    neg = -1e9
    dp = torch.full((time_steps, states), neg)
    back = torch.full((time_steps, states), -1, dtype=torch.long)
    dp[0, 0] = logp[0, extended[0]]
    dp[0, 1] = logp[0, extended[1]]
    for t in range(1, time_steps):
        for state in range(states):
            candidates = [(dp[t - 1, state], state)]
            if state:
                candidates.append((dp[t - 1, state - 1], state - 1))
            if state > 1 and extended[state] != blank and extended[state] != extended[state - 2]:
                candidates.append((dp[t - 1, state - 2], state - 2))
            value, previous = max(candidates, key=lambda item: float(item[0]))
            dp[t, state] = value + logp[t, extended[state]]
            back[t, state] = previous
    end = max((states - 1, states - 2), key=lambda state: float(dp[-1, state]))
    path = []
    state = end
    for t in range(time_steps - 1, -1, -1):
        path.append(state)
        state = int(back[t, state]) if t else 0
    path.reverse()
    spans = []
    for index, _ in enumerate(token_ids):
        occupied = [t for t, value in enumerate(path) if value == 2 * index + 1]
        if not occupied:
            return {"status": "INVALID", "reason": "missing_phone"}
        spans.append({"start_s": min(occupied) * frame_s, "end_s": (max(occupied) + 1) * frame_s, "frames": len(occupied)})
    return {"status": "OK", "spans": spans, "score": float(dp[-1, end] / time_steps)}


def fit_calibration(rows: list[dict], dataset_root: Path, pocket_config: Path | None) -> tuple[dict, object, list[dict]]:
    by_variant: dict[str, dict[str, list[tuple[np.ndarray, int]]]] = {"real": defaultdict(list)}
    if pocket_config:
        by_variant["codec"] = defaultdict(list)
    failures = []
    mimi = None
    if pocket_config:
        pocket_root = os.environ.get("UPB_POCKET")
        if pocket_root:
            import sys
            sys.path.insert(0, pocket_root)
        from pocket_tts import TTSModel
        from pocket_tts.modules.stateful_module import init_states
        config = pocket_config.expanduser().absolute()
        previous_cwd = Path.cwd()
        os.chdir(config.parent)
        try:
            tts = TTSModel.load_model(config=str(config)).eval()
        finally:
            os.chdir(previous_cwd)
        mimi = (tts.mimi.eval(), init_states)

    for row in rows:
        try:
            wave = read_24k(resolve_audio(row["audio"], dataset_root))
            variants = [("real", wave)]
            if mimi:
                mimi_model, init_states = mimi
                with torch.no_grad():
                    latent = mimi_model.encode_to_latent(torch.from_numpy(wave)[None, None]).float()
                    steps = int(mimi_model.encoder_frame_rate / mimi_model.frame_rate)
                    state = init_states(mimi_model, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
                    restored = mimi_model.decode_from_latent(latent, state).detach().cpu().numpy().reshape(-1)
                variants.append(("codec", restored[: len(wave)]))
            for variant, variant_wave in variants:
                for phone in row.get("phones", []):
                    if phone.get("ipa") not in ("t", "d"):
                        continue
                    feature = stop_features(variant_wave, phone["start_s"], phone["end_s"])
                    if feature is not None:
                        by_variant[variant][row["speaker"]].append((feature, int(phone["ipa"] == "d")))
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    calibration = {}
    for variant, speakers in by_variant.items():
        speaker_result = {}
        all_x = np.concatenate([[item[0] for item in values] for values in speakers.values()])
        all_y = np.concatenate([[item[1] for item in values] for values in speakers.values()])
        for train_speaker in sorted(speakers):
            train = speakers[train_speaker]
            test = [item for speaker, values in speakers.items() if speaker != train_speaker for item in values]
            train_x = np.stack([item[0] for item in train])
            train_y = np.asarray([item[1] for item in train])
            test_x = np.stack([item[0] for item in test])
            test_y = np.asarray([item[1] for item in test])
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(train_x, train_y)
            speaker_result[f"train_{train_speaker}"] = {
                "records": int(len(test_y)),
                "test_positive": int(test_y.sum()),
                "log_energy_auc": float(roc_auc_score(test_y, test_x[:, 0])),
                "periodicity_auc": float(roc_auc_score(test_y, test_x[:, 1])),
                "low_frequency_ratio_auc": float(roc_auc_score(test_y, test_x[:, 2])),
                "combined_auc": float(roc_auc_score(test_y, model.predict_proba(test_x)[:, 1])),
            }
        calibration[variant] = speaker_result

    all_train = [item for values in by_variant["real"].values() for item in values]
    if "codec" in by_variant:
        all_train += [item for values in by_variant["codec"].values() for item in values]
    final_x = np.stack([item[0] for item in all_train])
    final_y = np.asarray([item[1] for item in all_train])
    final_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(final_x, final_y)
    return calibration, final_model, failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--generated-manifest", type=Path, required=True)
    parser.add_argument("--generated-wav-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pocket-config", type=Path)
    args = parser.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    calibration, final_model, failures = fit_calibration(rows, args.dataset_root, args.pocket_config)

    ctc_dir = args.ctc_model_dir
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = json.loads((ctc_dir / "vocab.json").read_text())
    token_to_id = {token: int(value) for token, value in vocab.items()}
    frame_s = float(ctc_model.config.inputs_to_logits_ratio) / 16_000
    manifest = json.loads(args.generated_manifest.read_text())
    records = []
    for item in manifest["records"]:
        try:
            path = args.generated_wav_root / item["file"]
            wave, sample_rate = sf.read(path, dtype="float32")
            if wave.ndim == 2:
                wave = wave.mean(axis=1)
            if sample_rate != 16_000:
                wave = resample_poly(wave, 16_000, sample_rate).astype("float32")
            with torch.no_grad():
                logits = ctc_model(extractor(wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
            context = item["context"]
            alignment = forced_align(logits, [token_to_id[context], token_to_id[item["target"]], token_to_id[context]], token_to_id["<pad>"], frame_s)
            result = {"voice": item["voice"], "context": context, "target": item["target"], "seed": item["seed"], "file": item["file"], "duration_s": item["audio"]["duration_s"], "alignment": alignment}
            if alignment["status"] == "OK":
                spans = alignment["spans"]
                result["target_feature"] = stop_features(read_24k(path), spans[1]["start_s"], spans[1]["end_s"]).tolist()
                result["voicing_score"] = float(final_model.predict_proba(np.asarray([result["target_feature"]], dtype="float32"))[0, 1])
                result["neighbor_score"] = [float(final_model.predict_proba(np.asarray([stop_features(read_24k(path), span["start_s"], span["end_s"])], dtype="float32"))[0, 1]) for span in (spans[0], spans[2])]
            records.append(result)
        except Exception as exc:
            records.append({"voice": item.get("voice"), "context": item.get("context"), "target": item.get("target"), "seed": item.get("seed"), "file": item.get("file"), "error": f"{type(exc).__name__}: {exc}"})

    grouped = defaultdict(dict)
    for row in records:
        if "voicing_score" in row:
            grouped[(row["voice"], row["context"], row["seed"])][row["target"]] = row
    pairs = [value for value in grouped.values() if set(value) == {"t", "d"}]
    deltas = [pair["d"]["voicing_score"] - pair["t"]["voicing_score"] for pair in pairs]
    spans = [row["alignment"]["spans"][1]["frames"] for row in records if row.get("alignment", {}).get("status") == "OK"]
    result = {
        "status": "DIAGNOSTIC_ENDPOINT",
        "experiment": "stop_voicing_endpoint_audit",
        "calibration": calibration,
        "calibration_failures": failures,
        "ctc_model_snapshot": ctc_dir.name,
        "ctc_frame_s": frame_s,
        "generated_manifest": str(args.generated_manifest),
        "generated_records": records,
        "generated_summary": {
            "pairs": len(pairs),
            "valid_alignments": len(spans),
            "target_one_frame_fraction": float(np.mean(np.asarray(spans) <= 1)) if spans else None,
            "d_voicing_score_minus_t_median": float(np.median(deltas)) if deltas else None,
            "d_voicing_score_minus_t_positive_fraction": float(np.mean(np.asarray(deltas) > 0)) if deltas else None,
            "duration_d_minus_t_median_s": float(np.median([pair["d"]["duration_s"] - pair["t"]["duration_s"] for pair in pairs])) if pairs else None,
        },
        "interpretation": "Natural/codec stop-voicing calibration is independent of the generator. Generated scores use transcript-forced CTC spans for localization and remain diagnostic; one-frame spans fail the local phonetic promotion gate.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "calibration_failures": len(failures), "generated": len(records), "summary": result["generated_summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
