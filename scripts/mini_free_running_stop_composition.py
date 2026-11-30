#!/usr/bin/env python3
"""Remove oracle phone timing from the decoded miniature composition probe.

The duration model uses only training phone sequences and speaker IDs. At test
time, predicted durations create the acoustic timeline; no annotated phone
boundaries or total utterance duration are supplied to the decoder. The saved
atomic/factorized latent models are then compared on matched target/control
decoded audio. This remains a miniature lab, not Pocket free-running inference.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from mini_decoded_stop_composition import (  # noqa: E402
    MiniNet,
    STOPS,
    as_batch,
    decode,
    fit_evaluator,
    read_audio,
    resolve_audio,
    sha256,
    stop_features,
    timeline,
)


class DurationNet(nn.Module):
    def __init__(self, atom_count: int, speaker_count: int):
        super().__init__()
        self.atom = nn.Embedding(atom_count, 32)
        self.speaker = nn.Embedding(speaker_count, 8)
        self.gru = nn.GRU(40, 96, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 1))

    def forward(self, atom: torch.Tensor, speaker: torch.Tensor) -> torch.Tensor:
        speaker_emb = self.speaker(speaker)[:, None, :].expand(-1, atom.shape[1], -1)
        hidden, _ = self.gru(torch.cat([self.atom(atom), speaker_emb], dim=-1))
        return self.head(hidden).squeeze(-1)


def make_phone_sequence(row: dict, atom_to_id: dict[str, int], holdout: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    unknown = 1
    symbols = [phone.get("ipa", "") for phone in row.get("phones", [])]
    atom = torch.tensor([atom_to_id.get(symbol, unknown) if symbol != holdout else unknown for symbol in symbols], dtype=torch.long)[None]
    speaker = torch.tensor([row["speaker_id"]], dtype=torch.long)
    durations = torch.tensor([max(0.005, float(phone["end_s"]) - float(phone["start_s"])) for phone in row.get("phones", [])], dtype=torch.float32)
    return atom, speaker, durations


def predicted_row(row: dict, durations: np.ndarray) -> dict:
    result = copy.deepcopy(row)
    cursor = 0.0
    for phone, duration in zip(result["phones"], durations):
        phone["start_s"] = float(cursor)
        cursor += float(max(0.005, duration))
        phone["end_s"] = float(cursor)
    result["predicted_duration_s"] = cursor
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--composition-artifact", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--holdout", choices=["d", "ɡ"], default="d")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--duration-seed", type=int, default=31)
    parser.add_argument("--duration-checkpoint", type=Path)
    parser.add_argument("--decode-limit", type=int, default=80)
    parser.add_argument("--expected-model-sha256")
    args = parser.parse_args()

    config = args.config.expanduser().absolute()
    model_hash = sha256(config.parent / "model.safetensors")
    if args.expected_model_sha256 and model_hash != args.expected_model_sha256:
        raise RuntimeError(f"model hash mismatch: {model_hash} != {args.expected_model_sha256}")
    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel

    old = Path.cwd()
    os.chdir(config.parent)
    try:
        tts = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(old)
    mimi = tts.mimi.eval()
    mean = tts.flow_lm.emb_mean.detach().cpu()
    std = tts.flow_lm.emb_std.detach().cpu()
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    speakers = sorted({row["speaker"] for row in rows})
    speaker_to_id = {speaker: index for index, speaker in enumerate(speakers)}
    symbols = sorted({phone.get("ipa", "") for row in rows for phone in row.get("phones", [])})
    atom_to_id = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    base_symbols = sorted({symbol for symbol in symbols if symbol not in STOPS} | {"STOP"})
    base_to_id = {symbol: index + 2 for index, symbol in enumerate(base_symbols)}
    atom_count, base_count = len(atom_to_id) + 2, len(base_to_id) + 2
    cached = torch.load(args.cache, map_location="cpu", weights_only=False)
    items_by_id = cached["items"]
    for row in rows:
        row["speaker_id"] = speaker_to_id[row["speaker"]]
    train_rows = [row for row in rows if row.get("split") == "train"]
    test_rows = [row for row in rows if row.get("split") == "test" and any(phone.get("ipa") == args.holdout for phone in row.get("phones", []))]
    if args.decode_limit and len(test_rows) > args.decode_limit:
        test_rows = test_rows[: args.decode_limit]

    torch.manual_seed(args.duration_seed)
    np.random.seed(args.duration_seed)
    duration_net = DurationNet(atom_count, len(speakers))
    optimizer = torch.optim.AdamW(duration_net.parameters(), lr=2e-3, weight_decay=1e-4)
    duration_log = []
    for step in range(1, args.steps + 1):
        row = train_rows[(step * 41) % len(train_rows)]
        atom, speaker, truth = make_phone_sequence(row, atom_to_id, args.holdout)
        prediction = duration_net(atom, speaker)[0]
        loss = (prediction - torch.log(truth)).pow(2).mean()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if step in (1, 100, 300, args.steps):
            duration_log.append({"step": step, "loss": float(loss.detach())})
    duration_net.eval()
    duration_checkpoint = args.duration_checkpoint or (args.out.parent / f"{args.out.stem}_duration.safetensors")
    duration_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({key: value.detach().cpu() for key, value in duration_net.state_dict().items()}, str(duration_checkpoint))

    duration_errors = []
    predicted_sequences = {}
    with torch.no_grad():
        for row in test_rows:
            atom, speaker, truth = make_phone_sequence(row, atom_to_id, args.holdout)
            prediction = torch.exp(duration_net(atom, speaker)[0]).clamp(0.005, 1.5).numpy()
            duration_errors.extend((prediction - truth.numpy()).tolist())
            predicted_sequences[row["id"]] = predicted_row(row, prediction)

    calibration, evaluator = fit_evaluator(rows, items_by_id, mimi, ("t", "d") if args.holdout == "d" else ("k", "ɡ"))
    artifact = json.loads(args.composition_artifact.read_text())
    results = {"status": "MINI_FREE_RUNNING_COMPOSITION", "holdout": args.holdout, "model_sha256": model_hash, "duration_seed": args.duration_seed, "duration_steps": args.steps, "duration_checkpoint": str(duration_checkpoint), "duration_checkpoint_sha256": sha256(duration_checkpoint), "duration_log": duration_log, "duration_mae_s": float(np.mean(np.abs(duration_errors))), "calibration": calibration, "models": {}, "started": time.time()}
    frame_rate = float(mimi.frame_rate)
    for model_name in ("atomic", "factorized"):
        factorized = model_name == "factorized"
        net = MiniNet(int(mean.numel()), atom_count, base_count, len(speakers), factorized)
        checkpoint = args.checkpoint_dir / f"{model_name}.safetensors"
        from safetensors.torch import load_file
        net.load_state_dict(load_file(str(checkpoint)))
        net.eval()
        pairs = []
        for row in test_rows:
            target_index = next(index for index, phone in enumerate(row["phones"]) if phone.get("ipa") == args.holdout)
            target_row = predicted_sequences[row["id"]]
            control_row = copy.deepcopy(target_row)
            control_symbol = "t" if args.holdout == "d" else "k"
            control_row["phones"][target_index]["ipa"] = control_symbol
            phone = target_row["phones"][target_index]
            scores = {}
            waves = {}
            for variant, variant_row in (("target", target_row), ("control", control_row)):
                features = timeline(variant_row, max(1, int(np.ceil(variant_row["predicted_duration_s"] * frame_rate))), base_to_id, atom_to_id, speaker_to_id, args.holdout, factorized and variant == "target", factorized, frame_rate)
                with torch.no_grad():
                    latent = net(as_batch(features, torch.device("cpu")))[0].cpu() * std + mean
                wave = decode(mimi, latent[None])
                waves[variant] = wave
                feature = stop_features(wave, phone["start_s"], phone["end_s"])
                scores[variant] = float(evaluator.predict_proba(feature[None])[0, 1]) if feature is not None else None
            if scores["target"] is not None and scores["control"] is not None:
                common = min(len(waves["target"]), len(waves["control"]))
                target_wave, control_wave = waves["target"][:common], waves["control"][:common]
                center = 0.5 * (phone["start_s"] + phone["end_s"])
                inside_lo = max(0, int((center - 0.012) * 24_000)); inside_hi = min(common, int((center + 0.012) * 24_000))
                outside_lo = max(0, int((center - 0.052) * 24_000)); outside_hi = min(common, int((center + 0.052) * 24_000))
                difference = np.abs(target_wave - control_wave)
                outside_mask = np.ones(common, dtype=bool); outside_mask[outside_lo:outside_hi] = False
                pairs.append({"id": row["id"], "target": args.holdout, "control": control_symbol, "predicted_duration_s": target_row["predicted_duration_s"], "target_score": scores["target"], "control_score": scores["control"], "score_delta": scores["target"] - scores["control"], "inside_wave_mae": float(difference[inside_lo:inside_hi].mean()) if inside_hi > inside_lo else None, "outside_wave_mae": float(difference[outside_mask].mean()) if outside_mask.any() else None})
        deltas = [item["score_delta"] for item in pairs]
        inside = [item["inside_wave_mae"] for item in pairs if item["inside_wave_mae"] is not None]
        outside = [item["outside_wave_mae"] for item in pairs if item["outside_wave_mae"] is not None]
        results["models"][model_name] = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "pairs": len(pairs), "target_minus_control_median": float(np.median(deltas)) if deltas else None, "target_minus_control_positive_fraction": float(np.mean(np.asarray(deltas) > 0)) if deltas else None, "inside_wave_mae_median": float(np.median(inside)) if inside else None, "outside_wave_mae_median": float(np.median(outside)) if outside else None, "pairs_detail": pairs}
    results["composition_artifact"] = str(args.composition_artifact)
    results["composition_seed"] = artifact.get("seed")
    results["elapsed_s"] = time.time() - results.pop("started")
    results["interpretation"] = "Phone spans were produced by a text-only duration predictor trained on training annotations; no test timing or oracle total duration was supplied. This is still a compact miniature decoder diagnostic, not Pocket free-running inference."
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": results["status"], "holdout": args.holdout, "duration_mae_s": results["duration_mae_s"], "models": {key: {field: value[field] for field in ("pairs", "target_minus_control_median", "target_minus_control_positive_fraction")} for key, value in results["models"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
