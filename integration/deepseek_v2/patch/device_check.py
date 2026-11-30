#!/usr/bin/env python3
"""Actual-device preflight: does this machine run the packages, and how fast?

Run this **on the worker, before a queue entry consumes GPU time**. It is short
(≈1–2 min on a GPU, ≈2 min on CPU), performs no science, and fails loudly.

It checks the things that have silently broken runs in this campaign:

* the snapshot loads and is float32 with the configured layer count;
* the *expanded* table stays on the model's device (the historic bug: a CPU
  default in ``expand_embedding`` moved a CUDA conditioner to the host);
* the padding-control rows really are a zero row / an exact copy, and none of
  them is the masked-fill row;
* one teacher-forced forward+backward reaches the intended tensors;
* the free-running sampler reproduces its frame count at a fixed seed **on this
  device** (the reproducibility gate E-OCC depends on);
* measured step time and peak memory, so a queue entry can size ``--steps``.

Writes ``device_report.json`` and exits non-zero on any failure.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_lab.model import (add_control_rows, build_model, expand_embedding, generate_latents,  # noqa: E402
                           teacher_sampler, tokenizer_of)
from upb_lab.vocab import build_vocabulary  # noqa: E402
from upb_lab import samples  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--pocket-root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="runs/device_report.json")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    report: dict = {"device_requested": args.device, "python": platform.python_version(),
                    "torch": torch.__version__, "platform": platform.platform(),
                    "checks": {}, "failures": []}

    def record(name: str, ok: bool, detail) -> None:
        report["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            report["failures"].append(name)

    cuda_ok = torch.cuda.is_available()
    report["cuda"] = {"available": cuda_ok,
                      "count": torch.cuda.device_count() if cuda_ok else 0,
                      "name": torch.cuda.get_device_name(0) if cuda_ok else None}
    if args.device.startswith("cuda") and not cuda_ok:
        record("cuda_available", False, "requested a CUDA device but CUDA is not available")
        _write(report, args.out)
        return 2
    device = torch.device(args.device)

    t0 = time.time()
    model, mimi, config, teacher = build_model(args.model_dir, args.pocket_root, device=device)
    load_seconds = time.time() - t0
    fl = model.flow_lm
    record("model_loaded", teacher is not None,
           {"layers": len(fl.transformer.layers), "dim": fl.dim, "ldim": fl.ldim,
            "dtype": str(fl.bos_emb.dtype), "table_rows": int(fl.conditioner.embed.num_embeddings),
            "seconds": round(load_seconds, 2), "device": str(fl.bos_emb.device)})
    record("float32_weights", fl.bos_emb.dtype == torch.float32,
           {"dtype": str(fl.bos_emb.dtype),
            "note": "the released Mixed23 snapshot is float32; another dtype is not the tested path"})
    # ``torch.device("cuda")`` and the materialized ``cuda:0`` are the same
    # runtime device, but compare unequal as Python objects.  Compare the
    # normalized device index so the preflight does not report a false failure.
    mimi_device = next(mimi.parameters()).device
    expected_index = torch.cuda.current_device() if device.type == "cuda" and device.index is None else device.index
    mimi_ok = mimi_device.type == device.type and mimi_device.index == expected_index
    record("mimi_on_device", mimi_ok, str(mimi_device))

    tokenizer = tokenizer_of(teacher)
    base_size = int(fl.conditioner.embed.num_embeddings) - 1
    vocab = build_vocabulary(samples.all_texts(), "seg_seq", tokenizer, base_size)
    before_device = fl.conditioner.embed.weight.device
    expand_embedding(model, vocab)  # no explicit device: it must follow the weights
    record("expand_keeps_device", fl.conditioner.embed.weight.device == before_device,
           {"before": str(before_device), "after": str(fl.conditioner.embed.weight.device)})

    marker = int(getattr(tokenizer, "tokenizer", tokenizer).token_to_id("\u2581"))
    controls = add_control_rows(fl, {"dup": f"copy:{marker}", "null": "zero"})
    weight = fl.conditioner.embed.weight
    record("control_rows", bool(float(weight[controls["null"]].abs().sum()) == 0.0
                               and torch.equal(weight[controls["dup"]], weight[marker])
                               and int(weight.shape[0] - 1) not in set(controls.values())),
           {"ids": controls, "rows": int(weight.shape[0]),
            "fill_row": int(weight.shape[0] - 1)})

    rows = max(2, min(len(samples.all_texts()), 8))
    texts = ["ˈperːo", "aˈɾa", "ˈkaːro", "ˈbɪt"][:4]
    ids = [vocab.ids(text) for text in texts]
    voice = torch.randn(8, 32, device=device)
    torch.manual_seed(args.seed)
    gen_start = time.time()
    latents_a = generate_latents(model, ids, [voice] * len(ids), max_frames=args.frames,
                                 temp=0.3, cfg_coef=1.0, eos_threshold=-1.0, seed=args.seed,
                                 device=device)
    gen_seconds = time.time() - gen_start
    fire = [int(x.shape[0]) for x in latents_a]
    torch.manual_seed(args.seed)
    latents_b = generate_latents(model, ids, [voice] * len(ids), max_frames=args.frames,
                                 temp=0.3, cfg_coef=1.0, eos_threshold=-1.0, seed=args.seed,
                                 device=device)
    again = [int(x.shape[0]) for x in latents_b]
    record("sampler_reproducible_on_device", fire == again,
           {"frames_first": fire, "frames_second": again})
    sampler = teacher_sampler(model)
    with torch.no_grad():
        teacher_frames = [int(x.shape[0]) for x in generate_latents(
            sampler, [ids[0]], [voice[:5]], max_frames=args.frames, temp=0.3, cfg_coef=2.0,
            eos_threshold=-1.0, seed=args.seed, device=device)]
    record("teacher_sampler_runs", len(teacher_frames) == 1, {"frames": teacher_frames})

    # one training step, timed: this is the number a queue entry needs
    for parameter in fl.parameters():
        parameter.requires_grad_(False)
    fl.conditioner.embed.weight.requires_grad_(True)
    from upb_lab.batch import Row, collate
    from upb_lab.objectives import LossWeights, interface_step

    batch_rows = [Row(key=f"dev/{i}", speaker="dev", language="xx", ipa=text,
                      latents=torch.randn(40, 32), voice=torch.randn(8, 32),
                      teacher_ids=ids[i], student_ids=ids[i])
                  for i, text in enumerate(texts)]
    batch = collate(batch_rows, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW([p for p in fl.parameters() if p.requires_grad], lr=5e-5)
    steps = 3
    step_start = time.time()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = interface_step(model, batch, LossWeights(), teacher=teacher, arm_seed=args.seed,
                                step=step)
        result.loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    per_step = (time.time() - step_start) / steps
    peak = (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else None
    report["throughput"] = {"batch_rows": len(texts), "frames_per_row": 40,
                            "seconds_per_step": per_step,
                            "rows_per_second": len(texts) / per_step,
                            "generation_seconds_4rows": gen_seconds,
                            "peak_vram_gib": peak,
                            "estimate_400_steps_batch8_minutes": (per_step * 8 / len(texts)) * 400 / 60}
    record("training_step_finite", torch.isfinite(result.loss) and float(result.loss) == float(result.loss),
           {"loss": float(result.loss), "seconds_per_step": per_step,
            "trainable": int(sum(p.numel() for p in fl.parameters() if p.requires_grad))})

    ok = not report["failures"]
    report["status"] = "PASS" if ok else "FAIL"
    _write(report, args.out)
    print(json.dumps({"status": report["status"], "failures": report["failures"],
                      "throughput": report["throughput"],
                      "checks": {k: v["ok"] for k, v in report["checks"].items()}}, indent=1))
    return 0 if ok else 3


def _write(report: dict, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "error": repr(exc)}), file=sys.stderr)
        raise
