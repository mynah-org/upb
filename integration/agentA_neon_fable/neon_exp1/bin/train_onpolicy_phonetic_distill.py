#!/usr/bin/env python3
"""Part 1B — On-Policy Phonetic Distillation ("D1 for Phonetics") with Mergeable LoRA.

Trains ONE of four matched arms on top of immutable Mixed23 using mergeable rank-8 LoRA
on upper-mid transformer layers (default: layers 12..19, merged back into stock
`model.safetensors` at export -> ZERO extra serving parameters or FLOPs):

  1. `replay_only`            : real multilingual replay + E4 EOS + z-anchor (drift control)
  2. `random_rollout_control` : random non-capped rollouts + replay (self-distillation control)
  3. `selected_sft`           : acoustic-selected rollouts + divergence-weighted LSD + z-anchor + replay
  4. `flow_dpo`               : paired (chosen, rejected) Continuous Flow-DPO + z-anchor + replay

Every arm enforces:
  - Step-0 bitwise parity check (LoRA B=0 -> max |dz| == 0).
  - Exact gradient-path check (only LoRA A/B receive grads; frozen backbone & reference untouched).
  - E4 +1 terminal EOS supervision on every single batch row.
  - Independent same-speaker prompts on replay utterances (never same-clip, never truncated targets).
  - Fixed-seed dev evaluation before and after training.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import safetensors.torch
import soundfile as sf
import torch

from neon_upb.lora_merge import (
    LoRAConfig,
    export_lora_state,
    inject_lora,
    merge_and_unload_lora,
)
from neon_upb.onpolicy_losses import (
    build_localization_mask,
    continuous_flow_dpo_loss,
    make_e4_batch,
    weighted_sft_and_anchor_loss,
)

ARMS = ("replay_only", "random_rollout_control", "selected_sft", "flow_dpo")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def chdir(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--replay-train-manifest", type=Path, required=True)
    ap.add_argument("--replay-dev-manifest", type=Path, required=True)
    ap.add_argument("--pairs-jsonl", type=Path, default=None, help="selected_pairs.jsonl or random_control_pairs.jsonl")
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio prefix rewrite")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lora-layers", default="12,13,14,15,16,17,18,19")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--dpo-beta", type=float, default=2.0)
    ap.add_argument("--target-alpha", type=float, default=4.0)
    ap.add_argument("--w-anchor", type=float, default=1.0)
    ap.add_argument("--w-eos", type=float, default=0.1)
    ap.add_argument("--w-replay", type=float, default=1.0)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--prompt-seconds", type=float, default=5.0)
    ap.add_argument("--replay-limit", type=int, default=200)
    ap.add_argument("--dev-limit", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--eval-seed", type=int, default=424242)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--export-merged-model", action="store_true", default=True)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def load_replay_rows(path: Path, limit: int, path_map: list[tuple[str, str]], seed: int) -> tuple[list[dict], dict]:
    """Rows with an independent same-speaker prompt, then a seeded sample of ``limit`` of them.

    The prompt pool is the whole manifest and the sample is drawn by a stable hash of the filename:
    taking the first ``limit`` lines of a manifest that is grouped by language (the MLS manifests
    are) gives a single-language replay set, and restricting the prompt pool to those lines drops
    every speaker with one line in the prefix without saying so.
    """
    raw = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for old, new in path_map:
            if str(r["audio"]).startswith(old):
                r["audio"] = new + str(r["audio"])[len(old) :]
                break
        raw.append(r)
    by_spk: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in raw:
        by_spk[(r["language"], str(r["speaker"]))].append(r)
    out, no_prompt = [], 0
    for r in raw:
        mates = sorted(
            (m for m in by_spk[(r["language"], str(r["speaker"]))] if m["filename"] != r["filename"]),
            key=lambda m: m["filename"],
        )
        if not mates:
            no_prompt += 1  # strictly reject same-clip prompt fallback
            continue
        pick = mates[random.Random(f"{seed}:{r['filename']}").randrange(len(mates))]
        out.append({**r, "prompt_audio": pick["audio"], "prompt_filename": pick["filename"]})
    out.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['filename']}".encode()).hexdigest())
    if limit:
        out = out[:limit]
    langs: dict[str, int] = defaultdict(int)
    for r in out:
        langs[str(r["language"])] += 1
    audit = {"manifest_rows": len(raw), "dropped_no_same_speaker_prompt": no_prompt, "selected": len(out),
             "languages": dict(sorted(langs.items())),
             "speakers": len({(r["language"], str(r["speaker"])) for r in out})}
    return out, audit


def cache_replay(rows: list[dict], mimi, tokenizer, convert_audio, device: torch.device, max_s: float, prompt_s: float) -> tuple[list[dict], int]:
    cached = []
    dropped_long = 0
    for r in rows:
        info = sf.info(str(r["audio"]))
        if info.duration > max_s:
            dropped_long += 1  # drop overlong utterances; never truncate target audio
            continue
        x, sr = sf.read(str(r["audio"]), dtype="float32", always_2d=True)
        wav = convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1)
        px, psr = sf.read(str(r["prompt_audio"]), dtype="float32", always_2d=True)
        pwav = convert_audio(torch.from_numpy(px.T.copy()).mean(0, keepdim=True), psr, 24000, 1).clamp(-1, 1)
        pwav = pwav[..., : int(prompt_s * 24000)]
        with torch.no_grad():
            lat = mimi.encode_to_latent(wav[None].to(device)).float().cpu()[0]
            vlat = mimi.encode_to_latent(pwav[None].to(device)).float().cpu()[0]
        toks = torch.tensor(tokenizer.encode(r["ipa"]), dtype=torch.long)
        cached.append({"filename": r["filename"], "latents": lat, "voice": vlat, "tokens": toks, "loc_mask": None})
    return cached, dropped_long


def load_rollout_pairs(path: Path) -> list[tuple[dict, dict]]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        win_d = torch.load(row["win_latent_pt"], map_location="cpu", weights_only=False)
        lose_d = torch.load(row["lose_latent_pt"], map_location="cpu", weights_only=False)
        win_item = {
            "filename": f"win__{row['case_id']}__{row['voice']}",
            "latents": win_d["latents_raw"].float(),
            "voice": win_d["voice_latents"].float(),
            "tokens": win_d["pos_tokens"].long(),
            "loc_mask": build_localization_mask(win_d["z_diff_norm"], power=1.0),
        }
        lose_item = {
            "filename": f"lose__{row['case_id']}__{row['voice']}",
            "latents": lose_d["latents_raw"].float(),
            "voice": lose_d["voice_latents"].float(),
            # Notice: both win and lose are scored under the SAME requested pos_tokens!
            "tokens": win_d["pos_tokens"].long(),
            "loc_mask": build_localization_mask(lose_d["z_diff_norm"], power=1.0),
        }
        pairs.append((win_item, lose_item))
    return pairs


@torch.no_grad()
def eval_replay_dev(model, ref_fl, dev_items: list[dict], batch_size: int, device: torch.device, seed: int, w_eos: float, w_anchor: float) -> dict:
    cpu_st = torch.random.get_rng_state()
    cuda_st = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(seed)
    model.eval()
    totals = defaultdict(float)
    n = 0
    for i in range(0, len(dev_items), batch_size):
        chunk = dev_items[i : i + batch_size]
        b = make_e4_batch(chunk, device)
        with torch.enable_grad():
            _, m = weighted_sft_and_anchor_loss(model, ref_fl, b, target_alpha=0.0, w_eos=w_eos, w_anchor=w_anchor)
        for k, v in m.items():
            totals[k] += v * len(chunk)
        n += len(chunk)
    torch.random.set_rng_state(cpu_st)
    if cuda_st is not None:
        torch.cuda.set_rng_state_all(cuda_st)
    return {k: v / max(n, 1) for k, v in totals.items()}


def main() -> int:
    args = parse_args()
    if args.arm != "replay_only" and args.pairs_jsonl is None:
        raise SystemExit(f"--pairs-jsonl is required for arm={args.arm}")

    sys.path.insert(0, str(args.pocket_root))
    from pocket_tts.data.audio_utils import convert_audio
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models

    device = torch.device(args.device)
    path_map = [tuple(x.split("=", 1)) for x in args.path_map]
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model_sha = sha256(args.model_dir / "model.safetensors")
    tok_sha = sha256(args.model_dir / "tokenizer.json")
    with chdir(args.model_dir):
        targs = TrainArgs(
            model_config="model.yaml",
            start_from_pretrained=True,
            batch_size=args.batch_size,
            compile=False,
            flow_batch_multiplier=1,
            text_dropout=0.0,
            voice_dropout=0.0,
            flow=FlowArgs(type="lsd"),
            optim=OptimArgs(type="adamw", lr=args.lr, weight_decay=0.0),
            sample_sentences=[],
        )
        model, mimi, _ = build_models(targs)
    model, mimi = model.to(device).eval(), mimi.to(device).eval()
    ref_fl = copy.deepcopy(model.flow_lm).eval()
    for p in ref_fl.parameters():
        p.requires_grad_(False)

    lora_cfg = LoRAConfig(
        layers=tuple(sorted({int(x) for x in args.lora_layers.split(",") if x.strip()})),
        rank=args.lora_rank,
        alpha=args.lora_alpha,
    )
    trainable = inject_lora(model.flow_lm, lora_cfg)
    for p in model.flow.parameters():
        p.requires_grad_(False)

    # Data caching
    tok = model.flow_lm.conditioner.tokenizer
    tr_raw, tr_audit = load_replay_rows(args.replay_train_manifest, args.replay_limit, path_map, args.seed)
    dv_raw, dv_audit = load_replay_rows(args.replay_dev_manifest, args.dev_limit, path_map, args.seed + 1)
    if {(r["language"], str(r["speaker"])) for r in tr_raw} & {(r["language"], str(r["speaker"])) for r in dv_raw}:
        raise RuntimeError("replay train and dev manifests share speakers")
    replay_train, tr_audit["dropped_longer_than_max_seconds"] = cache_replay(
        tr_raw, mimi, tok, convert_audio, device, args.max_seconds, args.prompt_seconds)
    replay_dev, dv_audit["dropped_longer_than_max_seconds"] = cache_replay(
        dv_raw, mimi, tok, convert_audio, device, args.max_seconds, args.prompt_seconds)
    if len(replay_train) < args.batch_size or not replay_dev:
        raise RuntimeError(f"insufficient replay rows: train={len(replay_train)} dev={len(replay_dev)} "
                           f"audit_train={tr_audit} audit_dev={dv_audit}")

    pairs = load_rollout_pairs(args.pairs_jsonl) if args.pairs_jsonl else []
    if args.arm != "replay_only" and not pairs:
        raise RuntimeError(f"no rollout pairs loaded from {args.pairs_jsonl}")

    # Step-0 parity & gradient-path checks
    probe_b = make_e4_batch(replay_train[:2], device)
    with torch.no_grad():
        norm_p = (probe_b.latents - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        z0 = model.backbone_z(model.flow_lm, norm_p, probe_b.tokens, probe_b.voice, probe_b.voice_frames, False)
        zr = model.backbone_z(ref_fl, norm_p, probe_b.tokens, probe_b.voice, probe_b.voice_frames, False)
    parity_max = float((z0 - zr).abs().max().item())
    if parity_max > 1e-5:
        raise RuntimeError(f"step-0 LoRA parity failed: max |dz|={parity_max:.3e}")

    loss0, _ = weighted_sft_and_anchor_loss(model, ref_fl, probe_b, target_alpha=0.0, w_eos=args.w_eos, w_anchor=args.w_anchor)
    loss0.backward()
    no_grad = [n for n, p in model.flow_lm.named_parameters() if p.requires_grad and p.grad is None]
    leaked = [n for n, p in model.flow_lm.named_parameters() if not p.requires_grad and p.grad is not None]
    ref_leaked = [n for n, p in ref_fl.named_parameters() if p.grad is not None or p.requires_grad]
    if no_grad or leaked or ref_leaked:
        raise RuntimeError(f"gradient check failed: no_grad={no_grad[:3]} leaked={leaked[:3]} ref={ref_leaked[:3]}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    opt.zero_grad(set_to_none=True)

    before_dev = eval_replay_dev(model, ref_fl, replay_dev, args.batch_size, device, args.eval_seed, args.w_eos, args.w_anchor)
    total_steps = 2 if args.dry_run else args.steps
    logs = []
    started = time.time()

    for step in range(1, total_steps + 1):
        lr_now = args.lr * min(1.0, step / max(1, args.warmup))
        for g in opt.param_groups:
            g["lr"] = lr_now

        rep_items = rng.sample(replay_train, k=min(args.batch_size, len(replay_train)))
        rep_batch = make_e4_batch(rep_items, device)
        rep_loss, rep_m = weighted_sft_and_anchor_loss(
            model, ref_fl, rep_batch, target_alpha=0.0, w_flow=1.0, w_eos=args.w_eos, w_anchor=args.w_anchor
        )

        if args.arm == "replay_only":
            loss = rep_loss
            onp_m: dict[str, float] = {}
        elif args.arm in ("selected_sft", "random_rollout_control"):
            sel_pairs = [rng.choice(pairs) for _ in range(args.batch_size)]
            win_b = make_e4_batch([p[0] for p in sel_pairs], device)
            onp_loss, onp_m = weighted_sft_and_anchor_loss(
                model,
                ref_fl,
                win_b,
                target_alpha=args.target_alpha if args.arm == "selected_sft" else 0.0,
                w_flow=1.0,
                w_eos=args.w_eos,
                w_anchor=args.w_anchor,
            )
            loss = onp_loss + args.w_replay * rep_loss
        else:  # flow_dpo
            sel_pairs = [rng.choice(pairs) for _ in range(args.batch_size)]
            win_b = make_e4_batch([p[0] for p in sel_pairs], device)
            lose_b = make_e4_batch([p[1] for p in sel_pairs], device)
            onp_loss, onp_m = continuous_flow_dpo_loss(
                model,
                ref_fl,
                win_b,
                lose_b,
                beta=args.dpo_beta,
                target_alpha=args.target_alpha,
                w_eos=args.w_eos,
                w_anchor=args.w_anchor,
            )
            loss = onp_loss + args.w_replay * rep_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()

        if step == 1 or step % 25 == 0 or step == total_steps:
            logs.append({"step": step, "lr": lr_now, "grad_norm": grad_norm, "replay": rep_m, "onpolicy": onp_m})

    after_dev = eval_replay_dev(model, ref_fl, replay_dev, args.batch_size, device, args.eval_seed, args.w_eos, args.w_anchor)

    # Save compact LoRA delta (always) and merged stock Pocket safetensors (for zero-overhead serving)
    lora_path = args.out / "lora_delta.safetensors"
    safetensors.torch.save_file(export_lora_state(model.flow_lm), str(lora_path))
    merged_path = None
    merged_sha = None
    if args.export_merged_model and not args.dry_run:
        merge_and_unload_lora(model.flow_lm)
        full_state = {f"flow_lm.{k}": v.detach().cpu() for k, v in model.flow_lm.state_dict().items()}
        full_state.update({f"mimi.{k}": v.detach().cpu() for k, v in mimi.state_dict().items()})
        merged_path = args.out / "model_merged.safetensors"
        safetensors.torch.save_file(full_state, str(merged_path))
        merged_sha = sha256(merged_path)

    result = {
        "status": "DRY_RUN_OK" if args.dry_run else "COMPLETE",
        "experiment": "neon_exp1b_onpolicy_phonetic_distill",
        "arm": args.arm,
        "base_model_sha256": model_sha,
        "tokenizer_sha256": tok_sha,
        "lora_config": lora_cfg.to_json(),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "steps": total_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "replay_train_rows": len(replay_train),
        "replay_dev_rows": len(replay_dev),
        "replay_audit": {"train": tr_audit, "dev": dv_audit},
        "rollout_pairs": len(pairs),
        "step0_parity_max_abs": parity_max,
        "before_dev": before_dev,
        "after_dev": after_dev,
        "lora_checkpoint": str(lora_path),
        "lora_sha256": sha256(lora_path),
        "merged_checkpoint": str(merged_path) if merged_path else None,
        "merged_sha256": merged_sha,
        "elapsed_s": float(time.time() - started),
        "logs": logs,
    }
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "arm", "trainable_parameters", "before_dev", "after_dev")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
