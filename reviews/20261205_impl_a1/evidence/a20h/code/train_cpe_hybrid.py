#!/usr/bin/env python3
"""Train Contextual Non-Linear Factorized Phonetic Encoder (CPE) via Multi-Layer Subspace Distillation.

Supports 5 strictly matched arms sharing identical data, prompts, seeds, E4 EOS mask,
multi-layer subspace distillation targets, and evaluation protocol:
  1. linear_factorized            (Fable-style context-free linear baseline)
  2. contextual_factorized        (MLP + FiLM E_lang + 2-block ConvNeXt1d + norm-matched proj)
  3. contextual_no_lang           (identical CPE without FiLM E_lang)
  4. contextual_shuffled_features (identical CPE with deranged feature vectors — negative control)
  5. contextual_atomic_only       (atomic segment LUT + identical ConvNeXt1d — no features)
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

sys.path.insert(0, "/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder")  # A20H copy: the released package, unchanged
sys.path.insert(0, str(Path(__file__).resolve().parent))  # hybrid_cpe.py

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

from neon_cpe.distill import cpe_distillation_loss, make_cpe_batch, measure_text_attention_entropy
from neon_cpe.encoder import CPE_ARMS, ContextualPhoneticEncoder
from neon_cpe.phonetics import FEATURE_DIM, SegmenterConfig, apply_compositional_holdout
from hybrid_cpe import HybridCPE
HYBRID_ARMS = ("hybrid_pharyngeal", "hybrid_pharyngeal_perm")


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
    ap.add_argument("--arm", choices=CPE_ARMS + HYBRID_ARMS, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--dev-manifest", type=Path, required=True)
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix rewrite")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-segments", default="", help="comma-separated IPA segments held out from training, e.g. 'ɡ' or 'eː'")
    ap.add_argument("--stress-mode", choices=("attach", "separate"), default="attach")
    ap.add_argument("--sequential-modifiers", default="", help="optional comma-separated spacing modifiers e.g. 'ː,ʰ'")
    ap.add_argument("--d-enc", type=int, default=256)
    ap.add_argument("--lang-dropout", type=float, default=0.4)
    ap.add_argument("--train-layers", default="", help="optional comma-separated lower transformer layers to thaw, e.g. '0,1' (empty = 100% frozen backbone)")
    ap.add_argument("--distill-layers", default="4,12", help="comma-separated transformer layers for multi-layer subspace distillation")
    ap.add_argument("--w-z", type=float, default=1.0)
    ap.add_argument("--w-layers", type=float, default=0.5)
    ap.add_argument("--w-flow", type=float, default=0.25)
    ap.add_argument("--w-eos", type=float, default=0.1)
    ap.add_argument("--w-aux-probe", type=float, default=0.0, help="optional training-only mid-layer phonetic feature probe weight")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-cpe", type=float, default=5e-4)
    ap.add_argument("--lr-layers", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--prompt-seconds", type=float, default=5.0)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--dev-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--eval-seed", type=int, default=424242)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init-from", type=Path, default=None, help="encoder run dir to continue from (config and weights); default: new encoder")
    ap.add_argument("--guide-gamma", type=float, default=None, help="guidance distillation: target z = z0(text) + gamma * (z0(text) - z0(text with pair swapped)), z0 from the frozen --init-from encoder")
    ap.add_argument("--guide-pair", default="", help="POS,NEG symbols for the negative text, e.g. 'ɲ,n'")
    ap.add_argument("--w-guide", type=float, default=1.0)
    ap.add_argument("--guide-random", action="store_true", help="control: replace the contrast direction by a random direction of the same per-frame norm")
    ap.add_argument("--feature-version", type=int, default=1, help="2 = corrected parsing of ç, ᵻ, ᵑ, ᶢ (new encoders only)")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def read_manifest(path: Path, limit: int, path_map: list[tuple[str, str]]) -> list[dict]:
    rows = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["filename"] in seen:
            continue
        seen.add(r["filename"])
        for old, new in path_map:
            if str(r["audio"]).startswith(old):
                r["audio"] = new + str(r["audio"])[len(old) :]
                break
        rows.append(r)
        if limit and len(rows) >= limit:
            break
    return rows


def assign_independent_prompts(rows: list[dict], pool: list[dict], seed: int) -> tuple[list[dict], int]:
    by_spk: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in pool:
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    kept, dropped = [], 0
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):  # no speaker identity: the row's own recording is its prompt
            kept.append({**r, "prompt_filename": r["filename"]})
            continue
        mates = sorted(
            (m for m in by_spk[(str(r["language"]), str(r["speaker"]))] if m["filename"] != r["filename"]),
            key=lambda m: m["filename"],
        )
        if not mates:
            dropped += 1
            continue
        pick = mates[random.Random(f"{seed}:{r['filename']}").randrange(len(mates))]
        kept.append({**r, "prompt_audio": pick["audio"], "prompt_filename": pick["filename"]})
    return kept, dropped


def trim_edges(wav, sample_rate: int):
    """Trim leading/trailing silence when UPB_TRIM_SILENCE="lead_s,trail_s" is set (energy-based, 20 ms frames,
    threshold 5 % of the peak frame RMS). Unset: no change."""
    import os
    spec = os.environ.get("UPB_TRIM_SILENCE", "")
    if not spec:
        return wav
    lead, trail = (float(x) for x in spec.split(","))
    hop = int(0.02 * sample_rate)
    n = wav.shape[-1] // hop
    if n < 3:
        return wav
    e = wav[0, : n * hop].reshape(n, hop).square().mean(1).sqrt()
    act = (e > max(float(e.max()) * 0.05, 1e-4)).nonzero().flatten()
    if act.numel() == 0:
        return wav
    start = max(0, int(act[0]) * hop - int(lead * sample_rate))
    end = min(wav.shape[-1], (int(act[-1]) + 1) * hop + int(trail * sample_rate))
    return wav[..., start:end]


def cache_audio_rows(rows: list[dict], mimi, tokenizer, convert_audio, device: torch.device, max_s: float, prompt_s: float) -> tuple[list[dict], int]:
    out, dropped_long = [], 0
    for r in rows:
        info = sf.info(str(r["audio"]))
        if info.duration > max_s:
            dropped_long += 1
            continue
        x, sr = sf.read(str(r["audio"]), dtype="float32", always_2d=True)
        wav = trim_edges(convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1), 24000)
        px, psr = sf.read(str(r["prompt_audio"]), dtype="float32", always_2d=True)
        pwav = convert_audio(torch.from_numpy(px.T.copy()).mean(0, keepdim=True), psr, 24000, 1).clamp(-1, 1)
        pwav = pwav[..., : int(prompt_s * 24000)]
        with torch.no_grad():
            lat = mimi.encode_to_latent(wav[None].to(device)).float().cpu()[0]
            vlat = mimi.encode_to_latent(pwav[None].to(device)).float().cpu()[0]
        t_ids = torch.tensor(tokenizer.encode(r["ipa"]), dtype=torch.long)
        out.append({**r, "latents": lat, "voice": vlat, "teacher_tokens": t_ids})
    return out, dropped_long


def evaluate_group(
    model,
    teacher_fl,
    cpe: ContextualPhoneticEncoder,
    items: list[dict],
    batch_size: int,
    device: torch.device,
    eval_seed: int,
    distill_layers: tuple[int, ...],
    weights: dict[str, float],
    lang_mode: str = "true",
    all_languages: tuple[str, ...] = (),
) -> dict:
    if not items:
        return {}
    cpu_st = torch.random.get_rng_state()
    cuda_st = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(eval_seed)
    was_train = cpe.training
    cpe.eval()
    totals: dict[str, float] = defaultdict(float)
    n = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        b = make_cpe_batch(chunk, device)
        if lang_mode == "true":
            ov = None
        elif lang_mode == "null":
            ov = [None] * len(chunk)
        else:  # wrong language cyclic shift
            ov = []
            for lg in b.languages:
                others = [x for x in all_languages if x != lg]
                ov.append(others[0] if others else None)
        with torch.no_grad():  # evaluation needs no graph (it was built and discarded for every dev batch)
            _, m = cpe_distillation_loss(
                model,
                teacher_fl,
                cpe,
                b,
                distill_layers=distill_layers,
                w_z=weights["z"],
                w_layers=weights["layers"],
                w_flow=weights["flow"],
                w_eos=weights["eos"],
                override_languages=ov,
            )
        for k, v in m.items():
            totals[k] += v * len(chunk)
        n += len(chunk)
    # Also measure text-attention entropy on the first dev batch
    attn_stats = measure_text_attention_entropy(model.flow_lm, cpe, make_cpe_batch(items[: min(batch_size, len(items))], device))
    cpe.train(was_train)
    torch.random.set_rng_state(cpu_st)
    if cuda_st is not None:
        torch.cuda.set_rng_state_all(cuda_st)
    res = {k: v / max(n, 1) for k, v in totals.items()}
    res["rows"] = n
    res["attention"] = attn_stats
    return res


@torch.no_grad()
def wrong_text_reference(model, teacher_fl, items: list[dict], batch_size: int, device: torch.device) -> dict:
    """z-MSE of the frozen teacher reading ANOTHER row's transcript on the same audio and voice.

    Teacher-forced z is dominated by the audio history: a randomly initialised encoder already
    sits at z_mse ~0.025-0.03 on the real model. This reference is the scale on which any z_mse
    has to be read (ratio 1.0 = as wrong as the wrong sentence); absolute thresholds are not.
    """
    if len(items) < 2:
        return {}
    num = den = 0.0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        if len(chunk) < 2:
            continue
        b = make_cpe_batch(chunk, device)
        fl = model.flow_lm
        normalized = (b.latents - fl.emb_mean) / fl.emb_std
        right = model.backbone_z(teacher_fl, normalized, b.teacher_tokens, b.voice, b.voice_frames, False)
        rolled = b.teacher_tokens[1:] + b.teacher_tokens[:1]
        wrong = model.backbone_z(teacher_fl, normalized, rolled, b.voice, b.voice_frames, False)
        shifted = torch.cat([b.mask[:, :1], b.mask[:, :-1]], dim=1)
        num += float(((wrong - right).square().mean(dim=-1) * shifted).sum())
        den += float(shifted.sum())
    return {"z_mse_wrong_text": num / max(den, 1.0)}


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.pocket_root))
    from pocket_tts.data.audio_utils import convert_audio
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models

    device = torch.device(args.device)
    path_map = [tuple(x.split("=", 1)) for x in args.path_map]
    train_layers = sorted({int(x) for x in args.train_layers.split(",") if x.strip()})
    distill_layers = tuple(sorted({int(x) for x in args.distill_layers.split(",") if x.strip()}))
    seq_mods = tuple(x.strip() for x in args.sequential_modifiers.split(",") if x.strip())
    seg_cfg = SegmenterConfig(stress=args.stress_mode, sequential_modifiers=seq_mods, feature_version=args.feature_version)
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
            optim=OptimArgs(type="adamw", lr=args.lr_cpe, weight_decay=0.0),
            sample_sentences=[],
        )
        model, mimi, _ = build_models(targs)
    model, mimi = model.to(device).eval(), mimi.to(device).eval()
    fl = model.flow_lm
    teacher_fl = copy.deepcopy(fl).eval()
    for p in teacher_fl.parameters():
        p.requires_grad_(False)
    for p in model.parameters():
        p.requires_grad_(False)

    # Dynamically measure pretrained LUT median row norm (~32.0 on Mixed23)
    target_norm = float(fl.conditioner.embed.weight.detach().float().norm(dim=-1).median().item())

    # Data & optional compositional holdout
    tr_raw = read_manifest(args.train_manifest, args.train_limit, path_map)
    dv_raw = read_manifest(args.dev_manifest, args.dev_limit, path_map)
    if {r["filename"] for r in tr_raw} & {r["filename"] for r in dv_raw}:
        raise RuntimeError("train and dev manifests overlap")
    if {(str(r["language"]), str(r["speaker"])) for r in tr_raw} & {(str(r["language"]), str(r["speaker"])) for r in dv_raw}:
        raise RuntimeError("train and dev manifests share speakers: held-out rows would not be held-out speakers")
    tr_raw, drop_p_tr = assign_independent_prompts(tr_raw, tr_raw, args.seed)
    dv_raw, drop_p_dv = assign_independent_prompts(dv_raw, dv_raw, args.seed + 1)

    holdout_info = None
    eval_groups_raw = {"all": dv_raw}
    holdout_segs = {x.strip() for x in args.holdout_segments.split(",") if x.strip()}
    if holdout_segs:
        split = apply_compositional_holdout(tr_raw, dv_raw, holdout_segs, seg_cfg)
        tr_raw = split["train"]
        eval_groups_raw = {"seen": split["eval_seen"], "heldout": split["eval_heldout"]}
        holdout_info = {"targets": split["holdout_targets"], "removed_train_rows": split["removed_train_rows"]}

    tok = fl.conditioner.tokenizer
    train_items, drop_l_tr = cache_audio_rows(tr_raw, mimi, tok, convert_audio, device, args.max_seconds, args.prompt_seconds)
    eval_groups = {}
    drop_l_dv = 0
    for gname, grows in eval_groups_raw.items():
        cached_g, dl = cache_audio_rows(grows, mimi, tok, convert_audio, device, args.max_seconds, args.prompt_seconds)
        eval_groups[gname] = cached_g
        drop_l_dv += dl

    if len(train_items) < args.batch_size:
        raise RuntimeError(f"insufficient train rows: {len(train_items)}")

    if args.init_from is not None:  # continue an existing encoder: its configuration is kept unchanged
        from neon_cpe.encoder import CPEConfig
        init_cfg = CPEConfig.from_json(json.loads((args.init_from / "cpe_config.json").read_text(encoding="utf-8")))
        if args.arm in HYBRID_ARMS:  # A20H: hybrid built on the released factorised weights (+ zero-init lane)
            if init_cfg.arm != "contextual_factorized":
                raise RuntimeError(f"hybrid needs a contextual_factorized init, got {init_cfg.arm}")
            cpe = HybridCPE.from_base_export(init_cfg, safetensors.torch.load_file(str(args.init_from / "cpe_checkpoint.safetensors")),
                                             perm_train=(args.arm == "hybrid_pharyngeal_perm")).to(device)
        else:
          if init_cfg.arm != args.arm:
            raise RuntimeError(f"--init-from arm {init_cfg.arm} differs from --arm {args.arm}")
          cpe = ContextualPhoneticEncoder.from_export(
            init_cfg, safetensors.torch.load_file(str(args.init_from / "cpe_checkpoint.safetensors"))).to(device)
    else:
      cpe = ContextualPhoneticEncoder.build_for_corpus(
        args.arm,
        tr_raw,
        d_model=fl.dim,
        d_enc=args.d_enc,
        target_norm=target_norm,
        lang_dropout=args.lang_dropout,
        segmenter=seg_cfg,
        seed=args.seed,
      ).to(device)

    aux_probe = nn.Linear(fl.dim, FEATURE_DIM).to(device) if args.w_aux_probe > 0.0 else None

    cpe0 = None
    if args.guide_gamma is not None:
        if args.init_from is None or "," not in args.guide_pair:
            raise RuntimeError("--guide-gamma needs --init-from and --guide-pair POS,NEG")
        from neon_cpe.distill import assemble_sequence_with_prefix_embeddings, forward_backbone_with_captures
        cpe0 = copy.deepcopy(cpe).eval()
        for p0 in cpe0.parameters():
            p0.requires_grad_(False)
        g_pos, g_neg = args.guide_pair.split(",")

        def enc_z(enc, batch, texts):
            normalized = (batch.latents - fl.emb_mean) / fl.emb_std
            pack = enc.featurize_texts(texts, languages=batch.languages, device=normalized.device)
            emb = enc(pack["features"], pack["seg_ids"], pack["seg_mask"], pack["lang_ids"])
            x, pref = assemble_sequence_with_prefix_embeddings(fl, normalized, emb, pack["lengths"], batch.voice, batch.voice_frames)
            z, _ = forward_backbone_with_captures(fl, x, pref, normalized.shape[1], capture_layers=())
            return z

        def guide_loss(batch):
            with torch.no_grad():
                z_pos = enc_z(cpe0, batch, batch.texts)
                z_neg = enc_z(cpe0, batch, [t.replace(g_pos, g_neg) for t in batch.texts])
                delta = z_pos - z_neg
                if args.guide_random:
                    u = torch.randn_like(delta)
                    delta = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8) * delta.norm(dim=-1, keepdim=True)
                target = z_pos + args.guide_gamma * delta
            z_s = enc_z(cpe, batch, batch.texts)
            mask = batch.mask
            shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
            return ((z_s - target).square().mean(dim=-1) * shifted).sum() / shifted.sum().clamp_min(1)

    # Set exact trainable parameters
    layer_params = []
    if train_layers:
        prefixes = tuple(f"layers.{i}." for i in train_layers)
        for name, p in fl.transformer.named_parameters():
            if name.startswith(prefixes):
                p.requires_grad_(True)
                layer_params.append(p)

    cpe_params = list(cpe.parameters()) + (list(aux_probe.parameters()) if aux_probe is not None else [])
    param_groups = [{"params": cpe_params, "lr": args.lr_cpe, "name": "cpe"}]
    if layer_params:
        param_groups.append({"params": layer_params, "lr": args.lr_layers, "name": "layers"})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0)
    base_lrs = [g["lr"] for g in param_groups]
    all_trainable = [p for g in param_groups for p in g["params"]]

    # Gradient-path contract check before step 1
    weights = {"z": args.w_z, "layers": args.w_layers, "flow": args.w_flow, "eos": args.w_eos}
    probe_b = make_cpe_batch(train_items[:2], device)
    loss0, m0 = cpe_distillation_loss(
        model, teacher_fl, cpe, probe_b, distill_layers=distill_layers,
        w_z=args.w_z, w_layers=args.w_layers, w_flow=args.w_flow, w_eos=args.w_eos,
        aux_probe=aux_probe, w_aux_probe=args.w_aux_probe,
    )
    loss0.backward()
    leaked_fl = [n for n, p in fl.named_parameters() if not p.requires_grad and p.grad is not None]
    leaked_t = [n for n, p in teacher_fl.named_parameters() if p.grad is not None or p.requires_grad]
    cpe_gnorm = float(sum(float(p.grad.norm()) ** 2 for p in cpe.parameters() if p.grad is not None) ** 0.5)
    if leaked_fl or leaked_t or cpe_gnorm == 0.0:
        raise RuntimeError(f"gradient contract failed: leaked_fl={leaked_fl[:3]} leaked_t={leaked_t[:3]} cpe_gnorm={cpe_gnorm}")
    opt.zero_grad(set_to_none=True)

    def run_all_evals(step: int) -> dict:
        ev = {"step": step}
        for gname, gitems in eval_groups.items():
            if not gitems:
                continue
            ref = references.get(gname) or {}
            ev[f"{gname}/true_lang"] = evaluate_group(
                model, teacher_fl, cpe, gitems, args.batch_size, device, args.eval_seed,
                distill_layers, weights, lang_mode="true", all_languages=cpe.cfg.languages,
            )
            if ref.get("z_mse_wrong_text"):
                ev[f"{gname}/true_lang"]["z_mse_over_wrong_text"] = (
                    ev[f"{gname}/true_lang"]["z_mse"] / ref["z_mse_wrong_text"])
                ev[f"{gname}/true_lang"]["z_mse_wrong_text"] = ref["z_mse_wrong_text"]
            ev[f"{gname}/null_lang"] = evaluate_group(
                model, teacher_fl, cpe, gitems, args.batch_size, device, args.eval_seed,
                distill_layers, weights, lang_mode="null", all_languages=cpe.cfg.languages,
            )
            if len(cpe.cfg.languages) >= 2:
                ev[f"{gname}/wrong_lang"] = evaluate_group(
                    model, teacher_fl, cpe, gitems, args.batch_size, device, args.eval_seed,
                    distill_layers, weights, lang_mode="wrong", all_languages=cpe.cfg.languages,
                )
        return ev

    references = {g: wrong_text_reference(model, teacher_fl, it, args.batch_size, device) for g, it in eval_groups.items()}
    eval_history = [run_all_evals(0)]
    train_logs = []
    total_steps = 2 if args.dry_run else args.steps
    started = time.time()
    order: list[int] = []
    cpe.train()

    for step in range(1, total_steps + 1):
        if len(order) < args.batch_size:
            order = list(range(len(train_items)))
            rng.shuffle(order)
        chunk = [train_items[order.pop()] for _ in range(args.batch_size)]
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * min(1.0, step / max(1, args.warmup))
        batch = make_cpe_batch(chunk, device)
        loss, m = cpe_distillation_loss(
            model, teacher_fl, cpe, batch, distill_layers=distill_layers,
            w_z=args.w_z, w_layers=args.w_layers, w_flow=args.w_flow, w_eos=args.w_eos,
            aux_probe=aux_probe, w_aux_probe=args.w_aux_probe,
        )
        if cpe0 is not None:
            gl = guide_loss(batch)
            loss = loss + args.w_guide * gl
            m["guide_mse"] = float(gl.detach())
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0))
        opt.step()

        if step == 1 or step % 50 == 0 or step == total_steps:
            train_logs.append({"step": step, "grad_norm": gn, **m})
        if not args.dry_run and (step % args.eval_every == 0 or step == total_steps):
            eval_history.append(run_all_evals(step))

    # Export CPE weights (+ optional thawed backbone layers; training-only aux_probe is DROPPED!)
    state = cpe.export_state()
    if train_layers:
        prefixes = tuple(f"layers.{i}." for i in train_layers)
        for name, t in fl.transformer.state_dict().items():
            if name.startswith(prefixes):
                state[f"transformer.{name}"] = t.detach().cpu().clone()
    ckpt_path = args.out / "cpe_checkpoint.safetensors"
    safetensors.torch.save_file(state, str(ckpt_path))
    cfg_path = args.out / "cpe_config.json"
    cfg_path.write_text(json.dumps(cpe.cfg.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if isinstance(cpe, HybridCPE):
        (args.out / "hybrid_config.json").write_text(json.dumps({**cpe.hybrid_json(), "perm_stats": cpe.perm_stats}, indent=1) + "\n", encoding="utf-8")

    result = {
        "status": "DRY_RUN_OK" if args.dry_run else "COMPLETE",
        "experiment": "neon_exp2_contextual_factorized_encoder",
        "arm": args.arm,
        "base_model_sha256": model_sha,
        "tokenizer_sha256": tok_sha,
        "target_norm": target_norm,
        "cpe_parameters": cpe.count_parameters(),
        "hybrid": ({**cpe.hybrid_json(), "perm_stats": cpe.perm_stats} if isinstance(cpe, HybridCPE) else None),
        "total_trainable_parameters": sum(p.numel() for p in all_trainable),
        "train_layers": train_layers,
        "distill_layers": list(distill_layers),
        "holdout": holdout_info,
        "init_from": str(args.init_from) if args.init_from else None,
        "guide": {"gamma": args.guide_gamma, "pair": args.guide_pair, "w": args.w_guide, "random": args.guide_random},
        "loss_weights": {"z": args.w_z, "layers": args.w_layers, "flow": args.w_flow, "eos": args.w_eos},
        "lr_cpe": args.lr_cpe,
        "train_rows": len(train_items),
        "eval_rows": {k: len(v) for k, v in eval_groups.items()},
        "dropped": {"prompt_train": drop_p_tr, "prompt_dev": drop_p_dv, "long_train": drop_l_tr, "long_dev": drop_l_dv},
        "steps": total_steps,
        "batch_size": args.batch_size,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path),
        "config_path": str(cfg_path),
        "elapsed_s": float(time.time() - started),
        "wrong_text_reference": references,
        "eval_history": eval_history,
        "train_logs": train_logs,
    }
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "arm": args.arm, "cpe_parameters": result["cpe_parameters"],
                      "initial_eval": eval_history[0], "final_eval": eval_history[-1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
