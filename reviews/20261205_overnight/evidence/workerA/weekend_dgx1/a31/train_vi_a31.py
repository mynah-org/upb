#!/usr/bin/env python3
"""A31 COPY (regression/weekend_dgx1/a31/train_vi_a31.py) of regression/voice_inv/train_vi.py + --voice-summary
(4-slot speaker-summary projection / matched identity projection; see mk_a31.py). Original docstring follows.
VOICE-INVARIANCE COPY (regression/voice_inv/train_vi.py) of fable-experiments/r1_acquisition/train_r1.py. Only changes:
  --target-voice-drop P   extra voice dropout on TARGET rows only (the voice prompt length set to 0 for that row; the base
                          CFG dropout still applies on top), drawn from a separate RNG so the row sampling is identical
  --cross-speaker-prompt  TARGET rows get the prompt of a DIFFERENT speaker of the same language (same row set as
                          train_r1, deterministic in (seed, filename)); replay rows unchanged
  provenance records both; everything else is byte-identical in behaviour (same rng / torch draws for the same args).
Original docstring follows.

R1 - Can the model acquire a phone? Plain supervised adaptation on real speech, three matched arms.

One invocation = one arm. All arms share plan, data, seed, batch composition rule, steps and loss.

  lora          rank-r LoRA on every backbone layer + the text table; batches = target rows + replay rows
  table_only    the text table only (frozen backbone); same batches          -> is capacity the limit?
  replay_only   the same trainables as ``lora``; batches = replay rows only  -> what does adaptation
                                                                               alone do, without the target?

The target is whatever the plan was built for (``p4_acquisition/plan_acquisition.py --spec``): a
symbol, the symbol it is confused with, the languages to acquire it in, optional transfer languages.
Nothing here is specific to a phone.

Loss: the trainer's own objective, LSD flow + 0.1 * EOS (EOS weighted over valid frames and the first
invalid one), with the base recipe's CFG dropout of text and voice (default 0.2 each). The dropout
matters: serving combines a conditional and an unconditional branch through the same weights, and an
adapter trained only on conditioned rows moves the unconditional branch without ever supervising it.
No localisation, no contrast term, no distillation. Drift from the frozen model is measured on replay
rows at every log step and reported, not optimised (``--w-preserve`` > 0 turns it into a loss).

Outputs per checkpoint (``--out``):
  delta_<step>.safetensors + .json   merged weights minus base, original parameter names; consumed by
                                     p4_acquisition/generate_acquisition.py (serving decoder) and
                                     eval_acquisition.py. Serving cost is unchanged.
  factors_last.safetensors, optimizer_last.pt   for --resume
``--dry-run`` runs two steps and a restoration self-test: merged delta applied to a fresh frozen model
must reproduce the adapted model's z, and reloading the factors must reproduce it too.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))  # copy lives outside the package tree

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from upb_iface import acq, lora  # noqa: E402
from upb_iface import torch_core as tc  # noqa: E402
from upb_iface.data import DataError, assign_prompts, file_sha256, read_manifest  # noqa: E402
from upb_iface.vocab import ContractError  # noqa: E402

ARMS = ("lora", "table_only", "replay_only")
TABLE = "conditioner.embed.weight"


def plain_losses(model, batch: tc.Batch, tokens: list[torch.Tensor], cfg_dropout: bool) -> dict[str, torch.Tensor]:
    """Flow + EOS exactly as TrainableTTS.forward computes them (no teacher)."""
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    z = model.backbone_z(fl, normalized, [t.cpu() for t in tokens], batch.voice, batch.voice_frames,
                         cfg_dropout=cfg_dropout)
    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    eos = ((is_eos * F.softplus(-logits) + ~is_eos * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    sel_z, target = z[mask], normalized[mask]
    noise = torch.randn_like(target)
    if getattr(model.flow, "fp32_loss", False):
        sel_z, target, noise = sel_z.float(), target.float(), noise.float()
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, target)
    rows = torch.zeros(mask.shape, device=vec.device, dtype=vec.dtype)
    rows[mask] = vec
    return {"flow": vec.mean(), "eos": eos, "flow_rows": (rows.sum(1) / mask.sum(1).clamp_min(1)).detach()}


@torch.no_grad()
def z_of(model, module, batch: tc.Batch, tokens: list[torch.Tensor]) -> torch.Tensor:
    normalized = (batch.latents - module.emb_mean) / module.emb_std
    return model.backbone_z(module, normalized, [t.cpu() for t in tokens], batch.voice, batch.voice_frames,
                            cfg_dropout=False)


def drift(model, teacher, batch: tc.Batch, tokens: list[torch.Tensor]) -> torch.Tensor:
    """Per-row mean squared z difference to the frozen model over supervised frames ([B])."""
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    z = model.backbone_z(fl, normalized, [t.cpu() for t in tokens], batch.voice, batch.voice_frames, cfg_dropout=False)
    with torch.no_grad():
        z_t = model.backbone_z(teacher, normalized, [t.cpu() for t in tokens], batch.voice, batch.voice_frames,
                               cfg_dropout=False)
    shifted = torch.cat([batch.mask[:, :1], batch.mask[:, :-1]], dim=1)
    return ((z - z_t).square().mean(-1) * shifted).sum(1) / shifted.sum(1).clamp_min(1)


def full_delta(fl, base_table: torch.Tensor | None) -> dict[str, torch.Tensor]:
    d = lora.merged_delta(fl)
    if base_table is not None:
        d[TABLE] = (dict(fl.named_parameters())[TABLE].detach().cpu() - base_table).contiguous()
    return d



class VoiceSummary(torch.nn.Module):
    """A31 speaker-summary projection (weekend plan A31): input [B, S, C] -> [B, S, C], Linear(S*C -> S*C), identity init."""

    def __init__(self, c: int, slots: int = 4):
        super().__init__()
        self.c, self.slots = c, slots
        self.proj = torch.nn.Linear(slots * c, slots * c)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(slots * c))
            self.proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        return self.proj(x.reshape(b, -1)).reshape(b, self.slots, self.c)


def summary_inputs(mode: str, voices: list, voices2: list, slots: int = 4) -> torch.Tensor:
    """voices / voices2: per-row valid prompt latents [Tv, C] (voices2 entries may be None)."""
    out = []
    for v, v2 in zip(voices, voices2):
        if mode == "pool":
            m = v.mean(0) if v2 is None else (v.mean(0) + v2.mean(0)) / 2
            out.append(m[None].expand(slots, -1))
        else:
            idx = torch.linspace(0, v.shape[0] - 1, slots).round().long().to(v.device)
            out.append(v[idx])
    return torch.stack(out)


def apply_summary(vs, mode, batch, items, jitter, gen, training=True):
    frames = batch.voice_frames.clone()
    voices = [batch.voice[i, :max(1, int(frames[i]))] if int(frames[i]) > 0 else batch.voice[i, :1] for i in range(len(items))]
    voices2 = [it["voice2"].to(batch.voice.device) if (mode == "pool" and "voice2" in it) else None for it in items]
    x = summary_inputs(mode, voices, voices2, vs.slots)
    if training and mode == "pool" and jitter > 0:
        b, s, c = x.shape
        level = torch.exp(torch.randn(b, 1, 1, generator=gen) * jitter).to(x.device)
        chan = (1 + torch.randn(b, 1, c, generator=gen) * jitter / 2).to(x.device)
        x = x * level * chan
    batch.voice = vs(x)
    batch.voice_frames = torch.where(frames > 0, torch.full_like(frames, vs.slots), frames)
    return batch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True, help="plan.json from p4_acquisition/plan_acquisition.py (status PASS)")
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-layers", default="all", help='"all" or comma-separated layer indices')
    ap.add_argument("--no-table", action="store_true", help="keep the text table frozen (lora / replay_only arms)")
    ap.add_argument("--target-share", type=float, default=0.5, help="share of each batch drawn from target/twin rows")
    ap.add_argument("--use-donor", action="store_true", help="add the plan's relabelled donor rows to the target pool")
    ap.add_argument("--cfg-dropout", type=float, default=0.2, help="text and voice dropout, as in the base recipe")
    ap.add_argument("--w-eos", type=float, default=0.1)
    ap.add_argument("--w-preserve", type=float, default=0.0, help="z drift to the frozen model on replay rows, as a loss")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-table", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--prompt-seconds", type=float, default=5.0)
    ap.add_argument("--max-target-rows", type=int, default=0)
    ap.add_argument("--max-replay-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--voice-summary", choices=("off", "pool", "identity"), default="off", help="A31 4-slot voice summary")
    ap.add_argument("--vs-jitter", type=float, default=0.1, help="A31 pool arm: level / channel jitter (training only)")
    ap.add_argument("--target-voice-drop", type=float, default=0.0, help="extra voice dropout on target rows (voice_inv)")
    ap.add_argument("--cross-speaker-prompt", action="store_true", help="target rows prompted by another speaker (voice_inv)")
    ap.add_argument("--two-prompt", choices=("off", "resample", "consistency"), default="off",
                    help="target rows get a 2nd independent same-speaker prompt; resample = each step uses A or B at random; "
                         "consistency = resample + w * relative MSE between z with prompt A and z with prompt B (no CFG dropout) on target rows")
    ap.add_argument("--w-consistency", type=float, default=1.0)
    ap.add_argument("--dump-rows", type=Path, help="write the (target, prompt) rows as built for training to this jsonl and exit (contract audit)")
    args = ap.parse_args()
    if not 0.0 < args.target_share < 1.0:
        raise SystemExit("--target-share must be in (0, 1): replay rows are always present")
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("schema") != "upb-acquisition-plan/1" or plan["status"] != "PASS":
        raise ContractError(f"plan is not usable: schema={plan.get('schema')} status={plan.get('status')}")
    torch.manual_seed(args.seed)

    model_sha = file_sha256(args.model_dir / "model.safetensors")
    model, mimi, teacher = tc.build_trainable(args.model_dir, args.pocket_root, args.batch_size, device)
    fl = model.flow_lm
    tok = getattr(fl.conditioner.tokenizer, "tokenizer", None)
    if tok is None:
        raise ContractError("the model's tokenizer is not a tokenizers-json tokenizer; unsupported")
    model.flow.eval()
    model.args.text_dropout = model.args.voice_dropout = float(args.cfg_dropout)
    n_layers = len(fl.transformer.layers)
    layers = list(range(n_layers)) if args.lora_layers == "all" else sorted({int(x) for x in args.lora_layers.split(",") if x.strip()})

    # ---------------------------------------------------------------- data (prompts from the whole manifest)
    rows = read_manifest(args.train_manifest, 0, [tuple(x.split("=", 1)) for x in args.path_map])
    own_prompt = {r["filename"]: r["prompt_audio"] for r in rows if r.get("prompt_audio")}  # manifest-supplied prompts win
    rows, _ = assign_prompts(rows, rows, args.seed)
    rows = [{**r, "prompt_audio": own_prompt.get(r["filename"], r["prompt_audio"])} for r in rows]
    xspk = {"reassigned": 0, "no_other_speaker": 0}
    if args.cross_speaker_prompt:
        tnames = {it["filename"] for it in plan["roles"]["train_target"] + plan["roles"]["train_twin"]}
        pool = {}
        for r in sorted((r for r in rows if r["filename"] in tnames), key=lambda r: r["filename"]):
            pool.setdefault(r["language"], []).append(r)
        new = []
        for r in rows:
            if r["filename"] in tnames:
                cands = pool[r["language"]]
                g = random.Random(f"{args.seed}:xspk:{r['filename']}")
                pick = None
                for _ in range(1000):
                    m = cands[g.randrange(len(cands))]
                    if str(m["speaker"]) != str(r["speaker"]):
                        pick = m
                        break
                if pick is None:
                    xspk["no_other_speaker"] += 1
                else:
                    r = {**r, "prompt_audio": pick["audio"], "prompt_filename": pick["filename"], "prompt_speaker": pick["speaker"]}
                    xspk["reassigned"] += 1
            new.append(r)
        rows = new
    by_name = {r["filename"]: r for r in rows}
    second = {}
    two = {"with_second_prompt": 0, "only_one_mate": 0}
    if args.two_prompt != "off" or args.voice_summary == "pool":
        tn = {it["filename"] for it in plan["roles"]["train_target"] + plan["roles"]["train_twin"]}
        mates = {}
        for r in rows:
            mates.setdefault((r["language"], str(r["speaker"])), []).append(r)
        for r in rows:
            if r["filename"] not in tn or not r.get("prompt_audio"):
                continue
            c = sorted(m["audio"] for m in mates[(r["language"], str(r["speaker"]))] if m["audio"] not in (r["audio"], r["prompt_audio"]))
            if c:
                second[r["filename"]] = c[random.Random(f"{args.seed}:p2:{r['filename']}").randrange(len(c))]
                two["with_second_prompt"] += 1
            else:
                two["only_one_mate"] += 1
    if args.dump_rows:
        with args.dump_rows.open("w", encoding="utf-8") as fo:
            for role in ("train_target", "train_twin", "train_replay"):
                for it in plan["roles"][role]:
                    r = by_name.get(it["filename"])
                    if r is not None and r.get("prompt_audio"):
                        fo.write(json.dumps({"filename": r["audio"], "prompt_audio": r["prompt_audio"], "speaker": str(r["speaker"]),
                                             "prompt_speaker": str(r.get("prompt_speaker", r["speaker"])), "language": r["language"],
                                             "ipa": r.get("ipa", ""), "role": role}, ensure_ascii=False) + "\n")
        print(json.dumps({"dumped": str(args.dump_rows), "cross_speaker_counts": xspk}))
        return 0
    counters = {"no_prompt_or_missing": 0, "too_long": 0}

    def cache(items: list[dict], cap: int) -> list[dict]:
        out = []
        for it in (items[:cap] if cap else items):
            row = by_name.get(it["filename"])
            if row is None:
                counters["no_prompt_or_missing"] += 1
                continue
            wav = tc.read_audio(row["audio"], 24000, args.max_seconds, None)
            if wav is None:
                counters["too_long"] += 1
                continue
            out.append({"filename": it["filename"], "language": it["language"], "speaker": it["speaker"],
                        "latents": tc.encode_latents(mimi, wav, device),
                        "voice": tc.encode_latents(mimi, tc.read_audio(row["prompt_audio"], 24000, None, args.prompt_seconds), device),
                        "tokens": acq.ids_of(tok, it["text"]),
                        **({"voice2": tc.encode_latents(mimi, tc.read_audio(second[it["filename"]], 24000, None, args.prompt_seconds), device)}
                           if it["filename"] in second else {})})
        return out

    roles = plan["roles"]
    if args.use_donor and not roles.get("train_donor"):
        raise DataError("--use-donor was given but the plan has no donor rows")
    target_items = roles["train_target"] + roles["train_twin"] + (roles.get("train_donor", []) if args.use_donor else [])
    target_rows = cache(target_items, args.max_target_rows) if args.arm != "replay_only" else []
    replay = cache(roles["train_replay"], args.max_replay_rows)
    n_target = 0 if args.arm == "replay_only" else max(1, round(args.batch_size * args.target_share))
    if len(replay) < args.batch_size or (n_target and len(target_rows) < n_target):
        raise DataError(f"too few usable rows: target={len(target_rows)} replay={len(replay)} counters={counters}")

    # ---------------------------------------------------------------- trainables
    for p in fl.parameters():
        p.requires_grad_(False)
    lora_params = [] if args.arm == "table_only" else lora.inject(fl, layers, args.lora_rank, args.lora_alpha)
    train_table = args.arm == "table_only" or not args.no_table
    table_param = dict(fl.named_parameters())[TABLE]
    base_table = table_param.detach().cpu().clone() if train_table else None
    table_param.requires_grad_(train_table)
    groups = [g for g in ({"params": lora_params, "lr": args.lr_lora},
                          {"params": [table_param] if train_table else [], "lr": args.lr_table}) if g["params"]]
    params = [p for g in groups for p in g["params"]]
    vs = None
    if args.voice_summary != "off":
        if args.resume:
            raise ContractError("--voice-summary does not support --resume")
        vs = VoiceSummary(int(model.ldim), 4).to(device)
        groups.append({"params": list(vs.parameters()), "lr": args.lr_lora})
        params = params + list(vs.parameters())
    vs_gen = torch.Generator().manual_seed(args.seed + 104729)  # separate stream: row sampling unchanged
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    base_lrs = [g["lr"] for g in groups]
    trainable = sorted(n for n, p in fl.named_parameters() if p.requires_grad)

    provenance = {"schema": "upb-r1-acquisition/1", "arm": args.arm, "base_model_sha256": model_sha,
                  "plan_sha256": file_sha256(args.plan), "spec": plan["spec"],
                  "lora": None if args.arm == "table_only" else {"rank": args.lora_rank, "alpha": args.lora_alpha,
                                                                 "layers": layers, "targets": list(lora.TARGETS)},
                  "train_table": train_table, "target_share": args.target_share, "use_donor": args.use_donor,
                  "cfg_dropout": args.cfg_dropout, "w_eos": args.w_eos, "w_preserve": args.w_preserve,
                  "target_voice_drop": args.target_voice_drop, "cross_speaker_prompt": args.cross_speaker_prompt,
                  "cross_speaker_counts": xspk, "two_prompt": args.two_prompt, "voice_summary": args.voice_summary, "vs_jitter": args.vs_jitter, "vs_trainable": (4 * int(model.ldim)) ** 2 + 4 * int(model.ldim) if args.voice_summary != "off" else 0, "w_consistency": args.w_consistency, "two_prompt_counts": two, "trainer": "regression/voice_inv/train_vi.py",
                  "batch_size": args.batch_size, "lr_lora": args.lr_lora, "lr_table": args.lr_table, "seed": args.seed,
                  "rows": {"target": len(target_rows), "replay": len(replay)}, "counters": counters,
                  "target_speakers": len({r["speaker"] for r in target_rows}),
                  "replay_languages": sorted({r["language"] for r in replay}),
                  "trainable_tensors": len(trainable), "trainable_parameters": sum(p.numel() for p in params)}

    start_step = 0
    if args.resume:
        metas = sorted(args.resume.glob("delta_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        if not metas:
            raise ContractError(f"nothing to resume in {args.resume}")
        meta = json.loads(metas[-1].read_text(encoding="utf-8"))
        same = all(meta.get(k) == provenance[k] for k in ("arm", "base_model_sha256", "plan_sha256", "lora", "train_table"))
        opt_state = torch.load(args.resume / "optimizer_last.pt", map_location="cpu") if (args.resume / "optimizer_last.pt").exists() else None
        if not same or opt_state is None or opt_state["step"] != meta["step"]:
            raise ContractError("cannot resume: arm, base model, plan, adapter shape or optimizer step differ")
        import safetensors.torch
        state = safetensors.torch.load_file(str(args.resume / "factors_last.safetensors"))
        if train_table:
            with torch.no_grad():
                table_param.copy_(state.pop(TABLE).to(table_param.device, table_param.dtype))
        if lora_params:
            lora.load_factors(fl, state)
        opt.load_state_dict(opt_state["optimizer"])
        start_step = meta["step"]

    progress = (args.out / "progress.jsonl").open("a", encoding="utf-8")

    def log(rec: dict) -> None:
        progress.write(json.dumps(rec, ensure_ascii=False) + "\n")
        progress.flush()

    def checkpoint(step: int) -> Path:
        import safetensors.torch
        path = args.out / f"delta_{step:06d}.safetensors"
        safetensors.torch.save_file(full_delta(fl, base_table), str(path))
        if vs is not None:
            safetensors.torch.save_file({k: v.detach().cpu().contiguous() for k, v in vs.state_dict().items()}, str(args.out / f"voice_summary_{step:06d}.safetensors"))
            (args.out / f"voice_summary_{step:06d}.json").write_text(json.dumps({"mode": args.voice_summary, "slots": vs.slots, "c": vs.c, "jitter": args.vs_jitter, "step": step}) + "\n")
        path.with_suffix(".json").write_text(json.dumps({**provenance, "step": step}, ensure_ascii=False, indent=2) + "\n")
        factors = lora.export_factors(fl) if lora_params else {}
        if train_table:
            factors[TABLE] = table_param.detach().cpu().clone()
        safetensors.torch.save_file(factors, str(args.out / "factors_last.safetensors"))
        torch.save({"step": step, "optimizer": opt.state_dict()}, args.out / "optimizer_last.pt")
        return path

    # ---------------------------------------------------------------- step-0 contract
    rng = random.Random(args.seed + start_step)
    probe_items = (target_rows[:1] if target_rows else []) + replay[:2]
    probe = tc.make_batch(probe_items, device)
    probe_tokens = [it["tokens"] for it in probe_items]
    parity0 = float((z_of(model, fl, probe, probe_tokens) - z_of(model, teacher, probe, probe_tokens)).abs().max())
    if start_step == 0 and parity0 > 1e-5:
        raise ContractError(f"step-0 parity with the frozen model failed: max |dz| = {parity0:.3e}")
    log({"kind": "start", "step": start_step, "step0_parity_max_abs": parity0, **provenance})

    steps = start_step + 2 if args.dry_run else args.steps
    if steps <= start_step:
        raise SystemExit("--steps is not beyond the resumed step")
    fl.train()  # no dropout or norm statistics in the backbone; kept for parity with the trainer
    started, window = time.time(), []
    vrng = random.Random(args.seed + 7919 + start_step)  # separate stream: row sampling (rng) is unchanged
    for step in range(start_step + 1, steps + 1):
        items = (rng.sample(target_rows, n_target) if n_target else []) + rng.sample(replay, args.batch_size - n_target)
        is_replay = torch.tensor([i >= n_target for i in range(len(items))], device=device)
        n_swap, items_a, items_b = 0, None, None
        if args.two_prompt != "off":
            items_a = list(items[:n_target])
            items_b = [({**x, "voice": x["voice2"]} if "voice2" in x else x) for x in items[:n_target]]
            sw = [i < n_target and "voice2" in x and vrng.random() < 0.5 for i, x in enumerate(items)]
            items = [({**x, "voice": x["voice2"]} if sw[i] else x) for i, x in enumerate(items)]
            n_swap = sum(sw)
        batch = tc.make_batch(items, device)
        n_vdrop = 0
        if args.target_voice_drop > 0:
            for i in range(n_target):
                if vrng.random() < args.target_voice_drop:
                    batch.voice_frames[i] = 0
                    n_vdrop += 1
        if vs is not None:
            batch = apply_summary(vs, args.voice_summary, batch, items, args.vs_jitter, vs_gen)
        tokens = [it["tokens"] for it in items]
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * min(1.0, step / max(1, args.warmup))
        losses = plain_losses(model, batch, tokens, cfg_dropout=args.cfg_dropout > 0)
        total = losses["flow"] + args.w_eos * losses["eos"]
        cons = None
        if args.two_prompt == "consistency" and n_target:
            # items_a = target rows with prompt A (the row's assigned prompt), items_b = same rows with prompt B; same latents/text
            rng_cpu = torch.random.get_rng_state()  # keep the CPU torch stream identical to the resample control
            ba = tc.make_batch(items_a, device)
            bb = tc.make_batch(items_b, device)
            ta = [x["tokens"] for x in items_a]
            na = (ba.latents - fl.emb_mean) / fl.emb_std
            za = model.backbone_z(fl, na, [t.cpu() for t in ta], ba.voice, ba.voice_frames, cfg_dropout=False)
            zb = model.backbone_z(fl, na, [t.cpu() for t in ta], bb.voice, bb.voice_frames, cfg_dropout=False)
            sh = torch.cat([ba.mask[:, :1], ba.mask[:, :-1]], dim=1)
            cons = ((za - zb).square().mean(-1) * sh).sum() / sh.sum().clamp_min(1) / (za.detach().square().mean(-1) * sh).sum().div(sh.sum().clamp_min(1)).clamp_min(1e-6)
            torch.random.set_rng_state(rng_cpu)
            total = total + args.w_consistency * cons
        logging = step % args.log_every == 0 or step == steps or step == start_step + 1
        rec = {"flow": float(losses["flow"].detach()), "eos": float(losses["eos"].detach()),
               "flow_target_rows": float(losses["flow_rows"][~is_replay].mean().detach()) if n_target else float("nan"),
               "flow_replay_rows": float(losses["flow_rows"][is_replay].mean().detach()), "target_rows_voice_dropped": n_vdrop,
               "target_rows_prompt_b": n_swap, **({"consistency": float(cons.detach())} if cons is not None else {})}
        if args.w_preserve > 0 or logging:
            d = drift(model, teacher, batch, tokens)
            rec["drift_replay_rows"] = float(d[is_replay].mean().detach())
            if args.w_preserve > 0:
                total = total + args.w_preserve * d[is_replay].mean()
        if not torch.isfinite(total):
            raise ContractError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        total.backward()
        if step == start_step + 1:
            no_grad = [n for n, p in fl.named_parameters() if p.requires_grad and p.grad is None]
            leaked = [n for n, p in fl.named_parameters() if not p.requires_grad and p.grad is not None]
            touched = [n for n, p in teacher.named_parameters() if p.grad is not None or p.requires_grad]
            if no_grad or leaked or touched:
                raise ContractError(f"gradient-path check failed: no_grad={no_grad[:3]} leaked={leaked[:3]} teacher={touched[:3]}")
        rec["grad"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        rec["loss"] = float(total.detach())
        window.append(rec)
        if logging:
            keys = sorted({k for w in window for k in w})
            mean = {k: statistics.fmean([w[k] for w in window if k in w and w[k] == w[k]] or [float("nan")]) for k in keys}
            log({"kind": "train", "step": step, "elapsed_s": time.time() - started, **mean})
            window = []
        if not args.dry_run and (step % args.ckpt_every == 0 or step == steps):
            checkpoint(step)
    fl.eval()

    selftest = None
    if args.dry_run:
        # restoration: (1) merged delta on a fresh frozen model, (2) factors reloaded into a fresh injection
        z_live = z_of(model, fl, probe, probe_tokens)
        path = checkpoint(steps)
        import safetensors.torch
        fresh = copy.deepcopy(teacher)
        acq.apply_delta(fresh, safetensors.torch.load_file(str(path)))
        merged_err = float((z_of(model, fresh, probe, probe_tokens) - z_live).abs().max())
        again = copy.deepcopy(teacher)
        state = safetensors.torch.load_file(str(args.out / "factors_last.safetensors"))
        if train_table:
            with torch.no_grad():
                dict(again.named_parameters())[TABLE].copy_(state.pop(TABLE).to(device))
        if lora_params:
            lora.inject(again, layers, args.lora_rank, args.lora_alpha)
            lora.load_factors(again, state)
        factor_err = float((z_of(model, again, probe, probe_tokens) - z_live).abs().max())
        moved = float((z_live - z_of(model, teacher, probe, probe_tokens)).abs().max())
        selftest = {"merged_delta_max_abs_dz": merged_err, "reloaded_factors_max_abs_dz": factor_err,
                    "adapted_vs_frozen_max_abs_dz": moved,
                    "status": "PASS" if merged_err <= 1e-3 and factor_err <= 1e-5 and moved > 0 else "FAIL"}
        if selftest["status"] != "PASS":
            raise ContractError(f"restoration self-test failed: {selftest}")
    progress.close()
    status = "DRY_RUN_OK" if args.dry_run else "COMPLETE"
    (args.out / ("dry_run.json" if args.dry_run else "results.json")).write_text(
        json.dumps({"status": status, "final_step": steps, "step0_parity_max_abs": parity0, "restoration": selftest,
                    **provenance}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": status, "arm": args.arm, "final_step": steps, "rows": provenance["rows"],
                      "trainable_parameters": provenance["trainable_parameters"], "step0_parity_max_abs": parity0,
                      "restoration": selftest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
