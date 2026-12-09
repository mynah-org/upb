#!/usr/bin/env python3
"""GRADIENT-MODE COPY of regression/kab_contrast/train_r1_twin.py (weekend2_dgx2 B-CONFLICT-600, new file 2026-12-05;
the original 6f7043cd is untouched). PREREG_BCONFLICT.md is the authority.

The ONLY change is how the step gradient is formed (``--grad-mode``); data, minibatch draws (same python RNG), losses,
trainables, optimizer, schedule, clipping, checkpoints and exports are the parent's. Every mode runs the SAME computation
per step: the parent's minibatch is split by row group (donor languages of the target rows, e.g. ta / kab, and replay);
each group is one forward pass (plain_losses operations on that sub-batch) normalised by the FULL minibatch's frame /
EOS denominators, so the group losses sum to the parent's batch loss form; the twin hinge belongs to its target
language; one autograd.grad per present group (equal gradient evaluations in every mode). Separate forwards are needed
because pocket's LSD flow loss (RunOnlyInputGrad) frees its inner graph at the first backward, so one shared forward
cannot be differentiated per group. Consequence: noise / time / CFG-dropout draws differ from the parent trainer's
single-forward draws (identical across the three modes of this file, which is the matched comparison); the parent run
B30U-S seed 1 is a historical reference, not the ordinary arm. Then:
  ordinary   g = sum of the group gradients (= the parent's gradient up to float summation order)
  pcgrad     PCGrad between DONOR groups only (fixed sorted order, original vectors): when g_i . g_j < 0,
             g_i <- g_i - (g_i . g_j / |g_j|^2) g_j; the replay gradient is never projected; g = sum
  normmatch  g = ordinary; after the optimizer step the parameter update u_t is rescaled to the norm recorded at the
             same step by a reference pcgrad run (--norm-ref grad_log.jsonl); optimizer state follows the ordinary g
Per step grad_log.jsonl: group losses (flow + w_eos * eos, and the per-row flow mean of each group), group gradient
norms, donor-donor cosine, projected flag, combined norm before clipping, update norm, normmatch scale.

----- parent docstring (train_r1_twin.py) -----
TWIN-AWARE COPY of r1_acquisition/train_r1.py (new file, 2026-12-04; the original is untouched).

The ONLY addition is an optional twin-contrastive term (``--twin-pair h:ħ --w-twin W --twin-margin M``); with
``--w-twin 0`` this file trains exactly like train_r1.py (same RNG streams: the term runs inside torch.random.fork_rng
with its own seed, and it never draws from the python batch RNG).

Twin-contrastive term (conditional-likelihood margin, no alignment needed):
  For every TARGET row in the batch whose text contains a member of the pair (h or ħ), a swapped text is built by
  exchanging the two members character-wise (h <-> ħ, every occurrence). Both texts are run teacher-forced on the SAME
  real audio, with the text always present (no CFG dropout), the same voice prompt, the same flow noise e and the same
  time t per frame (fixed generator per step). Per frame the instantaneous flow-matching error
      err(text) = || v(z_text; t, t, x_t) - (x - e) ||^2            (the "diag" term of the LSD loss)
  and per row  Delta = sum_frames [err(swapped) - err(true)] / n_swapped_symbols.
  Loss = mean_rows relu(margin - Delta). Delta > 0 means the real audio is better explained by its true h / ħ text than
  by the swapped one, i.e. the conditioning distinguishes the two. If the model collapses h and ħ (base model: no
  distinction; K1: h pulled towards ħ) Delta ~ 0 and the hinge pushes them apart in BOTH directions: on h rows the
  h text must predict the [h] audio better than ħ does, on ħ rows the reverse. Gradients reach exactly the trainables
  (LoRA factors + text table) through the two target-row passes; replay rows and rows without h / ħ contribute nothing.
What it CANNOT do: it is a teacher-forced likelihood margin on training audio, not a constraint on free-running
generation (CFG, sampling, exposure); it does not localise frames explicitly (the difference is concentrated by
construction on frames whose conditioning changes); it says nothing about h in the other languages (replay rows are
never swapped); the margin is in units of flow error, calibrated once on the base / K1 models before the run.

----- original docstring -----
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

sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))  # this copy lives in regression/kab_contrast/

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


def plain_losses_rows(model, batch: tc.Batch, tokens: list[torch.Tensor], cfg_dropout: bool) -> dict[str, torch.Tensor]:
    """plain_losses with the SAME operations and RNG calls in the same order, returning per-row sums so the batch loss
    splits exactly by row group: flow = sum_r flow_sum[r] / flow_den, eos = sum_r eos_sum[r] / eos_den."""
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    z = model.backbone_z(fl, normalized, [t.cpu() for t in tokens], batch.voice, batch.voice_frames,
                         cfg_dropout=cfg_dropout)
    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    eos_sum = ((is_eos * F.softplus(-logits) + ~is_eos * F.softplus(logits)) * shifted).sum(1)
    eos_den = shifted.sum().clamp_min(1)
    sel_z, target = z[mask], normalized[mask]
    noise = torch.randn_like(target)
    if getattr(model.flow, "fp32_loss", False):
        sel_z, target, noise = sel_z.float(), target.float(), noise.float()
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, target)
    rows = torch.zeros(mask.shape, device=vec.device, dtype=vec.dtype)
    rows[mask] = vec
    flow_den = mask.sum().clamp_min(1)
    return {"flow_sum": rows.sum(1), "flow_den": flow_den, "eos_sum": eos_sum, "eos_den": eos_den,
            "flow": vec.mean(), "eos": eos_sum.sum() / eos_den,
            "flow_rows": (rows.sum(1) / mask.sum(1).clamp_min(1)).detach()}


def gdot(a: list[torch.Tensor], b: list[torch.Tensor]) -> torch.Tensor:
    return sum((x.double() * y.double()).sum() for x, y in zip(a, b))


def pcgrad_combine(donor: dict[str, list[torch.Tensor]]) -> tuple[dict[str, list[torch.Tensor]], dict]:
    """PCGrad over donor groups (fixed sorted order, original vectors as the projection targets)."""
    names = sorted(donor)
    out, info = {}, {"projected": [], "dots": {}}
    for i in names:
        gi = [t.clone() for t in donor[i]]
        for j in names:
            if j == i:
                continue
            d = gdot(gi, donor[j])
            info["dots"][f"{i}.{j}"] = float(d)
            if d < 0:
                nj = gdot(donor[j], donor[j])
                if nj > 0:
                    c = (d / nj).to(gi[0].dtype)
                    gi = [x - c * y for x, y in zip(gi, donor[j])]
                    info["projected"].append(f"{i}<-{j}")
        out[i] = gi
    return out, info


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


def swap_text(text: str, a: str, b: str) -> tuple[str, int]:
    """Exchange single characters a <-> b everywhere; returns (swapped text, number of swapped symbols)."""
    n = text.count(a) + text.count(b)
    return "".join(b if c == a else a if c == b else c for c in text), n


def twin_delta(model, items: list[dict], device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row Delta = sum_frames [err(swapped text) - err(true text)] / n_swapped ([R]) and the per-frame difference
    ([R, T], masked). Same audio, voice, noise and t for both texts; text always present; RNG isolated."""
    fl = model.flow_lm
    batch = tc.make_batch(items, device)
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    mask = batch.mask
    devs = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(seed)
        target = normalized[mask]
        e = torch.randn_like(target)
        t = model.flow.sample_t(target)
        x_t = t * target + (1 - t) * e
        v = target - e
        errs = []
        for key in ("tokens", "tokens_swap"):
            z = model.backbone_z(fl, normalized, [it[key].cpu() for it in items], batch.voice, batch.voice_frames,
                                 cfg_dropout=False)
            sel = z[mask]
            if getattr(model.flow, "fp32_loss", False):
                sel, xt_, v_, t_ = sel.float(), x_t.float(), v.float(), t.float()
            else:
                xt_, v_, t_ = x_t, v, t
            err = (fl.flow_net(sel, t_, t_, xt_) - v_).square().sum(-1)
            frame = torch.zeros(mask.shape, device=err.device, dtype=err.dtype)
            frame[mask] = err
            errs.append(frame)
    diff = errs[1] - errs[0]
    n = torch.tensor([float(it["n_swap"]) for it in items], device=diff.device)
    return diff.sum(1) / n.clamp_min(1), diff


def full_delta(fl, base_table: torch.Tensor | None) -> dict[str, torch.Tensor]:
    d = lora.merged_delta(fl)
    if base_table is not None:
        d[TABLE] = (dict(fl.named_parameters())[TABLE].detach().cpu() - base_table).contiguous()
    return d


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
    ap.add_argument("--twin-pair", default="h:ħ", help="two single characters exchanged in the swapped text")
    ap.add_argument("--twin-languages", default="kab", help="target-row languages that get the term")
    ap.add_argument("--w-twin", type=float, default=0.0, help="weight of the twin-contrastive hinge (0 = train_r1.py)")
    ap.add_argument("--twin-margin", type=float, default=0.0, help="hinge margin on Delta (flow-error units per swapped symbol)")
    ap.add_argument("--grad-mode", choices=("ordinary", "pcgrad", "normmatch"), required=True)
    ap.add_argument("--norm-ref", type=Path, help="normmatch: grad_log.jsonl of the reference pcgrad run (upd_norm per step)")
    args = ap.parse_args()
    twin_a, twin_b = args.twin_pair.split(":")
    if len(twin_a) != 1 or len(twin_b) != 1:
        raise SystemExit("--twin-pair takes two single characters")
    twin_langs = set(args.twin_languages.split(","))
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
    by_name = {r["filename"]: r for r in rows}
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
            swapped, n_swap = swap_text(it["text"], twin_a, twin_b)
            if it["language"] not in twin_langs:
                n_swap = 0
            out.append({"filename": it["filename"], "language": it["language"], "speaker": it["speaker"],
                        "latents": tc.encode_latents(mimi, wav, device),
                        "voice": tc.encode_latents(mimi, tc.read_audio(row["prompt_audio"], 24000, None, args.prompt_seconds), device),
                        "tokens": acq.ids_of(tok, it["text"]),
                        "tokens_swap": acq.ids_of(tok, swapped) if n_swap else None, "n_swap": n_swap,
                        "twin_kind": ("both" if twin_a in it["text"] and twin_b in it["text"] else twin_a if twin_a in it["text"] else twin_b) if n_swap else None})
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
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    base_lrs = [g["lr"] for g in groups]
    trainable = sorted(n for n, p in fl.named_parameters() if p.requires_grad)

    provenance = {"schema": "upb-r1-acquisition/1", "arm": args.arm, "base_model_sha256": model_sha,
                  "plan_sha256": file_sha256(args.plan), "spec": plan["spec"],
                  "lora": None if args.arm == "table_only" else {"rank": args.lora_rank, "alpha": args.lora_alpha,
                                                                 "layers": layers, "targets": list(lora.TARGETS)},
                  "train_table": train_table, "target_share": args.target_share, "use_donor": args.use_donor,
                  "cfg_dropout": args.cfg_dropout, "w_eos": args.w_eos, "w_preserve": args.w_preserve,
                  "batch_size": args.batch_size, "lr_lora": args.lr_lora, "lr_table": args.lr_table, "seed": args.seed,
                  "rows": {"target": len(target_rows), "replay": len(replay)}, "counters": counters,
                  "target_speakers": len({r["speaker"] for r in target_rows}),
                  "replay_languages": sorted({r["language"] for r in replay}),
                  "trainable_tensors": len(trainable), "trainable_parameters": sum(p.numel() for p in params),
                  "grad_mode": args.grad_mode, "norm_ref": str(args.norm_ref) if args.norm_ref else None,
                  "twin": {"trainer": "train_r1_twin_pcgrad.py (gradient-mode copy of train_r1_twin.py 6f7043cd)", "pair": [twin_a, twin_b], "languages": sorted(twin_langs),
                           "w_twin": args.w_twin, "margin": args.twin_margin,
                           "target_rows_with_pair": sum(1 for r in target_rows if r.get("n_swap")),
                           "rows_by_kind": {k: sum(1 for r in target_rows if r.get("twin_kind") == k) for k in (twin_a, twin_b, "both")}}}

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
    glog = (args.out / "grad_log.jsonl").open("a", encoding="utf-8")
    norm_ref = {}
    if args.grad_mode == "normmatch":
        if not args.norm_ref or not args.norm_ref.exists():
            raise ContractError("--grad-mode normmatch needs --norm-ref grad_log.jsonl of the pcgrad run")
        for line in args.norm_ref.read_text().splitlines():
            r = json.loads(line)
            norm_ref[int(r["step"])] = float(r["upd_norm"])
        if not args.dry_run and any(st not in norm_ref for st in range(start_step + 1, args.steps + 1)):
            raise ContractError("--norm-ref lacks a step of this run")

    def log(rec: dict) -> None:
        progress.write(json.dumps(rec, ensure_ascii=False) + "\n")
        progress.flush()

    def checkpoint(step: int) -> Path:
        import safetensors.torch
        path = args.out / f"delta_{step:06d}.safetensors"
        safetensors.torch.save_file(full_delta(fl, base_table), str(path))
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
    for step in range(start_step + 1, steps + 1):
        items = (rng.sample(target_rows, n_target) if n_target else []) + rng.sample(replay, args.batch_size - n_target)
        is_replay = torch.tensor([i >= n_target for i in range(len(items))], device=device)
        batch = tc.make_batch(items, device)
        tokens = [it["tokens"] for it in items]
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * min(1.0, step / max(1, args.warmup))
        gname = [("rep" if i >= n_target else it["language"]) for i, it in enumerate(items)]
        fmask = batch.mask
        flow_den = fmask.sum().clamp_min(1)
        eos_den = torch.cat([fmask[:, :1], fmask[:, :-1]], dim=1).sum().clamp_min(1)
        group_loss, flow_rows_all, flow_tot, eos_tot = {}, torch.zeros(len(items), device=device), 0.0, 0.0
        for g in sorted(set(gname)):
            idx = [i for i, x in enumerate(gname) if x == g]
            sub = [items[i] for i in idx]
            lr_ = plain_losses_rows(model, tc.make_batch(sub, device), [it["tokens"] for it in sub], cfg_dropout=args.cfg_dropout > 0)
            group_loss[g] = lr_["flow_sum"].sum() / flow_den + args.w_eos * lr_["eos_sum"].sum() / eos_den
            flow_rows_all[idx] = lr_["flow_rows"].to(flow_rows_all.dtype)
            flow_tot = flow_tot + float(lr_["flow_sum"].sum().detach()); eos_tot = eos_tot + float(lr_["eos_sum"].sum().detach())
        losses = {"flow": torch.tensor(flow_tot / float(flow_den)), "eos": torch.tensor(eos_tot / float(eos_den)), "flow_rows": flow_rows_all}
        total = sum(group_loss.values())
        logging = step % args.log_every == 0 or step == steps or step == start_step + 1
        rec = {"flow": float(losses["flow"].detach()), "eos": float(losses["eos"].detach()),
               "flow_target_rows": float(losses["flow_rows"][~is_replay].mean().detach()) if n_target else float("nan"),
               "flow_replay_rows": float(losses["flow_rows"][is_replay].mean().detach())}
        twin_items = [it for it in items[:n_target] if it.get("n_swap")]
        if args.w_twin > 0 and twin_items:
            delta_rows, _ = twin_delta(model, twin_items, device, args.seed * 100003 + step)
            hinge = torch.relu(args.twin_margin - delta_rows)
            total = total + args.w_twin * hinge.mean()
            for k, it in enumerate(twin_items):   # exact split of w_twin * mean(hinge) by the twin row's language
                term = args.w_twin * hinge[k] / len(twin_items)
                group_loss[it["language"]] = group_loss[it["language"]] + term if it["language"] in group_loss else term
            rec["twin_hinge"] = float(hinge.mean().detach()); rec["twin_rows"] = float(len(twin_items))
            rec["twin_active_frac"] = float((hinge > 0).float().mean())
            for kind in (twin_a, twin_b):
                sel = [i for i, it in enumerate(twin_items) if it["twin_kind"] == kind]
                if sel:
                    rec[f"twin_delta_{kind}"] = float(delta_rows[sel].mean().detach())
        if args.w_preserve > 0 or logging:
            d = drift(model, teacher, batch, tokens)
            rec["drift_replay_rows"] = float(d[is_replay].mean().detach())
            if args.w_preserve > 0:
                raise ContractError("train_r1_twin_pcgrad.py: --w-preserve > 0 is not supported (no group split)")
        if not torch.isfinite(total):
            raise ContractError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        gsum = sum(group_loss.values())
        if not torch.allclose(gsum.detach().float(), total.detach().float(), rtol=1e-4, atol=1e-6):
            raise ContractError(f"group split does not sum to the loss at step {step}: {float(gsum)} vs {float(total)}")
        G = {}
        names = sorted(group_loss)
        for k, g in enumerate(names):
            gr = torch.autograd.grad(group_loss[g], params, allow_unused=True)   # separate graph per group
            G[g] = [torch.zeros_like(p) if x is None else x for p, x in zip(params, gr)]
        donor = {g: v for g, v in G.items() if g != "rep"}
        gl = {"step": step, "mode": args.grad_mode, "groups": {g: {"loss": float(group_loss[g].detach()),
              "rows": gname.count(g), "flow_row_mean": float(losses["flow_rows"][[i for i, x in enumerate(gname) if x == g]].mean()),
              "grad_norm": float(gdot(G[g], G[g]).sqrt())} for g in names}}
        if len(donor) == 2:
            a_, b_ = sorted(donor)
            gl["cos_donors"] = float(gdot(donor[a_], donor[b_]) / (gdot(donor[a_], donor[a_]).sqrt() * gdot(donor[b_], donor[b_]).sqrt()).clamp_min(1e-30))
        if args.grad_mode == "pcgrad" and len(donor) >= 2:
            proj, info = pcgrad_combine(donor)
            gl["projected"] = info["projected"]
            donor = proj
        comb = [sum(t) for t in zip(*(list(donor.values()) + ([G["rep"]] if "rep" in G else [])))]
        for p, x in zip(params, comb):
            p.grad = x
        gl["combined_norm"] = float(gdot(comb, comb).sqrt())
        theta_old = [p.detach().clone() for p in params]
        if step == start_step + 1:
            no_grad = [n for n, p in fl.named_parameters() if p.requires_grad and p.grad is None]
            leaked = [n for n, p in fl.named_parameters() if not p.requires_grad and p.grad is not None]
            touched = [n for n, p in teacher.named_parameters() if p.grad is not None or p.requires_grad]
            if no_grad or leaked or touched:
                raise ContractError(f"gradient-path check failed: no_grad={no_grad[:3]} leaked={leaked[:3]} teacher={touched[:3]}")
        rec["grad"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        with torch.no_grad():
            upd = [p.detach() - o for p, o in zip(params, theta_old)]
            un = float(gdot(upd, upd).sqrt())
            gl["upd_norm_raw"] = un
            if args.grad_mode == "normmatch" and step in norm_ref and un > 0:
                sc = norm_ref[step] / un
                for p, o, u in zip(params, theta_old, upd):
                    p.copy_(o + sc * u)
                gl["normmatch_scale"] = sc
                un = norm_ref[step]
            gl["upd_norm"] = un
        glog.write(json.dumps(gl) + "\n"); glog.flush()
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
    progress.close(); glog.close()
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
