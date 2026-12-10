#!/usr/bin/env python3
"""Incremental donor admission on a UPB-native parent (experimental).

Starts from a revision-2 parent checkpoint, registers the donor language in the encoder (old languages stay
bit-identical, see `UPBEncoder.add_language`) and trains on a mix of donor rows and replay rows of the parent's
own languages. The trainable scope is an experimental variable:

  encoder    backbone frozen: tests ACCESS to what the backbone can already produce
  selective  encoder + listed transformer layers + EOS head: minimum acoustic capacity
  joint      encoder + whole backbone (bypassed embedding table excluded)

Optional terms, each off by default so that every arm differs from its control in one thing:

  --twin-weight   shared-noise twin margin (KC, 2026-12-04): on donor rows that carry a target phone the flow
                  loss of the true text must beat the loss of the text with the phone replaced by its plain
                  twin by a margin; same noise and flow time for both.
  --dh-weight     contrast-direction invariance across voices (hypothesis, Neon 2026-12-06): the hidden-state
                  difference between true and twin text under a HOST voice prompt is pulled towards the same
                  difference under the donor's own voice (stop-gradient), frame-weighted by the size of the
                  donor difference. Nothing here assumes speaker identity cancels in the difference: speaker
                  similarity and donor competence are measured by the evaluation, not implied by the loss.

`--donor-share 0` is the replay-only control (same steps and optimiser, no donor rows). Its replay exposure is the
whole batch: with the default batch of 8 it sees TWICE the replay rows of an acquisition arm (found 2026-12-10);
a matched control needs `--batch-size` equal to the acquisition arm's replay rows per step.
Checkpoints use the revision-2 schema, so `eval_upb_native.py` reads them unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn.encoder import build_encoder  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--donor-manifest", type=Path, required=True)
    p.add_argument("--donor-dev-manifest", type=Path, required=True)
    p.add_argument("--donor-language", required=True)
    p.add_argument("--init-language-from", default="", help="comma-separated registered languages (typological init)")
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--replay-dev-manifest", type=Path, required=True)
    p.add_argument("--replay-languages", default="en,it,hi,xh,yo,sw,cs")
    p.add_argument("--exclude-donor-segments", default="", help="donor rows containing one of these are removed (held-out combination)")
    p.add_argument("--max-donor-rows", type=int, default=0)
    p.add_argument("--max-replay-rows", type=int, default=0)
    p.add_argument("--replay-stratified", action="store_true",
                   help="replay rows are selected and drawn balanced by language (equal quota per language of "
                        "--max-replay-rows, each replay slot draws from the next language of a shuffled cycle); "
                        "default: first rows by file-name hash, uniform draw (the recipe of the first screen)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=("encoder", "selective", "joint"), required=True)
    p.add_argument("--selective-layers", default="0-3,8-15")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--donor-share", type=float, default=0.5)
    p.add_argument("--contrast-batch", type=int, default=4)
    p.add_argument("--twin-pairs", default="q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r")
    p.add_argument("--twin-weight", type=float, default=0.0)
    p.add_argument("--twin-margin", type=float, default=0.05)
    p.add_argument("--dh-weight", type=float, default=0.0)
    p.add_argument("--dh-layers", default="8,12")
    p.add_argument("--flow-batch-multiplier", type=int, default=4)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-encoder", type=float, default=2e-4)
    p.add_argument("--lr-min-ratio", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", default="250,500,1000")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--stop-at", type=int, default=0, help="stop early at this step (schedule still spans --steps)")
    p.add_argument("--no-initial-save", action="store_true", help="skip the step-0 state (operational audits; saves 5 GB)")
    p.add_argument("--recipe", default="acq")
    return p.parse_args()


def parse_layers(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def twin_text(ipa: str, pairs: dict[str, str], cfg: v2.SegmenterConfig) -> tuple[str, int]:
    """The utterance with every target segment replaced by its plain twin (length and stress kept), and how many
    segments changed. Segment count is unchanged, so true and twin prefixes align position by position."""
    words: list[list[str]] = []
    changed = 0
    for tok in v2.segment_utterance(ipa, cfg):
        text = tok.text
        core = v2.base_segment_key(text).replace("ː", "").replace("ˑ", "")
        if core in pairs:
            text = text.replace(core, pairs[core])
            changed += 1
        if tok.word_initial or not words:
            words.append([])
        words[-1].append(text)
    return " ".join("".join(w) for w in words), changed


def backbone_states(fl, x: torch.Tensor, prefix: torch.Tensor, T_audio: int, layers: tuple[int, ...]):
    """Final z and the requested layer outputs, both gathered on the audio positions."""
    idx = prefix[:, None] + torch.arange(T_audio, device=x.device)[None, :]
    gather = lambda t: t.gather(1, idx[:, :, None].expand(-1, -1, t.shape[-1]))  # noqa: E731
    caps: dict[int, torch.Tensor] = {}
    handles = [fl.transformer.layers[i].register_forward_hook(lambda _m, _i, out, li=i: caps.__setitem__(li, gather(out)))
               for i in layers]
    try:
        out = fl.out_norm(fl.transformer(x, model_state=None))
        if fl.z_proj is not None:
            out = fl.z_proj(out)
    finally:
        for h in handles:
            h.remove()
    return gather(out), caps


def row_flow_loss(model, z: torch.Tensor, normalized: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean flow loss per row."""
    fl = model.flow_lm
    sel_z, target = z[mask].float(), normalized[mask].float()
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    vec = vec.reshape(vec.shape[0], -1).mean(1)
    rows = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(mask)[mask]
    return torch.zeros(mask.shape[0], device=vec.device, dtype=vec.dtype).index_add_(0, rows, vec) / mask.sum(1).clamp_min(1)


def contrast_terms(model, enc, batch: dict, twin_pack: dict, host_voice: torch.Tensor, host_frames: torch.Tensor,
                   *, layers: tuple[int, ...], margin: float, use_dh: bool) -> tuple[torch.Tensor, torch.Tensor, dict]:
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    keep = torch.ones(B, dtype=torch.bool)
    true_emb, twin_emb = enc(batch["pack"]), enc(twin_pack)
    lens = batch["pack"]["lengths"]

    def run(emb, voice, frames, caps):
        x, prefix = T.assemble(fl, normalized, emb, lens, voice, frames, keep, keep)
        return backbone_states(fl, x, prefix, Ta, caps)

    z_true, h_true = run(true_emb, batch["voice"], batch["voice_frames"], layers if use_dh else ())
    z_twin, h_twin = run(twin_emb, batch["voice"], batch["voice_frames"], layers if use_dh else ())
    cpu, cuda = torch.random.get_rng_state(), (torch.cuda.get_rng_state_all() if z_true.is_cuda else None)
    flow_rng = T.flow_rng_state(model)             # LSD draws its skips from a private generator
    l_true = row_flow_loss(model, z_true, normalized, batch["mask"])
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)          # same noise and flow time for the twin text
    T.set_flow_rng_state(model, flow_rng)
    l_twin = row_flow_loss(model, z_twin, normalized, batch["mask"])
    twin = F.relu(margin - (l_twin - l_true)).mean()
    stats = {"twin_gap": float((l_twin - l_true).mean().detach()), "twin": float(twin.detach())}
    dh = torch.zeros((), device=z_true.device)
    if use_dh:
        _, g_true = run(true_emb, host_voice, host_frames, layers)
        _, g_twin = run(twin_emb, host_voice, host_frames, layers)
        m = batch["mask"].unsqueeze(-1).float()
        terms, cos = [], []
        for li in layers:
            d_donor = ((h_true[li] - h_twin[li]) * m).detach().float()
            d_host = ((g_true[li] - g_twin[li]) * m).float()
            norm = d_donor.norm(dim=-1)
            w = norm / norm.amax(dim=1, keepdim=True).clamp_min(1e-6)
            scale = (w * norm.square()).sum().clamp_min(1e-6)
            terms.append((w * (d_donor - d_host).square().sum(-1)).sum() / scale)
            cos.append(float((F.cosine_similarity(d_donor, d_host, dim=-1) * w).sum() / w.sum().clamp_min(1e-6)))
        dh = torch.stack(terms).mean()
        stats.update({"dh": float(dh.detach()), "dh_cos": sum(cos) / len(cos)})
    return twin, dh, stats


def main() -> int:
    a = parse()
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "results.json").exists() and not a.resume:
        raise SystemExit(f"refusing to write into a finished run directory: {a.out}")
    if os.path.realpath(a.out).startswith(os.path.realpath(a.parent.parent)):
        raise SystemExit("the output directory must not be inside the parent's run directory")
    last_step = min(a.steps, a.stop_at) if a.stop_at else a.steps
    save_steps = {int(x) for x in a.save_every.split(",") if x.strip()} | {last_step}
    random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    src = a.resume or a.parent
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{src} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    parent_sha = T.sha256(a.parent)
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha, tok_sha = T.sha256(a.model_dir / "model.safetensors"), T.sha256(a.model_dir / "tokenizer.json")
    if model_sha != ck["config"]["model_sha256"]:
        raise SystemExit("the base model is not the parent checkpoint's base model")
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if not a.resume and a.parent_weights == "ema":
        if not ck.get("ema"):
            raise SystemExit("--parent-weights ema: the parent has no EMA")
        for k, t in ck["ema"].items():
            group, name = k.split(".", 1)
            tgt = model_state if group == "model" else cpe_state
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    model.load_state_dict(model_state, strict=True)
    enc = build_encoder(ck["cpe_config"], cpe_state).to(device)
    seg_cfg = enc.cfg.segmenter

    donor_raw = [r for r in read_manifest(a.donor_manifest, 0, []) if str(r.get("language")) == a.donor_language]
    donor_dev_raw = [r for r in read_manifest(a.donor_dev_manifest, 0, []) if str(r.get("language")) == a.donor_language]
    excl = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in a.exclude_donor_segments.split(",") if s.strip()}
    removed = 0
    if excl:
        keep_rows = [r for r in donor_raw if not any(v2.base_segment_key(t.text).replace("ː", "") in excl
                                                    for t in v2.segment_utterance(r["ipa"], seg_cfg))]
        removed, donor_raw = len(donor_raw) - len(keep_rows), keep_rows
    order_key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
    if a.max_donor_rows:
        donor_raw = sorted(donor_raw, key=order_key)[:a.max_donor_rows]
    replay_langs = {x.strip() for x in a.replay_languages.split(",") if x.strip()}
    replay_raw = T.filtered(read_manifest(a.replay_manifest, 0, []), replay_langs)
    if a.max_replay_rows and a.replay_stratified:
        quota = a.max_replay_rows // max(len({str(r["language"]) for r in replay_raw}), 1)
        seen: dict[str, int] = {}
        kept = []
        for r in sorted(replay_raw, key=order_key):
            if seen.get(str(r["language"]), 0) < quota:
                seen[str(r["language"])] = seen.get(str(r["language"]), 0) + 1
                kept.append(r)
        replay_raw = kept
    elif a.max_replay_rows:
        replay_raw = sorted(replay_raw, key=order_key)[:a.max_replay_rows]
    replay_dev_raw = T.filtered(read_manifest(a.replay_dev_manifest, 0, []), replay_langs)
    if {str(r["speaker"]) for r in donor_raw} & {str(r["speaker"]) for r in donor_dev_raw}:
        raise RuntimeError("donor train / dev speaker overlap")
    dev_words = {w for r in donor_dev_raw for w in r["ipa"].split()}
    donor_raw, d1 = assign_independent_prompts(donor_raw, donor_raw, a.seed)
    donor_dev_raw, d2 = assign_independent_prompts(donor_dev_raw, donor_dev_raw, a.seed + 1)
    replay_raw, d3 = assign_independent_prompts(replay_raw, replay_raw, a.seed + 2)
    replay_dev_raw, d4 = assign_independent_prompts(replay_dev_raw, replay_dev_raw, a.seed + 3)
    for r in donor_raw + donor_dev_raw + replay_raw + replay_dev_raw:
        if os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"])):
            raise RuntimeError(f"prompt equals target recording: {r['filename']}")

    if not a.resume:
        if a.donor_language in enc.cfg.languages:
            raise SystemExit(f"{a.donor_language} is already a language of the parent")
        init = [x.strip() for x in a.init_language_from.split(",") if x.strip()]
        enc.add_language(a.donor_language, init_from=init or None,
                         profile=v3.profile_from_rows(a.donor_language, [r["ipa"] for r in donor_raw]))

    from pocket_tts.data.audio_utils import convert_audio
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=convert_audio,
                    device=device, max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    donor, _ = cache(donor_raw)
    donor_dev, _ = cache(donor_dev_raw[:200])
    replay, _ = cache(replay_raw)
    replay_dev, _ = cache(replay_dev_raw)
    pairs = dict(x.split(":") for x in a.twin_pairs.split(",") if x.strip())
    feat = {"segments": 0, "unknown_symbol": 0, "atomic_unknown": 0, "atomic_fallback_base": 0, "unknown_language_rows": 0}

    def pack_of(ipa: str, lang: str | None) -> dict:
        pk = enc.featurize_texts([ipa], [lang], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        for k in feat:
            feat[k] += pk["stats"][k]
        return {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}

    for it in donor + donor_dev + replay + replay_dev:
        it["pack"] = pack_of(it["ipa"], it.get("language"))
    contrast_rows = []
    for i, it in enumerate(donor):
        text, n = twin_text(it["ipa"], pairs, seg_cfg)
        if n:
            it["twin_pack"] = pack_of(text, it.get("language"))
            assert it["twin_pack"]["features"].shape[0] == it["pack"]["features"].shape[0], "twin changed the segment count"
            contrast_rows.append(i)
    use_contrast = (a.twin_weight > 0 or a.dh_weight > 0) and a.donor_share > 0
    if use_contrast and len(contrast_rows) < a.contrast_batch:
        raise RuntimeError("not enough donor rows carry a target phone")

    for p in model.parameters():
        p.requires_grad_(False)
    for p in mimi.parameters():
        p.requires_grad_(False)
    fl = model.flow_lm
    layers_trained = []
    if a.scope == "joint":
        for p in model.parameters():
            p.requires_grad_(True)
        fl.conditioner.embed.weight.requires_grad_(False)
    elif a.scope == "selective":
        layers_trained = parse_layers(a.selective_layers)
        for i in layers_trained:
            for p in fl.transformer.layers[i].parameters():
                p.requires_grad_(True)
        for p in fl.out_eos.parameters():
            p.requires_grad_(True)
    backbone = [p for p in model.parameters() if p.requires_grad]
    encoder_params = list(enc.parameters())
    groups = [{"params": encoder_params, "lr": a.lr_encoder, "weight_decay": 0.0, "name": "upb_encoder"}]
    if backbone:
        groups.insert(0, {"params": backbone, "lr": a.lr_backbone, "weight_decay": a.weight_decay, "name": "backbone"})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    named = {f"model.{k}": p for k, p in model.named_parameters() if p.requires_grad}
    named.update({f"cpe.{k}": p for k, p in enc.named_parameters()})
    ema = T.EMA(named, a.ema_decay) if a.ema_decay > 0 else None

    step = 0
    sampler = {"donor": [[], 0, 0], "replay": [[], 0, 0], "contrast": [[], 0, 0]}
    if a.resume:
        opt.load_state_dict(ck["optimizer"])
        step, sampler = int(ck["step"]), ck["acq_sampler"]
        random.setstate(ck["rng_python"]); torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        T.set_flow_rng_state(model, ck.get("rng_flow"))
        if ema is not None and ck.get("ema"):
            ema.shadow = {k: t.to(device).float() for k, t in ck["ema"].items()}
    parent = {"path": str(a.parent), "sha256": parent_sha, "step": int(ck["step"]) if not a.resume else None,
              "weights": a.parent_weights, "mode": "resume" if a.resume else "donor_admission_fork",
              "arm": ck["cpe_config"]["arm"]}
    parent_cfg = ck["config"]
    del ck

    n_donor = int(round(a.batch_size * a.donor_share))
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    config.update({
        "parent": parent, "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "contract_revision": 2,
        "feature_version": parent_cfg.get("feature_version"), "kind": "donor_admission",
        "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("acquire.py", "train.py", "encoder.py", "schema_v3.py", "phonetics_v2.py")},
        "donor_rows": len(donor), "donor_seconds": float(sum(float(r.get("duration") or 0) for r in donor)),
        "donor_speakers": len({str(r["speaker"]) for r in donor}), "donor_rows_removed_excluded": removed,
        "excluded_segments": sorted(excl), "contrast_rows": len(contrast_rows), "replay_rows": len(replay),
        "donor_dev_rows": len(donor_dev), "replay_dev_rows": len(replay_dev),
        "donor_dev_words_seen_in_train": sum(w in {x for r in donor_raw for x in r["ipa"].split()} for w in dev_words) / max(len(dev_words), 1),
        "dropped_prompt": [d1, d2, d3, d4], "donor_rows_per_step": n_donor, "replay_rows_per_step": a.batch_size - n_donor,
        "replay_rows_by_language": {lg: sum(str(r.get("language")) == lg for r in replay)
                                    for lg in sorted({str(r.get("language")) for r in replay})},
        "layers_trained": layers_trained, "trainable_backbone_parameters": sum(p.numel() for p in backbone),
        "trainable_encoder_parameters": sum(p.numel() for p in encoder_params), "featurization": feat,
        "languages": list(enc.cfg.languages), "twin_pairs": pairs,
        "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
    })
    (a.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n")
    t0 = time.time()

    def draw(name: str, pool: list[int], n: int) -> list[int]:
        st = sampler.setdefault(name, [[], 0, 0])
        out: list[int] = []
        while len(out) < n:
            if st[1] >= len(st[0]):
                st[0] = list(pool); random.shuffle(st[0]); st[1] = 0; st[2] += 1
            take = st[0][st[1]:st[1] + n - len(out)]
            st[1] += len(take)
            out.extend(take)
        return out

    def save(step_now: int) -> None:
        path = a.out / f"checkpoint_{step_now:06d}.pt"
        if path.exists():
            return
        payload = {"schema": T.CHECKPOINT_SCHEMA, "step": step_now, "model": model.state_dict(), "cpe": enc.state_dict(),
                   "cpe_config": enc.cfg.to_json(), "ema": ema.shadow if ema is not None else None,
                   "optimizer": opt.state_dict(), "acq_sampler": sampler, "sampler_order": [], "sampler_pos": 0,
                   "completed_passes": sampler["donor"][2], "rng_python": random.getstate(), "rng_cpu": torch.get_rng_state(),
                   "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                   "rng_flow": T.flow_rng_state(model), "config": config,
                   "parent": parent, "exposure_rows": step_now * a.batch_size}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        (a.out / f"checkpoint_{step_now:06d}.json").write_text(json.dumps(
            {"step": step_now, "full": str(path), "full_sha256": T.sha256(path), "parent": parent}, indent=2) + "\n")

    def evaluate(step_now: int) -> dict:
        rec = {"step": step_now,
               "donor_dev": T.eval_loss(model, enc, donor_dev, a.batch_size, device, a.eval_seed),
               "replay_dev": T.eval_loss(model, enc, replay_dev, a.batch_size, device, a.eval_seed + 1)}
        with (a.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    history = []
    if step == 0:
        if not a.no_initial_save:
            save(0)
        history.append(evaluate(0))
        torch.manual_seed(a.seed + 1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(a.seed + 1)
    model.train(); enc.train()
    by_name = {g["name"]: g for g in opt.param_groups}
    dh_layers = tuple(int(x) for x in a.dh_layers.split(",") if x.strip())
    donor_idx, replay_idx, first_step = list(range(len(donor))), list(range(len(replay))), step
    replay_by_lang: dict[str, list[int]] = {}
    for i, it in enumerate(replay):
        replay_by_lang.setdefault(str(it.get("language")), []).append(i)
    replay_langs_sorted = sorted(replay_by_lang)

    def draw_replay(n: int) -> list[int]:
        if not a.replay_stratified:
            return draw("replay", replay_idx, n)
        out: list[int] = []
        for li in draw("replay_languages", list(range(len(replay_langs_sorted))), n):
            lg = replay_langs_sorted[li]
            out.extend(draw(f"replay:{lg}", replay_by_lang[lg], 1))
        return out


    while step < last_step:
        step += 1
        if "backbone" in by_name:
            by_name["backbone"]["lr"] = a.lr_backbone * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        by_name["upb_encoder"]["lr"] = a.lr_encoder * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        opt.zero_grad(set_to_none=True)
        rows = [donor[i] for i in draw("donor", donor_idx, n_donor)] + [replay[i] for i in draw_replay(a.batch_size - n_donor)]
        loss, m = T.native_loss(model, enc, T.collate(rows, device), text_dropout=a.text_dropout,
                                voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight)
        rec = dict(m)
        if use_contrast:
            crow = [donor[i] for i in draw("contrast", contrast_rows, a.contrast_batch)]
            cb = T.collate(crow, device)
            twin_pack = T.collate([{**it, "pack": it["twin_pack"]} for it in crow], device)["pack"]
            hosts = [replay[i] for i in draw("replay", replay_idx, a.contrast_batch)]
            hb = T.collate(hosts, device)
            twin, dh, cs = contrast_terms(model, enc, cb, twin_pack, hb["voice"], hb["voice_frames"], layers=dh_layers,
                                          margin=a.twin_margin, use_dh=a.dh_weight > 0)
            loss = loss + a.twin_weight * twin + a.dh_weight * dh
            rec.update(cs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        gn_b = float(torch.nn.utils.clip_grad_norm_(backbone, a.clip)) if backbone else 0.0
        gn_e = float(torch.nn.utils.clip_grad_norm_(encoder_params, a.clip))
        opt.step()
        if ema is not None:
            ema.update(step)
        if step % 50 == 0 or step - first_step < 10:
            rec.update({"step": step, "loss": float(loss.detach()), "grad_norm_backbone": gn_b, "grad_norm_encoder": gn_e,
                        "elapsed_s": time.time() - t0, "donor_passes": sampler["donor"][2], "replay_passes": sampler["replay"][2]})
            with (a.out / "train_telemetry.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if step in save_steps:
            save(step)
        if step % a.eval_every == 0 or step == last_step:
            history.append(evaluate(step))

    result = {"schema": "upb-native-acquisition-result/1", "status": "COMPLETE" if step == a.steps else "STOPPED",
              "steps": step, "scope": a.scope,
              "elapsed_s": time.time() - t0, "parent": parent, "history": history, "config": config,
              "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt")}
    (a.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": "COMPLETE", "scope": a.scope, "steps": step, "last": history[-1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
