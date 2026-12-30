#!/usr/bin/env python3
"""UPB-native joint trainer, contract revision 2.

Contract repairs over `scripts/train_upb_native.py` (2026-12-05), each a verified defect, not a tuning choice:

* conditional dropout: text and voice prefixes are dropped independently per row, exactly like the parent's
  own training, so the unconditional branch used by guided inference keeps being trained;
* the atomic control receives word boundaries, stress and explicit unknown handling (`upbn.encoder`);
* the unused text-embedding table of the parent is frozen and kept out of the optimiser;
* gradient clipping is per parameter group (backbone / encoder), not one joint norm;
* exact resume also restores the Python RNG that draws the sampling order.

Recipe options (experimental variables, recorded in every checkpoint): learning rates, cosine decay, weight
decay, flow batch multiplier, gradient accumulation, EMA, encoder warm start.

Checkpoints are complete training states (backbone, encoder, EMA, optimiser, schedule position, RNGs,
sampler, configuration, source hashes) written atomically; `--resume` continues exactly, `--init-from` is an
explicit fork that never touches its parent. An arm writes only inside its own `--out`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
CPE_ROOT = Path(os.environ.get(
    "UPB_CPE_ROOT",
    "/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"))
sys.path.insert(0, str(CPE_ROOT / "bin"))
sys.path.insert(0, str(CPE_ROOT))

from upbn import phonetics_v2 as v2  # noqa: E402
from upbn.encoder import ARMS, UPBEncoder, build_encoder  # noqa: E402

CHECKPOINT_SCHEMA = "upb-native-full-checkpoint/2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--host-manifest", type=Path, default=None)
    p.add_argument("--host-languages", default="")
    p.add_argument("--languages", default="")
    p.add_argument("--holdout-segments", default="", help="comma-separated segments; training rows containing one are removed")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--flow-batch-multiplier", type=int, default=4)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--lr-backbone", type=float, default=5e-5)
    p.add_argument("--lr-encoder", type=float, default=5e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.1, help="cosine floor as a share of the peak; 1 = constant")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--encoder-warmstart", type=int, default=0, help="steps with the backbone frozen")
    p.add_argument("--weight-decay", type=float, default=0.01, help="backbone only")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999, help="0 disables")
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", default="250,500,1000,2000,4000,6000,8000")
    p.add_argument("--d-enc", type=int, default=256)
    p.add_argument("--lang-dropout", type=float, default=0.4)
    p.add_argument("--lang-rank", type=int, default=16)
    p.add_argument("--interaction-dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--boundary-mode", choices=("none", "typed"), default="none")
    p.add_argument("--phonetic-word-boundaries", action="store_true",
                   help="put word-initial/final flags on phonetic segments, excluding punctuation-only tokens")
    p.add_argument("--boundary-receipt", type=Path, default=None)
    p.add_argument("--max-train-rows", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--rolling-every", type=int, default=0,
                   help="also keep ONE rolling full state (rolling_checkpoint.pt, replaced atomically) every N steps: "
                        "a recovery point after a power cut, not a milestone")
    p.add_argument("--stop-at", type=int, default=0, help="stop early at this step (schedule still spans --steps)")
    p.add_argument("--recipe", default="r9", help="free label recorded in the checkpoint")
    return p.parse_args()


def filtered(rows: list[dict], languages: set[str]) -> list[dict]:
    return [r for r in rows if not languages or str(r.get("language")) in languages]


def validate_boundary_receipt(path: Path, train_manifest: Path, dev_manifest: Path) -> dict:
    """Validate the exact matched-manifest receipt before any audio or model work."""
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"invalid boundary receipt {path}: {exc}") from exc
    if not isinstance(receipt, dict) or receipt.get("schema") != "upb-prosody-manifest-receipt/3":
        raise SystemExit(f"invalid boundary receipt schema in {path}")
    if receipt.get("matched") is not True:
        raise SystemExit("boundary receipt does not declare matched A0/A1 manifests")
    rows = receipt.get("rows")
    if not isinstance(rows, dict) or rows.get("excluded") != 0:
        raise SystemExit("boundary receipt must declare zero excluded rows")
    pairs = (("train", train_manifest, "train_a0_sha256", "train_a1_sha256"),
             ("dev", dev_manifest, "dev_a0_sha256", "dev_a1_sha256"))
    for label, manifest, a0_key, a1_key in pairs:
        a0, a1 = receipt.get(a0_key), receipt.get(a1_key)
        if not isinstance(a0, str) or a0 != a1:
            raise SystemExit(f"boundary receipt has non-identical {label} A0/A1 hashes")
        got = sha256(manifest)
        if got != a0:
            raise SystemExit(f"{label} manifest hash {got} does not match boundary receipt {a0}")
    return receipt


def attach_boundary_events(items: list[dict], raw: list[dict], label: str, *, required: bool) -> None:
    """Re-attach metadata after legacy audio caching; do not trust helper key whitelists."""
    by_key = {}
    for r in raw:
        key = (str(r.get("language")), str(r.get("filename")))
        if key in by_key:
            raise RuntimeError(f"{label} manifest has duplicate row key: {key}")
        by_key[key] = r
    for item in items:
        key = (str(item.get("language")), str(item.get("filename")))
        source = by_key.get(key)
        if source is None:
            raise RuntimeError(f"{label} cached row is absent from its manifest: {key}")
        events = source.get("boundary_events")
        known = source.get("boundary_known")
        if required and not isinstance(events, list):
            raise RuntimeError(f"{label} row {key} has no boundary_events after manifest read")
        if required and (not isinstance(known, list) or len(known) != len(events)):
            raise RuntimeError(f"{label} row {key} has no boundary_known after manifest read")
        if events is not None:
            item["boundary_events"] = list(events)
        if known is not None:
            item["boundary_known"] = list(known)


def lr_factor(step: int, total: int, warmup: int, min_ratio: float, start: int = 0) -> float:
    """Linear warm-up then cosine decay to `min_ratio`; zero before `start` (frozen group)."""
    if step <= start:
        return 0.0
    s = step - start
    warm = min(1.0, s / max(1, warmup))
    span = max(1, total - start - warmup)
    progress = min(1.0, max(0.0, (s - warmup) / span))
    return warm * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def ema_decay_at(step: int, decay: float) -> float:
    return min(decay, (1.0 + step) / (10.0 + step))


def collate(items: list[dict], device: torch.device) -> dict:
    """Batch of cached rows: latents with one terminal EOS slot, voice prompt, pre-computed encoder inputs."""
    c = items[0]["latents"].shape[-1]
    t_max = max(int(x["latents"].shape[0]) for x in items) + 1
    v_max = max(int(x["voice"].shape[0]) for x in items)
    l_max = max(int(x["pack"]["features"].shape[0]) for x in items)
    b = len(items)
    lat = torch.zeros(b, t_max, c)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    voice = torch.zeros(b, v_max, c)
    feats = torch.zeros(b, l_max, items[0]["pack"]["features"].shape[-1])
    seg_ids = torch.zeros(b, l_max, dtype=torch.long)
    seg_mask = torch.zeros(b, l_max, dtype=torch.bool)
    prog = torch.zeros(b, t_max); prog_m = torch.zeros(b, t_max, dtype=torch.bool)
    endf = torch.full((b,), -1, dtype=torch.long)
    done = torch.zeros(b, t_max); done_m = torch.zeros(b, t_max, dtype=torch.bool)
    for i, x in enumerate(items):
        n, m, k = int(x["latents"].shape[0]), int(x["voice"].shape[0]), int(x["pack"]["features"].shape[0])
        lat[i, :n], mask[i, :n], voice[i, :m] = x["latents"], True, x["voice"]
        feats[i, :k], seg_ids[i, :k], seg_mask[i, :k] = x["pack"]["features"], x["pack"]["seg_ids"], True
        # C2 progress labels (optional per row): sliced to the row's real latent
        # frames, so the terminal EOS slot and padding stay masked out. Rows
        # without labels keep an all-False mask (excluded, never repaired).
        for key, dst, dstm in (("progress_remaining", prog, prog_m), ("acoustic_done", done, done_m)):
            if x.get(key) is not None:
                arr = torch.as_tensor(x[key], dtype=torch.float32)
                if arr.ndim != 1:
                    raise ValueError(f"C2 label {key} must be 1-D, got shape {tuple(arr.shape)}")
                if arr.numel() and (not torch.isfinite(arr).all() or float(arr.min()) < 0.0 or float(arr.max()) > 1.0):
                    raise ValueError(f"C2 label {key} values must be finite and within [0, 1]")
                if abs(int(arr.shape[0]) - n) > 1:   # builder/encode rounding tolerance, documented in SHOOTOUT_PREREG
                    raise ValueError(f"C2 label {key} length {int(arr.shape[0])} vs latents {n} frames differs by > 1")
                kk = min(int(arr.shape[0]), n)
                if kk > 0:
                    dst[i, :kk], dstm[i, :kk] = arr[:kk], True
        if x.get("end_frame") is not None:  # absorber EOS: first purely post-speech latent frame
            ef = int(x["end_frame"])
            if not (1 <= ef <= n):
                raise ValueError(f"end_frame {ef} outside [1, {n}] for row {i}")
            endf[i] = ef
    pack = {"features": feats.to(device), "seg_ids": seg_ids.to(device), "seg_mask": seg_mask.to(device),
            "lengths": torch.tensor([int(x["pack"]["features"].shape[0]) for x in items]),
            "lang_ids": torch.tensor([int(x["pack"]["lang_id"]) for x in items], device=device)}
    return {"latents": lat.to(device), "mask": mask.to(device), "voice": voice.to(device),
            "voice_frames": torch.tensor([int(x["voice"].shape[0]) for x in items]), "pack": pack,
            "progress_remaining": prog.to(device), "progress_mask": prog_m.to(device),
            "acoustic_done": done.to(device), "ending_mask": done_m.to(device),
            "end_frames": endf.to(device)}


def assemble(fl, normalized, text_emb, text_lens, voice, voice_frames, keep_text, keep_voice):
    """Pocket layout [bos_before_voice, voice, text, bos, audio] with per-row conditional dropout."""
    B, T, _ = normalized.shape
    dev = normalized.device
    bos = fl.bos_emb.view(1, 1, -1).expand(B, 1, -1)
    audio_emb = fl.input_linear(torch.cat([bos, normalized[:, :-1]], dim=1))
    dtype = audio_emb.dtype
    voice_emb = F.linear(voice.to(fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)
    Tv, Lmax = voice_emb.shape[1], text_emb.shape[1]
    v_len_cpu = voice_frames.cpu().long().clamp(max=Tv) * keep_voice.long()
    t_len_cpu = text_lens.cpu().long().clamp(max=Lmax) * keep_text.long()
    prefix_cpu = 1 + v_len_cpu + t_len_cpu
    x = torch.zeros(B, int((prefix_cpu + T).max()), audio_emb.shape[-1], device=dev, dtype=dtype)
    x[:, 0] = fl.bos_before_voice[0].to(dtype)
    v_len, t_len, prefix = v_len_cpu.to(dev), t_len_cpu.to(dev), prefix_cpu.to(dev)
    rows = torch.arange(B, device=dev)
    vmask = torch.arange(Tv, device=dev)[None, :] < v_len[:, None]
    vpos = (1 + torch.arange(Tv, device=dev))[None, :].expand(B, -1)
    x[rows[:, None].expand(-1, Tv)[vmask], vpos[vmask]] = voice_emb.to(dtype)[vmask]
    tmask = torch.arange(Lmax, device=dev)[None, :] < t_len[:, None]
    tpos = 1 + v_len[:, None] + torch.arange(Lmax, device=dev)[None, :]
    x[rows[:, None].expand(-1, Lmax)[tmask], tpos[tmask]] = text_emb.to(dtype)[tmask]
    apos = prefix[:, None] + torch.arange(T, device=dev)[None, :]
    x[rows[:, None].expand(-1, T).reshape(-1), apos.reshape(-1)] = audio_emb.reshape(-1, audio_emb.shape[-1])
    return x, prefix


def native_loss(model, enc, batch, *, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1, force_null=False):
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    x, prefix = assemble(fl, normalized, text_emb, batch["pack"]["lengths"], batch["voice"], batch["voice_frames"],
                         keep_text, keep_voice)
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T, device=out.device)[None, :]
    z = out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))
    mask = batch["mask"]
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    eos_logits = fl.out_eos(z).squeeze(-1)
    eos_loss = ((is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss + eos_weight * eos_loss
    return total, {"total": float(total.detach()), "flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
                   "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}


@torch.no_grad()
def eval_loss(model, enc, items, batch_size, device, seed, force_null=False) -> dict:
    if not items:
        return {"rows": 0}
    cpu = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    flow_rng = flow_rng_state(model)        # an evaluation must not advance any generator the training uses
    torch.manual_seed(seed)
    model.eval(); enc.eval()
    sums, n = {"total": 0.0, "flow": 0.0, "eos": 0.0}, 0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        _, m = native_loss(model, enc, collate(chunk, device), fbm=4, force_null=force_null)
        for k in sums:
            sums[k] += m[k] * len(chunk)
        n += len(chunk)
    model.train(); enc.train()
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    set_flow_rng_state(model, flow_rng)
    return {k: v / n for k, v in sums.items()} | {"rows": n}


def flow_rng_state(model):
    """State of the flow loss's private generator (LSD draws its distillation skips from it); None if absent."""
    g = getattr(model.flow, "_skip_rng", None)
    return g.get_state() if g is not None else None


def set_flow_rng_state(model, state) -> None:
    g = getattr(model.flow, "_skip_rng", None)
    if g is not None and state is not None:
        g.set_state(state)


class EMA:
    def __init__(self, named: dict[str, torch.nn.Parameter], decay: float):
        self.decay, self.named = decay, named
        self.shadow = {k: p.detach().clone().float() for k, p in named.items()}

    @torch.no_grad()
    def update(self, step: int) -> None:
        d = ema_decay_at(step, self.decay)
        for k, p in self.named.items():
            self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1 - d)

    @torch.no_grad()
    def swap(self) -> None:
        """Exchange live parameters and shadow (call twice to restore)."""
        for k, p in self.named.items():
            live = p.detach().clone().float()
            p.copy_(self.shadow[k].to(p.dtype))
            self.shadow[k] = live


def make_model(model_dir: Path, pocket_root: Path, batch_size: int, device: torch.device):
    sys.path.insert(0, str(pocket_root))
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models
    targs = TrainArgs(model_config="model.yaml", start_from_pretrained=True, batch_size=batch_size, compile=False,
                      flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, flow=FlowArgs(type="lsd"),
                      optim=OptimArgs(type="adamw", lr=1e-5, weight_decay=0.0), sample_sentences=[])
    old = Path.cwd()
    os.chdir(model_dir)
    try:
        model, mimi, _ = build_models(targs)
    finally:
        os.chdir(old)
    return model.to(device), mimi.to(device).eval()


def main() -> int:
    a = parse()
    if a.resume and a.init_from:
        raise SystemExit("use at most one of --resume and --init-from")
    if a.boundary_mode == "typed" and a.boundary_receipt is None:
        raise SystemExit("typed boundary mode requires --boundary-receipt")
    if a.phonetic_word_boundaries and a.boundary_receipt is None:
        raise SystemExit("phonetic word-boundary policy requires --boundary-receipt")
    trim_env = os.environ.get("UPB_TRIM_SILENCE") or None
    if a.boundary_receipt is not None and trim_env is not None:
        raise SystemExit("UPB_TRIM_SILENCE must be unset for the prosody receipt-backed recipe")
    if a.boundary_receipt is not None and not a.phonetic_word_boundaries:
        raise SystemExit("receipt-backed prosody mode requires --phonetic-word-boundaries for both A0 and A1")
    if a.boundary_receipt is not None and not a.boundary_receipt.is_file():
        raise SystemExit(f"boundary receipt is not readable: {a.boundary_receipt}")
    receipt = validate_boundary_receipt(a.boundary_receipt, a.train_manifest, a.dev_manifest) if a.boundary_receipt else None
    receipt_sha = sha256(a.boundary_receipt) if a.boundary_receipt else None
    if a.boundary_mode == "typed" and a.arm not in ("hybrid_v3", "hybrid_v3_shuffled"):
        raise SystemExit("typed boundary mode requires a hybrid_v3 arm")
    device = torch.device(a.device)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())) and not a.resume:
        raise SystemExit(f"refusing to write into a non-empty run directory: {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    langs = {x.strip() for x in a.languages.split(",") if x.strip()}
    host_langs = {x.strip() for x in a.host_languages.split(",") if x.strip()}
    last_step = min(a.steps, a.stop_at) if a.stop_at else a.steps
    save_steps = {int(x) for x in a.save_every.split(",") if x.strip()} | {0, last_step}
    random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest
    import train_cpe_distill as legacy
    sources = {"upbn/train.py": sha256(Path(__file__)), "upbn/encoder.py": sha256(HERE / "encoder.py"),
               "upbn/schema_v3.py": sha256(HERE / "schema_v3.py"), "upbn/phonetics_v2.py": sha256(HERE / "phonetics_v2.py"),
               "train_cpe_distill.py": sha256(Path(legacy.__file__))}

    model, mimi = make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha, tok_sha = sha256(a.model_dir / "model.safetensors"), sha256(a.model_dir / "tokenizer.json")
    train_sha, dev_sha = sha256(a.train_manifest), sha256(a.dev_manifest)

    train_raw = filtered(read_manifest(a.train_manifest, 0, []), langs)
    dev_raw = filtered(read_manifest(a.dev_manifest, 0, []), langs)
    host_raw = filtered(read_manifest(a.host_manifest, 0, []), host_langs) if a.host_manifest else []
    seg_cfg = v2.SegmenterConfig(stress="attach", feature_version=2, keep_punctuation=True)
    holdout = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in a.holdout_segments.split(",") if s.strip()}
    removed_holdout = 0
    if holdout:
        keep = [r for r in train_raw
                if not any(v2.base_segment_key(t.text) in holdout for t in v2.segment_utterance(r["ipa"], seg_cfg))]
        removed_holdout, train_raw = len(train_raw) - len(keep), keep
    if a.max_train_rows:
        train_raw = sorted(train_raw, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[:a.max_train_rows]
    if not train_raw:
        raise RuntimeError("no training rows after filters")
    if {(str(r["language"]), str(r["speaker"])) for r in train_raw} & {(str(r["language"]), str(r["speaker"])) for r in dev_raw}:
        raise RuntimeError("train/dev speaker overlap")
    train_files = {(str(r["language"]), str(r["filename"])) for r in train_raw}
    if train_files & {(str(r["language"]), str(r["filename"])) for r in host_raw + dev_raw}:
        raise RuntimeError("train rows also appear in dev/host")
    train_raw, drop_pt = assign_independent_prompts(train_raw, train_raw, a.seed)
    dev_raw, drop_pd = assign_independent_prompts(dev_raw, dev_raw, a.seed + 1)
    host_raw, drop_ph = assign_independent_prompts(host_raw, host_raw, a.seed + 2)
    for r in train_raw + dev_raw + host_raw:
        if os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"])):
            raise RuntimeError(f"prompt equals target recording: {r['filename']}")

    parent = None
    ck = None
    if a.resume or a.init_from:
        src = a.resume or a.init_from
        ck = torch.load(src, map_location="cpu", weights_only=False)
        if ck.get("schema") != CHECKPOINT_SCHEMA:
            raise SystemExit(f"{src} is not a {CHECKPOINT_SCHEMA} checkpoint")
        if ck["cpe_config"]["arm"] != a.arm:
            raise SystemExit(f"arm mismatch: checkpoint {ck['cpe_config']['arm']} vs --arm {a.arm}")
        if ck["cpe_config"].get("boundary_mode", "none") != a.boundary_mode:
            raise SystemExit("boundary mode mismatch between checkpoint and requested run")
        if bool(ck["cpe_config"].get("phonetic_word_boundaries", False)) != a.phonetic_word_boundaries:
            raise SystemExit("phonetic word-boundary policy mismatch between checkpoint and requested run")
        prior = ck.get("config", {})
        # A resume is an exact continuation.  An init-from is a deliberate
        # fork: it must load the same tensor contract and foundation, but may
        # choose a new receipt, manifest, seed or recipe.
        if a.resume:
            checks = {
                "boundary_receipt_sha256": receipt_sha, "train_manifest_sha256": train_sha,
                "dev_manifest_sha256": dev_sha, "model_sha256": model_sha,
                "tokenizer_sha256": tok_sha, "sources": sources, "trim_silence_env": trim_env,
                "seed": a.seed, "batch_size": a.batch_size, "accum": a.accum, "steps": a.steps,
                "languages": sorted(langs), "max_seconds": a.max_seconds, "prompt_seconds": a.prompt_seconds,
                "lr_backbone": a.lr_backbone, "lr_encoder": a.lr_encoder,
                "flow_batch_multiplier": a.flow_batch_multiplier, "text_dropout": a.text_dropout,
                "voice_dropout": a.voice_dropout, "lr_min_ratio": a.lr_min_ratio, "warmup": a.warmup,
                "encoder_warmstart": a.encoder_warmstart, "weight_decay": a.weight_decay,
                "clip": a.clip, "ema_decay": a.ema_decay, "eos_weight": a.eos_weight,
                "eval_seed": a.eval_seed, "holdout": sorted(holdout), "max_train_rows": a.max_train_rows,
                "recipe": a.recipe, "eval_every": a.eval_every, "save_every": a.save_every,
                "rolling_every": a.rolling_every, "boundary_mode": a.boundary_mode,
                "phonetic_word_boundaries": a.phonetic_word_boundaries,
            }
            for key, value in checks.items():
                fallback = {"boundary_mode": "none", "phonetic_word_boundaries": False}.get(key)
                if prior.get(key, fallback) != value:
                    raise SystemExit(f"{key} mismatch between checkpoint and requested run")
        else:
            for key, value in (("model_sha256", model_sha), ("tokenizer_sha256", tok_sha),
                               ("boundary_mode", a.boundary_mode),
                               ("phonetic_word_boundaries", a.phonetic_word_boundaries)):
                # Historical checkpoints predate the optional prosody keys.
                # Their absent values mean the immutable legacy contract, not
                # a mismatch with a requested baseline fork.
                fallback = {"boundary_mode": "none", "phonetic_word_boundaries": False}.get(key)
                if prior.get(key, fallback) != value:
                    raise SystemExit(f"{key} mismatch between checkpoint and requested fork")
        if bool(ck["cpe_config"].get("keep_punctuation", True)) is not True:
            raise SystemExit("checkpoint keep_punctuation policy is incompatible with the prosody contract")
        parent = {"path": str(src), "sha256": sha256(src), "step": int(ck["step"]), "mode": "resume" if a.resume else "fork"}
        enc = build_encoder(ck["cpe_config"], ck["cpe"]).to(device)
        model.load_state_dict(ck["model"], strict=True)
    else:
        target_norm = float(model.flow_lm.conditioner.embed.weight.detach().float().norm(dim=-1).median())
        enc = UPBEncoder.build_for_corpus(a.arm, train_raw, seed=a.seed, d_model=model.flow_lm.dim, d_enc=a.d_enc,
                                          target_norm=target_norm, lang_dropout=a.lang_dropout, lang_rank=a.lang_rank,
                                          interaction_dropout=a.interaction_dropout, boundary_mode=a.boundary_mode,
                                          phonetic_word_boundaries=a.phonetic_word_boundaries,
                                          keep_punctuation=True).to(device)

    from pocket_tts.data.audio_utils import convert_audio
    tokenizer = model.flow_lm.conditioner.tokenizer
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=tokenizer, convert_audio=convert_audio, device=device,
                    max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    train_items, long_t = cache(train_raw)
    dev_items, long_d = cache(dev_raw)
    host_items, long_h = cache(host_raw)
    attach_boundary_events(train_items, train_raw, "train", required=a.boundary_mode == "typed")
    attach_boundary_events(dev_items, dev_raw, "dev", required=a.boundary_mode == "typed")
    attach_boundary_events(host_items, host_raw, "host", required=a.boundary_mode == "typed")
    split_feat_stats: dict[str, dict[str, int]] = {}
    for name, items in (("train", train_items), ("dev", dev_items), ("host", host_items)):
        totals: dict[str, int] = {}
        for it in items:
            kwargs = {}
            if a.boundary_mode == "typed":
                kwargs["boundary_events"] = [it.get("boundary_events")]
                kwargs["boundary_known"] = [it.get("boundary_known")]
            pk = enc.featurize_texts([it["ipa"]], [it.get("language")], device=torch.device("cpu"),
                                     unknown_language="error" if name == "train" else "null", **kwargs)
            n = int(pk["lengths"][0])
            it["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}
            for k, value in pk["stats"].items():
                if isinstance(value, (int, float)):
                    totals[k] = totals.get(k, 0) + int(value)
        split_feat_stats[name] = totals
    if a.boundary_mode == "typed" and split_feat_stats.get("train", {}).get("boundary_events", 0) <= 0:
        raise RuntimeError("typed boundary training manifest contains no attached boundary events")
    if len(train_items) < a.batch_size:
        raise RuntimeError(f"insufficient train rows: {len(train_items)}")

    for p in model.parameters():
        p.requires_grad_(True)
    model.flow_lm.conditioner.embed.weight.requires_grad_(False)   # bypassed by the encoder: never trained, never decayed
    for p in mimi.parameters():
        p.requires_grad_(False)
    backbone = [p for p in model.parameters() if p.requires_grad]
    encoder_params = list(enc.parameters())
    opt = torch.optim.AdamW([
        {"params": backbone, "lr": a.lr_backbone, "weight_decay": a.weight_decay, "name": "backbone"},
        {"params": encoder_params, "lr": a.lr_encoder, "weight_decay": 0.0, "name": "upb_encoder"},
    ], betas=(0.9, 0.95))
    named = {f"model.{k}": p for k, p in model.named_parameters() if p.requires_grad}
    named.update({f"cpe.{k}": p for k, p in enc.named_parameters()})
    ema = EMA(named, a.ema_decay) if a.ema_decay > 0 else None

    step, order, order_pos, passes = 0, [], 0, 0
    if a.resume:
        opt.load_state_dict(ck["optimizer"])
        step, order, order_pos, passes = int(ck["step"]), list(ck["sampler_order"]), int(ck["sampler_pos"]), int(ck["completed_passes"])
        random.setstate(ck["rng_python"])
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        set_flow_rng_state(model, ck.get("rng_flow"))
        if ema is not None and ck.get("ema") is not None:
            ema.shadow = {k: v.to(device).float() for k, v in ck["ema"].items()}
    elif ema is not None and ck is not None and ck.get("ema") is not None:
        ema.shadow = {k: v.to(device).float() for k, v in ck["ema"].items()}
    del ck

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    config.update({
        "parent": parent, "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "sources": sources,
        "feature_version": 3 if a.arm.startswith("hybrid_v3") else 2, "contract_revision": 2,
        "train_rows": len(train_items), "dev_rows": len(dev_items), "host_rows": len(host_items),
        "train_seconds": float(sum(float(r.get("duration") or 0) for r in train_items)),
        "train_manifest_sha256": train_sha, "dev_manifest_sha256": dev_sha,
        "boundary_mode": a.boundary_mode, "boundary_receipt_sha256": sha256(a.boundary_receipt) if a.boundary_receipt else None,
        "segmenter": enc.cfg.segmenter.to_json(),
        "removed_holdout_rows": removed_holdout, "holdout": sorted(holdout),
        "dropped": {"prompt_train": drop_pt, "prompt_dev": drop_pd, "prompt_host": drop_ph,
                    "long_train": long_t, "long_dev": long_d, "long_host": long_h},
        "languages": sorted(langs), "featurization_train": split_feat_stats.get("train", {}),
        "featurization": split_feat_stats,
        "trim_silence_env": trim_env,
        "rows_by_language": {lg: sum(str(r["language"]) == lg for r in train_items) for lg in sorted({str(r["language"]) for r in train_items})},
        "trainable_backbone_parameters": sum(p.numel() for p in backbone),
        "trainable_encoder_parameters": sum(p.numel() for p in encoder_params),
        "effective_batch": a.batch_size * a.accum, "flow_draws_per_step": a.batch_size * a.accum * a.flow_batch_multiplier,
    })
    (a.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n")
    (a.out / "cpe_config.json").write_text(json.dumps(enc.cfg.to_json(), ensure_ascii=False, indent=2) + "\n")
    telemetry, progress = a.out / "train_telemetry.jsonl", a.out / "progress.jsonl"
    t0 = time.time()

    def save(step_now: int, rolling: bool = False) -> None:
        stem = "rolling_checkpoint" if rolling else f"checkpoint_{step_now:06d}"
        path = a.out / f"{stem}.pt"
        if path.exists() and not rolling:
            return
        payload = {
            "schema": CHECKPOINT_SCHEMA, "step": step_now, "model": model.state_dict(), "cpe": enc.state_dict(),
            "cpe_config": enc.cfg.to_json(), "ema": ema.shadow if ema is not None else None,
            "optimizer": opt.state_dict(), "sampler_order": order, "sampler_pos": order_pos,
            "completed_passes": passes, "rng_python": random.getstate(), "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "rng_flow": flow_rng_state(model), "config": config, "parent": parent, "exposure_rows": step_now * a.batch_size * a.accum,
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        index = a.out / f"{stem}.json"
        if rolling and index.exists():
            index.unlink()                      # never leave an index that describes the previous rolling state
        os.replace(tmp, path)
        index.write_text(json.dumps({
            "schema": "upb-native-checkpoint-index/2", "step": step_now, "full": str(path), "full_sha256": sha256(path),
            "arm": a.arm, "parent": parent, "exposure_rows": payload["exposure_rows"]}, indent=2) + "\n")

    def evaluate(step_now: int) -> dict:
        rec = {"step": step_now, "dev": eval_loss(model, enc, dev_items, a.batch_size, device, a.eval_seed),
               "dev_uncond": eval_loss(model, enc, dev_items, a.batch_size, device, a.eval_seed, force_null=True),
               "host": eval_loss(model, enc, host_items, a.batch_size, device, a.eval_seed + 1) if host_items else None}
        if ema is not None and step_now > 0:
            ema.swap()
            rec["dev_ema"] = eval_loss(model, enc, dev_items, a.batch_size, device, a.eval_seed)
            rec["host_ema"] = eval_loss(model, enc, host_items, a.batch_size, device, a.eval_seed + 1) if host_items else None
            ema.swap()
        with progress.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    history = []
    if step == 0:
        save(0)
        history.append(evaluate(0))
    model.train(); enc.train()
    groups = {g["name"]: g for g in opt.param_groups}
    if step == 0:
        # arms initialise different tensors and would otherwise enter step 1 with different noise / dropout draws
        torch.manual_seed(a.seed + 1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(a.seed + 1)

    first_step = step
    while step < last_step:
        step += 1
        groups["backbone"]["lr"] = a.lr_backbone * lr_factor(step, a.steps, a.warmup, a.lr_min_ratio, a.encoder_warmstart)
        groups["upb_encoder"]["lr"] = a.lr_encoder * lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        opt.zero_grad(set_to_none=True)
        agg = {"total": 0.0, "flow": 0.0, "eos": 0.0, "dropped_text": 0, "dropped_voice": 0}
        for _ in range(a.accum):
            idx: list[int] = []
            while len(idx) < a.batch_size:
                if order_pos >= len(order):
                    order = list(range(len(train_items)))
                    random.shuffle(order)
                    order_pos, passes = 0, passes + 1
                take = order[order_pos:order_pos + a.batch_size - len(idx)]
                order_pos += len(take)
                idx.extend(take)
            loss, m = native_loss(model, enc, collate([train_items[i] for i in idx], device),
                                  text_dropout=a.text_dropout, voice_dropout=a.voice_dropout,
                                  fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            (loss / a.accum).backward()
            for k in agg:
                agg[k] += m[k] / a.accum if k in ("total", "flow", "eos") else m[k]
        gn_b = float(torch.nn.utils.clip_grad_norm_(backbone, a.clip))
        gn_e = float(torch.nn.utils.clip_grad_norm_(encoder_params, a.clip))
        opt.step()
        if ema is not None:
            ema.update(step)
        if step % 50 == 0 or step - first_step < 10:    # the first steps after a (re)start feed the resume check
            rec = {**agg, "step": step, "grad_norm_backbone": gn_b, "grad_norm_encoder": gn_e,
                   "lr_backbone": groups["backbone"]["lr"], "lr_encoder": groups["upb_encoder"]["lr"],
                   "completed_passes": passes, "exposure_rows": step * a.batch_size * a.accum,
                   "elapsed_s": time.time() - t0}
            with telemetry.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if step in save_steps:
            save(step)
        elif a.rolling_every and step % a.rolling_every == 0:
            save(step, rolling=True)
        if step % a.eval_every == 0 or step == last_step:
            history.append(evaluate(step))

    result = {"schema": "upb-native-joint-result/2", "status": "COMPLETE" if step == a.steps else "STOPPED",
              "arm": a.arm, "steps": step, "elapsed_s": time.time() - t0, "parent": parent, "train_rows": len(train_items),
              "exposure_rows": step * a.batch_size * a.accum, "history": history,
              "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt"), "config": config}
    (a.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": "COMPLETE", "arm": a.arm, "steps": step, "last": history[-1] if history else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
