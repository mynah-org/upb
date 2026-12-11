"""Torch side of the interface experiments.

API dependencies (Pocket TTS trainer, verified against source at 9e8413e):
  training.args.TrainArgs / FlowArgs / OptimArgs
  training.modules.builders.build_models(args) -> (TrainableTTS, mimi, config)
  TrainableTTS.backbone_z(module, normalized_latents, text_tokens, voice_latents,
                          num_voice_prompt_frames, cfg_dropout) -> z [B, T, dim]
      z[:, t] conditions the heads for frame t; rows are gathered at their own prefix
      length, so student and teacher z are frame-aligned even when their text lengths differ.
  TrainableTTS.flow.loss(partial(flow_lm.flow_net, z), noise, target) -> (loss [N], metrics, t)
  flow_lm.conditioner.embed (nn.Embedding(n_bins + 1, dim)); conditioner.forward = embed (+ proj)
  training.modules.conditioner pads text with id ``embed.num_embeddings - 1``.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .ipa import FEATURE_NAMES, segment_features
from .vocab import ContractError, InterfaceVocab

EMBEDDING_MODES = ("pretrained", "hybrid", "atomic_fresh", "factorized", "factorized_shuffled")


# --------------------------------------------------------------------------- model loading
@contextlib.contextmanager
def working_directory(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def build_trainable(model_dir: Path, pocket_root: Path, batch_size: int, device: torch.device):
    """The pretrained model through the trainer's own builder, plus a frozen deep copy as teacher."""
    sys.path.insert(0, str(pocket_root))
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models

    with working_directory(model_dir):  # model.yaml may name its weights relative to the folder
        args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, batch_size=batch_size,
                         compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0,
                         flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
        model, mimi, _ = build_models(args)
    model, mimi = model.to(device).eval(), mimi.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    fl = model.flow_lm
    if getattr(fl.conditioner, "proj", None) is not None:
        raise ContractError("low-rank text tables (conditioner.proj) are not supported")
    if model.distill_teacher is not None or model.head_teacher is not None:
        raise ContractError("build_models attached a distillation teacher; expected a plain model")
    teacher = copy.deepcopy(fl).eval()
    return model, mimi, teacher


# --------------------------------------------------------------------------- embedding
class InterfaceEmbedding(nn.Module):
    """Drop-in for ``conditioner.embed``.

    row vector = atomic_scale[row] * weight[row] + features[row] @ feature_proj
    """

    def __init__(self, weight: torch.Tensor, atomic_scale: torch.Tensor, features: torch.Tensor | None,
                 feature_proj: torch.Tensor | None):
        super().__init__()
        if (features is None) != (feature_proj is None):
            raise ContractError("features and feature_proj must be given together")
        self.weight = nn.Parameter(weight.clone())
        self.register_buffer("atomic_scale", atomic_scale.clone().view(-1, 1).to(weight.dtype))
        if features is not None:
            if features.shape[0] != weight.shape[0] or feature_proj.shape != (features.shape[1], weight.shape[1]):
                raise ContractError("feature tensors do not match the table")
            self.register_buffer("features", features.clone().to(weight.dtype))
            self.feature_proj = nn.Parameter(feature_proj.clone())
        else:
            self.features, self.feature_proj = None, None
        self.num_embeddings, self.embedding_dim = weight.shape
        self.padding_idx = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(ids, self.weight) * self.atomic_scale[ids]
        if self.features is not None:
            out = out + self.features[ids] @ self.feature_proj
        return out

    def export(self) -> dict[str, torch.Tensor]:
        out = {"embed.weight": self.weight.detach().cpu(), "embed.atomic_scale": self.atomic_scale.detach().cpu()}
        if self.features is not None:
            out["embed.features"] = self.features.detach().cpu()
            out["embed.feature_proj"] = self.feature_proj.detach().cpu()
        return out

    @classmethod
    def from_export(cls, state: dict[str, torch.Tensor], vocab: InterfaceVocab) -> "InterfaceEmbedding":
        w = state["embed.weight"]
        if w.shape[0] != vocab.total_rows:
            raise ContractError(f"checkpoint table has {w.shape[0]} rows, contract has {vocab.total_rows}")
        return cls(w, state["embed.atomic_scale"], state.get("embed.features"), state.get("embed.feature_proj"))


def feature_matrix(vocab: InterfaceVocab, shuffle_seed: int | None, allow_unknown: bool) -> torch.Tensor:
    """[total_rows, F]; zero for pretrained pieces, language tokens and padding."""
    m = torch.zeros(vocab.total_rows, len(FEATURE_NAMES))
    rows = sorted(vocab.rows.values(), key=lambda r: r.key)
    vectors = [segment_features(r.segment, r.initial, allow_unknown) for r in rows]
    if shuffle_seed is not None:
        # a derangement of the feature rows: same sharing structure, wrong phonetics
        order = list(range(len(rows)))
        rng = random.Random(shuffle_seed)
        for _ in range(1000):
            rng.shuffle(order)
            if all(i != j for i, j in enumerate(order)) or len(order) < 2:
                break
        else:
            raise ContractError("could not derange the feature rows")
        vectors = [vectors[j] for j in order]
    for r, vec in zip(rows, vectors):
        m[r.id] = torch.tensor(vec)
    return m


def make_embedding(mode: str, pretrained: torch.Tensor, vocab: InterfaceVocab, seed: int,
                   allow_unknown: bool = False) -> InterfaceEmbedding:
    if mode not in EMBEDDING_MODES:
        raise ContractError(f"unknown embedding mode {mode!r}")
    if pretrained.shape[0] != vocab.base_rows:
        raise ContractError(f"pretrained table has {pretrained.shape[0]} rows, contract expects {vocab.base_rows}")
    dim = pretrained.shape[1]
    gen = torch.Generator().manual_seed(seed)
    table = torch.zeros(vocab.total_rows, dim, dtype=pretrained.dtype)
    table[: vocab.base_rows] = pretrained.detach().cpu()
    scale = torch.ones(vocab.total_rows)
    seg_ids = [r.id for r in vocab.rows.values()]
    if mode in ("pretrained", "hybrid"):
        for r in vocab.created:
            table[r.id] = table[r.init_ids].mean(0)
    else:
        if vocab.reuse_native:
            raise ContractError(f"embedding mode {mode!r} needs a contract built with reuse_native=False, "
                                "so that segment rows share nothing with pretrained pieces")
        row_std = float(pretrained.detach().float().std())
        for r in vocab.created:
            table[r.id] = torch.randn(dim, generator=gen) * row_std
    features = proj = None
    if mode in ("hybrid", "factorized", "factorized_shuffled"):
        features = feature_matrix(vocab, seed if mode == "factorized_shuffled" else None, allow_unknown)
        if mode == "hybrid":
            proj = torch.zeros(features.shape[1], dim)  # exact parity with "pretrained" at step 0
        else:
            active = features[seg_ids].sum(1).clamp_min(1).mean()
            row_std = float(pretrained.detach().float().std())
            proj = torch.randn(features.shape[1], dim, generator=gen) * row_std / float(active) ** 0.5
            scale[seg_ids] = 0.0  # segment rows are purely feature-composed
    return InterfaceEmbedding(table, scale, features, proj)


# --------------------------------------------------------------------------- trainable state
def layer_prefixes(indices: list[int]) -> tuple[str, ...]:
    return tuple(f"layers.{i}." for i in indices)


def set_trainable(fl, embed: InterfaceEmbedding, layers: list[int]) -> dict[str, list[nn.Parameter]]:
    n_layers = len(fl.transformer.layers)
    bad = [i for i in layers if not 0 <= i < n_layers]
    if bad:
        raise ContractError(f"layers {bad} do not exist (the backbone has {n_layers})")
    # Validate before changing requires_grad state.  Callers use this as a
    # contract check; a rejected request must not leave a previously prepared
    # model frozen and make the next backward pass fail.
    for p in fl.parameters():
        p.requires_grad_(False)
    groups = {"embed": [p for p in embed.parameters()], "layers": []}
    for p in groups["embed"]:
        p.requires_grad_(True)
    for name, p in fl.transformer.named_parameters():
        if name.startswith(layer_prefixes(layers)):
            p.requires_grad_(True)
            groups["layers"].append(p)
    return groups


def export_state(fl, layers: list[int]) -> dict[str, torch.Tensor]:
    state = fl.conditioner.embed.export()
    for name, t in fl.transformer.state_dict().items():
        if name.startswith(layer_prefixes(layers)):
            state[f"transformer.{name}"] = t.detach().cpu()
    return state


def install_state(fl, state: dict[str, torch.Tensor], vocab: InterfaceVocab, layers: list[int]) -> None:
    """Load an exported state into a pretrained FlowLM. Every tensor must be consumed."""
    if getattr(fl.conditioner, "proj", None) is not None:
        raise ContractError("low-rank text tables (conditioner.proj) are not supported")
    fl.conditioner.embed = InterfaceEmbedding.from_export(state, vocab).to(fl.bos_emb.device, fl.bos_emb.dtype)
    own = fl.transformer.state_dict()
    expected = {f"transformer.{n}" for n in own if n.startswith(layer_prefixes(layers))}
    given = {k for k in state if k.startswith("transformer.")}
    if expected != given:
        raise ContractError(f"layer tensors do not match layers {layers}: "
                            f"missing {sorted(expected - given)[:3]}, unexpected {sorted(given - expected)[:3]}")
    with torch.no_grad():
        for key in sorted(given):
            name = key.removeprefix("transformer.")
            if own[name].shape != state[key].shape:
                raise ContractError(f"shape mismatch for {key}")
            own[name].copy_(state[key].to(own[name].device, own[name].dtype))


# --------------------------------------------------------------------------- batches and losses
@dataclass
class Batch:
    latents: torch.Tensor  # [B, T+1, C] raw codec latents, one extra frame for the EOS target
    mask: torch.Tensor  # [B, T+1] valid frames; the first False of every row is its EOS target
    voice: torch.Tensor  # [B, Tv, C]
    voice_frames: torch.Tensor  # [B] (CPU)
    rows: list[dict]


def make_batch(items: list[dict], device: torch.device) -> Batch:
    c = items[0]["latents"].shape[-1]
    t = max(x["latents"].shape[0] for x in items) + 1
    v = max(x["voice"].shape[0] for x in items)
    lat = torch.zeros(len(items), t, c, device=device)
    mask = torch.zeros(len(items), t, dtype=torch.bool, device=device)
    voice = torch.zeros(len(items), v, c, device=device)
    frames = []
    for i, x in enumerate(items):
        n, m = x["latents"].shape[0], x["voice"].shape[0]
        if n < 1 or m < 1:
            raise ContractError(f"empty latents for {x['filename']}")
        lat[i, :n], mask[i, :n], voice[i, :m] = x["latents"].to(device), True, x["voice"].to(device)
        frames.append(m)
    check_mask(mask)
    return Batch(lat, mask, voice, torch.tensor(frames), items)


def check_mask(mask: torch.Tensor) -> None:
    """Valid frames must be a non-empty prefix and every row must keep one invalid frame."""
    lengths = mask.sum(1)
    prefix = torch.arange(mask.shape[1], device=mask.device)[None, :] < lengths[:, None]
    if not torch.equal(prefix, mask) or bool((lengths < 1).any()) or bool((lengths >= mask.shape[1]).any()):
        raise ContractError("invalid mask: each row needs a contiguous valid prefix and a terminal EOS slot")


def interface_losses(model, teacher, batch: Batch, student_tokens: list[torch.Tensor],
                     teacher_tokens: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Frozen-teacher z distillation + LSD flow loss + EOS loss, all teacher-forced on the same audio.

    Returned tensors: scalars ``distill``, ``flow``, ``eos`` and per-row ``distill_rows`` [B]."""
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    z = model.backbone_z(fl, normalized, [t.cpu() for t in student_tokens], batch.voice, batch.voice_frames,
                         cfg_dropout=False)
    with torch.no_grad():
        z_t = model.backbone_z(teacher, normalized, [t.cpu() for t in teacher_tokens], batch.voice,
                               batch.voice_frames, cfg_dropout=False)
    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)  # valid frames plus the first invalid one
    per_frame = (z - z_t).square().mean(-1) * shifted
    distill_rows = per_frame.sum(1) / shifted.sum(1).clamp_min(1)
    distill = per_frame.sum() / shifted.sum().clamp_min(1)

    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    eos = ((is_eos * F.softplus(-logits) + ~is_eos * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)

    sel_z, target = z[mask], normalized[mask]
    noise = torch.randn_like(target)
    if getattr(model.flow, "fp32_loss", False):
        sel_z, target, noise = sel_z.float(), target.float(), noise.float()
    flow_vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, target)
    return {"distill": distill, "flow": flow_vec.mean(), "eos": eos, "distill_rows": distill_rows.detach()}


def weighted(losses: dict[str, torch.Tensor], w: dict[str, float]) -> torch.Tensor:
    return w["distill"] * losses["distill"] + w["flow"] * losses["flow"] + w["eos"] * losses["eos"]


# --------------------------------------------------------------------------- audio
def read_audio(path: str, sample_rate: int, max_seconds: float | None, crop_seconds: float | None):
    """Mono float tensor [1, n] at ``sample_rate``. ``max_seconds`` rejects (never crops) long files;
    ``crop_seconds`` keeps only the head (voice prompts)."""
    import soundfile as sf
    from pocket_tts.data.audio_utils import convert_audio

    info = sf.info(str(path))
    if max_seconds is not None and info.duration > max_seconds:
        return None
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, sample_rate, 1).clamp(-1, 1)
    if crop_seconds is not None:
        wav = wav[..., : int(crop_seconds * sample_rate)]
    return wav


def encode_latents(mimi, wav: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        return mimi.encode_to_latent(wav[None].to(device)).float().cpu()[0]


def save_checkpoint(path: Path, state: dict[str, torch.Tensor], meta: dict) -> None:
    import safetensors.torch
    safetensors.torch.save_file(state, str(path))
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_checkpoint(path: Path, vocab: InterfaceVocab, model_sha256: str) -> tuple[dict[str, torch.Tensor], dict]:
    import safetensors.torch
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        raise ContractError(f"missing checkpoint or its metadata: {path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["contract_sha256"] != vocab.to_json()["contract_sha256"]:
        raise ContractError("checkpoint was trained with a different interface contract")
    if meta["base_model_sha256"] != model_sha256:
        raise ContractError("checkpoint was trained from a different base model")
    return safetensors.torch.load_file(str(path)), meta
