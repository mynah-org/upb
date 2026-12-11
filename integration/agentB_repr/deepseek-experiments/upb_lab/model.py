"""Model plumbing: build the real Pocket model, expand the text table, select
trainable groups, save/load an interface checkpoint, decode audio.

Everything that touches the installed ``pocket_tts``/``training`` packages is
inside a function, so the pure modules and their CPU tests import without a
model checkout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .features import DEFAULT_SPACE, FeatureSpace, features_of_key
from .vocab import SegmentVocabulary


# --------------------------------------------------------------------------- conditioning


class MaskedEmbedding(nn.Embedding):
    """An embedding whose frozen rows receive exactly zero gradient.

    ``trainable_mask`` selects rows.  Rows that are not trainable are replaced
    by their detached value in the forward pass, so a shared pretrained row can
    never be moved by an arm that is only supposed to learn new rows.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("trainable_mask", torch.ones(self.num_embeddings, dtype=torch.bool),
                             persistent=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = self.trainable_mask.to(self.weight.dtype)[:, None]
        weight = self.weight * mask + self.weight.detach() * (1.0 - mask)
        return F.embedding(tokens, weight, self.padding_idx, self.max_norm, self.norm_type,
                           self.scale_grad_by_freq, self.sparse)


class FactorizedConditioner(nn.Module):
    """``embed(tokens)`` or ``embed(tokens) + feat_proj(feat_table[tokens])``.

    Exposes ``.embed`` (an ``nn.Embedding``) because
    ``training.modules.conditioner`` reads ``fl.conditioner.embed.num_embeddings``
    to pick the id used to fill masked text positions.
    """

    def __init__(self, base: nn.Embedding, tokenizer, feature_table: torch.Tensor | None = None,
                 feature_dim: int = 0):
        super().__init__()
        self.embed = base
        self.tokenizer = tokenizer
        self.feature_dim = int(feature_dim)
        if feature_table is None or feature_dim == 0:
            self.register_buffer("feature_table", torch.zeros(self.embed.num_embeddings, 0))
            self.feat_proj = None
        else:
            self.register_buffer("feature_table", feature_table)
            self.feat_proj = nn.Linear(feature_dim, base.embedding_dim, bias=False)
            nn.init.zeros_(self.feat_proj.weight)
        self.proj = None

    @property
    def dim(self) -> int:
        return int(self.embed.embedding_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = self.embed(tokens)
        if self.feat_proj is not None:
            out = out + self.feat_proj(self.feature_table[tokens])
        return out

    def extra_repr(self) -> str:
        return f"rows={self.embed.num_embeddings}, dim={self.dim}, features={self.feature_dim}"


def build_model(model_dir: str | Path, pocket_root: str | Path, *, device: str | torch.device = "cpu",
                float32: bool = True):
    """The real trainable model + frozen Mimi, loaded from a released snapshot."""
    import os
    import sys

    old_cwd = Path.cwd()
    sys.path.insert(0, str(pocket_root))
    model_dir = Path(model_dir)
    from training.args import TrainArgs
    from training.modules.builders import build_models

    os.chdir(model_dir)
    try:
        args = TrainArgs(
            model_config="model.yaml",
            start_from_pretrained=True,
            batch_size=1,
            compile=False,
            flow_batch_multiplier=1,
            text_dropout=0.0,
            voice_dropout=0.0,
            sample_sentences=[],
            distill_cfg_coef=1.0,  # gives us the frozen teacher copy
        )
        model, mimi, config = build_models(args)
    finally:
        os.chdir(old_cwd)
    model = model.to(device).eval()
    mimi = mimi.to(device).eval()
    teacher = getattr(model, "distill_teacher", None)
    if teacher is not None:
        teacher = teacher.to(device).eval()
    return model, mimi, config, teacher


def tokenizer_of(model_or_teacher) -> object:
    return model_or_teacher.flow_lm.conditioner.tokenizer if hasattr(model_or_teacher, "flow_lm") \
        else model_or_teacher.conditioner.tokenizer


def cast_float32(module: nn.Module) -> nn.Module:
    """The released Mixed23 snapshot is float32; keep it that way.

    A student whose table is float64 or bf16 would make the parity check
    meaningless, so the cast is explicit and recorded.
    """
    return module.to(torch.float32)


# --------------------------------------------------------------------------- table expansion


def expand_embedding(model, vocab: SegmentVocabulary, feature_table: torch.Tensor | None = None,
                     device: str | torch.device | None = None) -> tuple[nn.Embedding, dict]:
    """Replace the text table with the contract's rows (pretrained rows copied verbatim).

    ``device=None`` (the default) keeps the table where the pretrained one lives:
    a CPU default here would silently move a CUDA model's conditioner to the host
    and every later forward would fail with a device mismatch.
    """
    fl = model.flow_lm
    old = fl.conditioner.embed
    device = old.weight.device if device is None else torch.device(device)
    base_size = int(old.num_embeddings) - 1  # last pretrained row is the padding row
    if base_size != vocab.base_size:
        raise ValueError(f"contract base_size={vocab.base_size} but the model's tokenizer has "
                         f"{base_size} rows")
    n_rows = max(vocab.n_rows, old.num_embeddings + 1)
    new = MaskedEmbedding(n_rows, old.embedding_dim, padding_idx=None, device=device)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[: old.num_embeddings] = old.weight.detach()
        for key, spec in sorted(vocab.specs.items(), key=lambda kv: kv[1].id):
            if spec.native:
                continue
            if spec.init_sources:
                new.weight[spec.id] = old.weight[spec.init_sources].mean(0)
            else:
                new.weight[spec.id] = old.weight[1].detach() if old.num_embeddings > 1 else 0.0
    groups = {
        "pretrained_rows": int(old.num_embeddings),
        "invented_rows": len(vocab.invented()),
        "n_rows": int(n_rows),
        "pad_row": vocab.pad_id,
        "fill_row": int(n_rows - 1),
        "fill_row_is_symbol": bool(n_rows - 1 in set(vocab.rows.values())),
    }
    conditioner = FactorizedConditioner(new, fl.conditioner.tokenizer, feature_table,
                                       feature_dim=0 if feature_table is None else feature_table.shape[1])
    conditioner = conditioner.to(device)
    fl.conditioner = conditioner
    return new, groups


def assert_token_ids(flow_lm, tokens, where: str = "") -> dict:
    """Host-side check that every id is a real row of the *installed* text table.

    Run on python ints before the forward: on CUDA an out-of-range id is an asynchronous
    device assert reported at an unrelated later line, and it poisons the context. The last
    row is the masked-fill row of ``build_sequences_with_conditions`` (a zero vector here):
    an id equal to it is in range but reads no symbol, so it is rejected as well.
    """
    n_rows = int(flow_lm.conditioner.embed.num_embeddings)
    flat = [int(i) for seq in tokens for i in (seq.tolist() if hasattr(seq, "tolist") else seq)]
    if not flat:
        raise ValueError(f"{where}: empty token batch")
    lo, hi = min(flat), max(flat)
    if lo < 0 or hi >= n_rows - 1:
        bad = sorted({i for i in flat if i < 0 or i >= n_rows - 1})
        raise IndexError(f"{where}: token ids {bad[:8]} are outside the usable rows [0, {n_rows - 2}] of the "
                         f"installed text table ({n_rows} rows, last row = masked fill). The ids were "
                         "produced by a contract the table was not expanded for.")
    return {"n_rows": n_rows, "min_id": lo, "max_id": hi}


def add_control_rows(flow_lm, specs: dict[str, str]) -> dict[str, int]:
    """Append padding-control rows to a text table and return their ids.

    ``specs`` maps a control name to what its row must contain:

    * ``"zero"``     a zero row: a position with no symbol content at all;
    * ``"copy:<id>"`` an exact copy of another row: the same content under a
      different id, so identity is separable from content;
    * ``"randn"``    a random row of the same norm as the mean pretrained row (a
      content control that is definitely not a symbol).

    The table grows by ``len(specs) + 1``; the last row is left as the masked-fill
    row that ``training.modules.conditioner`` uses for masked text positions, so a
    control id can never coincide with it.
    """
    cond = flow_lm.conditioner
    old = cond.embed
    old_device, old_dtype = old.weight.device, old.weight.dtype
    n_old = int(old.num_embeddings)
    n_new = n_old + len(specs) + 1
    new = MaskedEmbedding(n_new, old.embedding_dim, padding_idx=None, device=old_device,
                          dtype=old_dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:n_old] = old.weight.detach()
        new.trainable_mask.fill_(False)
        ids: dict[str, int] = {}
        for offset, (name, spec) in enumerate(specs.items()):
            row = n_old + offset
            ids[name] = row
            if spec == "zero":
                new.weight[row].zero_()
            elif spec.startswith("copy:"):
                new.weight[row] = old.weight[int(spec.split(":", 1)[1])].detach()
            elif spec == "randn":
                generator = torch.Generator(device="cpu").manual_seed(0)
                vector = torch.randn(old.embedding_dim, generator=generator, dtype=old_dtype)
                scale = old.weight.detach().norm(dim=1).mean() / vector.norm().clamp_min(1e-8)
                new.weight[row] = (vector * scale).to(old_device)
            else:
                raise ValueError(f"unknown control spec {spec!r}")
    cond.embed = new.to(old_device)
    if getattr(cond, "feature_table", None) is not None and cond.feature_table.numel():
        raise RuntimeError("add_control_rows cannot grow a table that carries a feature_table; "
                           "grow that buffer in the same call")
    return ids


def install_feature_table(model, table: torch.Tensor) -> None:
    """Attach the (frozen) per-row feature matrix to the factorized conditioner."""
    cond = model.flow_lm.conditioner
    if not isinstance(cond, FactorizedConditioner):
        raise TypeError("install_feature_table needs a FactorizedConditioner")
    cond.feature_table = table
    cond.feature_dim = int(table.shape[1])
    cond.feat_proj = nn.Linear(int(table.shape[1]), cond.embed.embedding_dim, bias=False)
    nn.init.zeros_(cond.feat_proj.weight)
    cond.feat_proj = cond.feat_proj.to(cond.embed.weight.device)


def feature_matrix(vocab: SegmentVocabulary, space: FeatureSpace = DEFAULT_SPACE,
                   device=None) -> torch.Tensor:
    """[n_rows, dim] feature rows; a symbol's row holds its own feature vector."""
    table = torch.zeros(vocab.n_rows, space.dim, device=device)
    for key, row_id in vocab.rows.items():
        table[row_id] = torch.tensor(space.vectorize(features_of_key(key)), dtype=torch.float32)
    return table


# --------------------------------------------------------------------------- trainable groups


def set_trainable(model, *, table: str = "frozen", layers: tuple[int, ...] = (),
                  feature_proj: bool = False) -> dict:
    """Freeze everything, then unfreeze exactly the requested parts.

    ``table``: ``frozen`` (no row moves), ``invented`` (only rows the pretrained
    tokenizer did not have), ``all`` (every row, including shared ones -- the
    setting that can damage other languages, so it is measured).
    """
    fl = model.flow_lm
    for parameter in fl.parameters():
        parameter.requires_grad_(False)
    cond = fl.conditioner
    trainable: list[str] = []
    embed = cond.embed
    if table != "frozen":
        embed.weight.requires_grad_(True)
        if isinstance(embed, MaskedEmbedding) and table == "invented":
            invented = getattr(cond, "invented_ids", None)
            if invented is None:
                raise RuntimeError("table='invented' needs mark_invented() first")
            mask = torch.zeros(embed.num_embeddings, dtype=torch.bool)
            mask[torch.tensor(sorted(invented), dtype=torch.long)] = True
            embed.trainable_mask.copy_(mask)
            trainable.append("conditioner.embed.weight[invented rows]")
        else:
            if isinstance(embed, MaskedEmbedding):
                embed.trainable_mask.fill_(True)
            trainable.append("conditioner.embed.weight")
    if feature_proj and getattr(cond, "feat_proj", None) is not None:
        cond.feat_proj.weight.requires_grad_(True)
        trainable.append("conditioner.feat_proj.weight")
    for index in layers:
        for name, parameter in fl.transformer.layers[index].named_parameters():
            parameter.requires_grad_(True)
            trainable.append(f"transformer.layers.{index}.{name}")
    params = [p for p in fl.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters selected")
    return {"table_mode": table, "layers": list(layers), "feature_proj": bool(feature_proj),
            "trainable_names": trainable, "trainable_parameters": int(sum(p.numel() for p in params))}


def mark_invented(model, vocab: SegmentVocabulary) -> list[int]:
    """Record which rows were invented (so ``table='invented'`` is well defined)."""
    ids = [spec.id for spec in vocab.invented()]
    model.flow_lm.conditioner.invented_ids = ids
    return ids


# --------------------------------------------------------------------------- checkpoints


def interface_state(model) -> dict:
    """Only the tensors an interface run can change."""
    cond = model.flow_lm.conditioner
    state = {"conditioner.embed.weight": cond.embed.weight.detach().cpu()}
    if getattr(cond, "feat_proj", None) is not None:
        state["conditioner.feat_proj.weight"] = cond.feat_proj.weight.detach().cpu()
    for name, parameter in model.flow_lm.transformer.named_parameters():
        if parameter.requires_grad:
            state[f"transformer.{name}"] = parameter.detach().cpu()
    return state


def save_interface(model, vocab: SegmentVocabulary, path: str | Path, meta: dict | None = None) -> dict:
    import safetensors.torch

    state = interface_state(model)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(state, str(path))
    digest = sha256_file(Path(path))
    sidecar = {"checkpoint": str(path), "sha256": digest, "vocabulary_digest": vocab.digest(),
               "tensors": sorted(state), "meta": meta or {}}
    Path(str(path) + ".json").write_text(json.dumps(sidecar, indent=1) + "\n")
    return sidecar


def load_interface(model, path: str | Path) -> dict:
    import safetensors.torch

    state = safetensors.torch.load_file(str(path))
    applied = {}
    transformer_params = dict(model.flow_lm.transformer.named_parameters())
    for name, tensor in state.items():
        if name == "conditioner.embed.weight":
            target = model.flow_lm.conditioner.embed.weight
        elif name == "conditioner.feat_proj.weight":
            target = model.flow_lm.conditioner.feat_proj.weight
        elif name.startswith("transformer."):
            target = transformer_params[name[len("transformer."):]]
        else:
            raise KeyError(f"unexpected checkpoint tensor {name!r}")
        if target.shape != tensor.shape:
            raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} vs model {tuple(target.shape)}")
        with torch.no_grad():
            target.copy_(tensor.to(target.device, target.dtype))
        applied[name] = tuple(tensor.shape)
    return applied


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- audio


@torch.no_grad()
def decode_latents(mimi, latents: torch.Tensor, device="cpu") -> torch.Tensor:
    """[B, T, C] raw latents -> waveform [B, 1, samples] through a fresh Mimi state."""
    from pocket_tts.modules.stateful_module import increment_steps, init_states

    latents = latents.to(device)
    ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
    # the decoder runs ``ratio`` internal steps per latent frame; the state is
    # sized in encoder frames (the serving sampler does the same)
    state = init_states(mimi, latents.shape[0], (latents.shape[1] + 2) * ratio)
    audio = mimi.decode_from_latent(latents, state)
    increment_steps(mimi, state, increment=latents.shape[1] * ratio)
    return audio


@torch.no_grad()
def encode_audio(mimi, wav: torch.Tensor) -> torch.Tensor:
    """[1, samples] or [B, 1, samples] audio -> [B, T, C] latents (always batched)."""
    if wav.dim() == 2:
        wav = wav[None]
    if wav.dim() != 3:
        raise ValueError(f"expected [1, samples] or [B, 1, samples], got {tuple(wav.shape)}")
    return mimi.encode_to_latent(wav)


def teacher_sampler(model):
    """A ``TrainableTTS`` view of the frozen teacher.

    The upstream sampler (``TrainableTTS.generate``) is the evaluation sampler
    the released models were chosen on.  Reusing it for the teacher, instead of
    re-implementing the loop, keeps teacher and student sampling identical by
    construction.
    """
    from training.modules.model import TrainableTTS

    teacher = getattr(model, "distill_teacher", None)
    if teacher is None:
        raise RuntimeError("model has no distill_teacher: build it with distill_cfg_coef > 0")
    return TrainableTTS(teacher, model.flow, model.args)


@torch.no_grad()
def generate_latents(model, tokens: list[list[int]], voices: list[torch.Tensor], *,
                     max_frames: int = 375, temp: float = 0.3, cfg_coef: float = 1.0,
                     eos_threshold: float = -1.0, eos_countdown: int = 1,
                     seed: int | None = None, device="cpu") -> list[torch.Tensor]:
    """The trainer's evaluation sampler (``TrainableTTS.generate``), unchanged.

    Both the teacher and a student are generated through this one function, so a
    free-running comparison can only differ by weights and ids.  Pass
    ``teacher_sampler(model)`` for the teacher.
    """
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    return model.generate(
        [torch.tensor(t, dtype=torch.long) for t in tokens],
        [v.to(device) for v in voices],
        max_frames=max_frames,
        temp=temp,
        n_steps=1,
        cfg_coef=cfg_coef,
        eos_threshold=eos_threshold,
        eos_countdown=eos_countdown,
    )
