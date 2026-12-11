"""Zero-overhead mergeable LoRA adapters for Pocket FlowLM transformer layers.

Why LoRA + merge instead of permanent runtime hooks:
  - Step-0 bitwise parity: B is zero-initialized -> delta W = 0 identically.
  - Strictly localized parameter budget: e.g. layers 12..19 rank-8 = ~655K params
    (<0.2% of 316M FlowLM), protecting voice cloning and 23-language acoustics.
  - Zero serving cost: `merge_and_unload(flow_lm)` folds `(alpha / r) * B @ A`
    directly back into stock `nn.Linear.weight`, producing a 100% standard
    Pocket checkpoint compatible with PhonemeBatchTTS, ContinuousPhonemeTTS,
    int4 quantization, CUDA graphs, and C11/CUDA mynah-tts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

TARGET_SUBMODULES = ("self_attn.in_proj", "self_attn.out_proj", "linear1", "linear2")


class LoRALinear(nn.Module):
    """Drop-in replacement for `nn.Linear` with zero-initialized LoRA branch."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        in_f = base.in_features
        out_f = base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_b @ self.lora_a) * self.scaling
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


@dataclass(frozen=True)
class LoRAConfig:
    layers: tuple[int, ...]
    rank: int = 8
    alpha: float = 16.0
    submodules: tuple[str, ...] = TARGET_SUBMODULES

    def to_json(self) -> dict:
        return {
            "layers": list(self.layers),
            "rank": self.rank,
            "alpha": self.alpha,
            "submodules": list(self.submodules),
        }


def _resolve_parent(module: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur = module
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def inject_lora(flow_lm: nn.Module, cfg: LoRAConfig) -> list[nn.Parameter]:
    """Freeze all FlowLM weights and wrap selected transformer layer linears with LoRALinear."""
    for p in flow_lm.parameters():
        p.requires_grad_(False)
    n_layers = len(flow_lm.transformer.layers)
    bad = [i for i in cfg.layers if not (0 <= i < n_layers)]
    if bad:
        raise ValueError(f"layer indices {bad} out of range for {n_layers}-layer transformer")

    trainable: list[nn.Parameter] = []
    for idx in cfg.layers:
        layer = flow_lm.transformer.layers[idx]
        for sub in cfg.submodules:
            parent, attr = _resolve_parent(layer, sub)
            orig = getattr(parent, attr)
            if not isinstance(orig, nn.Linear):
                raise TypeError(f"layers.{idx}.{sub} is {type(orig).__name__}, expected nn.Linear")
            wrapped = LoRALinear(orig, rank=cfg.rank, alpha=cfg.alpha)
            setattr(parent, attr, wrapped)
            trainable.extend([wrapped.lora_a, wrapped.lora_b])
    return trainable


def export_lora_state(flow_lm: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only the lightweight LoRA A/B tensors (CPU)."""
    out: dict[str, torch.Tensor] = {}
    for name, module in flow_lm.named_modules():
        if isinstance(module, LoRALinear):
            out[f"{name}.lora_a"] = module.lora_a.detach().cpu().clone()
            out[f"{name}.lora_b"] = module.lora_b.detach().cpu().clone()
    return out


def load_lora_state(flow_lm: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load LoRA A/B tensors into an already-injected FlowLM (strict key check)."""
    expected: set[str] = set()
    for name, module in flow_lm.named_modules():
        if isinstance(module, LoRALinear):
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            expected.add(ka)
            expected.add(kb)
            if ka not in state or kb not in state:
                raise KeyError(f"missing LoRA keys for {name}")
            with torch.no_grad():
                module.lora_a.copy_(state[ka].to(module.lora_a.device, module.lora_a.dtype))
                module.lora_b.copy_(state[kb].to(module.lora_b.device, module.lora_b.dtype))
    unexpected = set(state.keys()) - expected
    if unexpected:
        raise KeyError(f"unexpected LoRA keys: {sorted(unexpected)[:5]}")


def merge_and_unload_lora(flow_lm: nn.Module) -> int:
    """Replace every LoRALinear with a merged stock nn.Linear. Returns count merged."""
    count = 0
    for layer in flow_lm.transformer.layers:
        for sub in TARGET_SUBMODULES:
            parent, attr = _resolve_parent(layer, sub)
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merged_linear())
                count += 1
    return count
