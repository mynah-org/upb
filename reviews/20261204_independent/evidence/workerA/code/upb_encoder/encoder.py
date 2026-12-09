"""Contextual Non-Linear Factorized Phonetic Prefix Encoder (CPE) + FiLM Language Realization.

Runs ONCE per utterance during prefix prefill (0 extra decode-loop FLOPs, 0 extra KV bytes).

Five strictly matched architectural arms share this module:
  1. `linear_factorized`            : context-free linear `F @ W` baseline (Fable-style comparator)
  2. `contextual_factorized`        : Non-Linear Articulatory MLP + FiLM E_lang (with dropout)
                                      + 2-block mask-safe multi-scale ConvNeXt1d + norm-matched projection
  3. `contextual_no_lang`           : identical CPE with FiLM E_lang disabled
  4. `contextual_shuffled_features` : identical CPE with deranged phonetic feature mapping (negative control)
  5. `contextual_atomic_only`       : atomic segment LUT + identical 2-block ConvNeXt1d (no articulatory features)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .phonetics import (
    FEATURE_DIM,
    SegmenterConfig,
    base_segment_key,
    build_feature_derangement,
    segment_feature_vector,
    segment_utterance,
)

CPE_ARMS = (
    "linear_factorized",
    "contextual_factorized",
    "contextual_no_lang",
    "contextual_shuffled_features",
    "contextual_atomic_only",
)


class MaskSafeConvNeXt1dBlock(nn.Module):
    """Mask-safe depthwise-separable ConvNeXt1d block over the segment prefix.

    Multiplies activations by `seg_mask` before and after depthwise convolution so
    right-padded slots NEVER leak into valid segment representations.
    """

    def __init__(self, dim: int, kernel_size: int = 3, expansion: int = 2):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd for symmetric same-padding")
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=True
        )
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.pw1 = nn.Linear(dim, dim * expansion)
        self.pw2 = nn.Linear(dim * expansion, dim)
        # Moderate residual scale init gives healthy contextual mixing & gradients from step 0
        self.res_scale = nn.Parameter(torch.full((dim,), 0.5))

    def forward(self, x: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D], seg_mask: [B, L] bool."""
        m = seg_mask.unsqueeze(-1).to(x.dtype)
        h = (x * m).transpose(1, 2)               # [B, D, L]
        h = self.dwconv(h).transpose(1, 2) * m    # [B, L, D]
        h = self.norm(h)
        h = self.pw2(F.gelu(self.pw1(h), approximate="tanh"))
        return (x + h * self.res_scale) * m


class LanguageFiLM(nn.Module):
    """Zero-initialized per-language FiLM modulation with guaranteed null-language identity.

    Index 0 is strictly reserved for `<NULL / ZERO-SHOT>`, where gamma=0 and beta=0
    are enforced structurally (not merely at init) so `lang_id=0` is ALWAYS exact identity.
    """

    def __init__(self, num_languages: int, dim: int, lang_dropout: float = 0.4):
        super().__init__()
        # Rows 1..num_languages correspond to named languages; row 0 is <NULL>
        self.num_languages = int(num_languages)
        self.dim = int(dim)
        self.lang_dropout = float(lang_dropout)
        self.gamma = nn.Embedding(self.num_languages + 1, dim)
        self.beta = nn.Embedding(self.num_languages + 1, dim)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, lang_ids: torch.Tensor | None) -> torch.Tensor:
        """x: [B, L, D], lang_ids: [B] int64 (0 = null/zero-shot)."""
        if lang_ids is None:
            return x
        ids = lang_ids.to(x.device).long()
        if self.training and self.lang_dropout > 0.0:
            drop = torch.rand(ids.shape, device=ids.device) < self.lang_dropout
            ids = torch.where(drop, torch.zeros_like(ids), ids)
        # Structural mask guarantees row 0 is ALWAYS exact identity even if weight[0] drifted
        non_null = (ids != 0).to(x.dtype)[:, None, None]
        g = self.gamma(ids)[:, None, :] * non_null
        b = self.beta(ids)[:, None, :] * non_null
        return x * (1.0 + g) + b


@dataclass(frozen=True)
class CPEConfig:
    arm: str
    d_model: int = 1024
    d_enc: int = 256
    target_norm: float = 32.0
    lang_dropout: float = 0.4
    languages: tuple[str, ...] = ()
    atomic_vocab: tuple[str, ...] = ()
    shuffle_map: tuple[tuple[str, str], ...] = ()
    segmenter: SegmenterConfig = SegmenterConfig()

    def to_json(self) -> dict:
        return {
            "arm": self.arm,
            "d_model": self.d_model,
            "d_enc": self.d_enc,
            "target_norm": self.target_norm,
            "lang_dropout": self.lang_dropout,
            "languages": list(self.languages),
            "atomic_vocab": list(self.atomic_vocab),
            "shuffle_map": [list(x) for x in self.shuffle_map],
            "segmenter": self.segmenter.to_json(),
        }

    @classmethod
    def from_json(cls, d: dict) -> "CPEConfig":
        return cls(
            arm=d["arm"],
            d_model=int(d["d_model"]),
            d_enc=int(d["d_enc"]),
            target_norm=float(d["target_norm"]),
            lang_dropout=float(d["lang_dropout"]),
            languages=tuple(d["languages"]),
            atomic_vocab=tuple(d["atomic_vocab"]),
            shuffle_map=tuple((a, b) for a, b in d["shuffle_map"]),
            segmenter=SegmenterConfig.from_json(d["segmenter"]),
        )


class ContextualPhoneticEncoder(nn.Module):
    """Maps canonical IPA segment sequences (+ optional language ID) -> Pocket prefix embeddings [B, L, d_model]."""

    def __init__(self, cfg: CPEConfig):
        super().__init__()
        if cfg.arm not in CPE_ARMS:
            raise ValueError(f"unknown arm={cfg.arm!r}; expected one of {CPE_ARMS}")
        self.cfg = cfg
        self.arm = cfg.arm
        self.d_model = cfg.d_model
        self.d_enc = cfg.d_enc
        self.lang_to_id = {lang: i + 1 for i, lang in enumerate(cfg.languages)}  # 0 = <NULL>
        # 0 = <UNK/PAD> for unseen segments in atomic arm
        self.seg_to_id = {seg: i + 1 for i, seg in enumerate(cfg.atomic_vocab)}
        self.shuffle_map = dict(cfg.shuffle_map)

        if self.arm == "linear_factorized":
            self.linear_proj = nn.Linear(FEATURE_DIM, cfg.d_model, bias=True)
            # Match pretrained LUT row norm scale (~32.0) at init
            nn.init.normal_(self.linear_proj.weight, std=cfg.target_norm / (cfg.d_model ** 0.5) / 2.5)
            nn.init.zeros_(self.linear_proj.bias)
            self.feat_mlp = None
            self.atomic_embed = None
            self.lang_film = None
            self.ctx_blocks = nn.ModuleList()
            self.out_norm = None
            self.out_proj = None
            self.out_gain = None
        else:
            if self.arm == "contextual_atomic_only":
                self.atomic_embed = nn.Embedding(len(cfg.atomic_vocab) + 1, cfg.d_enc, padding_idx=0)
                nn.init.normal_(self.atomic_embed.weight, std=0.5)
                with torch.no_grad():
                    self.atomic_embed.weight[0].zero_()
                self.feat_mlp = None
            else:
                self.atomic_embed = None
                self.feat_mlp = nn.Sequential(
                    nn.Linear(FEATURE_DIM, cfg.d_enc),
                    nn.LayerNorm(cfg.d_enc, eps=1e-5),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(cfg.d_enc, cfg.d_enc),
                    nn.LayerNorm(cfg.d_enc, eps=1e-5),
                )
            self.linear_proj = None
            use_lang = self.arm in ("contextual_factorized", "contextual_shuffled_features", "contextual_atomic_only")
            self.lang_film = (
                LanguageFiLM(len(cfg.languages), cfg.d_enc, lang_dropout=cfg.lang_dropout)
                if (use_lang and len(cfg.languages) > 0)
                else None
            )
            self.ctx_blocks = nn.ModuleList([
                MaskSafeConvNeXt1dBlock(cfg.d_enc, kernel_size=3, expansion=2),
                MaskSafeConvNeXt1dBlock(cfg.d_enc, kernel_size=5, expansion=2),
            ])
            self.out_norm = nn.LayerNorm(cfg.d_enc, eps=1e-5)
            self.out_proj = nn.Linear(cfg.d_enc, cfg.d_model, bias=True)
            # RMS-normalize output and multiply by learnable scalar initialized to target_norm (~32)
            self.out_gain = nn.Parameter(torch.tensor(float(cfg.target_norm)))

    @classmethod
    def build_for_corpus(
        cls,
        arm: str,
        train_rows: list[dict],
        *,
        d_model: int = 1024,
        d_enc: int = 256,
        target_norm: float = 32.0,
        lang_dropout: float = 0.4,
        segmenter: SegmenterConfig = SegmenterConfig(),
        seed: int = 20261201,
    ) -> "ContextualPhoneticEncoder":
        languages = tuple(sorted({str(r["language"]) for r in train_rows if r.get("language")}))
        seg_set: set[str] = set()
        for r in train_rows:
            for tok in segment_utterance(r["ipa"], segmenter):
                seg_set.add(tok.text)
                seg_set.add(base_segment_key(tok.text))
        atomic_vocab = tuple(sorted(seg_set))
        shuffle_map: tuple[tuple[str, str], ...] = ()
        if arm == "contextual_shuffled_features":
            derang = build_feature_derangement(list(atomic_vocab), seed=seed)
            shuffle_map = tuple(sorted(derang.items()))
        cfg = CPEConfig(
            arm=arm,
            d_model=d_model,
            d_enc=d_enc,
            target_norm=target_norm,
            lang_dropout=lang_dropout,
            languages=languages,
            atomic_vocab=atomic_vocab,
            shuffle_map=shuffle_map,
            segmenter=segmenter,
        )
        return cls(cfg)

    def featurize_texts(
        self,
        texts: list[str],
        languages: list[str | None] | None = None,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Convert a batch of IPA strings into padded feature/id/mask/lang tensors."""
        dev = device if device is not None else next(self.parameters()).device
        tok_lists = [segment_utterance(t, self.cfg.segmenter) for t in texts]
        lengths = [max(1, len(tl)) for tl in tok_lists]
        l_max = max(lengths)
        B = len(texts)

        feats = torch.zeros(B, l_max, FEATURE_DIM, dtype=torch.float32)
        seg_ids = torch.zeros(B, l_max, dtype=torch.long)
        seg_mask = torch.zeros(B, l_max, dtype=torch.bool)

        for b, tl in enumerate(tok_lists):
            for i, tok in enumerate(tl):
                seg_mask[b, i] = True
                if self.arm == "contextual_shuffled_features":
                    # Derange the base segment while preserving stress/boundary flags
                    mapped = self.shuffle_map.get(tok.text, self.shuffle_map.get(base_segment_key(tok.text), tok.text))
                    vec = segment_feature_vector(mapped, word_initial=tok.word_initial, word_final=tok.word_final,
                                                 version=self.cfg.segmenter.feature_version)
                else:
                    vec = segment_feature_vector(tok.text, word_initial=tok.word_initial, word_final=tok.word_final,
                                                 version=self.cfg.segmenter.feature_version)
                feats[b, i] = torch.tensor(vec, dtype=torch.float32)
                seg_ids[b, i] = self.seg_to_id.get(tok.text, 0)

        lang_ids = torch.zeros(B, dtype=torch.long)
        if languages is not None:
            for b, lg in enumerate(languages):
                if lg is not None:
                    lang_ids[b] = self.lang_to_id.get(str(lg), 0)

        return {
            "features": feats.to(dev),
            "seg_ids": seg_ids.to(dev),
            "seg_mask": seg_mask.to(dev),
            "lengths": torch.tensor([len(tl) for tl in tok_lists], dtype=torch.long, device=dev),
            "lang_ids": lang_ids.to(dev),
        }

    def forward(
        self,
        features: torch.Tensor,
        seg_ids: torch.Tensor,
        seg_mask: torch.Tensor,
        lang_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode padded segment batch -> `[B, L, d_model]` with exact zero on padded positions."""
        m = seg_mask.unsqueeze(-1).to(features.dtype)
        if self.arm == "linear_factorized":
            assert self.linear_proj is not None
            return self.linear_proj(features) * m

        if self.arm == "contextual_atomic_only":
            assert self.atomic_embed is not None
            h = self.atomic_embed(seg_ids) * m
        else:
            assert self.feat_mlp is not None
            h = self.feat_mlp(features) * m

        if self.lang_film is not None:
            h = self.lang_film(h, lang_ids) * m

        for blk in self.ctx_blocks:
            h = blk(h, seg_mask)

        assert self.out_norm is not None and self.out_proj is not None and self.out_gain is not None
        out = self.out_proj(self.out_norm(h))
        # Unit-L2 normalize along d_model and rescale to target_norm (~32) to match Pocket's LUT geometry
        rms = out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        out = (out / rms) * self.out_gain
        return out * m

    def encode_texts(
        self,
        texts: list[str],
        languages: list[str | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convenience: IPA strings -> (padded embeddings [B, L, d_model], lengths [B])."""
        pack = self.featurize_texts(texts, languages=languages)
        emb = self.forward(pack["features"], pack["seg_ids"], pack["seg_mask"], pack["lang_ids"])
        return emb, pack["lengths"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_state(self) -> dict[str, torch.Tensor]:
        return {f"cpe.{k}": v.detach().cpu().clone() for k, v in self.state_dict().items()}

    @classmethod
    def from_export(cls, cfg: CPEConfig, state: dict[str, torch.Tensor]) -> "ContextualPhoneticEncoder":
        enc = cls(cfg)
        own = {k.removeprefix("cpe."): v for k, v in state.items() if k.startswith("cpe.")}
        enc.load_state_dict(own, strict=True)
        return enc
