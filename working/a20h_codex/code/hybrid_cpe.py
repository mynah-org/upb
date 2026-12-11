"""A20H-v1 hybrid phonetic encoder: base segment path + same-length gated residual modifier lane (pharyngealisation).

HybridCPE subclasses the released ContextualPhoneticEncoder (arm contextual_factorized) WITHOUT changing it:
  base path   = the identical feat_mlp -> FiLM -> 2 ConvNeXt blocks -> out_norm -> out_proj -> RMS x gain, fed the segment
                feature vector with the "pharyngealized" column set to 0 (so zˤ and z, ðˤ and ð share one base input);
  modifier m  = the original "pharyngealized" flag of the segment (0/1), same sequence length (no extra tokens);
  lane        = out + m * sigmoid(w_g . h_ctx + b_g) * u, with u in R^d_model one shared event vector (zero init) and the gate
                read from the base path's contextual state h_ctx (zero-init weights, bias 0 -> 0.5).
Added trainables: d_model + d_enc + 1 (1,024 + 257 = 1,281 on the 895,233 released encoder: +0.143 %).
Zero-residual parity: with u = 0 the output equals the parent forward on the base features exactly, and equals the released
encoder exactly on every row without a pharyngealised segment.
perm_train (control arm): DURING TRAINING ONLY the lane flags of each row are permuted among the segments of the same context
class (consonant / vowel x word position initial / medial / final) by a frozen per-row derangement (sha256(seed|text)); the base
path is unchanged and evaluation always uses the true flags. Same architecture and capacity as the hybrid.
"""
from __future__ import annotations

import hashlib
import json
import random

import torch
from torch import nn

from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
from neon_cpe.phonetics import FEATURE_INDEX

PH = FEATURE_INDEX["pharyngealized"]
IS_C, IS_V, W_I, W_F = (FEATURE_INDEX[k] for k in ("is_consonant", "is_vowel", "word_initial", "word_final"))


class HybridCPE(ContextualPhoneticEncoder):
    def __init__(self, cfg: CPEConfig, perm_train: bool = False, perm_seed: int = 20261205):
        if cfg.arm != "contextual_factorized":
            raise ValueError("HybridCPE extends the contextual_factorized base only")
        super().__init__(cfg)
        self.lane_u = nn.Parameter(torch.zeros(cfg.d_model))
        # explicit zero parameters (no RNG draw: the torch random stream stays identical to the factorised arm)
        self.lane_gate_w = nn.Parameter(torch.zeros(cfg.d_enc))
        self.lane_gate_b = nn.Parameter(torch.zeros(()))
        self.perm_train = bool(perm_train)
        self.perm_seed = int(perm_seed)
        self.perm_stats = {"rows": 0, "flags": 0, "moved": 0, "unmovable": 0}

    # ---- config / io -------------------------------------------------------------------------------------------------
    def hybrid_json(self) -> dict:
        return {"schema": "a20h-hybrid/1", "base_arm": self.cfg.arm, "modifier_feature": "pharyngealized", "lane": "output_residual_gated",
                "perm_train": self.perm_train, "perm_seed": self.perm_seed, "added_parameters": self.cfg.d_model + self.cfg.d_enc + 1}

    @classmethod
    def from_base_export(cls, cfg: CPEConfig, state: dict, perm_train: bool = False) -> "HybridCPE":
        enc = cls(cfg, perm_train=perm_train)
        own = {k.removeprefix("cpe."): v for k, v in state.items() if k.startswith("cpe.")}
        missing, unexpected = enc.load_state_dict(own, strict=False)
        if unexpected or set(missing) != {"lane_u", "lane_gate_w", "lane_gate_b"}:
            raise RuntimeError(f"base export does not match: missing={missing} unexpected={unexpected}")
        return enc

    @classmethod
    def from_hybrid_export(cls, cfg: CPEConfig, hyb: dict, state: dict) -> "HybridCPE":
        enc = cls(cfg, perm_train=bool(hyb.get("perm_train")), perm_seed=int(hyb.get("perm_seed", 20261205)))
        own = {k.removeprefix("cpe."): v for k, v in state.items() if k.startswith("cpe.")}
        enc.load_state_dict(own, strict=True)
        return enc

    # ---- control-arm flag permutation (training only) ------------------------------------------------------------------
    def _permute_flags(self, feats: torch.Tensor, seg_mask: torch.Tensor, texts: list[str]) -> torch.Tensor:
        out = feats.clone()
        for b, t in enumerate(texts):
            n = int(seg_mask[b].sum())
            fl = feats[b, :n, PH]
            if float(fl.sum()) == 0.0:
                continue
            self.perm_stats["rows"] += 1
            cls_of = []
            for i in range(n):
                f = feats[b, i]
                kind = "C" if f[IS_C] > 0.5 else ("V" if f[IS_V] > 0.5 else "O")
                pos = "I" if f[W_I] > 0.5 else ("F" if f[W_F] > 0.5 else "M")
                cls_of.append(kind + pos)
            rng = random.Random(hashlib.sha256(f"{self.perm_seed}|{t}".encode()).hexdigest())
            newfl = fl.clone()
            # Stable ordering keeps the per-row RNG stream reproducible across processes.
            for c in sorted(set(cls_of)):
                idx = [i for i in range(n) if cls_of[i] == c]
                vals = [float(fl[i]) for i in idx]
                if sum(vals) == 0:
                    continue
                self.perm_stats["flags"] += int(sum(vals))
                if len(idx) < 2 or sum(vals) == len(idx):
                    self.perm_stats["unmovable"] += int(sum(vals)); continue
                for _ in range(20):  # a shuffle that moves at least one flag
                    p = vals[:]; rng.shuffle(p)
                    if p != vals:
                        break
                self.perm_stats["moved"] += sum(1 for a, b2 in zip(vals, p) if a > 0.5 and b2 < 0.5)
                for i, v in zip(idx, p):
                    newfl[i] = v
            out[b, :n, PH] = newfl
        return out

    def featurize_texts(self, texts, languages=None, device=None):
        pack = super().featurize_texts(texts, languages=languages, device=device)
        if self.perm_train and self.training:
            pack["features"] = self._permute_flags(pack["features"], pack["seg_mask"], list(texts))
        return pack

    # ---- forward -------------------------------------------------------------------------------------------------------
    def forward(self, features, seg_ids, seg_mask, lang_ids=None):
        m = seg_mask.unsqueeze(-1).to(features.dtype)
        mod = features[..., PH]
        base = features.clone()
        base[..., PH] = 0.0
        h = self.feat_mlp(base) * m
        if self.lang_film is not None:
            h = self.lang_film(h, lang_ids) * m
        for blk in self.ctx_blocks:
            h = blk(h, seg_mask)
        out = self.out_proj(self.out_norm(h))
        rms = out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        out = (out / rms) * self.out_gain
        g = torch.sigmoid(h @ self.lane_gate_w + self.lane_gate_b)
        out = out + (mod * g).unsqueeze(-1) * self.lane_u
        return out * m


def load_any(d, device="cpu"):
    """Load a CPE run dir: hybrid when hybrid_config.json exists, else the released class."""
    from pathlib import Path
    import safetensors.torch
    d = Path(d)
    cfg = CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text()))
    st = safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))
    if (d / "hybrid_config.json").exists():
        return HybridCPE.from_hybrid_export(cfg, json.loads((d / "hybrid_config.json").read_text()), st).eval().to(device)
    return ContextualPhoneticEncoder.from_export(cfg, st).eval().to(device)
