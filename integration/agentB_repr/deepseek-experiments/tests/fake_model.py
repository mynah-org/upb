"""Tiny stand-ins for the Pocket modules, so the objectives and the check suite
can be exercised on CPU without a 1.3 GB checkpoint.

They mirror the *interfaces* the real code uses (``model.flow_lm``,
``model.backbone_z``, ``model.flow.loss``, ``flow_lm.conditioner.embed``,
``flow_lm.out_eos``), not the architecture.  The real-model test
(``test_real_model.py``) covers the actual interfaces.
"""
from __future__ import annotations

import torch
from torch import nn

from upb_lab.model import FactorizedConditioner, MaskedEmbedding


class FakeTokenizer:
    """Character pieces with a word marker and a few fused pieces.

    Word-initial ``▁X`` is native only for the fused pieces, exactly like the
    real IPA tokenizer (this is what forces a word marker + base symbol design).
    """

    def __init__(self, base_size: int = 40):
        pieces = ["▁", "ː", "ˈ", "ˌ", "ʰ", "ʲ", "b", "d", "e", "i", "m", "n", "o", "p",
                  "r", "s", "t", "u", "z", "ɾ", "ɡ", "a", "ˈ", "▁a", "▁b", "▁ma", "▁pe",
                  "t͡ʃ", "▁t͡ʃa", "ʃ", "ɛ", "ɔ", "k", "g", "l", "ŋ", "j", "w", "ə", "x"]
        self.vocab = {piece: index for index, piece in enumerate(pieces[:base_size])}
        self.base_size = base_size

    # tokenizers.Tokenizer-like API
    def token_to_id(self, piece: str):
        return self.vocab.get(piece)

    def encode(self, text: str):
        ids, tokens = [], []
        for word_index, word in enumerate(text.split()):
            first = True
            i = 0
            while i < len(word):
                for prefix in (("▁", "") if first else ("",)):
                    for size in (3, 2, 1):
                        piece = prefix + word[i : i + size]
                        if piece in self.vocab:
                            ids.append(self.vocab[piece])
                            tokens.append(piece)
                            i += size
                            first = False
                            break
                    else:
                        continue
                    break
                else:
                    raise KeyError(word[i:])
        return type("Encoding", (), {"ids": ids, "tokens": tokens})()


class FakeFlow(nn.Module):
    def loss(self, v_t, x_0, x_1):
        pred = v_t(torch.full_like(x_0[..., :1], 0.5), x_0)
        loss = ((pred - x_1) ** 2).mean(dim=-1)
        return loss, {"loss": loss.mean()}, None

    def decode(self, v_t, x_0, num_steps=1):
        return v_t(torch.full_like(x_0[..., :1], 0.5), x_0)


class FakeFlowNet(nn.Module):
    def __init__(self, z_dim: int, ldim: int):
        super().__init__()
        self.z = nn.Linear(z_dim, z_dim)
        self.out = nn.Linear(z_dim + ldim + 1, ldim)

    def forward(self, z, t, x):
        if z.shape[0] != x.shape[0]:
            raise ValueError(f"z rows {z.shape[0]} vs x rows {x.shape[0]}")
        return self.out(torch.cat([self.z(z), x, t], dim=-1))


class FakeLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)


class FakeTransformer(nn.Module):
    def __init__(self, dim: int, layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([FakeLayer(dim) for _ in range(layers)])


class FakeFlowLM(nn.Module):
    def __init__(self, n_rows: int, dim: int = 24, ldim: int = 8, feature_dim: int = 0):
        super().__init__()
        self.dim, self.ldim = dim, ldim
        self.conditioner = FactorizedConditioner(
            MaskedEmbedding(n_rows, dim), FakeTokenizer(),
            torch.zeros(n_rows, feature_dim) if feature_dim else None, feature_dim=feature_dim)
        self.input_linear = nn.Linear(ldim, dim)
        self.mixer = nn.GRU(dim, dim, batch_first=True)
        self.transformer = FakeTransformer(dim)
        self.out_norm = nn.LayerNorm(dim)
        self.out_eos = nn.Linear(dim, 1)
        self.flow_net = FakeFlowNet(dim, ldim)
        self.register_buffer("emb_mean", torch.zeros(ldim))
        self.register_buffer("emb_std", torch.ones(ldim))
        self.bos_before_voice = nn.Parameter(torch.zeros(1, 1, dim))
        self.bos_emb = nn.Parameter(torch.zeros(ldim))
        self.speaker_proj_weight = nn.Parameter(torch.zeros(dim, ldim))

    def forward_backbone(self, tokens_emb: torch.Tensor, audio: torch.Tensor,
                         lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None:
            text = tokens_emb.mean(dim=1, keepdim=True)
        else:
            valid = (torch.arange(tokens_emb.shape[1], device=tokens_emb.device)[None, :]
                     < lengths[:, None])
            weight = valid.to(tokens_emb.dtype)[..., None]
            text = (tokens_emb * weight).sum(dim=1, keepdim=True) / weight.sum(dim=1, keepdim=True).clamp_min(1)
        text = text.expand(-1, audio.shape[1], -1)
        hidden, _ = self.mixer(audio + text)
        return self.out_norm(hidden)


class FakeTrainable(nn.Module):
    """The subset of ``TrainableTTS`` the objectives use."""

    def __init__(self, n_rows: int, dim: int = 24, ldim: int = 8, feature_dim: int = 0):
        super().__init__()
        self.flow_lm = FakeFlowLM(n_rows, dim=dim, ldim=ldim, feature_dim=feature_dim)
        self.flow = FakeFlow()
        self.__dict__["distill_teacher"] = None

    def backbone_z(self, module, normalized_latents, text_tokens, voice_latents,
                   num_voice_prompt_frames, cfg_dropout=False, force_null=False):
        device = normalized_latents.device
        lengths = [int(t.shape[0]) for t in text_tokens]
        width = max(lengths)
        pad_id = module.conditioner.embed.num_embeddings - 1
        padded = torch.full((len(text_tokens), width), pad_id, dtype=torch.long, device=device)
        for row, tokens in enumerate(text_tokens):
            padded[row, : int(tokens.shape[0])] = tokens.to(device)
        text_emb = module.conditioner(padded)
        voice = torch.nn.functional.linear(voice_latents.to(module.speaker_proj_weight.dtype),
                                           module.speaker_proj_weight)
        audio = module.input_linear(normalized_latents)
        out = module.forward_backbone(text_emb, audio, torch.tensor(lengths, device=device))
        return out + 0.0 * voice.mean()
