"""UPB-native prefix encoders with a shared back end and an expandable language channel.

Four arms differ ONLY in how a segment becomes a d_enc vector; segmentation, word boundaries, stress,
unknown handling, language conditioning, context blocks and output projection are shared:

* `atomic_fixed`       - segment lookup. Repairs the 2026-12-05 atomic control: unseen segments fall back to
                         their stress-free base and then to a trained <unk> row (never the padding zero), and
                         word boundaries + stress enter through the same 4 bits the feature arms see.
* `flat_v2`            - the schema-v2 87-D vector through the original two-layer MLP (baseline).
* `hybrid_v3`          - schema v3: strictly additive featural core, explicit gated modifier lane, and a
                         low-rank interaction residual that is dropped per segment during training.
* `hybrid_v3_shuffled` - `hybrid_v3` with a deranged segment -> feature mapping (same capacity and density).

Language conditioning is a low-rank FiLM: gamma = w(lang) B_gamma, beta = w(lang) B_beta, with w(null) = 0
enforced structurally. `add_language` appends one row of w; existing rows, every other tensor and the
optimiser moments are untouched, so old languages are bit-identical after an expansion. A language missing
from the mapping is never silently treated as known: it is generated as null and counted, or refused.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from . import phonetics_v2 as v2
from . import schema_v3 as v3

ARMS = ("atomic_fixed", "flat_v2", "hybrid_v3", "hybrid_v3_shuffled")
ENCODER_SCHEMA = "upbn/1"
PROSODY_BITS = 4  # word_initial, word_final, stress_primary, stress_secondary
PAD, UNK = 0, 1


class UnknownLanguage(ValueError):
    pass


@dataclass
class EncoderConfig:
    arm: str
    d_model: int = 1024
    d_enc: int = 256
    target_norm: float = 32.0
    lang_dropout: float = 0.4
    lang_rank: int = 16
    languages: list[str] = field(default_factory=list)          # append-only; id = index + 1, 0 = null
    profiles: dict[str, dict] = field(default_factory=dict)     # schema-v3 annotation profile per language
    atomic_vocab: list[str] = field(default_factory=list)
    shuffle_map: dict[str, str] = field(default_factory=dict)
    interaction_rank: int = 32
    interaction_dropout: float = 0.3
    unk_dropout: float = 0.01
    stress: str = "attach"

    def to_json(self) -> dict:
        return {"encoder_schema": ENCODER_SCHEMA, **self.__dict__}

    @classmethod
    def from_json(cls, d: dict) -> "EncoderConfig":
        if d.get("encoder_schema") != ENCODER_SCHEMA:
            raise ValueError(f"not a {ENCODER_SCHEMA} encoder config: {d.get('encoder_schema')!r}")
        return cls(**{k: v for k, v in d.items() if k != "encoder_schema"})

    @property
    def segmenter(self) -> v2.SegmenterConfig:
        return v2.SegmenterConfig(stress=self.stress, feature_version=2)


class ContextBlock(nn.Module):
    """Mask-safe depthwise ConvNeXt block over the segment sequence (same as the 2026-12-01 encoder)."""

    def __init__(self, dim: int, kernel_size: int, expansion: int = 2):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.pw1 = nn.Linear(dim, dim * expansion)
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.res_scale = nn.Parameter(torch.full((dim,), 0.5))

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = self.dwconv((x * m).transpose(1, 2)).transpose(1, 2) * m
        h = self.pw2(F.gelu(self.pw1(self.norm(h)), approximate="tanh"))
        return (x + h * self.res_scale) * m


class LowRankLanguageFiLM(nn.Module):
    def __init__(self, n_languages: int, dim: int, rank: int, dropout: float):
        super().__init__()
        self.dropout = float(dropout)
        self.w = nn.Parameter(torch.zeros(n_languages + 1, rank))
        self.basis_gamma = nn.Parameter(torch.randn(rank, dim) * 0.05)
        self.basis_beta = nn.Parameter(torch.randn(rank, dim) * 0.05)

    def forward(self, x: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        ids = lang_ids.to(x.device).long()
        if self.training and self.dropout > 0:
            ids = torch.where(torch.rand(ids.shape, device=ids.device) < self.dropout, torch.zeros_like(ids), ids)
        w = self.w[ids] * (ids != 0).to(x.dtype)[:, None]          # null row is identity by construction
        return x * (1.0 + (w @ self.basis_gamma)[:, None, :]) + (w @ self.basis_beta)[:, None, :]


def _strip_stress(seg: str) -> tuple[str, str]:
    marks = "".join(ch for ch in seg if ch in v2.STRESS)
    return marks, v2.base_segment_key(seg)


class UPBEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        if cfg.arm not in ARMS:
            raise ValueError(f"unknown arm {cfg.arm!r}; expected one of {ARMS}")
        self.cfg, self.arm = cfg, cfg.arm
        d = cfg.d_enc
        self.seg_to_id = {s: i + 2 for i, s in enumerate(cfg.atomic_vocab)}
        if self.arm == "atomic_fixed":
            self.atomic = nn.Embedding(len(cfg.atomic_vocab) + 2, d, padding_idx=PAD)
            nn.init.normal_(self.atomic.weight, std=0.5)
            with torch.no_grad():
                self.atomic.weight[PAD].zero_()
            self.prosody = nn.Linear(PROSODY_BITS, d, bias=False)
        elif self.arm == "flat_v2":
            self.feat_mlp = nn.Sequential(nn.Linear(v2.FEATURE_DIM, d), nn.LayerNorm(d, eps=1e-5),
                                          nn.GELU(approximate="tanh"), nn.Linear(d, d))
        else:
            a, b = v3.LANES["modifier"]
            self.n_mod = b - a
            self.additive = nn.Linear(v3.FEATURE_DIM - self.n_mod, d, bias=False)   # core + tone + state + unknown
            self.modifier = nn.Parameter(torch.randn(self.n_mod, d) * 0.5)
            self.mod_gate = nn.Linear(d, self.n_mod)
            nn.init.zeros_(self.mod_gate.weight)
            nn.init.constant_(self.mod_gate.bias, 2.0)
            self.mod_scale = nn.Parameter(torch.tensor(1.0))
            self.inter_in = nn.Linear(v3.FEATURE_DIM, cfg.interaction_rank)
            self.inter_out = nn.Linear(cfg.interaction_rank, d, bias=False)
            nn.init.zeros_(self.inter_out.weight)                                  # starts strictly additive
        self.front_norm = nn.LayerNorm(d, eps=1e-5)
        self.lang_film = LowRankLanguageFiLM(len(cfg.languages), d, cfg.lang_rank, cfg.lang_dropout)
        self.ctx_blocks = nn.ModuleList([ContextBlock(d, 3), ContextBlock(d, 5)])
        self.out_norm = nn.LayerNorm(d, eps=1e-5)
        self.out_proj = nn.Linear(d, cfg.d_model)
        self.out_gain = nn.Parameter(torch.tensor(float(cfg.target_norm)))

    # ------------------------------------------------------------------ construction

    @classmethod
    def build_for_corpus(cls, arm: str, train_rows: list[dict], *, seed: int, **kw) -> "UPBEncoder":
        seg_cfg = v2.SegmenterConfig(stress=kw.get("stress", "attach"), feature_version=2)
        languages = sorted({str(r["language"]) for r in train_rows if r.get("language")})
        by_lang: dict[str, list[str]] = {lg: [] for lg in languages}
        vocab: set[str] = set()
        for r in train_rows:
            by_lang[str(r["language"])].append(r["ipa"])
            for tok in v2.segment_utterance(r["ipa"], seg_cfg):
                vocab.update((tok.text, v2.base_segment_key(tok.text)))
        shuffle = {}
        if arm == "hybrid_v3_shuffled":
            shuffle = v2.build_feature_derangement(sorted({v2.base_segment_key(s) for s in vocab}), seed=seed)
        cfg = EncoderConfig(arm=arm, languages=languages, atomic_vocab=sorted(vocab), shuffle_map=shuffle,
                            profiles={lg: v3.profile_from_rows(lg, by_lang[lg]) for lg in languages}, **kw)
        return cls(cfg)

    def lang_id(self, language: str | None) -> int:
        return 0 if language is None else self.cfg.languages.index(language) + 1 if language in self.cfg.languages else -1

    def add_language(self, language: str, *, profile: dict | None = None, init_from: list[str] | None = None,
                     optimizer: torch.optim.Optimizer | None = None) -> int:
        """Append one language. Old rows are untouched; the new row is zero (identical to null) or the mean of
        `init_from` rows (typological initialisation). Adam moments of the grown tensor are zero-padded."""
        if language in self.cfg.languages:
            raise ValueError(f"language {language!r} already registered")
        old = self.lang_film.w
        row = torch.zeros(1, old.shape[1], device=old.device, dtype=old.dtype)
        if init_from:
            missing = [x for x in init_from if x not in self.cfg.languages]
            if missing:
                raise UnknownLanguage(f"cannot initialise from unregistered languages {missing}")
            row = old.detach()[[self.lang_id(x) for x in init_from]].mean(0, keepdim=True)
        new = nn.Parameter(torch.cat([old.detach(), row], dim=0))
        if optimizer is not None:
            for group in optimizer.param_groups:
                for i, p in enumerate(group["params"]):
                    if p is old:
                        group["params"][i] = new
            if old in optimizer.state:
                state = optimizer.state.pop(old)
                optimizer.state[new] = {k: (torch.cat([t, torch.zeros_like(row)], dim=0)
                                            if torch.is_tensor(t) and t.shape == old.shape else t)
                                        for k, t in state.items()}
        self.lang_film.w = new
        self.cfg.languages.append(language)
        self.cfg.profiles[language] = dict(profile) if profile else dict(v3.NULL_PROFILE)
        return len(self.cfg.languages)

    def atomic_keys_of(self, texts: list[str]) -> list[str]:
        """Stress-free segment keys of `texts`, in first-seen order: the fallback key featurize_texts uses for a segment
        whose exact (possibly stressed) text is not in the vocabulary. Length marks are part of the key (a geminate is
        its own row, as in the parent's vocabulary)."""
        out: dict[str, None] = {}
        for t in texts:
            for tok in v2.segment_utterance(t, self.cfg.segmenter):
                base = _strip_stress(tok.text)[1]
                if base:
                    out.setdefault(base, None)
        return list(out)

    def add_segments(self, segments: list[str]) -> list[str]:
        """Atomic arm only (revision 5, audit ledger OWN-28): append one vocabulary row per segment the vocabulary
        does not have, in the given order. A new row is a COPY of the <unk> row, i.e. of the row the segment used until
        now, so the encoder's output for every text is bit-identical right after the extension (the extension changes
        what CAN be learned, not what the parent computes). Existing rows and ids are untouched. Must be called before
        the optimiser is built (as add_language without an optimiser). -> the segments actually added."""
        if self.arm != "atomic_fixed":
            raise ValueError("add_segments is defined for the atomic arm only")
        stressed = [x for x in segments if _strip_stress(x)[0]]
        if stressed:                                            # a stressed key would stop falling back to its base row: not a copy of what it used before
            raise ValueError(f"add_segments takes stress-free keys (atomic_keys_of); got {stressed[:3]}")
        new = [x for x in dict.fromkeys(segments) if x and x not in self.seg_to_id]
        if not new:
            return []
        old = self.atomic.weight.detach()
        # built from the tensors themselves: no random initialisation is drawn (the random stream of the run is untouched)
        weight = torch.cat([old, old[UNK].unsqueeze(0).expand(len(new), -1)], dim=0).clone()
        grown = nn.Embedding(weight.shape[0], weight.shape[1], padding_idx=PAD, _weight=weight)
        grown.weight.requires_grad_(self.atomic.weight.requires_grad)
        self.atomic = grown
        vocab = list(self.cfg.atomic_vocab)                     # a new list: a configuration object shared with another encoder is not edited
        for x in new:
            self.seg_to_id[x] = len(vocab) + 2
            vocab.append(x)
        self.cfg.atomic_vocab = vocab
        return new

    # ------------------------------------------------------------------ featurisation

    def featurize_texts(self, texts: list[str], languages: list[str | None] | None = None,
                        device: torch.device | None = None, unknown_language: str = "error") -> dict:
        dev = device if device is not None else self.out_gain.device
        languages = languages if languages is not None else [None] * len(texts)
        toks = [v2.segment_utterance(t, self.cfg.segmenter) for t in texts]
        B, L = len(texts), max(1, max(len(t) for t in toks))
        dim = {"flat_v2": v2.FEATURE_DIM, "atomic_fixed": PROSODY_BITS}.get(self.arm, v3.FEATURE_DIM)
        feats = torch.zeros(B, L, dim)
        seg_ids = torch.zeros(B, L, dtype=torch.long)
        mask = torch.zeros(B, L, dtype=torch.bool)
        lang_ids = torch.zeros(B, dtype=torch.long)
        stats = {"segments": 0, "atomic_fallback_base": 0, "atomic_unknown": 0, "unknown_symbol": 0,
                 "unknown_language_rows": 0}
        for b, (tl, lg) in enumerate(zip(toks, languages)):
            lid = self.lang_id(lg)
            if lid < 0:
                if unknown_language == "error":
                    raise UnknownLanguage(f"language {lg!r} is not in the encoder mapping {self.cfg.languages}")
                stats["unknown_language_rows"] += 1
                lid, lg = 0, None
            lang_ids[b] = lid
            profile = self.cfg.profiles.get(lg) if lg is not None else None
            for i, tok in enumerate(tl):
                mask[b, i] = True
                stats["segments"] += 1
                marks, base = _strip_stress(tok.text)
                if self.arm == "atomic_fixed":
                    sid = self.seg_to_id.get(tok.text)
                    if sid is None:
                        sid = self.seg_to_id.get(base)
                        stats["atomic_fallback_base" if sid is not None else "atomic_unknown"] += 1
                    seg_ids[b, i] = UNK if sid is None else sid
                    feats[b, i] = torch.tensor([float(tok.word_initial), float(tok.word_final),
                                                float("ˈ" in marks), float("ˌ" in marks)])
                elif self.arm == "flat_v2":
                    vec = v2.segment_feature_vector(tok.text, tok.word_initial, tok.word_final, version=2)
                    stats["unknown_symbol"] += int(vec[v2.FEATURE_INDEX["unknown_symbol"]])
                    feats[b, i] = torch.tensor(vec)
                else:
                    text = tok.text
                    if self.arm == "hybrid_v3_shuffled":
                        text = marks + self.cfg.shuffle_map.get(base, base)
                    vec = v3.segment_feature_vector(text, tok.word_initial, tok.word_final, profile=profile)
                    stats["unknown_symbol"] += int(vec[v3.FEATURE_INDEX["unknown_symbol"]])
                    feats[b, i] = torch.tensor(vec)
        return {"features": feats.to(dev), "seg_ids": seg_ids.to(dev), "seg_mask": mask.to(dev),
                "lengths": torch.tensor([len(t) for t in toks], dtype=torch.long, device=dev),
                "lang_ids": lang_ids.to(dev), "stats": stats}

    # ------------------------------------------------------------------ forward

    def front(self, pack: dict) -> torch.Tensor:
        x = pack["features"]
        if self.arm == "atomic_fixed":
            ids = pack["seg_ids"]
            if self.training and self.cfg.unk_dropout > 0:
                drop = (torch.rand(ids.shape, device=ids.device) < self.cfg.unk_dropout) & (ids != PAD)
                ids = torch.where(drop, torch.full_like(ids, UNK), ids)
            return self.atomic(ids) + self.prosody(x)
        if self.arm == "flat_v2":
            return self.feat_mlp(x)
        a, b = v3.LANES["modifier"]
        core = self.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1))
        gate = torch.sigmoid(self.mod_gate(core)) * x[..., a:b]
        h = core + self.mod_scale * (gate @ self.modifier)
        inter = self.inter_out(F.gelu(self.inter_in(x), approximate="tanh"))
        if self.training and self.cfg.interaction_dropout > 0:
            keep = (torch.rand(inter.shape[:2], device=inter.device) >= self.cfg.interaction_dropout).to(inter.dtype)
            inter = inter * keep[..., None]
        return h + inter

    def forward(self, pack: dict) -> torch.Tensor:
        m = pack["seg_mask"].unsqueeze(-1).to(pack["features"].dtype)
        h = self.front_norm(self.front(pack)) * m
        h = self.lang_film(h, pack["lang_ids"]) * m
        for blk in self.ctx_blocks:
            h = blk(h, m)
        out = self.out_proj(self.out_norm(h))
        return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6) * self.out_gain * m

    def encode_texts(self, texts: list[str], languages: list[str | None] | None = None,
                     unknown_language: str = "error") -> tuple[torch.Tensor, torch.Tensor]:
        pack = self.featurize_texts(texts, languages, unknown_language=unknown_language)
        return self.forward(pack), pack["lengths"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_encoder(cfg_json: dict, state: dict | None = None) -> UPBEncoder:
    enc = UPBEncoder(EncoderConfig.from_json(dict(cfg_json)))
    if state is not None:
        enc.load_state_dict(state, strict=True)
    return enc


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)
