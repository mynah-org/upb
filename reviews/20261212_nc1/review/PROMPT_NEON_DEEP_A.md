You are an independent senior reviewer (phonetics, speech synthesis, representation learning, continual learning). PART A of two: the SCIENCE. Be critical, concrete, no praise. You are given the actual encoder and objective code, the readout sections with the raw numbers (including negative results and corrections), the calibration tool, the running cycle with its pre-registered rules, and a first short review made this morning (so you can disagree with it).

RULES FOR YOUR ANSWER
- Label every statement as [EVIDENCE] (follows from numbers or code in this bundle: cite the section or the line), [HYPOTHESIS] (plausible, testable, not shown) or [SPECULATION].
- Do not treat agreement with the first review as support. Where you disagree with it or with our reading, say so.
- Every proposed experiment needs: arm or readout; control; falsifiable prediction per competing explanation; cost in GPU-hours (one 1,000-step acquisition = 0.28; one panel generation = 0.07-0.15; CPU free); a stopping criterion. Remaining budget after the running cycle: about 4.5 GPU-hours. No new infrastructure.
- If you cite papers or implementations, give authors, year and title, and mark any citation you could not verify as UNVERIFIED. Do not invent references.

INVESTIGATE, each in its own numbered section:
1. Modifier transfer versus base-consonant identity: read the encoder's front (core + mod_scale * gate @ modifier + interaction, then LayerNorm, FiLM, two context conv blocks, projection). Measured: the applied modifier (norm 5.3-5.5) is larger than the core vector (2.6-3.6); gate and norms are the same in the three seeds; yet seed 2 loses the sibilant frication of the held-out zˤ. Where can the seed-dependent loss live, and what in the architecture makes the base fragile? Which SINGLE architectural change is best supported (e.g. normalising the modifier relative to the core, orthogonalising the modifier against manner / voicing directions, base-conditioned low-rank modifier), and how would you test it at the lowest cost?
2. Donor-dependent entanglement and seed instability: the two joint holdouts ({zˤ, ðˤ} -> zˤ decoded s; {zˤ, sˤ} -> zˤ drifts to v / ð). Is "the modifier absorbs the average non-modifier features of its trained emphatics" the best account? What would falsify it with existing checkpoints?
3. Core-lane composition failure (q) and the twin objective: read objective3's contrast term. Can the twin-margin term be satisfied by moving the PLAIN twin (k -> ɡ, h weakened)? Point to the lines. What change to the objective prevents it (e.g. anchoring the plain twin to the parent's output), and what is the cheapest test?
4. The disagreement between q marking (338 of 433), the calibrated q-against-k rule (302) and the greedy decode (q 27, p 121, k 113): what is the most likely acoustic object produced, and which measurement would settle it?
5. Evaluator calibration: is our speaker-disjoint two-class posterior rule sound? What is still missing (context-disjoint splits, codec condition, multi-class confusers), and which of our conclusions depend on the weakest evaluator?
6. Sequential and joint acquisition (cycle NC1 with its amendment): is the design able to answer "A, then B, keeping A"? What result patterns are uninterpretable? Which arm would you drop and which would you add within the budget?
7. Retention and consolidation strategies that fit THIS trainer (joint scope, replay of parent languages, EMA, twin term): rank at most five with expected information per GPU-hour.
8. Alternative mechanisms from the literature (adapters / low-rank updates for continual TTS, articulatory-feature encoders, multilingual phone-feature TTS, feature-based zero-shot phone synthesis, contrastive minimal-pair objectives): which are relevant, what did they report, and what is transferable without adding inference-time modules?
9. What in our interpretation is still overstated or wrong after today's corrections (sections 24-26).
End with: (i) a table of at most ten prioritised experiments (with the fields required above), (ii) the three results that would most change the direction of the project.

==================== ENCODER (upbn/encoder.py) ====================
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

==================== OBJECTIVE (upbn/objective3.py) ====================
"""Corrected training objective and instrumentation (recipe revision 3).

The trainers of revision 2 (`train.py`, `acquire.py`) are kept unchanged: every result recorded before 2026-12-10
was produced by them. This module holds the corrections verified on 2026-12-10
(`reviews/20261210_neon_training_review/VERIFICATION.md`); revision-3 entry points import from here.

1. Fixed loss weight. The flow objective carries a learned log-variance network (`model.flow.w_s_t`) that is zero
   in the released base model and was trained inside the backbone group: one scalar drifting linearly, lowering
   every logged loss and dominating the clipped gradient norm. `fix_flow_weight` replaces it by a constant
   REFERENCE_LOGVAR = 0.0 (weight exp(0) = 1, i.e. the objective of the base model at its released state). The
   module keeps its tensors as buffers under the same names, so checkpoints of both revisions load each other
   strictly; the stored values are inert. It has no parameters: it cannot enter an optimiser, a clipped group or
   an EMA.
2. Separate terms. `native_loss3` returns the unweighted per-dimension flow_diag and flow_distill errors and the
   EOS loss separately (flow_distill is None on the steps where the objective skips it).
3. Contrast pass. `contrast_terms3` encodes the true and the twin text under the SAME dropout draws (language,
   interaction, unknown-symbol), the same voice-dropout decision, the same noise and the same flow time, and uses
   the instantaneous flow_diag error only: no gradient of the margin goes through the self-distillation term.
   An optional frame selection restricts the margin to the frames where the two texts change the conditioning
   most (top fraction of ||z_true - z_twin|| per row, detached).
4. Function-space anchor. `anchor_terms` keeps the student's conditioning vector and EOS logit on selected rows
   close to those of a frozen copy of the parent under identical inputs and dropout draws.
5. `grad_report` gives the gradient norm per parameter group and the clipping decision, for telemetry.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

REFERENCE_LOGVAR = 0.0
RECIPE_REVISION = 3


class FixedLogVar(nn.Module):
    """Constant log-variance in place of the learned network; same state-dict keys, no parameters."""

    def __init__(self, old: nn.Module, value: float = REFERENCE_LOGVAR):
        super().__init__()
        self.value = float(value)
        for module in old.modules():                           # any depth: no parameter of the old network survives
            holder = self if module is old else module         # tensors held by the old module itself move here
            for pname in list(module._parameters):
                t = module._parameters.pop(pname)
                if t is not None:
                    holder.register_buffer(pname, t.detach().clone())
        for pname, t in list(old._buffers.items()):
            if t is not None and pname not in self._buffers:
                self.register_buffer(pname, t)
        for name, child in old.named_children():
            self.add_module(name, child)

    def forward(self, input: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.new_full((*input.shape[:-1], 1), self.value)


def fix_flow_weight(model, value: float = REFERENCE_LOGVAR) -> dict:
    """Replace the learned loss weight of `model.flow` by a constant. Idempotent. Returns what was found."""
    flow = model.flow
    old = getattr(flow, "w_s_t", None)
    if old is None:
        return {"present": False, "reference_logvar": value}
    if isinstance(old, FixedLogVar):
        old.value = float(value)
        return {"present": True, "already_fixed": True, "reference_logvar": value}
    found = {k: float(v.detach().abs().max()) for k, v in old.state_dict().items()}
    flow.w_s_t = FixedLogVar(old, value)
    assert not list(flow.w_s_t.parameters())
    return {"present": True, "already_fixed": False, "reference_logvar": value, "abs_max_before": found}


def rng_snapshot(device: torch.device):
    return torch.random.get_rng_state(), (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def rng_restore(state) -> None:
    cpu, cuda = state
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _backbone_z(fl, x: torch.Tensor, prefix: torch.Tensor, T_audio: int) -> torch.Tensor:
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T_audio, device=out.device)[None, :]
    return out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))


def _eos_loss(fl, z: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    loss = ((is_eos * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    return loss, logits


def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1,
                 force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None):
    """The revision-2 objective with a fixed loss weight expected on the model, its terms reported separately,
    optional noise on the teacher-forced audio history (inputs only, targets clean) and an optional function-space
    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w}.
    `voice_dropout_rows` (B,) gives each row its own voice-dropout probability (donor rows against replay rows); it
    consumes the same random draw as the scalar whenever the scalar would draw, and one draw when only the per-row
    probabilities are non-zero."""
    from functools import partial

    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    enc_rng = rng_snapshot(normalized.device)
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        if voice_dropout_rows is not None and (voice_dropout > 0 or bool((voice_dropout_rows > 0).any())):
            keep_voice = torch.rand(B) >= voice_dropout_rows.to(torch.float32).cpu()
        else:
            keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    history = normalized
    if history_noise > 0 and model.training:
        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    body_rng = rng_snapshot(normalized.device)                 # for the anchor teacher: same draws in the backbone too
    x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, T)
    mask = batch["mask"]
    eos_loss, eos_logits = _eos_loss(fl, z, mask)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss + eos_weight * eos_loss
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           "flow_diag": float(metrics["flow_diag"].detach()) / dim,
           "flow_distill": float(metrics["flow_distill"].detach()) / dim if "flow_distill" in metrics else None,
           "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
    if anchor is not None and bool(anchor["rows"].any()):
        after = rng_snapshot(normalized.device)
        with torch.no_grad():
            rng_restore(enc_rng)                               # the frozen encoder sees the same dropout draws
            t_emb = anchor["enc"](batch["pack"])
            rng_restore(body_rng)                              # and the same draws in the backbone, if it has any
            tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
            tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
            t_logits = anchor["model"].flow_lm.out_eos(tz).squeeze(-1)
        rng_restore(after)
        a_z, a_eos = anchor_terms(z, tz, eos_logits, t_logits, mask, anchor["rows"].to(mask.device))
        total = total + anchor["z_weight"] * a_z + anchor["eos_weight"] * a_eos
        out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach())})
    out["total"] = float(total.detach())
    return total, out


def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
    """Mean squared distance to the frozen parent on the valid audio frames of the selected rows: conditioning
    vector (per dimension, relative to the parent's mean square so the weight is scale-free) and EOS logit
    (every slot that carries an EOS target, i.e. the valid frames and the terminal slot)."""
    m = (mask & rows[:, None]).unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    a_z = ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    e = (shifted & rows[:, None]).float()
    a_eos = ((eos_logits.float() - t_logits.float()).square() * e).sum() / e.sum().clamp_min(1)
    return a_z, a_eos


def flow_diag_frames(model, z_sel: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Instantaneous flow-matching error per frame (mean over latent dimensions), at given noise and time."""
    x_t = t * target + (1 - t) * noise
    pred = model.flow_lm.flow_net(z_sel, t, t, x_t)
    return (pred - (target - noise)).square().mean(-1)


def frame_selection(z_true: torch.Tensor, z_twin: torch.Tensor, mask: torch.Tensor, frac: float) -> torch.Tensor:
    """Bool (B, T): the valid frames kept for the margin. frac <= 0 keeps all valid frames; otherwise, per row, the
    ceil(frac * valid) frames where the two texts move the conditioning vector most."""
    if frac <= 0:
        return mask.clone()
    d = (z_true.detach().float() - z_twin.detach().float()).norm(dim=-1).masked_fill(~mask, -1.0)
    keep = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        n = int(mask[b].sum())
        if n:
            keep[b, d[b].topk(min(n, max(1, math.ceil(frac * n)))).indices] = True
    return keep & mask


def contrast_terms3(model, enc, batch: dict, twin_pack: dict, *, assemble, margin: float, voice_dropout: float = 0.0,
                    frame_frac: float = 0.0, history_noise: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Hinge on (twin error - true error) per row, flow_diag only, everything random shared between the two texts.

    `history_noise` (revision 4, audit ledger NA-I03): the teacher-forced audio history of the contrast pass gets
    the same kind of noise as the main pass (inputs only, targets clean, training mode only), ONE draw shared by the
    true and the twin text, so that a donor arm trained with history noise does not see a clean history in the
    margin and a noised one in the main loss. With 0 no random number is drawn: the pass is bit-identical to
    revision 3. `twin_history_rms` reports the measured noise level on the valid frames.

    Units. The errors are multiplied by the flow objective's own weight of the flow_diag term (`model.flow.p_equal`,
    0.75 in the base recipe), so margin and weight mean what they mean in the main loss at the fixed loss weight
    (flow = p_equal * flow_diag on the steps without self-distillation). The revision-2 margin was computed on
    that weighted loss (times exp of the drifting log-variance, about 0.80-0.81 in all); the first revision-3
    version used the bare per-dimension error, i.e. a margin about 1.25 times looser in flow_diag units and a
    gradient 1.24-1.33 times larger than revision 2 at the same options (implementation audit 2026-12-10, D-10).
    `twin_gap_diag` reports the gap in bare flow_diag units."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    c_history, c_rms = normalized, 0.0
    if history_noise > 0 and model.training:
        c_delta = history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)   # one draw for both texts
        c_history = normalized + c_delta
        # measured on what the backbone will really get (history minus clean history), valid frames only
        c_rms = float((c_history - normalized)[batch["mask"]].float().square().mean().sqrt()) if bool(batch["mask"].any()) else 0.0
    state = rng_snapshot(dev)
    true_emb = enc(batch["pack"])
    rng_restore(state)
    twin_emb = enc(twin_pack)
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, twin_pack["lengths"]):
        raise ValueError("true and twin texts must have the same segment counts")

    def run(emb):
        x, prefix = assemble(fl, c_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
        return _backbone_z(fl, x, prefix, Ta)

    body = rng_snapshot(dev)
    z_true = run(true_emb)
    rng_restore(body)                                          # same draws in the backbone for the twin, if it has any
    z_twin = run(twin_emb)
    mask = batch["mask"]
    sel = frame_selection(z_true, z_twin, mask, frame_frac)
    target = normalized[sel].float()
    noise = torch.randn_like(target)
    t = model.flow.sample_t(target)
    head = rng_snapshot(dev)
    e_true = flow_diag_frames(model, z_true[sel].float(), target, noise, t)
    rng_restore(head)
    e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    scale = float(getattr(model.flow, "p_equal", 1.0))
    rows = torch.arange(B, device=dev)[:, None].expand_as(sel)[sel]
    count = sel.sum(1).clamp_min(1)
    gap = scale * torch.zeros(B, device=dev, dtype=e_true.dtype).index_add_(0, rows, e_twin - e_true) / count
    twin = F.relu(margin - gap).mean()
    return twin, {"twin_gap": float(gap.mean().detach()), "twin_gap_diag": float(gap.mean().detach()) / scale,
                  "twin_scale": scale, "twin": float(twin.detach()),
                  "twin_active": float((gap.detach() < margin).float().mean()),
                  "twin_frames": float(sel.sum()) / max(float(mask.sum()), 1.0),
                  "twin_dropped_voice": int((~keep_voice).sum()), "twin_history_rms": c_rms}


def group_of(name: str) -> str:
    """Parameter group of a `model.` / `cpe.` qualified name (same grouping as the gradient anatomy)."""
    if name.startswith("cpe."):
        return "upb_encoder"
    name = name.removeprefix("model.")
    if name.startswith("flow_lm.transformer.layers."):
        return "layer_%02d" % int(name.split(".")[3])
    for key in ("flow_lm.flow_net", "flow_lm.out_eos", "flow_lm.input_linear", "flow_lm.speaker_proj_weight",
                "flow_lm.out_norm", "flow."):
        if name.startswith(key):
            return key.split(".", 1)[1].rstrip(".") if key != "flow." else "flow_objective"
    return "other_backbone"


def grad_report(named: dict[str, torch.Tensor]) -> dict[str, float]:
    """Gradient L2 norm per parameter group, over the parameters that received a gradient."""
    sq: dict[str, float] = {}
    for name, p in named.items():
        if p.grad is not None:
            g = group_of(name)
            sq[g] = sq.get(g, 0.0) + float(p.grad.detach().float().square().sum())
    return {g: math.sqrt(v) for g, v in sorted(sq.items())}

==================== READOUT, sections 13-26 ====================
## 13. Modifier strength sweep on held-out zˤ (hybrid held-out arm, seed 1; read 00:45 UTC)
The modifier lane of the zˤ tokens multiplied by a factor at inference (1.00 = the model as trained; 0 = lane
removed). Speakers split once, before reading, by `sha256("upb-sweep-split/1|speaker")` (even = selection). Every
token scored in every cell. Judged marked:

| factor | selection (77 tokens, 63 speakers) | report (73 tokens, 59 speakers) | whole panel (150) | plain z, whole panel (24) |
|---|---|---|---|---|
| 0 | 0.09 | 0.08 [0.03, 0.15] | 0.09 | 0.00 |
| 0.25 | 0.05 | 0.08 [0.03, 0.15] | 0.07 | 0.00 |
| 0.50 | 0.05 | 0.08 [0.03, 0.15] | 0.07 | 0.00 |
| 0.75 | 0.64 | 0.58 [0.46, 0.69] | 0.61 | 0.04 |
| **1.00** | **0.79** | 0.66 [0.55, 0.76] | 0.73 | 0.04 |
| 1.25 | 0.70 | 0.70 [0.59, 0.81] | 0.70 | 0.04 |
| 1.50 | 0.60 | 0.67 [0.56, 0.78] | 0.63 | 0.04 |

- The response is a THRESHOLD, not a slope: nothing up to half strength (the level of the removed lane), most of the
  effect at 0.75. This agrees with the half-dose cell at the encoder output (section 8).
- The selection half picks the trained strength (1.00). On the report half the trained strength gives 0.66 and
  stronger factors 0.70 and 0.67: no gain shown from amplifying (intervals overlap widely; not evidence that there
  is none). The trained modifier sits on the plateau, about a quarter above the threshold.
- Plain z is not made marked by any factor (the factor is applied to zˤ tokens only; this column is a check of
  side effects on neighbours).
- Pending for the same cells: the base-consonant decoding per factor (does a stronger modifier cost the z?), the
  seen arm and seeds 2 / 3, and sˤ.

## 14. Strength sweep: other seeds, the seen arm, and sˤ (read 01:50 UTC; whole panels, every token scored)
| arm | factor 0 | 0.50 | 0.75 | 1.00 (trained) | 1.50 |
|---|---|---|---|---|---|
| hybrid, zˤ held out, seed 1 | 0.09 | 0.07 | 0.61 | 0.73 | 0.63 |
| hybrid, zˤ held out, seed 2 | 0.09 | 0.15 | — | 0.71 | — |
| hybrid, zˤ held out, seed 3 | 0.15 | 0.17 | 0.70 | 0.81 | — |
| hybrid, zˤ SEEN in training | 0.16 | 0.55 | — | 0.95 | 0.96 |
| hybrid, sˤ held out (57 tokens) | 0.05 (feature removed) | 0.14 | — | 0.51 | 0.67 |

- **The threshold replicates over the three acquisition seeds** of the held-out arm: half strength is at the level
  of the removed lane (0.07-0.17), three quarters gives most of the effect (0.61, 0.70).
- **The seen arm is graded instead**: half strength keeps 0.55 [0.47, 0.63] of 0.95. A model that has heard zˤ needs
  less of the modifier; a model that composes it needs nearly all of it. The lane is necessary in the seen arm too
  (0.16 [0.11, 0.22] without it): having seen zˤ did not move the marking into the core.
- **sˤ held out gains from amplification**: 0.67 [0.53, 0.79] at 1.5 against 0.51, +0.158 [0.017, 0.304] on the
  same 57 tokens; plain s unchanged (0.04). One comparison on one seed, no selection / report split (the panel is
  too small to halve), one of several cells read tonight: a HYPOTHESIS that the trained strength is below the
  plateau for sˤ, to be confirmed on other seeds and with the base-consonant reading before it is used.
- **Side observation, seen arm**: plain z in the same sentences is judged marked in 0.33 of 24 tokens when zˤ is
  untouched and in 0.00 when the lane of the zˤ tokens is removed (−0.33 [−0.55, −0.16]); 0.08 at half strength.
  The false alarms on plain z of the seen arm follow the neighbouring zˤ: the model spreads the marking over the
  word or sentence (as Kabyle does: emphasis spreads), it does not confuse z with zˤ in isolation. 24 tokens; a
  panel of plain z WITHOUT any emphatic nearby already exists (the plain-twin panel) and reads 0.04 for the
  held-out arm — the seen arm's reading on it is the check, queued for the day.

## 15. Joint reading per strength: the modifier costs the base consonant (EXPLORATORY decoding, read 02:00 UTC)
Same 150 zˤ tokens; "decoded as z" is the uncalibrated recogniser reading of sections 2 and 9 (real zˤ: 0.87,
121 marked and z). Hybrid arm with zˤ held out, seed 1:

| factor | judged marked | decoded as z | marked AND z (of 150) | deleted |
|---|---|---|---|---|
| 0 | 0.09 | 0.87 | 10 | 1 |
| 0.25 | 0.07 | 0.87 | 8 | 1 |
| 0.50 | 0.07 | 0.89 | 8 | 1 |
| **0.75** | 0.61 | **0.85** | **76** | 8 |
| **1.00 (trained)** | 0.73 | 0.75 | **78** | 10 |
| 1.25 | 0.70 | 0.47 | 54 | 20 |
| 1.50 | 0.63 | 0.20 | 14 | 34 |

- **The marking and the base trade against each other above the threshold.** Up to half strength the token is a
  plain z (0.87-0.89, the real-speech level). At 0.75 the marking is there and the base is still intact (0.85); at
  the trained strength the base starts to go (0.75); beyond it the token is destroyed (deletions and back vowels:
  0.47, then 0.20). The joint outcome is flat between 0.75 and 1.00 (76 and 78 of 150) and collapses after.
- So amplifying is not a way to more zˤ: the marked-rate plateau of section 13 hides a falling base. The trained
  strength is at the upper edge of the usable window, not below it. This is the measured form of the identity
  interference: the modifier direction, scaled up, overwrites what makes the token a z.
- Seed 3 at 0.75: marked 0.70, z 0.65, 70 marked and z (trained strength, section 2: 66): the same flat joint
  outcome; 21 tokens decoded as s at 0.75 in that seed.
- Seen arm: 0.50 → z 0.85, 74 marked and z; 1.00 → 0.78, 112; 1.50 → 0.65, 95. The same trade, later and milder.
- **sˤ held out**: 0.50 → s 0.96, 8 marked and s; 1.00 → 0.89, 26; 1.50 → 0.84, **34** (real speech 39 of 57). For sˤ
  the joint outcome still RISES at 1.5: the base tolerates the stronger modifier (0.84) and the marking gains. The
  trained strength is below the usable optimum for sˤ and at its edge for zˤ — one seed each for the high factors.
- **Base swap** (the voiceless core with the pharyngeal modifier, section 8): decoded as z 0.02, as s 62 of 150,
  judged marked 86 of 150. The core decides the base, the modifier decides the marking: the two inputs act on two
  separable properties of the output — until the modifier is strong enough to damage the base.
- Flat arm, sˤ held out: removing the pharyngeal feature brings "decoded as s" from 0.54 back to 0.84 (the 15 f
  disappear). In the flat encoder the feature that marks is also what breaks the base.
- Limits: recogniser decoding, not the calibrated identity rule; one seed for most cells; no interval on the joint
  outcome yet. Hypotheses that follow (not claims): (a) a per-segment or learned strength would serve sˤ and zˤ
  better than one global scale; (b) keeping the modifier orthogonal to the directions that carry manner and voicing
  of the core would widen the window; (c) the flat encoder's failure mode is base destruction, the hybrid's is
  under-marking. Each has a cheap test on existing checkpoints before any training.

## 16. Joint holdout {zˤ, sˤ}: both arms, both panels (XZS; read 03:45 UTC)
Neither sibilant emphatic in training (ðˤ 2,999, tˤ 1,042, rˤ 856 tokens remain). One seed per arm. Marking by the
calibrated probe with speaker bootstrap; "decoded" is the exploratory recogniser reading.

| | zˤ judged marked (150) | plain z marked (24) | zˤ decoded z | zˤ marked AND z | sˤ judged marked (57) | plain s marked (45) | sˤ decoded s | sˤ marked AND s |
|---|---|---|---|---|---|---|---|---|
| real speech | — | — | 0.87 | 121 | — | — | 0.91 | 39 |
| hybrid, single holdout | 0.727 | 0.04 | 0.75 | 78 | 0.509 | 0.04 | 0.89 | 26 |
| **hybrid, {zˤ, sˤ} out** | **0.693** [0.623, 0.760] | 0.04 | **0.78** | **80** | **0.333** [0.214, 0.458] | 0.00 | 0.86 | 18 |
| hybrid, {zˤ, ðˤ} out | 0.593 | 0.00 | 0.07 | 3 | — | — | — | — |
| flat, single holdout | 0.200 | 0.04 | 0.77 | 22 | 0.456 | 0.09 | 0.54 | 14 |
| **flat, {zˤ, sˤ} out** | **0.060** [0.026, 0.099] | 0.04 | 0.83 | 7 | **0.140** [0.053, 0.236] | 0.02 (1 unread) | 0.89 | 7 |

Paired differences on the same tokens:
- hybrid − flat, both with {zˤ, sˤ} out: zˤ **+0.633 [0.560, 0.705]**; sˤ **+0.193 [0.088, 0.305]**; plain twins 0.00
  and −0.02.
- hybrid, {zˤ, sˤ} out − single holdout: zˤ −0.033 [−0.122, 0.052] (no loss shown; not equivalence);
  sˤ −0.175 [−0.304, −0.051].
- flat, {zˤ, sˤ} out − single holdout: zˤ −0.140 [−0.207, −0.073]; sˤ −0.316 [−0.436, −0.200].

Reading:
- **The flat encoder's composition of a sibilant emphatic rested on the OTHER sibilant emphatic.** With both out it
  is at the false-alarm level on zˤ (0.06) and near it on sˤ (0.14). What looked like feature composition in the flat
  arm on sˤ (sections 9 of the day and 12 here) was largely transfer from the nearest seen neighbour (zˤ).
- **The hybrid encoder keeps zˤ whole without any sibilant emphatic**: marking 0.69, base 0.78, 80 tokens marked and
  z against 78 in the single holdout and 121 on real speech. Its sˤ drops (0.33; 18 marked and s) but stays above
  the flat arm. With this holdout the two architectures ARE separated on sˤ, which the single holdout could not
  show.
- **Prediction written before the result (section 7): half right.** "zˤ stays voiced while ðˤ is in training":
  confirmed (0.78 decoded z, no s). "sˤ is pulled toward a voiced sibilant": NOT confirmed — sˤ stays s (0.86; one
  token decoded z). The donor account must be narrower than stated: a held-out emphatic loses its base when NO
  remaining emphatic obstruent shares its voicing (zˤ without ðˤ: the donors were tˤ and sˤ, both voiceless), and
  keeps it when one does (sˤ here still has tˤ; zˤ here still has ðˤ). Two holdouts, one seed each: a hypothesis
  with one confirming and one disconfirming detail on record; the graded exclusion of ðˤ is the direct test.
- Why the hybrid's sˤ MARKING falls without zˤ while its zˤ marking does not fall without sˤ is open (ðˤ, six times
  more frequent than any voiceless emphatic, may carry most of the modifier's training; the strength result of
  section 15 — sˤ below its optimum at the trained strength — points the same way).
- Limits: one seed per arm; the flat joint-holdout arm {zˤ, ðˤ} is still to be read; decodings uncalibrated.

## 17. A second, independently trained hybrid parent (P2H; read 06:55 UTC)
Parent 2: the matched parents' recipe with another seed (20261212), 8,000 steps; then the seen arm and the
zˤ-held-out arm with acquisition seed 1. Same panel (150 zˤ and 24 plain z tokens, every token scored).

| | parent without Kabyle | Kabyle acquired, zˤ SEEN | Kabyle acquired, zˤ HELD OUT | plain z judged marked (held-out arm) |
|---|---|---|---|---|
| hybrid parent 1 | 0.253 [0.188, 0.327] | 0.947 [0.909, 0.980] | 0.727 / 0.707 / 0.813 (acquisition seeds 1 / 2 / 3) | 0.04 / 0.00 / 0.08 |
| **hybrid parent 2** | 0.233 [0.169, 0.300] | 0.920 [0.873, 0.960] | **0.780 [0.715, 0.841]** (acquisition seed 1) | 0.04 |
| flat parent (one parent) | — | — | 0.200 / 0.09 / 0.18 | 0.04 |

- Parent 2 against parent 1 on the same tokens, held-out arms of acquisition seed 1: +0.053 [−0.021, 0.130]. Against
  the flat held-out arm: +0.580 [0.493, 0.662], false alarms equal.
- **Parent-level replication, stated separately from acquisition-seed replication**: the held-out marking is now
  observed on TWO independently trained hybrid parents (0.73 and 0.78 with the same acquisition seed), each starting
  from the same level without Kabyle (0.25 and 0.23). Acquisition-seed replication (three seeds) exists for parent 1
  only. The FLAT side still rests on ONE parent: "hybrid above flat" is replicated over hybrid parents, not over
  flat parents — a flat parent 2 is the missing cell.
- Two parents are two: this is an observation on a second parent, not an estimate of parent-to-parent variance.
- The seen arm of parent 2 has 0.08 false alarms on plain z where parent 1's has 0.33 (24 tokens; intervals overlap).
- Base consonant of parent 2's arms: decoding running (reported when read).

## 18. The matched flat arm of the joint holdout {zˤ, ðˤ}, and the base consonant on parent 2 (read 07:05 UTC)
**Joint holdout {zˤ, ðˤ}, both arms** (one seed each; 150 zˤ, 24 plain z, every token scored):

| arm | zˤ judged marked | plain z judged marked | decoded as z (exploratory) | marked AND z |
|---|---|---|---|---|
| hybrid, {zˤ, ðˤ} out | 0.593 [0.513, 0.671] | 0.00 | 0.07 (54 tokens decoded s) | 3 |
| flat, {zˤ, ðˤ} out | 0.073 [0.034, 0.116] | 0.08 | pending | pending |
| flat, zˤ out only | 0.200 | 0.04 | 0.77 | 22 |

- hybrid − flat on the MARKING, same tokens: +0.520 [0.434, 0.600]; the flat arm loses what it had (0.20 → 0.07,
  −0.127 [−0.189, −0.066]) when ðˤ is removed too.
- With the matched control read, the architecture-level statement that the evidence supports is about the marking
  only: **in three holdouts (zˤ; zˤ + sˤ; zˤ + ðˤ) the hybrid encoder produces the pharyngeal marking on a zˤ it never
  saw and the flat encoder does not** (0.73 / 0.69 / 0.59 against 0.20 / 0.06 / 0.07; one flat parent, one seed in
  the joint holdouts). It does NOT extend to "the hybrid composes the segment": in the {zˤ, ðˤ} holdout the hybrid's
  marked tokens are not z (3 of 150 marked and z). Marking transfer and segment composition are two findings.

**Base consonant on the second hybrid parent** (exploratory decoding, same 150 tokens):

| | decoded as z | marked AND z |
|---|---|---|
| real speech | 0.87 | 121 |
| parent 1, zˤ held out (acquisition seeds 1 / 2 / 3) | 0.75 / 0.67 / 0.53 | 78 / 69 / 66 |
| **parent 2, zˤ held out** | **0.76** | **90** |
| parent 1 / parent 2, zˤ seen | 0.78 / 0.79 | 112 / 110 |
| parent 2 without Kabyle | 0.85 | 33 |

The joint outcome on parent 2 (90 of 150) is at or above parent 1's three acquisition seeds (66-78); the seen arms of
the two parents agree (112 and 110).

## 19. First relational parent (REL1: every core deranged, modifier relations kept; read 07:20 UTC)
Rules written beforehand: NIGHT_PLAN.md, "Relational parents". Same panel, every token scored, acquisition seed 1.

| arm | zˤ judged marked | plain z judged marked | against hybrid held-out | against flat held-out |
|---|---|---|---|---|
| REL1, zˤ seen | 0.660 [0.582, 0.737] | 0.04 | — | — |
| **REL1, zˤ held out** | **0.333 [0.260, 0.409]** | 0.00 | −0.393 [−0.483, −0.305] | +0.133 [0.045, 0.224] |
| hybrid, zˤ held out (true cores) | 0.727 | 0.04 | — | +0.527 |
| flat, zˤ held out | 0.200 | 0.04 | −0.527 | — |
| hybrid, zˤ seen | 0.947 | 0.33 | | |

- Validity gate "the seen arm acquires zˤ": passed (0.66 − 0.04 = 0.62 ≥ 0.5), though the seen arm itself is lower
  than the true-core hybrid's (0.66 against 0.95). Gates still open: the relational parent's own panel (queued last
  in the lane) and the other emphatics of the held-out arm.
- By the rule fixed beforehand the held-out result falls in the THIRD case — between flat and hybrid, both intervals
  excluding zero — which reads **INCONCLUSIVE at parent level** until the second map is read: a parent whose cores
  are deranged but whose modifier relations are true gives a third of the held-out tokens, above the flat encoder and
  well below the true-core hybrid. If REL2 agrees, the provisional reading is that true core geometry (or another
  property that the derangement also changes: the map stretches core distances, 8.0 against 6.8) contributes about
  0.4 of the 0.5 hybrid-over-flat difference, and the modifier relation alone about 0.13. Not a claim yet.

## 20. Second relational parent (REL2, the bounded map) and the parent-level verdict (read 07:40 UTC)
| arm | zˤ judged marked | plain z | against hybrid held-out | against flat held-out |
|---|---|---|---|---|
| REL2 (bounded derangement), zˤ seen | 0.967 [0.935, 0.993] | 0.04 | — | — |
| **REL2, zˤ held out** | **0.607 [0.527, 0.685]** | 0.00 | −0.120 [−0.217, −0.026] | +0.407 [0.304, 0.506] |
| REL1 (free derangement), zˤ held out | 0.333 [0.260, 0.409] | 0.00 | −0.393 | +0.133 |
| REL1, zˤ seen | 0.660 | 0.04 | | |
| hybrid, true cores, held out / flat held out | 0.727 / 0.200 | 0.04 / 0.04 | | |

- **Verdict by the rule fixed beforehand: INCONCLUSIVE at parent level** — the two maps disagree (0.33 and 0.61), and
  neither falls in the "no detectable difference from hybrid" case (both intervals against hybrid exclude zero) nor
  in the "at the flat level" case (both are above flat with intervals excluding zero). Recorded as such; the
  validity gate on the relational parents' own panels is still queued.
- What the two maps show together, as an observation and not a claim: with the modifier relations kept and the
  cores deranged, the held-out marking is still acquired above the flat encoder, and how much of it survives
  follows how the cores were deranged — the bounded map keeps 0.61 of the hybrid's 0.73 and a seen arm equal to the
  hybrid's (0.97), the free map 0.33 and a weaker seen arm (0.66). HYPOTHESIS for the next cycle: the marking needs
  the modifier relation AND a core geometry in which the base of the held-out segment still lies near where its
  trained neighbours' bases lie; a graded series of derangements (distance moved as the dose) tests it. Two maps,
  one acquisition seed each, core distances not matched between maps: nothing more can be said.
- For the record of predictions: no prediction was written for the ORDER of the two maps; the plan only said both
  had to agree for a parent-level reading. They did not.

## 21. Relational parents before the acquisition, and each arm against its OWN parent (2026-12-12, 08:40 UTC)

Panel `kab_zx2` (150 held-out zˤ, 122 speakers; 24 plain z twins, 22 speakers); all tokens scored, none unread;
speaker bootstrap. Tables: `results/night/iv_tables/RELPE_084023.json`, `REL1OWN_084033.json`, `REL2OWN_084034.json`,
`HYBP2OWN_084034.json`. Reading: judged marked at the expected position — modifier marking, not base identity.

| parent (no acquisition) | zˤ marked | twin z judged marked | vs hybrid parent 1 (zˤ) |
|---|---|---|---|
| hybrid parent 1 | 0.253 [0.19, 0.33] | 0.208 [0.07, 0.41] | — |
| hybrid parent 2 | 0.233 [0.17, 0.30] | 0.167 [0.04, 0.33] | −0.020 [−0.09, 0.05] |
| flat parent | 0.347 [0.28, 0.43] | 0.292 [0.14, 0.46] | +0.093 [0.01, 0.17] |
| relational 1 (free map) | 0.253 [0.19, 0.32] | 0.292 [0.12, 0.50] | 0.000 [−0.06, 0.06] |
| relational 2 (bounded map) | 0.233 [0.17, 0.30] | 0.417 [0.23, 0.62] | −0.020 [−0.10, 0.06] |

Before any acquisition every parent judges about a quarter of the held-out zˤ tokens "marked" and a similar or
larger share of the plain twins: the parents do not separate the pair (the relational 2 parent marks MORE twins than
targets). The intervals of the differences between parents contain zero for the hybrid and relational ones; that is
not evidence that the parents are equal.

| arm vs its own parent (paired, 150 zˤ) | held-out zˤ | gain over own parent | twin false alarm (24) | twin change vs parent |
|---|---|---|---|---|
| hybrid parent 2, held-out arm | 0.780 | **+0.547 [0.47, 0.62]** | 0.042 | −0.125 [−0.32, 0.05] |
| hybrid parent 2, seen arm | 0.920 | +0.687 [0.62, 0.76] | 0.083 | −0.083 [−0.27, 0.08] |
| relational 1, held-out arm | 0.333 | **+0.080 [−0.01, 0.17]** | 0.000 | −0.292 [−0.50, −0.12] |
| relational 1, seen arm | 0.660 | +0.407 [0.32, 0.49] | 0.042 | −0.250 [−0.50, −0.04] |
| relational 2, held-out arm | 0.607 | **+0.373 [0.28, 0.47]** | 0.000 | −0.417 [−0.62, −0.23] |
| relational 2, seen arm | 0.967 | +0.733 [0.66, 0.80] | 0.042 | −0.375 [−0.59, −0.14] |

What this adds to section 20:
- The validity gate of the relational arms is met in the sense that the parents were scored on the same panel with
  no unread token and start at the hybrid parents' level; the low held-out rate of relational 1 is therefore a small
  GAIN (+0.08, interval containing zero — not evidence of no gain), not a low starting point.
- Relational 2's held-out gain (+0.37) is real against its own parent and smaller than either hybrid parent's
  (+0.55 for parent 2). The two relational maps still disagree, so the parent-level verdict of section 20
  (INCONCLUSIVE by the pre-written rule) stands unchanged.
- In every arm the acquisition REMOVES twin false alarms that the parent had (to 0-2 of 24): the acquired behaviour
  separates the pair, the parents' quarter of "marked" judgements does not.
- Not measured here: base identity of the relational arms' outputs (decoding queued separately); only 24 twins.

## 22. Seed replication of the joint holdout {zˤ, sˤ} (stage XZS, seeds 2 and 3; read 09:06 and 09:32 UTC)

Reading rule written before any result (`experiments/r9/next/make_night6_entries.py`): a claim is replicated in a
seed when hybrid − flat is positive with an interval excluding zero, the hybrid rate reaches its floor (zˤ 0.50, sˤ
0.25) and the difference of the twin false alarms is not positive with an interval excluding zero; it stands over
seeds only if BOTH new seeds satisfy it. Same panels, prompts and scorer as seed 1; every token scored, none unread;
speaker bootstrap; paired on tokens. Tables: `results/night/iv_tables/XZSS2_*.json`, `XZSS3_*.json`.

| held-out zˤ (150 tokens, 122 speakers; 24 plain z twins) | hybrid | flat | hybrid − flat | twin false alarm hybrid / flat | twin difference |
|---|---|---|---|---|---|
| seed 1 (section 16) | 0.69 | 0.06 | +0.63 [0.56, 0.71] | — | — |
| seed 2 | 0.720 [0.65, 0.79] | 0.227 [0.16, 0.30] | **+0.493 [0.40, 0.59]** | 0.042 / 0.000 | +0.042 [0.00, 0.14] |
| seed 3 | 0.807 [0.75, 0.87] | 0.120 [0.07, 0.18] | **+0.687 [0.62, 0.75]** | 0.042 / 0.000 | +0.042 [0.00, 0.14] |

| held-out sˤ (57 tokens, 53 speakers; 45 plain s twins, 24 speakers) | hybrid | flat | hybrid − flat | twin false alarm hybrid / flat | twin difference |
|---|---|---|---|---|---|
| seed 1 (section 16) | 0.33 | 0.14 | +0.19 [0.09, 0.31] | — | — |
| seed 2 | 0.526 [0.39, 0.66] | 0.175 [0.09, 0.28] | **+0.351 [0.20, 0.50]** | 0.089 / 0.089 | 0.000 [−0.12, 0.13] |
| seed 3 | 0.597 [0.47, 0.72] | 0.193 [0.10, 0.30] | **+0.404 [0.28, 0.53]** | 0.089 / 0.044 | +0.044 [−0.05, 0.17] |

**Verdict by the rule: both claims REPLICATED over acquisition seeds** (zˤ: both new seeds satisfy the three
conditions; sˤ: both new seeds satisfy them with the 0.25 floor).

What the numbers say beyond the rule:
- The hybrid advantage on the held-out voiced emphatic is stable across three acquisition seeds (+0.49 to +0.69).
  The flat arm is not constant: 0.06, 0.23, 0.12 — the flat encoder's held-out marking varies with the seed more
  than the hybrid's does (0.69, 0.72, 0.81).
- Held-out sˤ is HIGHER in the new seeds (0.53, 0.60) than in seed 1 (0.33): the seed-1 value was the low one of
  three. The failed prediction of section 16 about sˤ (recorded there) is not revised by this; what changes is the
  size of the effect to explain.
- Twin false alarms: hybrid 1 of 24 on z in both seeds (flat 0); on s 4 of 45 in both seeds (flat 4 and 2). The
  intervals of the differences contain zero — with 24 and 45 twins that is not evidence of equal false-alarm rates.

Scope: one hybrid parent and one flat parent (seeds vary the ACQUISITION only: this is acquisition-seed replication,
not parent-level replication — for parents see sections 17, 19-21). Marking at the expected position, not base
identity: the base consonant of these arms was not decoded.

## 23. Core-lane holdout: q held out of the acquisition (stage XQH; read 09:55 UTC)

Panel `kab_qx2` (433 q tokens, 235 speakers; 73 plain k twins, 58 speakers), pair q|k, hybrid parent 1, one
acquisition seed; every token scored, none unread. Table: `results/night/iv_tables/XQH_094952_qk.json`.

| system | q judged marked | twin k judged marked | vs parent (q) |
|---|---|---|---|
| hybrid parent (no acquisition) | 0.090 [0.06, 0.12] | 0.041 | — |
| seen arm (q among the donor rows) | 0.781 [0.74, 0.82] | 0.041 | +0.691 [0.65, 0.74] |
| **held-out arm (every q donor segment excluded)** | **0.046 [0.03, 0.07]** | 0.014 | **−0.044 [−0.08, −0.01]** |

Reading: with q excluded from the donor rows the model does NOT produce a q that the probe marks — the held-out
rate is at (slightly below) the parent's level, against 0.78 when q is seen. Unlike the emphatics, whose mark is one
modifier bit added to a base the model already has, q differs from k in the CORE lane (place); the hybrid encoder's
factorisation did not let the backbone build that place from its features in this arm.
**Hypothesis "composition holds beyond the modifier lane (place + manner)": NOT SUPPORTED by this arm** — recorded as
a failed prediction for the hybrid design, with these limits: one parent, one seed; exposure condition (13 of the
parents' 11,412 pretraining rows carry the symbol q, realisation unverified — it could only have helped); the probe
separates q from k and says nothing else about what was produced at the position (not decoded); no flat arm with q
held out was run, so nothing is said about hybrid versus flat here.

## 24. Joint reading of the day's arms: modifier marking × decoded base (EXPLORATORY; read 12:00 UTC)

Owner's instruction: report identity and marking jointly, not marking alone. Method and limits as in section 12:
the phone recogniser's decode at the token's position (`identity_extract.py`, `identity_summary.py`); it has no
pharyngealised symbols, so it says whether the consonant is decoded as the expected BASE; no threshold, no
copy-synthesis condition; the ceiling of the reading is the row of REAL recordings. Counts over all tokens, no
intervals (exploratory). Summaries: `results/night/identity/summary_d12_{zx,sx,q}*.json`.
**Acoustic voicing check: NOT applied** — the voicing rule failed its calibration gate (section 4) and stays
unvalidated; no voicing statement is made for these arms.

### zˤ panel (150 tokens): "marked AND decoded as z"
| system | marked | decoded z | **marked AND z** | main other decodings |
|---|---|---|---|---|
| real recordings (ceiling) | 139 | 130 | **121** | a 7, o 4 |
| hybrid parent 1 | 38 | 116 | 31 | s 19 |
| hybrid parent 1, zˤ held out | 109 | 112 | **78** | deleted 10, ɔ 6 |
| hybrid parent 2 (HYBP2) | 35 | 128 | 33 | deleted 8 |
| HYBP2, zˤ held out | 117 | 114 | **90** | ɔ 14, o 6 |
| relational parent 1 | 38 | 126 | 36 | deleted 8, s 6 |
| relational parent 1, zˤ held out | 50 | 134 | 45 | — |
| relational parent 2 | 35 | 117 | 32 | dʒ 9, s 9 |
| relational parent 2, zˤ held out | 91 | 36 | **15** | deleted 29, v 19, a 11, ɔ 10 |
| relational parent 2, seen arm | 145 | 129 | 126 | ɔ 9 |
| joint holdout (zˤ + sˤ), hybrid seed 1 | 104 | 117 | **80** | v 8 |
| joint holdout, hybrid seed 2 | 108 | 41 | **25** | v 21, ɔ 17, deleted 16, ð 13 |
| joint holdout, hybrid seed 3 | 121 | 76 | **65** | deleted 14, v 10 |
| joint holdout, flat seed 1 / 2 / 3 | 9 / 34 / 18 | 125 / 133 / 129 | **7 / 26 / 17** | — |

### sˤ panel (57 tokens): "marked AND decoded as s"
| system | marked | decoded s | **marked AND s** | main other decodings |
|---|---|---|---|---|
| real recordings (ceiling) | 44 | 52 | **39** | — |
| hybrid parent 1 | 8 | 45 | 8 | — |
| joint holdout, hybrid seed 1 / 2 / 3 | 19 / 30 / 34 | 49 / 35 / 42 | **18 / 21 / 24** | f 10 (seed 2), f 6 (seed 3) |
| joint holdout, flat seed 1 / 2 / 3 | 8 / 10 / 11 | 51 / 48 / 51 | **7 / 8 / 11** | — |

### q panel (434 q tokens, 73 k twins); the recogniser HAS a q symbol
| system | q: marked by the probe | q: decoded q | q: decoded k | q: decoded p | **marked AND decoded q** | twin k decoded k / ɡ |
|---|---|---|---|---|---|---|
| real recordings (q tokens of the two emphatic panels, 54) | 53 of 53 | 33 | 2 | 1 | **32 of 54** | 34 / 1 of 53 |
| hybrid parent 1 | 39 | 0 | 369 | 8 | 0 | 60 / 0 |
| seen arm (q among the donor rows) | 338 | 27 | 113 | 121 | **27 of 434** | 26 / 26 |
| held-out arm | 20 | 0 | 376 | 5 | 0 | 52 / 1 |

### What this changes (failed predictions recorded explicitly)
1. **The seed replication of section 22 holds for MARKING, not for the joint reading on zˤ.** By "marked AND z"
   the hybrid's three seeds are 80, 25, 65 of 150 against flat 7, 26, 17: in seed 2 the hybrid is at the flat
   arm's level (25 against 26) because the base is no longer decoded as z in 109 of 150 tokens (v, ɔ, deleted, ð).
   The verdict REPLICATED of section 22 stands as written (its pre-written rule was on marking and is not edited);
   **read jointly, zˤ composition is NOT replicated across acquisition seeds (2 of 3)**. On sˤ the joint counts are
   18 / 21 / 24 against 7 / 8 / 11: same direction in the three seeds, at less than two thirds of the real
   recordings' 39, with an f decoding appearing in seeds 2 and 3.
2. **The gain of relational parent 2 (+0.37 marking, section 21) is not a zˤ**: 91 tokens marked, 15 marked and
   decoded as z — BELOW its own parent's 32. Marking was bought by losing the base. Relational parent 1: 45 against
   36. With identity, the parent-level picture is: hybrid parent 1 78, hybrid parent 2 90, relational 45 and 15.
   The parent-level verdict stays INCONCLUSIVE; what the joint reading adds is that only the two hybrid parents show
   a held-out zˤ with its base, and that one of three acquisition seeds of parent 1 does not.
3. **Held-out q is realised as k** (376 of 434 decoded k, as in the parent: 369): substitution by the nearest
   segment the model has, not deletion and not an intermediate. This answers the first question of stage 3 of
   `docs/NEXT_CYCLE.md`.
4. **New negative on the SEEN q arm**: the probe marks 338 of 433 q tokens, but the recogniser decodes q in 27,
   p in 121 and k in 113 (real recordings: 33 of 54 decoded q), and the arm's plain k twins are decoded ɡ as often
   as k (26 / 26; parent 60 / 0). The 0.78 of section 23 is therefore **marking by the probe, not an established
   q**: either the probe's q|k direction accepts a non-uvular realisation (evaluator weakness: a calibration case
   for STIT) or the arm produces a stop the recogniser places elsewhere. Not resolved here; the q capability of the
   seen arm is UNVERIFIED until a listening check and a place measurement decide, and the held-out comparison of
   section 23 is against an unverified reference.
Limits: one recogniser, exploratory decode, no intervals; the real-recording ceiling is itself 0.81 (zˤ), 0.68 (sˤ)
and 0.59 (q) for the joint count, so absolute joint rates are compared with those, not with 1.

## 25. Evaluator calibration on real speech, matched real recordings of the q panel, and what they change (12 December, about 12:35-12:45 UTC; CPU)

Sections 23 and 24 are kept as written. This section adds measurements and CORRECTS two of section 24's readings
where a calibrated rule disagrees with the greedy decode; both readings are reported.

### 25.1 Recogniser on REAL Kabyle (greedy decode at the token; q panel recordings decoded today, 407 files)
| expected | n | decoded as (top) |
|---|---|---|
| q | 434 | q 262, deleted 79, k 19, a 14, p 8, t 8 |
| k | 73 | k 47, deleted 14, ɡ 2 |
| z / zˤ | 76 / 29 | z 73 / z 27 |
| s / sˤ | 363 / 19 | s 322 (ʃ 8, z 4) / s 17 |
| t / tˤ | 73 / 38 | t 62 / t 35 |
| ð / ðˤ | 426 / 68 | ð 204, deleted 75, d 60 / ð 43, v 7 |
| ħ | 72 | ħ 24, h 17, deleted 16 |
| h | 31 | h 22, deleted 5 |
| ʁ | 209 | ʁ 43, q 42, deleted 37, a 23, r 17 |
| χ | 32 | x 17, deleted 8 |
| ʕ | 95 | deleted 27, aː 18, ʕ 14 |
The greedy decode is reliable for the sibilants and the coronal stops (0.85-0.96), usable for q (0.60, almost never
p or k: 0.02 / 0.04) and unreliable for ħ, ʁ, χ, ʕ, ð.

### 25.2 Calibrated two-class rules (`experiments/r9/next/identity_calib.py`; `reviews/20261212_nc1/calib/`)
Feature: log posterior ratio of the two symbols in the token's window; threshold chosen on one half of the SPEAKERS
(fixed hash), rates read on the other half; gate AUC ≥ 0.90 and balanced accuracy ≥ 0.85, per pair.
| rule | tokens (fit / report) | AUC | balanced accuracy | status |
|---|---|---|---|---|
| q against k | 234 + 55 / 200 + 51 | 0.985 | 0.926 (q judged q 0.95, k judged q 0.10) | **validated** |
| z against s (z, zˤ / s, sˤ) | 126 + 268 / 122 + 255 | 0.998 | 0.982; z\|s 0.989, zˤ\|sˤ 0.987 | **validated** |
| ð against t | 371 + 81 / 320 + 53 | 0.965 | 0.904; ðˤ\|tˤ not tested (14 tˤ) | validated for ð\|t only |
| ħ against h | 54 + 24 / 51 + 14 | — | — | **not tested** (fewer than 20 h in a half) |
Limits: real recordings only (no codec condition); two classes — a rule says "q rather than k", "z rather than s",
not "nothing else"; context-disjoint calibration was not done (the panels' sentences are unique, speakers are split).

### 25.3 q: evaluator failure, wrong realisation, or both? BOTH, in measured parts
| system (q panel: 434 q, 73 k) | q judged q by the calibrated rule | probe-marked AND judged q | greedy decode of q: q / p / k | k judged q |
|---|---|---|---|---|
| real recordings | 419 (0.97) | 416 | 262 / 8 / 19 | 6 of 73 |
| parent | 28 (0.06) | 10 | 0 / 8 / 369 | 3 |
| **seen arm** | **302 (0.70)** | **276** | 27 / 121 / 113 | 13 |
| q held out | 24 (0.06) | 9 | 0 / 5 / 376 | 4 |
Token by token on the same sentences: of the 262 q tokens the recogniser decodes q in the REAL recording, the seen
arm's are decoded q in 22, p in 78, k in 72, deleted in 17.
Reading: (a) the seen arm does move q away from k — 0.70 by a validated speaker-disjoint rule against 0.06 for the
parent: the acquisition is real relative to k; (b) it is not the q of real speech — the greedy decode calls it p or k
where it calls the real one q, so the realisation is a back / labial-like stop short of a uvular; (c) the pair probe is
more permissive than the calibrated rule (338 marked, 276 also judged q) and neither sees a p-like error, because both
are two-class against k. **Section 24's "not an established q" stands; its implication that the arm produced no q-like
contrast is corrected: there is one, measured against k only.** The held-out arm's q is k by every reading. A
q-against-p calibration is not possible from the exports (p is not a probed segment); an acoustic place measurement
is the missing independent evidence. The seen arm also shifts plain k (judged q 13 of 73 against 6 real; greedy ɡ 26).

### 25.4 Held-out zˤ with the calibrated z-against-s rule (150 tokens): marked AND judged z
| system | judged z | marked AND judged z | (greedy "marked AND z", section 24) |
|---|---|---|---|
| real recordings | 145 | 135 | 121 |
| parent | 122 | 32 | 31 |
| seen arm, seeds 1 / 2 / 3 | 133 / 134 / 140 | 128 / 115 / 130 | 112 / 100 / 118 |
| zˤ held out, hybrid seeds 1 / 2 / 3 | 129 / 111 / 85 | 93 / 80 / 72 | 78 / — / — |
| zˤ and sˤ held out, hybrid seeds 1 / 2 / 3 | 134 / 78 / 88 | **94 / 59 / 74** | 80 / 25 / 65 |
| zˤ and sˤ held out, flat seeds 1 / 2 / 3 | 141 / 146 / 140 | **8 / 31 / 18** | 7 / 26 / 17 |
| second hybrid parent, zˤ held out | 128 | 100 | 90 |
| relational parents 1 / 2, zˤ held out | 145 / 53 | 49 / 27 | 45 / 15 |
| zˤ and ðˤ held out (hybrid) | 9 | 3 | — |
Reading: with the calibrated rule the hybrid is above the flat arm in all three seeds (94 / 59 / 74 against 8 / 31 /
18); with the greedy decode seed 2 was at the flat level (25 against 26). The two readings differ on the tokens whose
top decode is v, a vowel, ð or nothing but whose z posterior still exceeds s. **Correction of section 24, point 1**:
"not replicated" holds for the strict reading (z is the decoded consonant) and not for the calibrated two-class one;
what both show is that the base is degraded in seeds 2 and 3 (judged z 0.52 and 0.59 against 0.89 in seed 1 and
0.97 in real speech) while the plain twin z stays intact (21-24 of 24). The seen arm keeps the base (0.89-0.93).

### 25.5 Is the marking probe responding to something else?
- On REAL zˤ the probe marks 18 of the 20 tokens the recogniser does not decode as z: the probe detects the modifier
  whatever the base is — by construction it cannot certify the consonant. Marked tokens of seed 2 of the joint
  holdout: 108, of which 59 are also judged z; marking without a sibilant base is what the probe counts there.
- q|k: 62 of the seen arm's 338 marked tokens are not judged q by the calibrated rule (real: 10 of 426).
- New observation, recorded (not explained): in the seen arm plain h is decoded h in 0 of 31 tokens (parent 17,
  real 22) while ħ is decoded h in 50 of 72 — the ħ|h probe reports a clean contrast (66 of 72, false alarms 3 of
  31) on audio where the recogniser finds ħ realised like h and h weakened. ħ identity is unverified and has no
  calibrated rule (too few h tokens).

## 26. Recogniser-independent spectral audit, the independent review, and corrections (12 December, 12:45-12:55 UTC; CPU)

### 26.1 Spectral audit at the token position (`experiments/r9/next/acoustic_audit.py`)
Position from the recogniser's window, label not used. **Every acoustic rule FAILED its speaker-disjoint calibration
on real speech and is NOT used as a rule** (sibilant against dental by high-frequency share: AUC 0.865, balanced
accuracy 0.78; by centre of gravity 0.835 / 0.78; q against k by grave / acute ratio 0.67 / 0.65, by centre of gravity
0.70 / 0.70; ħ against h not testable). The MEDIANS below are therefore descriptive only (exploratory, no intervals).
| system (zˤ panel) | zˤ: energy at 4-8 kHz, dB | zˤ: centre of gravity, Hz | plain z: 4-8 kHz, dB | plain ð |
|---|---|---|---|---|
| real recordings | −5.1 | 4,573 | −5.5 | −24.4 |
| parent | −3.6 | 5,146 | −2.6 | −21.8 |
| seen arm, seeds 1 / 2 | −12.3 / −6.3 | 2,347 / 4,204 | −9.5 / −8.4 | −28.0 / −30.3 |
| zˤ and sˤ held out, hybrid seeds 1 / 2 / 3 | −6.2 / **−28.6** / −8.6 | 4,373 / **880** / 3,408 | −4.8 / −9.1 / −6.2 | −24.7 / −27.4 / −26.2 |
| same, flat seed 2 | −3.5 | 4,896 | −6.8 | −26.7 |
| relational parent 2, zˤ held out | **−31.7** | **878** | −6.3 | −23.9 |
| zˤ and ðˤ held out | −2.2 | 4,605 | −7.7 | −28.8 |
Reading: in seed 2 of the joint holdout (and in relational parent 2) the held-out zˤ has LOST its high-frequency
frication — its spectrum is that of a non-sibilant (plain ð: −24 to −30 dB) — while plain z in the same audio keeps
it. The loss of the base in those arms is an acoustic fact, not a recogniser artefact. In the {zˤ, ðˤ} holdout the
frication is kept (the base there is decoded s: voicing, not sibilance, is what changed).
| system (q panel) | q: grave / acute, dB | q: centre of gravity, Hz | k: grave / acute | k: centre of gravity |
|---|---|---|---|---|
| real recordings | 14.0 | 1,306 | 6.3 | 2,508 |
| parent | 13.8 | 1,637 | 14.1 | 1,550 |
| seen arm | 19.9 | 988 | 14.8 | 1,751 |
| q held out | 10.6 | 2,156 | 11.1 | 1,929 |
Reading: the seen arm creates a spectral difference between q and k in the direction of real speech (graver q); the
parent and the held-out arm have none. Generated k is graver than real k in every system, so absolute values are not
comparable across real and generated audio. Consistent with 25.3: a q-like contrast against k exists in the seen arm.

### 26.2 Independent review (Neon, high effort; `reviews/20261212_nc1/review/`) — read against the evidence
| point | disposition |
|---|---|
| "Every acquisition removes the twin false alarms" is false (seen seed 1: 8 of 24 on z; ðˤ\|ð false alarms RISE in the three seen seeds) | **ACCEPTED: the sentence in FINDINGS is corrected.** |
| Held-out q recorded as NEGATIVE against an unverified reference | **ACCEPTED in part**: the held-out arm is k by every reading and does not reproduce the seen arm's contrast (stands); "composition of a true q failed" is INCONCLUSIVE because the seen arm's q is itself only q-like against k (25.3). |
| ħ\|h "identity unverified" understates it: plain h is destroyed while ħ becomes h (push-pull on the twins, also k → ɡ with q) | **ACCEPTED as a hypothesis with evidence**: the twin-margin term may be satisfied by moving the PLAIN twin. Cycle NC1's capability B is read with this in mind; plain h and plain k are reported in every arm. |
| The voicing-matched hypothesis of section 16 is contradicted; simpler: the modifier absorbs the average non-modifier features of the emphatics it was trained on (without {zˤ, ðˤ}: voiceless ones → zˤ → s; without {zˤ, sˤ}: a non-sibilant one → zˤ → v / ð, sˤ → f) | **ACCEPTED as the working hypothesis** (replaces the earlier one; both joint holdouts and 26.1 fit it; not yet tested by an intervention). |
| The marking probe probably responds to vowel backing next to the consonant | Consistent with 25.5; not measured directly (no formant measurement was made). |
| NC1 confounds: A and B share pharyngeal vowel backing; no replay-only control; exclusion skews length and speakers; raw against EMA; one seed with an under-estimated noise band; machines | Row skew MEASURED and small (median duration 3.35 s against 3.42 s; 143 of 144 speakers). Readouts and second stages both use raw weights. The others stand as limits; a replay-only arm is added if the trainer allows a donor share of zero (smoke first). |
| "decoded z 3 of 150" against "0.07" for the {zˤ, ðˤ} holdout | **ACCEPTED: a mislabel.** Decoded z is 10 of 150 (0.07); 3 is "marked AND z". FINDINGS corrected. |
| Proposed: scale / interaction interventions inside seed 2; encoder / backbone swap with a plain-segment control; encoder-protected second stage; small rehearsal | Swap queued before the review (seeds 2 and 3, plain twins in the same panel). Encoder-protected second stage: added to the cycle (learning rate of the encoder set to zero in stage B, no code change). |

==================== PLAN AND RUNNING CYCLE (docs/NEXT_CYCLE.md) ====================
# Next research cycle (prepared 2026-12-12; NOTHING here is launched or authorised)

Goal of the cycle: move from separate 1,000-step arms toward ONE consolidated model, by answering the four questions
that block it. Anchor: **W2-HYBRID** (confirmed by the owner on 2026-12-12 as the primary research anchor — a
research designation, not a release); independent alternative **W2-HYBRID-P2**; control **W2-FLAT**
(`MODEL_REGISTRY.md`). Every experiment below starts from the anchor's EMA with the acquisition trainer of the checkout (revision 5),
runs from the checkout (`STANDALONE.md`: ledger stage `NC1`, trainer revision 5 with its added options off, machine 1
until revision 5 is deployed on machine 2) and is read on existing panels with the pinned evaluator and probe.

Budget: about 11 GPU-hours remain of 80 by the guard (measured use + 0.5 margin; read it with `standalone/budget.py`
before planning). Stages 1-2 below fit; the whole
cycle does not: it needs a new authorisation, stated per stage. Costs are estimates from measured runs (a 1,000-step
acquisition about 0.25 h, a panel generation about 0.2 h, scoring on CPU).

Reporting rule for every arm (owner's instruction): per panel **modifier marking AND base identity jointly** —
marked, decoded as the expected base, both, neither — with target recall and twin false alarms, coverage, speaker
bootstrap intervals, and an acoustic voicing check where the contrast is voiced / voiceless (`experiments/r9/next/
voicing.py`). Marking alone is not reported as a capability. Decision rules are written before results.

## 1. Sequential versus joint acquisition, and retention (FIRST: decides whether consolidation is possible)
Question: does a second acquisition keep the first capability?
| arm | recipe | read on |
|---|---|---|
| S1 | anchor → Kabyle with every segment EXCEPT q (the existing q-held-out arm reused: no new training) | zˤ, sˤ, q panels |
| S2 | S1's EMA → q rows + replay WITHOUT emphatic donor rows | all three panels + parents' languages |
| S3 | S1's EMA → q rows + replay WITH a share of emphatic donor rows | same |
| J | anchor → Kabyle with all segments, emphatics and q together (the existing seen arm reused) | same |
| C | S1's EMA → replay only, same steps (matched control for forgetting by continuation alone) | same |
Rule (to fix before launch): retention = emphatic marking in S2 / S3 not lower than S1 by more than the seed spread
measured on 2026-12-12 (0.69-0.81 on held-out zˤ), with twin false alarms not higher; the JOINT count (marked AND
base) is reported beside it and decides when the two disagree; because stage 1's q reference is unverified, the q
side of S2 / S3 is read as "probe-marked" only until stage 3's check is done; S3 − S2 measures what donor
replay buys; J against S3 says whether order matters. New training: 3 arms; cost about 0.75 h training + 9 panel
readouts about 1.8 h = **about 2.6 GPU-hours**. Storage: 3 arms × 4.7 GiB during the run, 2.5 GiB each as snapshots.

## 2. Identity-preserving modifier composition
Evidence: above the trained strength the mark rises and the base degrades (decoded z 0.75 → 0.20); in the joint
holdout the hybrid marks but the base is not z. Question: can the modifier be applied without overwriting the base?
- 2a (no training, about 0.6 h): per-segment strength at inference — strength chosen per token from the base's
  class; read joint marking × identity on the zˤ and sˤ panels at 3 strengths. Decides whether a learned gate is
  worth training.
- 2b (training, about 1.0 h + readouts 0.8 h): the acquisition with an added identity term on donor rows — the
  twin margin kept, plus a penalty when the marked token's base-class posterior drops relative to its plain twin
  (uses the trainer's existing twin pairing; a trainer change: NEW REVISION with smoke and independent review before
  any arm). Arms: held-out zˤ with and without the term, same seed.
Rule: success = "marked AND base" count on held-out zˤ higher than the current arms' with marking not lower by more
than the seed spread. Baseline measured on 2026-12-12 (readout section 24): single holdout 78 (parent 1) and 90
(parent 2) of 150; joint holdout over three seeds 80 / 25 / 65 — the seed spread of the JOINT count is as large as the
effect, so 2b needs three seeds per arm (cost × 3) or it cannot be read; real recordings 121.

## 3. Core-lane composition failure analysis (q)
Evidence: held-out q 0.05 against 0.78 seen. Before any new training (about 0.5 GPU-hours, mostly CPU):
- what IS produced at the q position in the held-out arm: ANSWERED on 2026-12-12 — k (376 of 434 decoded k, as in
  the parent);
- **first, verify the reference**: the SEEN arm's q is probe-marked (0.78) but decoded q in 27 of 434 tokens (p 121,
  k 113) and its plain k is decoded ɡ half of the time. Listening (day pack) and a place measurement on the seen arm,
  and a calibration case for the q|k probe cell, before any q result is used (ledger D12-10). CPU;
- intervention table on the q token as for zˤ: replace the encoder output by k's, by the seen arm's q output
  (cross-model patch at the encoder output: does the BACKBONE of the held-out arm know how to realise a q vector it
  never trained on?), zero the core features that differ from k;
- exposure: the 13 pretraining rows with the symbol q.
Outcome decides between "the encoder never emits a usable q vector" (representation problem: a feature-to-vector
map that extrapolates in the core lane) and "the backbone cannot realise an unseen place" (then new places need
data, and the claim of UPB narrows to modifiers). No training arm is proposed until this is read.

## 4. Reliable stopping (EOS) and completion supervision
Evidence: the stop head regresses after every continuation; no completion rule passed its controls; the larger
control run was invalid (pair panel). Order:
1. The completion control set as a STIT capability (unique texts, appended speech from another text and language,
   ≥ 100 recordings per language, fixtures and a regression case) — CPU only.
2. Head refit on the model's own states (1,025 parameters) judged by that control set on Kabyle AND the parents'
   languages; released only if it passes both.
3. If the refit fails: stop supervision inside the acquisition (the existing anchor-EOS weight swept, 3 arms,
   about 0.75 h + readouts).
Rule: free-running completion rate and truncation rate on the control set, per language, against the parent's.

## Order and what each stage unlocks
1 → (if retention holds) a consolidation candidate is possible by sequential acquisition; (if not) joint training
only, and the cycle's later arms are trained jointly. 3-analysis and 4.1 are CPU / small and run in parallel.
2a before 2b. A consolidated candidate (one model: emphatics + q + stop head, all panels, retention, identity,
voices, listening) is proposed to the owner only after 1, 2 and 4 are read, with its cost and storage.

## Not in this cycle
More holdout arms of the kinds already read; relational parents; new donor languages; anything that produces
another disconnected arm without answering one of the four questions.

---

# Cycle NC1, LAUNCHED 2026-12-12 12:31 UTC (owner's GO of that day; rules below written BEFORE any readout)

Budget at launch: 68.99 of 80 GPU-hours by the guard (measured 36.75 + 31.57 + 0.17, plus the 0.5 h margin); 11.0
available. Planned use of this cycle: about 4.5 h (seven trainings of about 0.25 h, about 21 panel generations of
0.07-0.15 h, smokes). Runner: `experiments/nc1/run.sh` through the standalone launchers (stage `NC1`, trainer
revision 5 on both workers); queue entries `SA-nc1-*`.

## Why the capabilities were changed from the plan above (documented choice)
The plan above made the consolidation test depend on q. The joint reading shows that the seen arm's q is NOT an
established q (probe-marked 338 of 433, decoded q 27), so q is not used as a capability here.
Evidence read before the launch (`reviews/20261212_nc1/baselines/`, existing arms, exploratory decode):
- **A = pharyngealised consonants** (the modifier lane): the only capability supported by BOTH readings. zˤ "marked
  AND decoded z" of 150: real 121, parent 31, seen arm 112 / 100 / 118 over three seeds; sˤ of 57: real 39, parent
  8, seen 29. ðˤ and tˤ are reported beside them (ðˤ: real 13 of 27, parent 0, seen 10).
- **B = the pharyngeal fricative ħ** (core lane; ʕ excluded with it): supported by the calibrated pair probe only —
  real recordings 47 of 47 marked with 0 of 12 twin false alarms; parent 45 of 72 with 13 of 31 false alarms; seen
  arm 66 of 72 with 3 of 31. **Identity of B is NOT verified**: the recogniser decodes real ħ as ħ in 19 of 47 and
  as h in 17; the seen arm's ħ is decoded h in 50 of 72, and the seen arm's PLAIN h is decoded h in 0 of 31 (parent
  17 of 31, real 10 of 12) — a new observation, recorded: acquisition may shift ħ toward h and weaken h. Every
  statement about B below is therefore "probe-marked contrast, identity unverified". No better second capability
  exists in the evidence: the emphatic stops share A's modifier (a held-out one is composed, so it is not a separate
  capability), the uvulars are where the recogniser is weakest (real ʁ decoded q in 36 of 122).

## Arms (hybrid anchor W2-HYBRID, one acquisition seed, recipe of the seen arm: joint scope, 1,000 steps)
Exclusion drops every donor ROW that holds the segment (9,793 Kabyle rows: 4,591 hold ħ or ʕ, 5,081 an emphatic).
| arm | start | donor rows | status |
|---|---|---|---|
| P | — | — | anchor, read before |
| J (joint A+B) | anchor | all | existing seen arm, three seeds |
| A-only | anchor | no ħ, ʕ | new (machine 1) |
| B-only | anchor | no emphatic (ðˤ, tˤ, rˤ, zˤ, sˤ) | new (machine 2) |
| A→B | A-only, raw weights | no emphatic | new |
| B→A | B-only, raw weights | no ħ, ʕ | new |
| C_A (matched control) | A-only, raw weights | no ħ, ʕ (same as A-only, 1,000 more steps) | new |
| C_B (matched control) | B-only, raw weights | no emphatic | new |
| A→J (rehearsal) | A-only, raw weights | all | new, if budget permits |
Panels per arm: zˤ panel (150 / 24 twins), sˤ panel (57 / 45), ħ sub-panel of the q panel (100 rows: 72 ħ, 31 h;
sha256 `a96ed7f0…0977`). Generation on the machine that trained, probe scoring and decoding on machine 1 only.

## Decision rules (fixed here)
Capability A is judged on the JOINT count of zˤ (marked AND decoded z, of 150); marking alone and sˤ, ðˤ, tˤ are
reported beside it and never decide. Capability B is judged on ħ|h recall minus twin false alarm on the ħ sub-panel
(parent 0.21, seen arm 0.82), labelled probe-only.
1. A acquired (A-only): joint zˤ ≥ 100 (the lowest of the three seen seeds).
2. B absent without its rows (A-only): ħ|h recall − false alarm ≤ 0.40; B acquired (B-only): ≥ 0.60.
3. A absent without its rows (B-only): joint zˤ within 18 of the parent's 31 (18 = spread of the seen seeds). If
   B-only is above that, the "never saw A" level is B-only's own count and rule 4 uses it.
4. **Retention of A after B (A→B)**: RETAINED if joint zˤ ≥ 100; FORGOTTEN if within 18 of the B-only arm's count;
   PARTIAL otherwise. C_A states what 1,000 more steps WITH A's rows hold; A→B is also reported against C_A.
5. **Retention of B after A (B→A)**: RETAINED if ħ|h recall − false alarm ≥ 0.60; FORGOTTEN if ≤ 0.40; PARTIAL
   otherwise; against C_B.
6. Order: A→B and B→A are compared on both capabilities with J as the reference of a single joint acquisition.
7. Beside every verdict: twin false alarms (z, s, h), plain h decoded as h, frames at the cap per generation
   (stopping), the trainer's replay-dev losses per parent language (multilingual regression: a proxy; the standard
   preservation readout is not part of this cycle and that is a stated limit).
Predictions recorded before the readouts: (i) A→B without A's rows loses A (FORGOTTEN or PARTIAL), because the
acquisition trains the whole model and nothing holds the modifier's use; (ii) C_A stays ≥ 100; (iii) B→A keeps the
ħ contrast less than C_B. A failed prediction is recorded as such.
Limits known before the run: one acquisition seed per new arm (the seed spread is known for the seen arm only; a
held-out arm's joint count varied 25-80 across seeds); B's identity unverified; exploratory decode without a
calibrated threshold; one parent.

## Amendment of 12:50 UTC (after the independent review; still BEFORE any readout of the cycle)
Added arms and diagnostics, with their rules:
| arm / diagnostic | what | rule |
|---|---|---|
| A→B, encoder frozen (`ABE0`) | as A→B with the phonetic encoder's learning rate at 0 in the second stage | if A→B is FORGOTTEN / PARTIAL and ABE0 is RETAINED (rule 4): the loss is carried by the encoder; if ABE0 loses A as well: by the backbone. B's contrast in ABE0 is reported (the encoder already holds ħ's features). |
| A→replay only (`AR`) | 1,000 steps from A-only on parent-language replay, no donor rows, no twin term (only if the trainer's smoke accepts a donor share of 0) | A→B FORGOTTEN and AR RETAINED: interference by the second stage's Kabyle; both FORGOTTEN: drift by continuation; A→B RETAINED and AR FORGOTTEN: the second stage's pharyngeals propped A up (the reviewer's overlap confound). |
| encoder / backbone swap, seeds 2 and 3 of the {zˤ, sˤ} holdout | diagnostic files (`derive_chimera.py`), zˤ panel | control first: plain z decoded z ≥ 20 of 24 and plain ð, s not degraded against the two source arms, otherwise the swap is UNINTERPRETABLE (co-adapted halves). Then: the half whose origin in seed 2 gives judged-z ≤ 0.65 (seed 2: 0.52, seed 3: 0.59 — the two seeds are close by the calibrated rule and far by the greedy decode, 41 against 76 decoded z, so the greedy count is the one read here) carries the loss. |
| modifier strength 0.65 and 0.80 in seed 2 | pharyngeal vector scaled in a diagnostic copy (`derive_modscale.py`), zˤ panel | an operating point exists if "marked AND z" (greedy) reaches ≥ 60 of 150 at either strength (seed 1 at full strength: 80; seed 2: 25); otherwise the loss is not a matter of strength. |
Measured before the amendment (CPU, `reviews/20261212_nc1/`): the front-end of the encoder is the SAME in the three
seeds of the joint holdout — gate of the pharyngeal modifier on z 0.896 / 0.898 / 0.902, norm of the applied modifier
5.375 / 5.380 / 5.410, interaction change 0.05-0.06 (1 % of the modifier), one shared modifier direction for every
base. A norm overshoot or an interaction artefact at the lookup is therefore ruled out for seed 2; what remains is
the encoder's context layers or the backbone (the swap decides). In every hybrid arm the applied modifier (norm 5.3-
5.5) is LARGER than the base's core vector (2.6-3.6): a pharyngealised segment's vector is dominated by the shared
modifier, which puts a held-out zˤ close to the trained ðˤ — consistent with the reviewer's "absorbed features"
hypothesis and a candidate cause of base fragility (HYPOTHESIS).
Budget at 12:50 UTC: planned total of the cycle about 6.3 GPU-hours of the 11.0 available.

==================== CALIBRATION TOOL (identity_calib.py) ====================
#!/usr/bin/env python3
"""A calibrated two-class identity rule on the phone recogniser's posteriors (pure reading of identity_extract.py
outputs; no model). It replaces "the greedy decode says X" by a rule with a measured error on REAL speech.

Feature of a token: log(max posterior over the POSITIVE symbols) - log(max posterior over the NEGATIVE symbols) in
the token's window (a symbol missing from the file is below the extraction floor and is given the floor).
Speakers are split in two halves by a fixed hash of the speaker id: the threshold (maximum of sensitivity +
specificity) is chosen on one half, AUC and balanced accuracy are read on the other. Gate (same as voicing.py):
at least 20 tokens of each class in each half, AUC >= 0.90 and balanced accuracy >= 0.85 on the report half.
Status validated | rejected | not_tested. A rejected rule is never applied.

  calibrate OUT.json NAME POS_SYMBOLS NEG_SYMBOLS POS_TOKENS NEG_TOKENS PANEL.jsonl[,PANEL...] REAL.jsonl[+REAL...]
      POS_SYMBOLS / NEG_SYMBOLS  recogniser symbols, comma-separated (e.g. q and k; z and s)
      POS_TOKENS / NEG_TOKENS    expected segments whose real tokens are the two classes (e.g. q and k; z,zˤ and s,sˤ);
                                 with several, the gate is also read per listed pair position-wise (z|s, zˤ|sˤ)
      PANEL                      panel manifests giving filename -> speaker
  apply OUT.json CAL.json SEGMENT[,SEGMENT...] NAME=FILE[+FILE] [...] [--only-files LIST]
      share of each SEGMENT's tokens judged POSITIVE, per system (and the real rows if given as a system).
  --feature NAME   (both commands) use the scalar field NAME of the rows (e.g. hf_share_db written by acoustic_audit.py;
                   -NAME for the opposite sign) instead of the posterior ratio; POS / NEG symbols are then only labels.
A token present in several REAL files (the same recording in two panels) is used once."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

MIN_PER_HALF, AUC_GATE, BA_GATE = 20, 0.90, 0.85


def sym(r):
    return str(r.get("sym", "")).replace("ː", "")


FEATURE = None          # --feature NAME (or -NAME for the opposite sign): a scalar field of the rows instead of the posterior ratio


def feature(r, pos, neg):
    if FEATURE:
        v = r.get(FEATURE.lstrip("-"))
        return None if v is None else (-float(v) if FEATURE.startswith("-") else float(v))
    mp = r.get("max_post")
    if not isinstance(mp, dict):
        return None
    floor = float(r.get("max_post_floor") or 0.001)
    p = max([float(mp.get(s, 0.0)) for s in pos] + [floor])
    n = max([float(mp.get(s, 0.0)) for s in neg] + [floor])
    return math.log(p) - math.log(n)


def half(speaker: str) -> int:
    return int(hashlib.sha256(("identity-calib:" + speaker).encode()).hexdigest(), 16) % 2


def auc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def best_threshold(pos, neg):
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def load(spec):
    seen, rows = set(), []
    for f in spec.split("+"):
        for x in open(f, encoding="utf-8"):
            if x.strip():
                r = json.loads(x); k = (r.get("filename"), r.get("j"))
                if k not in seen:
                    seen.add(k); rows.append(r)
    return rows


def calibrate(a):
    out, name, pos, neg, ptok, ntok, panels, real = a[0], a[1], a[2].split(","), a[3].split(","), a[4].split(","), a[5].split(","), a[6].split(","), a[7]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    spk = {}
    for p in panels:
        for x in open(p, encoding="utf-8"):
            if x.strip():
                r = json.loads(x); spk[str(r["filename"])] = str(r.get("speaker"))
    rows = [r for r in load(real) if r.get("condition") == "original" or r.get("role") == "reference"]
    data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
    per = {}
    unknown = 0
    for r in rows:
        s = sym(r)
        cls = "pos" if s in ptok else "neg" if s in ntok else None
        v = feature(r, pos, neg)
        if cls is None or v is None:
            continue
        sp = spk.get(str(r.get("filename")))
        if sp is None or sp == "None":
            unknown += 1; continue
        h = half(sp)
        data[h][cls].append(v); per.setdefault(s, {0: [], 1: []})[h].append(v)
    fit, rep = data[0], data[1]
    res = {"schema": "upb-identity-calibration/1", "name": name, "feature": FEATURE or "log posterior ratio", "positive_symbols": pos, "negative_symbols": neg, "positive_tokens": ptok, "negative_tokens": ntok,
           "tokens": {"fit": {k: len(v) for k, v in fit.items()}, "report": {k: len(v) for k, v in rep.items()}}, "tokens_without_speaker": unknown,
           "limits": "real recordings only (no codec condition); greedy posteriors of one recogniser; threshold fitted on one half of the speakers, rates read on the other"}
    reasons = []
    if min(len(fit["pos"]), len(fit["neg"]), len(rep["pos"]), len(rep["neg"])) < MIN_PER_HALF:
        res.update({"status": "not_tested", "reasons": ["fewer than 20 tokens of a class in a half"]})
    else:
        t = best_threshold(fit["pos"], fit["neg"])
        sens = sum(v >= t for v in rep["pos"]) / len(rep["pos"]); spec = sum(v < t for v in rep["neg"]) / len(rep["neg"])
        A = auc(rep["pos"], rep["neg"])
        res.update({"threshold": t, "auc": round(A, 4), "positive_judged_positive": round(sens, 4), "negative_judged_negative": round(spec, 4), "balanced_accuracy": round((sens + spec) / 2, 4)})
        if A < AUC_GATE or (sens + spec) / 2 < BA_GATE:
            reasons.append(f"AUC {A:.3f}, balanced accuracy {(sens + spec) / 2:.3f}")
        res["per_token_report_half"] = {s: {"n": len(v[1]), "judged_positive": round(sum(x >= t for x in v[1]) / len(v[1]), 4) if v[1] else None} for s, v in sorted(per.items())}
        for i in range(min(len(ptok), len(ntok))):                  # position-wise pairs (z|s, zˤ|sˤ): each must pass with enough tokens
            pp, nn = per.get(ptok[i], {1: []})[1], per.get(ntok[i], {1: []})[1]
            if len(pp) >= MIN_PER_HALF and len(nn) >= MIN_PER_HALF:
                ba = (sum(x >= t for x in pp) / len(pp) + sum(x < t for x in nn) / len(nn)) / 2
                res.setdefault("pairs", {})[f"{ptok[i]}|{ntok[i]}"] = {"auc": round(auc(pp, nn), 4), "balanced_accuracy": round(ba, 4), "n": [len(pp), len(nn)]}
                if auc(pp, nn) < AUC_GATE or ba < BA_GATE:
                    reasons.append(f"{ptok[i]}|{ntok[i]}: AUC {auc(pp, nn):.3f}, balanced accuracy {ba:.3f}")
            else:
                res.setdefault("pairs", {})[f"{ptok[i]}|{ntok[i]}"] = {"status": "not_tested", "n": [len(pp), len(nn)]}
        res.update({"status": "rejected" if reasons else "validated", "reasons": reasons})
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def apply(a):
    only = None
    if "--only-files" in a:
        i = a.index("--only-files"); only = {x.strip() for x in open(a[i + 1], encoding="utf-8") if x.strip()}; a = a[:i] + a[i + 2:]
    out, cal, segs = a[0], json.load(open(a[1], encoding="utf-8")), a[2].split(",")
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    res = {"schema": "upb-identity-apply/1", "calibration": cal["name"], "calibration_status": cal["status"], "systems": {}}
    if (cal.get("feature") or "log posterior ratio") != (FEATURE or "log posterior ratio"):
        print("the calibration was made with another feature", file=sys.stderr); return 3
    if cal["status"] != "validated":
        res["status"] = "INCONCLUSIVE"; json.dump(res, open(out, "w"), indent=1); print("calibration not validated: INCONCLUSIVE"); return 4
    t, pos, neg = cal["threshold"], cal["positive_symbols"], cal["negative_symbols"]
    for spec in a[3:]:
        name, files = spec.split("=", 1)
        rows = load(files)
        if only is not None:
            rows = [r for r in rows if str(r.get("filename")) in only]
        res["systems"][name] = {}
        for s in segs:
            toks = [(feature(r, pos, neg), [v for k, v in (r.get("scores") or {}).items() if k.startswith(s + "|")]) for r in rows if sym(r) == s]
            n_all = len(toks); toks = [x for x in toks if x[0] is not None]
            j = sum(x[0] >= t for x in toks)
            scored = [x for x in toks if x[1]]                       # tokens the pair probe of this segment scored (its first pair)
            marked = sum(x[1][0] > 0 for x in scored); both = sum(x[1][0] > 0 and x[0] >= t for x in scored)
            res["systems"][name][s] = {"tokens": n_all, "read": len(toks), "judged_positive": j, "share": round(j / len(toks), 4) if toks else None,
                                       "probe_scored": len(scored), "probe_marked": marked, "marked_and_judged_positive": both}
            print(f"{name:22} {s:3} read {len(toks):4}/{n_all:4} judged {'/'.join(pos)}: {j:4} ({(j / len(toks) if toks else float('nan')):.2f})  probe marked {marked}/{len(scored)}  both {both}")
    res["status"] = "COMPLETE"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


def main(argv):
    global FEATURE
    if "--feature" in argv:
        i = argv.index("--feature"); FEATURE = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 2 or argv[0] not in ("calibrate", "apply"):
        print(__doc__, file=sys.stderr); return 2
    return calibrate(argv[1:]) if argv[0] == "calibrate" else apply(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

==================== FIRST REVIEW OF THIS MORNING (for disagreement) ====================
### 1. Modifier marking transfer vs. base-consonant instability across seeds

**(a) Reading**
The marking–identity divergence is primarily an **unconstrained out-of-distribution (OOD) shift from sibilance toward the trained emphatic distribution**, amplified by **what the pair probe actually detects**.

Two patterns in the raw tables point directly to this:
1. **Plain `z` is intact in the bad seed.** In `Bonly-s2`, `twin ok` on plain `z` is `24/24` (higher than `s1`'s `23/24` and `s3`'s `20/24`). The backbone has not forgotten how to synthesise `z`; the failure occurs specifically at the unseen composed point `(core=z, mod=phar)`.
2. **The error distribution in `Bonly-s2` is not random noise—it is systematic loss of sibilant stridency and drift toward `ðˤ` and backed vowels.** In `Bonly-s2` on `zˤ`, `38/150` tokens are decoded as voiced *non-sibilant* obstruents (`v:21, ð:13, d:4`) and `47/150` as backed/central vowels or deletion (`ɔ:17, del:16, o:9, ə:5`). Simultaneously, on `sˤ`, `Bonly-s2` and `s3` gain marking over `s1` (`30` and `34` vs `19`) while losing `id(s)` (`35` and `42` vs `49`) and picking up voiceless *non-sibilant* `f` (`10` and `6` vs `0` in `s1`). In `Bonly`, the only trained emphatic fricative is non-sibilant `ðˤ` (and `Bonly-s2` fits `ðˤ` best: `16/27` decoded `ð` vs `12/27` in `s1`). Meanwhile, the pair probe responds strongly to adjacent-vowel F2 lowering (backing), which *survives or intensifies* when consonant stridency collapses—so probe marking stays high (`108/150`) even when the consonant turns into `v/ð/ɔ/deleted`.

**(b) Live alternative explanations**
1. **E1 — Modifier gain / norm overshoot (encoder scalar):** `Bonly-s2` learned a larger effective norm $\|\Delta_{\text{phar}}\|$ than `s1`, pushing `zˤ` past the sibilance cliff already seen in the `s1` strength sweep (`id(z)` drops `0.75 → 0.47 → 0.20` from `1.0×` to `1.5×`, while `sˤ` still gains at `1.5×`). This matches `s2`/`s3` having higher `sˤ` marking than `s1`.
2. **E2 — Non-sibilant directional leakage in $\Delta_{\text{phar}}$ (encoder geometry):** Because `Bonly` trains $\Delta_{\text{phar}}$ only on `{ðˤ, tˤ, rˤ}` (zero sibilants), the learned modifier vector is not orthogonal to `[+sibilant]`; across seeds it picks up a variable component pointing toward non-sibilant dental/labiodental frication (`ð/v/f`).
3. **E3 — OOD extrapolation in the interaction term:** Zeroing the interaction term was only reported for *marking* on one seed (`0.73 → 0.69`), not for *base identity* on `Bonly-s2`. An interaction term trained only on `{ðˤ, tˤ, rˤ}` can corrupt `(z, phar)` arbitrarily on an unseen base.
4. **E4 — Backbone OOD attractor capture:** Joint-scope fine-tuning updates the whole backbone for 1,000 steps with no supervision near `e(z) + Δ_phar`. Stochastic batch/replay order can expand the backbone's `ðˤ` (or vowel-only) attractor basin over `e(z) + Δ_phar` in `s2` while leaving plain `e(z)` intact.
5. **E5 — Recogniser threshold / alignment cliff (partial evaluator artefact):** Pure evaluator failure is ruled out because `real zˤ` decodes `z` in `130/150` and `seen-s1..3` in `117–129/150`. However, a continuous drop in sibilant amplitude or shortening into the backed vowel could cross a sharp recogniser decision boundary (`z → v/ð/ɔ`), exaggerating a moderate acoustic weakening into a 117→41 cliff.

**(c) Cheapest separating experiments and predicted outcomes**
1. **CPU geometry + acoustics on existing checkpoints/audio (0 GPU-h):** Measure $\|\Delta_{\text{phar}}\|$, $\|\text{interaction}(z, \text{phar})\|$, and $\cos(\Delta_{\text{phar}}, e(\text{ð})-e(z))$ across `Bonly-s1..3`; measure 4–8 kHz frication energy and frication duration on `Bonly-s1..3` vs `real zˤ`.
   - *E1*: `s2` has strictly larger $\|\Delta_{\text{phar}}\|$ than `s1`.
   - *E2*: `s2` has higher projection onto `e(ð)-e(z)` / `-sibilant` direction.
   - *E5*: `s2` retains near-normal 4–8 kHz sibilant energy and duration despite `v/ð/ɔ` decodes.
2. **Within-seed `Bonly-s2` sweep: modifier scale `0.65`, `0.80`, and interaction-zeroed at `1.0` (`zˤ` panel, 3 gens = 0.25–0.35 GPU-h):**
   - *E1*: `0.65` or `0.80` recovers `both ≥ 70` (same peak as `s1` at `1.0`).
   - *E3*: Interaction-zeroed at `1.0` restores `id(z)` while keeping marking high.
   - *E2 or E4*: Neither scaling nor zeroing interaction finds a high-`both` operating point.
3. **Cross-seed encoder/backbone swap `Enc1+BB2` and `Enc2+BB1` on `zˤ` panel (2 gens = 0.20–0.30 GPU-h):**
   - *Mandatory control*: Check plain `z` (`twin ok`) and non-emphatic phone accuracy on the swapped models first. Because both seeds fine-tuned encoder and backbone jointly for 1,000 steps, representation drift can break a whole-encoder swap trivially. If plain segments degrade under whole-encoder swap, switch to **single-token encoder output patching** (`e_s1(zˤ)` into `BB2` and `e_s2(zˤ)` into `BB1`, checking `e_s1(z)` into `BB2` as alignment control).
   - *E1/E2/E3 (encoder)*: `Enc1+BB2` recovers `id(z)` (~100+) and `Enc2+BB1` collapses (~40).
   - *E4 (backbone)*: `Enc2+BB1` stays high (~100+) and `Enc1+BB2` collapses (~40).

---

### 2. Core-lane place composition failure (`q → k`) and whether `seen q` is a real `q`

**(a) Reading**
1. **Is `seen-s1 q` a real `q`? Almost certainly NOT—at minimum it is unestablished, and the tables strongly indicate a contrast-gaming / acoustic-shortcut failure.**
   - On `real q`, the recogniser decodes `q` in `33/54` (`61%`). On `seen-s1 q`, it decodes `q` in only `27/434` (`6.2%`)—a **10-fold drop**—while decoding `p` (`121`), `k` (`113`), and vowel/deletion (`del:40, a:32, ɔ:22` = `94`).
   - Critically, look at plain `k` (the twin): `parent` decodes `k` in `60/73` (`82%`), `qheldout` keeps `k` at `52/73` (`71%`), and **`seen-s1` collapses plain `k` to `26/73` (`36%`) with `ɡ` in `26/73` (`36%`)!** Because `qheldout` also saw Kabyle `/k/` rows and did *not* turn `k` into `ɡ`, the `k → ɡ` shift is linked specifically to training `q` (and the `q|k` twin-margin loss).
   - Notice the exact same signature on `ħ|h` in `seen-s1` and `qheldout`: `ħ` becomes `h` (`50/72`, `46/72`; `ħ` only `1/72`), while plain `h` collapses from `17/31` (`parent`) to `0/31` (`seen-s1`) and `5/31` (`qheldout`). Both core-lane contrasts show **push–pull twin distortion**: the model satisfies the twin-margin loss and fools the binary pair probe by warping the *plain* twin (`k → ɡ`, `h → erased`) and substituting a coarse, low-F2/weak-burst proxy (`p`/backed vowel for `q`, `[h]` for `ħ`) rather than synthesising the true target consonant.
2. **Why `qheldout` realises `q` as `k` (`376/434` vs `parent` `369/434`):**
   - Unlike pharyngealisation (a quasi-additive, manner-invariant tongue-root retraction cue spread onto adjacent vowels), **stop place of articulation is acoustically non-additive across manners**. Even if the parent or Kabyle donor contains uvular fricative/approximant `ʁ`, a uvular stop `[q]` requires a full dorso-uvular closure, silent gap, compact low-frequency transient burst (~1–2 kHz), and short VOT—none of which exist in `ʁ`. Neither a linear feature shift from `ʁ` nor an unconstrained neural backbone has a physical mechanism to extrapolate a new stop burst from a voiced fricative/approximant.

**(b) Live alternative explanations**
- **For `seen-s1 q` (`p:121, k:113, q:27` and `k → ɡ`):**
  1. **S1 — Acoustic shortcut + twin-margin collateral damage:** `seen-s1` produces a weak/diffuse grave burst + backed vowel (which sounds labial-like `[p]` or elided `a/ɔ`, triggering the `q|k` probe via F2 lowering/weak burst) and voices/lenites plain `k → ɡ` to widen the twin margin.
  2. **S2 — Recogniser domain mismatch on synthetic uvulars:** `[q]` and `[p]` share grave (low-frequency) bursts, short VOT, and low F2 transitions. If `seen-s1` produces a slightly weak/uncalibrated `[q]`, the recogniser might misclassify genuine uvular stops as `p` (though this does *not* easily explain `del/a/ɔ = 94/434` or the `10×` gap to `real q`'s `61%`).
  3. **S3 — Kabyle `/k/` spirantisation/lenition in the `q`-bearing rows:** In Kabyle, singleton `/k/` is frequently spirantised (`[ç]`), which could confuse the recogniser into `ɡ` if the `q`-containing rows disproportionately carry lenited `/k/` (testable immediately on `real k` decodes).
- **For `qheldout` (`k:376/434`):**
  4. **Q1 — Core encoder non-extrapolation:** Without `q` rows (and only 13 pretraining rows), `e_qheldout(q)` stays geometrically close to `e(k)` (tiny uvular weight or nonlinear core interaction).
  5. **Q2 — Backbone cannot realise an unseen stop place:** Even given a valid `q` vector, `qheldout`'s backbone defaults to `k` because it never trained on uvular stop bursts.
  6. **Q3 — Invalid reference:** If S1 holds, `0.05 vs 0.78` is not a valid test of `q` composition at all—it only shows `qheldout` did not learn `seen-s1`'s shortcut.

**(c) Cheapest separating experiments and predicted outcomes**
1. **CPU acoustic + decode audit + 20-pair listening check on `real`, `seen-s1`, `qheldout` (0 GPU-h):**
   - Print the full decode distributions of `real q` (the 21/54 non-`q` tokens) and `real k`; measure `||e(q) - e(k)||` and `cos(e(q)-e(k), e(ʁ)-e(ɣ))` in `parent`, `qheldout`, `seen-s1`; run the burst/F1/F2/VOT checks from Section 3.
   - *S1*: `seen-s1 q` lacks compact 1–2 kHz uvular burst / shows low/flat F1 (`p`-like) or missing bursts; `seen-s1` plain `k` shows prevoicing/negative VOT absent in `real k` and `qheldout k`.
   - *S2*: `seen-s1 q` matches `real q` on burst CoG + F2 drop + F1 rise despite `p` decodes.
   - *S3*: `real k` itself shows the same `ɡ` decode rate and voicing/spirantisation as `seen-s1 k`.
2. **Cross-model single-token encoder patch (`e_seen(q)` into `qheldout` backbone and `e_qheldout(q)` into `seen-s1` backbone, with `k` patched as alignment control; 2 gens = 0.20–0.30 GPU-h):**
   - *Gate*: Interpret as a test of *true `q`* only if Step 1 verifies `seen-s1` produces real `q` (at least on its `q`-decoded subset); otherwise it only separates encoder vs backbone for the probe shift.
   - *Q1 (encoder)*: `e_seen(q) → qheldout BB` reproduces `seen-s1`'s acoustic/probe shift; `e_qheldout(q) → seen-s1 BB` outputs `k`.
   - *Q2 (backbone)*: `e_seen(q) → qheldout BB` still outputs `k` (while patched plain controls stay intact).

---

### 3. Separating evaluator failure from acquisition failure on CPU

**(a) Protocol (speaker-disjoint, matched-sentence, vowel-stratified)**
- **Segmentation:** Do not use greedy recogniser symbols to define boundaries (misaligned consonants turn into `deleted` or `ɔ/a`). Use a matched transcript-anchored forced aligner / acoustic landmark detector (closure/burst release for stops; frication onset/offset for fricatives; vowel onset) run identically on `real` and `generated` audio of the same `(sentence, speaker)`. Report **landmark detection rate** (e.g., % tokens with a detectable burst or frication interval) as a first-class metric—missing landmarks directly quantify deletion/lenition.
- **Speaker-disjoint calibration on real speech:** Leave-One-Speaker-Out (or K-fold speaker-disjoint) CV on real Kabyle recordings—zero speaker overlap between calibration fit and test. Normalise features **within speaker** (e.g., dB relative to adjacent vowel; formant offsets relative to speaker vowel mean) and **stratify by following vowel class** (front/unrounded vs back/rounded—pharyngealisation and uvularity drop F2 by 300–600 Hz before `/i, e, a/` but barely move F2 before `/u, o/`).
- **Calibration gate:** A feature set passes only if speaker-disjoint ROC-AUC / balanced accuracy separates the target from **every relevant confuser** on real speech (not just the binary twin): `q` vs `{k, p, vowel}`, `k` vs `{ɡ, q}`, `zˤ` vs `{z, sˤ, v/ð, vowel}`.
- **2×2 diagnostic rule on matched `(real, gen)` pairs:**
  - Real separates cleanly + `gen` lands in real target distribution + recogniser fails $\Rightarrow$ **Evaluator failure**.
  - Real separates cleanly + `gen` lands in confuser distribution (e.g. `p` or `v/ð` or missing landmark) $\Rightarrow$ **Genuine acquisition/synthesis failure**.
  - Real fails to separate on the calibrated cue $\Rightarrow$ **Contrast/transcript underspecified in donor data** (check phonology/transcription, e.g., Kabyle `/k/` spirantisation).

**(b) Acoustic measurements and what each decides**

| Contrast | Measurement (CPU) | What it separates & diagnostic readout |
|---|---|---|
| `q / k / p / ɡ` | **Closure silence + burst presence & burst-to-vowel intensity (dB)** | Separates true stop from elision/vowel (`del:40, a:32, ɔ:22`) or spirantisation. Missing bursts in `seen-s1 q` confirm synthesis failure. |
| `q / k / p` | **Burst spectral CoG, peak frequency, and 0.5–2 kHz vs 2.5–6 kHz energy ratio (15–25 ms at release)** | `[k]` tracks vowel with mid/high peak (2.5–4 kHz before front V); `[q]` has a **compact 1–2 kHz peak**; `[p]` has a **weak, diffuse/flat low-frequency burst** (<1.5 kHz). Separates real `[q]` from `[p]`-like collapse in `seen-s1`. |
| `q / k / p` | **Following-vowel F2 onset (first 25 ms), F2 slope, AND F1 onset (vowel-stratified)** | `[k]` has high F2 onset (velar pinch); both `[q]` and `[p]` lower F2, **but `[q]` raises F1 onset (pharyngeal/uvular constriction) while `[p]` keeps F1 low/flat**. Directly separates `q` from `p`! |
| `k / ɡ` and `q / k` | **VOT & closure low-frequency periodicity (70–500 Hz HNR/energy relative to vowel)** | Separates voiced `[ɡ]` (prevoicing / negative VOT) from voiceless `[k]` (longer VOT) and unaspirated `[q]` (short positive VOT). Directly tests whether `seen-s1` plain `k → ɡ` (`26/73`) is real prevoicing. |
| `zˤ / z / v / ð / del` | **High-frequency frication energy (4–8 kHz dB relative to vowel) & >1 kHz spectral CoG** *(high-pass >500 Hz to strip voicing bar!)* | Separates **sibilants** (`z, zˤ, s, sˤ`: strong 4–8 kHz noise, >1 kHz CoG ~4.5–7 kHz) from **non-sibilants** (`v, ð, f`: weak flat noise) and **vowel/deletion** (near-zero >4 kHz noise). Directly tests whether `Bonly-s2` lost stridency. |
| `zˤ / z` and `sˤ / s` | **Adjacent-vowel F2 onset/offset drop & F1 rise (vowel-stratified)** | Direct measure of pharyngeal coarticulation. Jointly plotting `(4–8 kHz sibilance)` vs `(F2 drop)` separates "intact `zˤ` misdecoded by recogniser" from "backed vowel + dead sibilant" in `Bonly-s2`. |
| `zˤ / sˤ` | **Relative low-frequency periodicity during frication (70–500 Hz consonant minus adjacent vowel energy + CPP/autocorrelation), stratified by intervocalic vs cluster/final** | Explains & fixes the earlier voicing-rule failure (0.83–0.84 vs 0.85 gate: global unstratified thresholds fail on partial cluster/final devoicing). Directly tests `{zˤ, ðˤ}` holdout (`zˤ → s` 54/150). |
| `zˤ / del` | **Frication duration (ms, speaking-rate normalised)** | Separates genuine fricative (~65–100 ms) from swallowed/elided consonant (<35 ms, explaining `ɔ/o/del` in `Bonly-s2`). |

*(Addendum for NC1's Capability B: on `ħ / h`, measure 1–4 kHz frication intensity relative to vowel, frication presence on plain `h`, and adjacent-vowel F1 rise—this immediately tests whether `seen-s1` erased plain `h` and turned `ħ` into `[h]`.)*

---

### 4. Critique of the NC1 consolidation design

**(a) Reading**
NC1 is **capable of producing a clean negative** (if `A→B` loses A while `C_A` keeps it), **not a clean positive** for "one checkpoint can acquire A, then B, and keep A." Its confounds affect both the validity of Capability B and the causal attribution of retention or forgetting.

**(b) Concrete confounds**
1. **Capability B (`ħ|h`) is likely a contrast-gaming artefact, not a real pharyngeal fricative.** Across every existing arm trained on `ħ` (`seen-s1..3`, `Bonly-s1..3`, `qheldout`), `ħ` is decoded as `h` (`46–50/72`, `ħ` only `1/72`) while plain `h` collapses from `17/31` (`parent`) to `0/31` (`seen-s1`) and `5/31` (`qheldout`). Retaining a probe-only contrast achieved by erasing plain `h` does not establish consolidation of two phonetic capabilities.
2. **Phonetic non-independence of A (`Cˤ`) and B (`ħ, ʕ`).** `ħ` and `ʕ` are *pharyngeal* consonants that induce the same tongue-root retraction (low F2 / high F1) on adjacent vowels as pharyngealised emphatics! Training Stage B on `4,591` rows containing `ħ/ʕ` keeps exercising the backbone's pharyngeal vowel-backing machinery. This can **artificially prop up pharyngeal cues in `A→B`** (false retention that would fail on an unrelated capability B) *or* leak pharyngealisation into `B-only`.
3. **Missing pure-replay control (`A→Replay`).** NC1 replaced the original plan's `C` (replay-only continuation) with `C_A` (1,000 more steps *with A's rows*). If `A→B` forgets A while `C_A` retains A, you cannot distinguish: (i) interference from acquiring `ħ/ʕ`, (ii) interference from plain Kabyle `z/s` rows without emphatics, or (iii) generic forgetting from 1,000 steps of parent-language replay + weight drift.
4. **Whole-row exclusion skews utterance length, speakers, and plain-segment balance.** Dropping `5,081/9,793` (`52%`) emphatic rows and `4,591/9,793` (`47%`) `ħ/ʕ` rows disproportionately eliminates **longer sentences** (since occurrence probability grows with length). Thus `A-only` and `B-only` train on systematically shorter utterances than `J`, directly confounding EOS/frames-at-cap and possibly speaker mix.
5. **Raw weights vs. EMA handoff.** Stage 1 starts from anchor EMA, but Stage 2 (`A→B`, `B→A`, `C_A`, `C_B`, `A→J`) starts from Stage 1's **raw weights**. If Stage 1 is evaluated on EMA (or if raw weights sit noisier than EMA), restarting an optimiser from raw weights introduces an immediate perturbation unrelated to Stage B.
6. **Single seed (`n=1`) with an under-estimated noise band (`18`).** The threshold `18` comes from the range of 3 in-distribution `seen` seeds (`100–118`), whereas OOD `zˤ` spread across 3 seeds was `55` (`25–80`), and `seen-s1` had `8/24` twin FA vs `1/24` in `s2/s3`. A 2-stage sequential run with `n=1` seed has high risk of misclassifying seed noise as `PARTIAL` or `FORGOTTEN`.
7. **Machine confounding and weak preservation proxy.** `A-only` trains/generates on machine 1 and `B-only` on machine 2; without bit-level or cross-machine generation checks, machine effects confound A vs B. Using only replay-dev loss for the 7 parent languages misses parent EOS/intelligibility regressions.

**(c) Single most valuable extra arm or readout**
- **Most valuable readout (0 GPU-h CPU + 0.10–0.15 GPU-h if EMA/raw not both generated):** CPU acoustic audit of `A-only` and `B-only` (`ħ` vs `h` frication, plain-`h` erasure, filtered-split utterance length/speaker skew) plus **`A-only` raw-vs-EMA comparison** on `zˤ`.
- **Single most valuable extra arm (`~0.55 GPU-h`: 0.25 training + 3 panels):** **`A→Replay` (1,000 steps from `A-only` on parent-language replay ONLY, zero Kabyle rows).**
  - *If `A→B` forgets A and `A→Replay` also forgets A*: forgetting is generic continuation/replay drift, not Stage-B conflict.
  - *If `A→B` forgets A and `A→Replay` retains A*: forgetting is specifically Stage-B Kabyle/B interference.
  - *If `A→B` retains A while `A→Replay` forgets A*: exposes the `ħ/ʕ` pharyngeal-overlap confound (Stage B covertly rehearsed pharyngeal acoustics).

---

### 5. Ranking mechanisms for forgetting / identity loss (by expected information per GPU-hour, ≤ 5)

Ranked within the ~6 GPU-h budget (no new infrastructure):

1. **Freeze modifier lane + low core-encoder LR (`0.1×`) during Stage B (`A→B`)** *(~0.55 GPU-h: 0.25 train + 3 panels; if CPU geometry shows `e(ħ)` is already well-separated from `e(h)` in `A-only`, freeze the entire encoder).*
   - *Separates:* Encoder-drift forgetting vs backbone-drift forgetting of A, **and** tests whether protecting core embeddings stops plain-`h` destruction (`0/31`) during B acquisition.
   - *Predicted outcomes:* Retention restored $\Rightarrow$ forgetting lives in encoder overwrite (cheap fix). Still forgotten $\Rightarrow$ backbone forgets how to read a frozen $\Delta_{\text{phar}}$ (need backbone regularisation or rehearsal). Highest mechanistic clarity per GPU-hour, zero new loss code.

2. **Small-share A-row rehearsal (10% emphatic donor rows mixed into Stage B)** *(~0.55 GPU-h: 0.25 train + 3 panels; data-mix change only).*
   - *Separates:* Whether retention requires full joint retraining (`A→J`, ~52% emphatic rows) or only a tiny episodic buffer (analogous to parent replay).
   - *Predicted outcomes:* `10%` matches `A→J` $\Rightarrow$ consolidation scales with small stored buffers; `10%` fails while `A→J` passes $\Rightarrow$ forgetting is sensitive to plain-vs-emphatic ratio / twin-margin balance.

3. **Audio-free self-anchor / self-rehearsal on A's pairs (NOT raw twin-margin without A's audio!)** *(~0.60 GPU-h: 0.25 train + 3 panels; small trainer change + smoke).*
   - *Critique of "twin-margin kept for A's pairs without A's audio":* Keeping an ungrounded twin-margin push on A's pairs *without* A's acoustic reconstruction pull is dangerous—it only pushes `e(zˤ)` away from `e(z)` in encoder space (already tested cleaner by Rank 1) or pushes acoustic states arbitrarily, risking **worse base-identity collapse** (driving `zˤ` past the sibilance cliff or warping plain `z`, just as `ħ|h` erased plain `h`).
   - *Better audio-free test:* **Self-rehearsal** (generate synthetic audio for ~10% A texts using `A-only` on GPU for ~0.10 h and mix as replay in Stage B—zero trainer code change!) or L2 anchoring of Stage-B encoder/backbone states to frozen `A-only` on A texts.
   - *Separates:* Whether A can be retained **without storing real donor audio** (pure parametric/self-generated consolidation).

4. **Restricting trainable backbone scope in Stage B (e.g., freezing lower/acoustic decoder layers, training only upper conditioning/cross-attention + input projection)** *(~0.55 GPU-h).*
   - *Separates:* Whether A's acoustic realisation and B's acquisition can be compartmented across backbone depth, vs requiring full-backbone plasticity.
   - *Why ranked #4:* Lower information/GPU-h than #1–#2 until #1 shows whether forgetting is even in the backbone, and scope restriction often fails trivially by blocking B plasticity.

5. **Training-time identity regularisation for held-out modifier composition (modifier norm bound + removing/regularising the interaction term, or plain-twin base-posterior penalty)** *(~1.50 GPU-h for 3 seeds of `Bonly`—unreadable at 1 seed given the `80/25/65` spread!).*
   - *Why ranked #5 on info/GPU-hour:* Because single-seed joint `zˤ` is too noisy (`±55`), any training-time fix costs ≥3 seeds (~1.5 GPU-h). It should **not** be run until the cheap inference-only tests in Section 1 (0.45–0.65 GPU-h) prove whether identity collapse is scalar norm overshoot, interaction-term extrapolation, or backbone attractor capture.

---

### 6. Overstated or wrong interpretations in the bundle

1. **"VALIDATED: modifier MARKING of held-out emphatic sibilants" overstates what the probe validates.** In `Bonly-s2` (`marked 108`, `id(z) 41`, `v/ð/ɔ/del = 85`) and the `{zˤ, ðˤ}` holdout (`marked 0.59`, `id(z) 3/150`, `s 54/150`), the probe fires heavily when the segment is *no longer a voiced sibilant at all*. What is validated is that the modifier lane locally triggers a **probe-detectable pharyngeal cue (almost certainly adjacent-vowel F2 lowering)**—not emphatic sibilant realisation.
2. **"Every acquisition removes the twin false alarms" is factually false against the raw tables.** In `seen-s1`, `zˤ|z` twin FA is `8/24` (worse than `parent`'s `5/24`); `sˤ|s` twin FA is `6/45` (equal to `parent`'s `6/45`); and `ðˤ|ð` twin FA rises in *all three* `seen` seeds (`17/164, 20/164, 14/164` vs `parent` `7/164`, and `39/426` vs `28/426` on the q-panel). When a segment is *seen* in training, pharyngealisation leaks onto plain twins on some seeds.
3. **Recording `qheldout` as a `NEGATIVE` for core-lane composition violates your own evidence rules.** Because `seen-s1` (the positive control) only decodes `q` in `27/434` (`6.2%` vs `61%` real) and corrupts plain `k → ɡ`, the reference is unverified. Comparing `qheldout` to an unverified reference is **INCONCLUSIVE**, not NEGATIVE.
4. **Treating `ħ|h` in NC1 as "identity unverified" understates an active failure already visible in the tables.** Plain `h` dropping from `17/31` (`parent`) to `0/31` (`seen-s1`) while `ħ` becomes `h` (`50/72`) is not mere uncertainty about `ħ`'s quality—it is direct evidence of **twin destruction / label swapping**.
5. **The voicing-matched emphatic hypothesis ("keeps its base only if a trained emphatic obstruent shares its voicing") is already contradicted by your own data.** `Bonly-s2` *had* voiced `ðˤ` in training (and learned `ðˤ` better than `s1`: `16/27` vs `12/27`), yet still lost `z` (`41/150`), and the hypothesis already failed its pre-registered prediction on `sˤ`. A simpler unified explanation fits *both* joint holdouts: **unbalanced training sets leak average non-modifier features into $\Delta_{\text{phar}}$**—omitting `{zˤ, ðˤ}` leaves only voiceless emphatic obstruents (`tˤ, sˤ`), leaking voicelessness (`zˤ → s`); omitting `{zˤ, sˤ}` leaves only non-sibilant emphatic fricative (`ðˤ`), leaking non-sibilance (`zˤ → v/ð`, `sˤ → f`).
6. **`tˤ` and `ðˤ` are poor secondary readouts as currently scored.** `parent` already scores `7/8` (`z`-panel) and `23/38` (`q`-panel, `1/58` FA) on `tˤ|t`—leaving little headroom to measure acquisition. On `ðˤ|ð`, `real` plain `ð` is decoded `ð` only `56/164` (`34%`), showing the recogniser barely tracks plain `ð`.
7. **Minor internal discrepancy to fix:** The `{zˤ, ðˤ}` holdout reports `decoded z 3 of 150` (`0.02`) in the 2026-12-12 measured section, but `decoded z 0.07` in the exploratory section of the same night.

---

### Concrete next experiments (≤ 8, total ~3.5–4.7 GPU-hours of ~6 remaining)

1. **CPU Acoustic, Geometry & Dataset Audit** *(existing `real`, `parent`, `seen-s1..3`, `Bonly-s1..3`, `qheldout`, plus NC1 `A-only`/`B-only`)*
   - *Decides:* (i) Whether `Bonly-s2`'s `zˤ` collapse is real 4–8 kHz sibilance/duration loss vs recogniser artefact; (ii) whether `seen-s1 q` has a real uvular burst + F1 rise or is `[p]`/lenition + prevoiced plain `k`; (iii) whether `ħ|h` in NC1 erases plain `h`; (iv) encoder norms/directions (`||Δ_phar||`, `||interaction||`, `||e(q)-e(k)||`) and NC1 row-length/speaker skew.
   - *Cost:* **0.00 GPU-h** (CPU only).

2. **Within-seed `Bonly-s2` Modifier Scale (`0.65`, `0.80`) + Interaction-Zeroed (`1.0`) Readout** *(`zˤ` panel, 3 gens)*
   - *Decides:* Separates scalar modifier-norm overshoot (sweet spot at `0.65–0.80`), interaction-term OOD corruption (recovery when interaction is zeroed), and directional/backbone attractor failure (neither recovers `both`).
   - *Cost:* **0.25–0.35 GPU-h**.

3. **Cross-seed `Bonly-s1` ↔ `Bonly-s2` Encoder/Backbone Swap (or Token-Level Encoder Output Patch if plain segments drift)** *(`zˤ` panel + plain-segment sanity check, 2 gens)*
   - *Decides:* Cleanly attributes seed-2 base-identity collapse to encoder geometry (`Enc2+BB1` fails) vs backbone OOD attractor capture (`Enc1+BB2` fails).
   - *Cost:* **0.20–0.30 GPU-h**.

4. **Cross-model `q`-Token Encoder Patch (`e_seen(q) → qheldout BB` and reverse, with `k` control)** *(`q` panel, 2 gens; interpret for true `q` only if Exp 1 verifies `seen-s1` acoustics)*
   - *Decides:* Whether `qheldout → k` is an encoder representation failure (core lane never moves `e(q)` off `e(k)`) or a backbone limitation (backbone cannot realise an unseen stop place even given a shifted vector).
   - *Cost:* **0.20–0.30 GPU-h**.

5. **NC1 Missing Controls: `A-only` Raw-vs-EMA Check + `A→Replay` Arm (1,000 steps parent replay only, zero Kabyle rows)** *(1 training + 3–4 panel gens)*
   - *Decides:* Eliminates raw-vs-EMA handoff confound; separates Stage-B donor interference from generic parent-replay drift; detects whether Stage B's `ħ/ʕ` covertly propped up pharyngealisation.
   - *Cost:* **0.65–0.85 GPU-h**.

6. **Encoder-Protected `A→B` (modifier lane frozen + `0.1×` core-encoder LR, or full encoder frozen if Exp 1 confirms `e(ħ)` is already separated)** *(1 training + 3 panels)*
   - *Decides:* Separates encoder-drift vs backbone-drift forgetting of A, and tests whether constraining core-encoder updates stops plain-`h` destruction during Stage B.
   - *Cost:* **0.55–0.65 GPU-h**.

7. **Minimal A-Rehearsal `A→B` (10% emphatic Kabyle rows mixed into Stage B)** *(1 training + 3 panels; skip if NC1's `A→B` already retains A cleanly)*
   - *Decides:* Whether sequential forgetting is prevented by a tiny episodic buffer (10% vs 0% `A→B` and ~52% `A→J`).
   - *Cost:* **0.55–0.65 GPU-h**.

8. **Conditional Multi-Seed Verification / Audio-Free Self-Rehearsal Branch** *(2–3 trainings + panels, selected ONLY after Exps 1–7)*
   - *Branch A (if Exp 6 or 7 recovers retention, or NC1 `A→B` lands near the noise band):* 2 additional seeds of the winning consolidation arm (confirms result above the `18–55` seed spread).
   - *Branch B (if Exp 7 succeeds and audio-free retention is needed):* 10% self-rehearsal `A→B` using `A-only`-generated audio (tests retention without storing real A audio, zero trainer changes).
   - *Branch C (if Exps 2–3 isolate encoder norm/interaction leak as cause of identity loss):* 3-seed `Bonly` with bounded modifier norm / no interaction term.
   - *Cost:* **1.10–1.60 GPU-h** (total across Exps 1–8: **~3.5–4.7 GPU-h**, leaving ~1.3–2.5 GPU-h margin).
END OF BUNDLE A
