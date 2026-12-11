"""CPU-only verification suite for Package 2 (Contextual Non-Linear Factorized Phonetic Encoder).

Exercises the REAL Pocket TTS `FlowLMModel`, `StreamingTransformer`, `SimpleMLPAdaLN`,
`TrainableTTS`, and `LSD` classes on CPU across ALL 5 matched arms.
"""
from __future__ import annotations

import copy
import sys
import unicodedata
from pathlib import Path

import pytest
import torch
from torch import nn

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path("/Users/gabrielemastrapasqua/source/personal/mynah-s2s")
POCKET_ROOT = REPO_ROOT / ".work/research-src/pocket-tts"

sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(POCKET_ROOT))

from neon_cpe.distill import (  # noqa: E402
    MaskError,
    check_e4_mask,
    cpe_distillation_loss,
    make_cpe_batch,
    measure_text_attention_entropy,
)
from neon_cpe.encoder import CPE_ARMS, CPEConfig, ContextualPhoneticEncoder  # noqa: E402
from neon_cpe.phonetics import (  # noqa: E402
    FEATURE_DIM,
    FEATURE_INDEX,
    SegmenterConfig,
    apply_compositional_holdout,
    find_compositional_holdout_candidates,
    segment_feature_vector,
    segment_utterance,
)
from neon_cpe.serving_bridge import generate_with_cpe  # noqa: E402


class _TinyConditioner(nn.Module):
    def __init__(self, n_bins: int = 64, dim: int = 64):
        super().__init__()
        self.dim = dim
        self.output_dim = dim
        self.embed = nn.Embedding(n_bins + 1, dim)
        self.proj = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed(tokens)


def build_mini_pocket(seed: int = 7, num_layers: int = 3, d_model: int = 64, ldim: int = 8):
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.modules.mlp import SimpleMLPAdaLN
    from pocket_tts.modules.transformer import StreamingTransformer
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.model import TrainableTTS
    from training.modules.samplers import LSD

    torch.manual_seed(seed)
    cond = _TinyConditioner(n_bins=64, dim=d_model)
    flow_net = SimpleMLPAdaLN(ldim, 32, ldim, d_model, num_res_blocks=2, num_time_conds=2)
    transformer = StreamingTransformer(d_model=d_model, num_heads=4, num_layers=num_layers, dim_feedforward=d_model * 2)
    fl = FlowLMModel(
        conditioner=cond,
        flow_net=flow_net,
        transformer=transformer,
        dim=d_model,
        ldim=ldim,
        dtype=torch.float32,
        insert_bos_before_voice=True,
        flow_type="lsd",
    )
    fl.speaker_proj_weight = nn.Parameter(torch.randn(d_model, ldim) * 0.1)
    nn.init.constant_(fl.out_eos.bias, -2.0)
    args = TrainArgs(
        model_config="unused.yaml", start_from_pretrained=False, batch_size=2, compile=False,
        flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0,
        flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[],
    )
    model = TrainableTTS(fl, LSD(distill_prob=1.0), args).eval()
    return model


SYNTH_ROWS = [
    {"filename": "r0", "language": "es", "speaker": "s1", "ipa": "el ˈpero ˈkore ˈrapido"},
    {"filename": "r1", "language": "es", "speaker": "s1", "ipa": "el ˈpeɾo ˈkore ˈlento"},
    {"filename": "r2", "language": "it", "speaker": "s2", "ipa": "ˈkwesto ˈfatːo ɛ ˈvero"},
    {"filename": "r3", "language": "it", "speaker": "s2", "ipa": "la ˈɡala ˈsera ˈpjɛna"},
    {"filename": "r4", "language": "it", "speaker": "s2", "ipa": "la ˈkala ˈsera ˈpjɛna"},
    {"filename": "r5", "language": "cs", "speaker": "s3", "ipa": "ta ˈr̝ɛka ˈtɛtʃɛ ˈpomalu"},
    {"filename": "r6", "language": "cs", "speaker": "s3", "ipa": "ta ˈrɛka ˈtɛtʃɛ ˈpomalu"},
    {"filename": "r7", "language": "it", "speaker": "s2", "ipa": "il ˈdato ˈnjɛnte ˈkambja"},
    {"filename": "r8", "language": "it", "speaker": "s2", "ipa": "il ˈtato ˈnjɛnte ˈkambja"},
]


def test_phonetics_nfc_ascii_g_trill_tap_and_open_vocab():
    cfg = SegmenterConfig(stress="attach")
    # ASCII g and IPA ɡ produce identical segments and identical feature vectors
    s_ascii = segment_utterance("gala", cfg)
    s_ipa = segment_utterance("ɡala", cfg)
    assert [t.text for t in s_ascii] == [t.text for t in s_ipa]
    assert segment_feature_vector(s_ascii[0].text) == segment_feature_vector(s_ipa[0].text)

    # NFC vs NFD invariance (nasalized vowel & Czech ř)
    nfc = segment_utterance(unicodedata.normalize("NFC", "r̝ã"), cfg)
    nfd = segment_utterance(unicodedata.normalize("NFD", "r̝ã"), cfg)
    assert [t.text for t in nfc] == [t.text for t in nfd]
    assert len(nfc) == 2  # simultaneous modifiers bundled -> 2 segments, not 4!

    # Explicit trill vs tap distinction (fixing PanPhon's collapse!)
    v_trill = segment_feature_vector("r")
    v_tap = segment_feature_vector("ɾ")
    assert v_trill[FEATURE_INDEX["manner_trill"]] == 1.0 and v_trill[FEATURE_INDEX["manner_tap"]] == 0.0
    assert v_tap[FEATURE_INDEX["manner_tap"]] == 1.0 and v_tap[FEATURE_INDEX["manner_trill"]] == 0.0

    # Open-vocabulary unseen combination (e.g. nasalized long velarized vowel or ejective click)
    v_unseen = segment_feature_vector("ɡʰː")
    assert v_unseen[FEATURE_INDEX["place_velar"]] == 1.0
    assert v_unseen[FEATURE_INDEX["manner_stop"]] == 1.0
    assert v_unseen[FEATURE_INDEX["voiced"]] == 1.0
    assert v_unseen[FEATURE_INDEX["aspirated"]] == 1.0
    assert v_unseen[FEATURE_INDEX["long"]] == 1.0


def test_compositional_holdout_removes_stressed_and_unstressed():
    cfg = SegmenterConfig(stress="attach")
    split = apply_compositional_holdout(SYNTH_ROWS, SYNTH_ROWS, {"ɡ"}, cfg)
    assert split["removed_train_rows"] == 1
    assert len(split["eval_heldout"]) == 1 and split["eval_heldout"][0]["filename"] == "r3"
    assert all("ɡ" not in r["ipa"] for r in split["train"])
    cands = find_compositional_holdout_candidates(SYNTH_ROWS, cfg, min_count=1, min_feature_support=1)
    assert len(cands) > 0


def test_conv1d_padding_zero_leak_and_repeated_token_disambiguation():
    torch.manual_seed(42)
    cpe_lin = ContextualPhoneticEncoder.build_for_corpus("linear_factorized", SYNTH_ROWS, d_model=64, d_enc=32, target_norm=8.0)
    cpe_ctx = ContextualPhoneticEncoder.build_for_corpus("contextual_factorized", SYNTH_ROWS, d_model=64, d_enc=32, target_norm=8.0)
    cpe_lin.eval()
    cpe_ctx.eval()

    # 1. Repeated-token disambiguation: in "p a t a", the two `a` tokens have different neighbors!
    emb_lin, _ = cpe_lin.encode_texts(["pata"], languages=["it"])
    emb_ctx, _ = cpe_ctx.encode_texts(["pata"], languages=["it"])
    cos_lin = float(torch.nn.functional.cosine_similarity(emb_lin[0, 1:2], emb_lin[0, 3:4]).item())
    cos_ctx = float(torch.nn.functional.cosine_similarity(emb_ctx[0, 1:2], emb_ctx[0, 3:4]).item())
    # Index 1 is word-internal 'a', index 3 is word-final 'a'; test also strictly internal repeated 'a' in "p a t a k"
    emb_lin2, _ = cpe_lin.encode_texts(["patak"], languages=["it"])
    emb_ctx2, _ = cpe_ctx.encode_texts(["patak"], languages=["it"])
    cos_lin_int = float(torch.nn.functional.cosine_similarity(emb_lin2[0, 1:2], emb_lin2[0, 3:4]).item())
    cos_ctx_int = float(torch.nn.functional.cosine_similarity(emb_ctx2[0, 1:2], emb_ctx2[0, 3:4]).item())
    assert abs(cos_lin_int - 1.0) < 1e-6, "linear baseline must give identical vectors to identical internal tokens"
    assert cos_ctx_int < 0.999, f"contextual encoder must disambiguate repeated internal tokens (cos={cos_ctx_int})"

    # 2. Strict padding zero-leakage: batching short text with long text must match running short text alone!
    solo, _ = cpe_ctx.encode_texts(["ta"], languages=["es"])
    paired, _ = cpe_ctx.encode_texts(["ta", "el ˈpero ˈkore ˈrapido"], languages=["es", "es"])
    assert float((solo[0, :2] - paired[0, :2]).abs().max().item()) < 1e-6
    assert float(paired[0, 2:].abs().max().item()) == 0.0

    # 3. Norm-matching invariant: valid embeddings match target_norm
    norms = paired[1].norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 8.0), atol=1e-4)


def test_film_language_null_identity_and_specialization():
    torch.manual_seed(55)
    cpe = ContextualPhoneticEncoder.build_for_corpus(
        "contextual_factorized", SYNTH_ROWS, d_model=64, d_enc=32, target_norm=8.0, lang_dropout=1.0
    )
    assert cpe.lang_film is not None
    # Step-0 FiLM is zero-initialized -> es == it == None identically
    cpe.eval()
    e_es, _ = cpe.encode_texts(["ˈpero"], languages=["es"])
    e_it, _ = cpe.encode_texts(["ˈpero"], languages=["it"])
    e_null, _ = cpe.encode_texts(["ˈpero"], languages=[None])
    assert torch.allclose(e_es, e_null, atol=1e-6)
    assert torch.allclose(e_it, e_null, atol=1e-6)

    # Perturb FiLM weights with channel-varying vectors for es and it (and even row 0!) -> row 0 must STILL be exact identity!
    with torch.no_grad():
        g_vec = torch.linspace(-0.5, 0.5, cpe.d_enc)
        b_vec = torch.linspace(0.5, -0.5, cpe.d_enc)
        cpe.lang_film.gamma.weight[0].fill_(9.0)  # structural guard must ignore row 0
        cpe.lang_film.beta.weight[0].fill_(9.0)
        cpe.lang_film.gamma.weight[cpe.lang_to_id["es"]].copy_(g_vec)
        cpe.lang_film.beta.weight[cpe.lang_to_id["es"]].copy_(b_vec)
        cpe.lang_film.gamma.weight[cpe.lang_to_id["it"]].copy_(-g_vec)
        cpe.lang_film.beta.weight[cpe.lang_to_id["it"]].copy_(-b_vec)
    e_null2, _ = cpe.encode_texts(["ˈpero"], languages=[None])
    assert torch.allclose(e_null, e_null2, atol=1e-6), "lang=None must remain exact identity"
    e_es2, _ = cpe.encode_texts(["ˈpero"], languages=["es"])
    e_it2, _ = cpe.encode_texts(["ˈpero"], languages=["it"])
    assert float((e_es2 - e_it2).abs().max().item()) > 0.1, "es and it FiLM must specialize realization"

    # With lang_dropout=1.0 in train mode, named language drops to exact null identity!
    cpe.train()
    e_drop, _ = cpe.encode_texts(["ˈpero"], languages=["es"])
    assert torch.allclose(e_drop, e_null, atol=1e-6)


@pytest.mark.parametrize("arm", CPE_ARMS)
def test_all_five_arms_multilayer_distill_gradients_and_export_roundtrip(arm: str):
    """Verify multi-layer subspace distillation, E4 EOS, zero frozen-param grad leak, and export across all 5 arms."""
    model = build_mini_pocket(seed=61, num_layers=3, d_model=64, ldim=8)
    fl = model.flow_lm
    teacher_fl = copy.deepcopy(fl).eval()
    for p in teacher_fl.parameters():
        p.requires_grad_(False)
    for p in model.parameters():
        p.requires_grad_(False)

    cpe = ContextualPhoneticEncoder.build_for_corpus(arm, SYNTH_ROWS, d_model=64, d_enc=32, target_norm=8.0, lang_dropout=0.4)
    aux_probe = nn.Linear(64, FEATURE_DIM)

    # Deliberately make teacher Unigram token length != student segment length!
    items = [
        {"ipa": SYNTH_ROWS[0]["ipa"], "language": "es", "latents": torch.randn(5, 8), "voice": torch.randn(3, 8),
         "teacher_tokens": torch.tensor([1, 2, 3], dtype=torch.long)},
        {"ipa": SYNTH_ROWS[3]["ipa"], "language": "it", "latents": torch.randn(7, 8), "voice": torch.randn(4, 8),
         "teacher_tokens": torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)},
    ]
    batch = make_cpe_batch(items, torch.device("cpu"))

    loss, metrics = cpe_distillation_loss(
        model, teacher_fl, cpe, batch, distill_layers=(0, 1), w_aux_probe=0.1, aux_probe=aux_probe
    )
    assert torch.isfinite(loss)
    assert metrics["mean_seg_len"] != metrics["mean_unigram_len"]
    loss.backward()

    # Every frozen backbone & teacher parameter must have ZERO grad
    for n, p in fl.named_parameters():
        assert p.grad is None, f"frozen student backbone param got grad in {arm}: {n}"
    for n, p in teacher_fl.named_parameters():
        assert p.grad is None and not p.requires_grad, f"teacher touched in {arm}: {n}"
    # CPE parameters must receive real finite gradient
    cpe_gnorm = sum(float(p.grad.norm()) ** 2 for p in cpe.parameters() if p.grad is not None) ** 0.5
    assert cpe_gnorm > 0.0

    # Export -> JSON config + state dict -> reload exact parity
    cfg_re = CPEConfig.from_json(cpe.cfg.to_json())
    reloaded = ContextualPhoneticEncoder.from_export(cfg_re, cpe.export_state()).eval()
    cpe.eval()
    e1, _ = cpe.encode_texts([SYNTH_ROWS[3]["ipa"]], languages=["it"])
    e2, _ = reloaded.encode_texts([SYNTH_ROWS[3]["ipa"]], languages=["it"])
    assert torch.allclose(e1, e2, atol=1e-6)


def test_serving_bridge_and_attention_entropy_and_training_convergence():
    model = build_mini_pocket(seed=71, num_layers=3, d_model=64, ldim=8)
    fl = model.flow_lm
    teacher_fl = copy.deepcopy(fl).eval()
    for p in teacher_fl.parameters():
        p.requires_grad_(False)
    for p in model.parameters():
        p.requires_grad_(False)

    cpe = ContextualPhoneticEncoder.build_for_corpus("contextual_factorized", SYNTH_ROWS, d_model=64, d_enc=32, target_norm=8.0)
    items = [
        {"ipa": SYNTH_ROWS[0]["ipa"], "language": "es", "latents": torch.randn(5, 8), "voice": torch.randn(3, 8),
         "teacher_tokens": torch.tensor([1, 2, 3, 4], dtype=torch.long)},
        {"ipa": SYNTH_ROWS[2]["ipa"], "language": "it", "latents": torch.randn(6, 8), "voice": torch.randn(3, 8),
         "teacher_tokens": torch.tensor([5, 6, 7], dtype=torch.long)},
    ]
    batch = make_cpe_batch(items, torch.device("cpu"))

    # Verify E4 mask rejects all-valid
    with pytest.raises(MaskError):
        check_e4_mask(torch.ones(2, 5, dtype=torch.bool))

    # Multi-step optimization reduces distillation loss cleanly on frozen Pocket backbone!
    opt = torch.optim.AdamW(cpe.parameters(), lr=3e-3)
    torch.manual_seed(10)
    _, m_before = cpe_distillation_loss(model, teacher_fl, cpe, batch, distill_layers=(0, 1))
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss, _ = cpe_distillation_loss(model, teacher_fl, cpe, batch, distill_layers=(0, 1))
        loss.backward()
        opt.step()
    torch.manual_seed(10)
    _, m_after = cpe_distillation_loss(model, teacher_fl, cpe, batch, distill_layers=(0, 1))
    assert m_after["z_mse"] < m_before["z_mse"], f"z_mse did not decrease: {m_before['z_mse']} -> {m_after['z_mse']}"
    assert m_after["layer_mse"] < m_before["layer_mse"]

    # Attention entropy diagnostic runs cleanly and returns normalized [0, 1] entropy
    ent = measure_text_attention_entropy(fl, cpe.eval(), batch)
    assert 0.0 <= ent["mean_norm_text_entropy"] <= 1.0
    assert ent["samples"] > 0

    # Serving bridge generates free-running latents on an UNSEEN zero-shot IPA segment without crashing!
    out = generate_with_cpe(
        fl, cpe.eval(), "ɡʰːaˈr̝o", torch.randn(4, 8), language=None, cfg=2.0, max_frames=6, seed=11
    )
    assert out["latents_raw"].shape[-1] == 8
    assert out["cpe_prefill_ms"] >= 0.0
    assert out["segment_length"] == len(segment_utterance("ɡʰːaˈr̝o", cpe.cfg.segmenter))
