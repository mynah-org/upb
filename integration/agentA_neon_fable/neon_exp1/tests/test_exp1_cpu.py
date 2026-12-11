"""CPU-only verification suite for Package 1 (Contrastive CFG + On-Policy Phonetic Distillation).

Exercises the REAL Pocket TTS `FlowLMModel`, `StreamingTransformer`, `SimpleMLPAdaLN`,
`TrainableTTS`, and `LSD` classes on CPU using a compact 2-layer / d=64 / ldim=8 instance.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path("/Users/gabrielemastrapasqua/source/personal/mynah-s2s")
POCKET_ROOT = REPO_ROOT / ".work/research-src/pocket-tts"
PHONEME_ROOT = REPO_ROOT / ".work/wt-phon"

sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(POCKET_ROOT))
sys.path.insert(0, str(PHONEME_ROOT))

from neon_upb.acoustic_eval import (  # noqa: E402
    active_duration_metrics,
    outer_carrier_preservation,
    paired_unit_bootstrap,
    r_caron_frication_score,
    stop_voicing_score,
    trill_modulation_score,
)
from neon_upb.contrastive_cfg import compute_contrastive_z, generate_contrastive_rollout  # noqa: E402
from neon_upb.lora_merge import (  # noqa: E402
    LoRAConfig,
    LoRALinear,
    export_lora_state,
    inject_lora,
    load_lora_state,
    merge_and_unload_lora,
)
from neon_upb.onpolicy_losses import (  # noqa: E402
    MaskContractError,
    build_localization_mask,
    check_e4_mask,
    continuous_flow_dpo_loss,
    e4_eos_loss,
    make_e4_batch,
    weighted_sft_and_anchor_loss,
)
from neon_upb.pairs import load_cases  # noqa: E402


class _TinyConditioner(nn.Module):
    """Minimal duck-typed LUTConditioner matching Pocket's exact interface (embed + proj=None)."""

    def __init__(self, n_bins: int = 64, dim: int = 64):
        super().__init__()
        self.dim = dim
        self.output_dim = dim
        self.embed = nn.Embedding(n_bins + 1, dim)
        self.proj = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed(tokens)


def build_mini_pocket(seed: int = 7, num_layers: int = 2, d_model: int = 64, ldim: int = 8):
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.modules.mlp import SimpleMLPAdaLN
    from pocket_tts.modules.transformer import StreamingTransformer
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.model import TrainableTTS
    from training.modules.samplers import LSD

    torch.manual_seed(seed)
    cond = _TinyConditioner(n_bins=64, dim=d_model)
    flow_net = SimpleMLPAdaLN(
        in_channels=ldim,
        model_channels=32,
        out_channels=ldim,
        cond_channels=d_model,
        num_res_blocks=2,
        num_time_conds=2,
    )
    transformer = StreamingTransformer(
        d_model=d_model,
        num_heads=4,
        num_layers=num_layers,
        dim_feedforward=d_model * 2,
        context=None,
    )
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
    # Give EOS bias a reasonable negative value so test rollouts run a few frames before stopping
    nn.init.constant_(fl.out_eos.bias, -2.5)
    args = TrainArgs(
        model_config="unused.yaml",
        start_from_pretrained=False,
        batch_size=2,
        compile=False,
        flow_batch_multiplier=1,
        text_dropout=0.0,
        voice_dropout=0.0,
        flow=FlowArgs(type="lsd"),
        optim=OptimArgs(type="adamw"),
        sample_sentences=[],
    )
    flow = LSD(distill_prob=1.0)
    model = TrainableTTS(fl, flow, args).eval()
    return model


def test_minimal_pair_cases_have_train_and_heldout():
    tr = load_cases(splits=["train"])
    ho = load_cases(splits=["heldout"])
    assert len(tr) >= 5
    assert len(ho) >= 5
    assert not ({c.case_id for c in tr} & {c.case_id for c in ho})
    assert all(" " in c.pos_ipa for c in tr + ho), "cases must be natural carriers, not isolated tokens"


def test_contrastive_cfg_gamma0_exact_parity_with_trainable_generate():
    """Verify gamma=0.0 3-branch Contrastive CFG matches stock 2-branch TrainableTTS.generate."""
    model = build_mini_pocket(seed=11)
    fl = model.flow_lm
    pos_tok = torch.tensor([3, 7, 12, 19], dtype=torch.long)
    neg_tok = torch.tensor([3, 8, 12, 19], dtype=torch.long)
    voice = torch.randn(6, fl.ldim)

    torch.manual_seed(123)
    stock = model.generate(
        [pos_tok],
        [voice],
        max_frames=10,
        temp=0.3,
        n_steps=1,
        cfg_coef=2.0,
        eos_threshold=-1.0,
        eos_countdown=1,
    )[0]

    roll = generate_contrastive_rollout(
        fl,
        pos_tok,
        neg_tok,
        voice,
        cfg=2.0,
        gamma=0.0,
        temp=0.3,
        eos_threshold=-1.0,
        eos_countdown=1,
        max_frames=10,
        seed=123,
    )
    assert roll.frames == stock.shape[0]
    max_abs = float((roll.latents_raw - stock).abs().max().item())
    assert max_abs < 1e-5, f"gamma=0 parity violated: max_abs={max_abs}"
    assert max(roll.z_diff_norm) > 0.0, "distinct pos/neg tokens must induce non-zero z_diff_norm"


def test_contrastive_cfg_identical_pair_and_random_dir_control():
    model = build_mini_pocket(seed=13)
    fl = model.flow_lm
    tok = torch.tensor([4, 9, 15], dtype=torch.long)
    voice = torch.randn(5, fl.ldim)

    # Identical pos and neg -> z_diff_norm == 0 -> gamma has ZERO effect
    r0 = generate_contrastive_rollout(fl, tok, tok, voice, cfg=2.0, gamma=0.0, max_frames=8, seed=5)
    r1 = generate_contrastive_rollout(fl, tok, tok, voice, cfg=2.0, gamma=1.5, max_frames=8, seed=5)
    assert max(r0.z_diff_norm) < 1e-5
    assert torch.allclose(r0.latents_raw, r1.latents_raw, atol=1e-5)

    # Random-direction control matches exact per-frame norm and is strictly orthogonal to z_pos - z_neg
    z_pos = torch.randn(4, 64)
    z_neg = torch.randn(4, 64)
    z_unc = torch.randn(4, 64)
    gen = torch.Generator().manual_seed(42)
    z_cfg_c, z_out_c, diag_c = compute_contrastive_z(z_pos, z_neg, z_unc, cfg=2.0, gamma=1.2, control_mode="none")
    z_cfg_r, z_out_r, diag_r = compute_contrastive_z(
        z_pos, z_neg, z_unc, cfg=2.0, gamma=1.2, control_mode="random_dir", control_gen=gen
    )
    assert torch.allclose(z_cfg_c, z_cfg_r)
    assert torch.allclose(diag_c["eff_delta_norm"], diag_r["eff_delta_norm"], atol=1e-5)
    push_c = z_out_c - z_cfg_c
    push_r = z_out_r - z_cfg_r
    cos = (push_c * push_r).sum(-1) / (push_c.norm(dim=-1) * push_r.norm(dim=-1)).clamp_min(1e-8)
    assert float(cos.abs().max().item()) < 1e-5, f"random_dir not orthogonal: cos={cos}"


def test_eos_source_decoupling():
    model = build_mini_pocket(seed=17)
    fl = model.flow_lm
    pos_tok = torch.tensor([2, 10, 20], dtype=torch.long)
    neg_tok = torch.tensor([2, 11, 20], dtype=torch.long)
    voice = torch.randn(4, fl.ldim)
    r_dec = generate_contrastive_rollout(
        fl, pos_tok, neg_tok, voice, gamma=1.5, max_frames=6, seed=9, eos_source="pos_cfg"
    )
    r_cpl = generate_contrastive_rollout(
        fl, pos_tok, neg_tok, voice, gamma=1.5, max_frames=6, seed=9, eos_source="contrastive"
    )
    # On step 0 (identical prefix & BOS input), eos_logit_pos_cfg matches while eos_logit_out diverges
    assert abs(r_dec.eos_logit_pos_cfg[0] - r_cpl.eos_logit_pos_cfg[0]) < 1e-5
    assert abs(r_dec.eos_logit_pos_cfg[0] - r_dec.eos_logit_out[0]) > 1e-6


def test_e4_mask_contract_rejects_all_valid_and_supervises_eos():
    # Must reject all-valid mask (the historical UPB bug!)
    with pytest.raises(MaskContractError):
        check_e4_mask(torch.ones(2, 5, dtype=torch.bool))
    # Must reject non-contiguous mask
    bad = torch.tensor([[True, False, True, False]])
    with pytest.raises(MaskContractError):
        check_e4_mask(bad)

    items = [
        {"latents": torch.randn(4, 8), "voice": torch.randn(3, 8), "tokens": torch.tensor([1, 2, 3])},
        {"latents": torch.randn(6, 8), "voice": torch.randn(5, 8), "tokens": torch.tensor([4, 5])},
    ]
    batch = make_e4_batch(items, torch.device("cpu"))
    assert batch.latents.shape == (2, 7, 8)  # max(4, 6) + 1 = 7
    assert batch.mask.sum(dim=1).tolist() == [4, 6]
    assert not bool(batch.mask[:, -1].any())

    logits = torch.zeros(2, 7, requires_grad=True)
    loss = e4_eos_loss(logits, batch.mask)
    loss.backward()
    # Positive EOS slots (idx 4 for row 0, idx 6 for row 1) must have NEGATIVE gradient (pushing logit UP)
    assert logits.grad[0, 4].item() < 0.0
    assert logits.grad[1, 6].item() < 0.0
    # Valid frames must have POSITIVE gradient (pushing logit DOWN)
    assert logits.grad[0, 0].item() > 0.0
    assert logits.grad[1, 5].item() > 0.0
    # Padding beyond first invalid slot (idx 5, 6 for row 0) must have ZERO gradient
    assert logits.grad[0, 5].item() == 0.0
    assert logits.grad[0, 6].item() == 0.0


def test_lora_zero_parity_gradients_and_exact_merge():
    model = build_mini_pocket(seed=21)
    ref_fl = copy.deepcopy(model.flow_lm).eval()
    for p in ref_fl.parameters():
        p.requires_grad_(False)

    cfg = LoRAConfig(layers=(1,), rank=4, alpha=8.0)
    trainable = inject_lora(model.flow_lm, cfg)
    assert len(trainable) == 8  # 4 linears x (A, B)

    items = [
        {"latents": torch.randn(5, 8), "voice": torch.randn(4, 8), "tokens": torch.tensor([1, 2, 3]), "loc_mask": [0, 0, 1, 0, 0]},
        {"latents": torch.randn(6, 8), "voice": torch.randn(3, 8), "tokens": torch.tensor([4, 5, 6]), "loc_mask": [0, 1, 1, 0, 0, 0]},
    ]
    batch = make_e4_batch(items, torch.device("cpu"))

    # Step-0 bitwise parity
    with torch.no_grad():
        norm = (batch.latents - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        z0 = model.backbone_z(model.flow_lm, norm, batch.tokens, batch.voice, batch.voice_frames, False)
        zr = model.backbone_z(ref_fl, norm, batch.tokens, batch.voice, batch.voice_frames, False)
    assert float((z0 - zr).abs().max().item()) == 0.0

    # Gradient path verification
    loss, m = weighted_sft_and_anchor_loss(model, ref_fl, batch, target_alpha=4.0, w_anchor=1.0)
    assert m["anchor_mse"] == 0.0
    loss.backward()
    for n, p in model.flow_lm.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"missing grad for {n}"
        else:
            assert p.grad is None, f"leaked grad to frozen {n}"
    for n, p in ref_fl.named_parameters():
        assert p.grad is None and not p.requires_grad, f"reference param touched: {n}"

    # Take one optimizer step, export LoRA, test load + merge_and_unload exact equivalence
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)

    exported = export_lora_state(model.flow_lm)
    with torch.no_grad():
        z_lora = model.backbone_z(model.flow_lm, norm, batch.tokens, batch.voice, batch.voice_frames, False)

    # Reload into fresh copy and merge
    fl_copy = copy.deepcopy(ref_fl)
    inject_lora(fl_copy, cfg)
    load_lora_state(fl_copy, exported)
    merged_count = merge_and_unload_lora(fl_copy)
    assert merged_count == 4
    assert not any(isinstance(mod, LoRALinear) for mod in fl_copy.modules())
    with torch.no_grad():
        z_merged = model.backbone_z(fl_copy, norm, batch.tokens, batch.voice, batch.voice_frames, False)
    assert float((z_lora - z_merged).abs().max().item()) < 1e-5


def test_flow_dpo_loss_and_four_arm_training_step():
    model = build_mini_pocket(seed=31)
    ref_fl = copy.deepcopy(model.flow_lm).eval()
    for p in ref_fl.parameters():
        p.requires_grad_(False)
    trainable = inject_lora(model.flow_lm, LoRAConfig(layers=(0, 1), rank=4, alpha=8.0))
    opt = torch.optim.AdamW(trainable, lr=2e-3)

    win_items = [
        {"latents": torch.randn(5, 8) + 0.5, "voice": torch.randn(3, 8), "tokens": torch.tensor([2, 5, 9]),
         "loc_mask": build_localization_mask([0.1, 0.2, 1.0, 0.3, 0.1])},
        {"latents": torch.randn(6, 8) + 0.5, "voice": torch.randn(4, 8), "tokens": torch.tensor([3, 6, 8]),
         "loc_mask": build_localization_mask([0.1, 0.9, 0.4, 0.1, 0.1, 0.0])},
    ]
    lose_items = [
        {"latents": torch.randn(5, 8) - 0.5, "voice": win_items[0]["voice"], "tokens": win_items[0]["tokens"],
         "loc_mask": win_items[0]["loc_mask"]},
        {"latents": torch.randn(6, 8) - 0.5, "voice": win_items[1]["voice"], "tokens": win_items[1]["tokens"],
         "loc_mask": win_items[1]["loc_mask"]},
    ]
    win_b = make_e4_batch(win_items, torch.device("cpu"))
    lose_b = make_e4_batch(lose_items, torch.device("cpu"))

    # At step 0, policy == ref -> delta_win == 0, delta_lose == 0, margin == 0, dpo_loss == log(2)
    loss0, m0 = continuous_flow_dpo_loss(model, ref_fl, win_b, lose_b, beta=2.0)
    assert abs(m0["dpo_margin"]) < 1e-5
    assert abs(m0["dpo_loss"] - float(np.log(2.0))) < 1e-5
    assert torch.isfinite(loss0)

    # Several steps on fixed pair should increase dpo_margin > 0 cleanly
    torch.manual_seed(99)
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        loss, m = continuous_flow_dpo_loss(model, ref_fl, win_b, lose_b, beta=2.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
    assert m["dpo_margin"] > 0.0, f"expected positive DPO margin after updates, got {m}"
    assert m["anchor_mse"] >= 0.0


def test_independent_dsp_acoustic_positive_controls():
    sr = 24000
    t = np.arange(int(0.6 * sr)) / sr
    carrier_voice = 0.4 * np.sin(2 * np.pi * 180 * t) + 0.25 * np.sin(2 * np.pi * 540 * t)

    # 1. Synthetic alveolar trill (28 Hz amplitude modulation in middle 0.14 s) vs single tap (1 brief dip)
    trill = carrier_voice.copy()
    mid = (t >= 0.22) & (t <= 0.36)
    trill[mid] *= 0.55 + 0.45 * np.cos(2 * np.pi * 28.0 * (t[mid] - 0.22))

    tap = carrier_voice.copy()
    dip = (t >= 0.28) & (t <= 0.305)
    tap[dip] *= 0.25

    s_trill = trill_modulation_score(trill, sr=sr, center_s=0.29)
    s_tap = trill_modulation_score(tap, sr=sr, center_s=0.29)
    assert s_trill["score"] > s_tap["score"], f"trill {s_trill} should exceed tap {s_tap}"

    # 2. Synthetic Czech ř frication (high-frequency noise added in middle) vs plain r
    rng = np.random.default_rng(7)
    noise_hf = rng.normal(0, 0.25, size=t.size)
    # Highpass noise above 3.5 kHz
    from scipy import signal as sig
    sos_hp = sig.butter(4, 3500.0 / (0.5 * sr), btype="highpass", output="sos")
    r_caron = trill + (sig.sosfiltfilt(sos_hp, noise_hf) * mid.astype(np.float64))
    assert r_caron_frication_score(r_caron, sr=sr, center_s=0.29)["score"] > r_caron_frication_score(
        trill, sr=sr, center_s=0.29
    )["score"]

    # 3. Synthetic voiced stop vs voiceless stop
    voiced_stop = carrier_voice.copy()
    voiced_stop[mid] = 0.20 * np.sin(2 * np.pi * 140 * t[mid])
    voiceless_stop = carrier_voice.copy()
    voiceless_stop[mid] = 0.08 * sig.sosfiltfilt(sos_hp, rng.normal(0, 1.0, size=int(mid.sum())))
    assert stop_voicing_score(voiced_stop, sr=sr, center_s=0.29)["score"] > stop_voicing_score(
        voiceless_stop, sr=sr, center_s=0.29
    )["score"]

    # 4. Outer-carrier preservation separates local target edit from global perturbation
    pres_local = outer_carrier_preservation(r_caron, trill, sr=sr, target_center_s=0.29, target_half_width_s=0.10)
    global_corrupt = trill + 0.15 * rng.normal(0, 1.0, size=t.size)
    pres_global = outer_carrier_preservation(global_corrupt, trill, sr=sr, target_center_s=0.29, target_half_width_s=0.10)
    assert pres_local["outer_mel_cos"] > 0.99
    assert pres_local["locality_ratio"] > pres_global["locality_ratio"] * 2.0

    # 5. Active duration & bootstrap sanity
    dur = active_duration_metrics(trill, sr=sr)
    assert 0.55 <= dur["active_s"] <= 0.62
    boot = paired_unit_bootstrap([0.2, 0.3, 0.25, 0.35, 0.18])
    assert boot["ci_lo"] > 0.0 and boot["positive_rate"] == 1.0


def test_select_rollouts_cli_excludes_heldout_and_caps(tmp_path: Path):
    oracle_dir = tmp_path / "oracle"
    (oracle_dir / "latents").mkdir(parents=True)
    for name in ("win.pt", "lose.pt", "cap.pt", "ho.pt"):
        torch.save(
            {"latents_raw": torch.randn(5, 8), "voice_latents": torch.randn(3, 8),
             "pos_tokens": torch.tensor([1, 2]), "z_diff_norm": [0.1, 0.8, 0.2, 0.1, 0.1]},
            oracle_dir / "latents" / name,
        )
    oracle = {
        "records": [
            {"voice": "v1", "case_id": "es_perro_kore", "contrast": "es_rhotic", "language": "es", "split": "train",
             "arm": "base_pos", "gamma": 0.0, "control_mode": "none", "frames": 15, "hit_max_frames": False,
             "latent_file": "latents/lose.pt", "cue": {"score": 0.20}, "duration": {"total_s": 1.2},
             "preservation": {"outer_mel_cos": 1.0}},
            {"voice": "v1", "case_id": "es_perro_kore", "contrast": "es_rhotic", "language": "es", "split": "train",
             "arm": "ccfg_gp1d00", "gamma": 1.0, "control_mode": "none", "frames": 16, "hit_max_frames": False,
             "latent_file": "latents/win.pt", "cue": {"score": 0.65}, "duration": {"total_s": 1.25},
             "preservation": {"outer_mel_cos": 0.96}},
            {"voice": "v1", "case_id": "es_perro_kore", "contrast": "es_rhotic", "language": "es", "split": "train",
             "arm": "ccfg_gp1d50", "gamma": 1.5, "control_mode": "none", "frames": 375, "hit_max_frames": True,
             "latent_file": "latents/cap.pt", "cue": {"score": 0.99}, "duration": {"total_s": 30.0},
             "preservation": {"outer_mel_cos": 0.99}},
            {"voice": "v1", "case_id": "es_koro_lento_ho", "contrast": "es_rhotic", "language": "es", "split": "heldout",
             "arm": "ccfg_gp1d00", "gamma": 1.0, "control_mode": "none", "frames": 15, "hit_max_frames": False,
             "latent_file": "latents/ho.pt", "cue": {"score": 0.90}, "duration": {"total_s": 1.2},
             "preservation": {"outer_mel_cos": 0.98}},
        ]
    }
    oracle_json = oracle_dir / "results.json"
    oracle_json.write_text(json.dumps(oracle), encoding="utf-8")
    out_dir = tmp_path / "sel"
    proc = subprocess.run(
        [sys.executable, str(PKG_ROOT / "bin/select_rollouts.py"),
         "--oracle-results", str(oracle_json), "--out", str(out_dir)],
        capture_output=True, text=True, check=True,
    )
    summary = json.loads((out_dir / "selection_summary.json").read_text(encoding="utf-8"))
    assert summary["selected_pairs"] == 1
    assert summary["audit"]["rejected_capped"] == 1
    pair = json.loads((out_dir / "selected_pairs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert pair["win_arm"] == "ccfg_gp1d00"  # capped gamma=1.5 was rejected despite higher score!
    assert pair["case_id"] == "es_perro_kore"  # heldout was excluded!
