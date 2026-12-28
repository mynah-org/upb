"""Synthetic fidelity test for tf_freecap.make_attention_proxy (gate iii core).

Proves captured rows equal a manual softmax(q_last K^T/sqrt(d) [+mask])
computation and that the proxy returns the real SDPA output unchanged,
for decode + prefill shapes, bool/additive masks, and GQA head counts.
Run: python3 -m pytest -q reviews/20261229_night/stage0/test_attn_proxy_fidelity.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/r9/next"))
import tf_freecap  # noqa: E402


def manual_row(q, k, mask):
    # q [B,H,Q,D], k [B,Hk,KV,D] -> softmax over last query row, GQA-expanded
    B, H, Q, D = q.shape
    Hk, KV = k.shape[1], k.shape[2]
    rep = H // Hk
    ke = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    s = (q[:, :, -1:].float() @ ke.float().transpose(-1, -2)) / (D ** 0.5)
    if mask is not None:
        m = mask
        if m.ndim == 4:
            m = m[:, :, -1:]
        elif m.ndim == 3:
            m = m[:, -1:]
        elif m.ndim == 2:
            m = m[-1:]
        if m.dtype == torch.bool:
            s = s.masked_fill(~m, float("-inf"))
        else:
            s = s + m.float()
    return s.softmax(-1)[:, :, 0, :]


@pytest.mark.parametrize("qlen,heads,kheads,mask_kind", [
    (1, 16, 16, None), (1, 16, 16, "bool4"), (1, 16, 8, "add4"),
    (200, 16, 16, "bool4"), (7, 16, 8, None),
])
def test_proxy_capture_matches_manual_and_output_unchanged(qlen, heads, kheads, mask_kind):
    torch.manual_seed(0)
    B, D, KV = 2, 64, 37
    q = torch.randn(B, heads, qlen, D)
    k = torch.randn(B, kheads, KV, D)
    v = torch.randn(B, kheads, KV, D)
    mask = None
    if mask_kind == "bool4":
        mask = torch.rand(B, 1, qlen, KV) > 0.3
        mask[..., 0] = True
    elif mask_kind == "add4":
        mask = torch.randn(B, 1, qlen, KV) * 0.1
    cap = []
    proxy = tf_freecap.make_attention_proxy(lambda: cap, torch.nn.functional)
    kw = {"enable_gqa": True} if kheads != heads else {}
    out = proxy.scaled_dot_product_attention(q, k, v, attn_mask=mask, **kw)
    real = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, **kw)
    assert torch.equal(out, real)  # pure forward, bit-identical
    assert len(cap) == 1
    got = cap[0].numpy()
    exp = manual_row(q, k, mask).numpy()
    assert got.shape == exp.shape == (B, heads, KV)
    np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-6)


def test_disarmed_is_pure_forward():
    torch.manual_seed(1)
    q = torch.randn(1, 8, 1, 32); k = torch.randn(1, 8, 5, 32); v = torch.randn(1, 8, 5, 32)
    proxy = tf_freecap.make_attention_proxy(lambda: None, torch.nn.functional)
    out = proxy.scaled_dot_product_attention(q, k, v)
    real = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.equal(out, real)
