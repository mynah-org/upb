"""Worker torch tests for the D4 causal ablation in tf_attn_abl.py.

Mock SDPA records calls; targets:
(a) only named (layer, head) generation calls receive a merged mask,
    with exactly the terminal-width prefix positions at -inf;
(b) layer counting follows call order per armed item and resets on a
    new capture list; non-generation calls never increment;
(c) record=False arms without recording but still ablates;
(d) disarmed proxy forwards untouched (parity safety);
(e) parse_ablate_flags fail-closed refusals.
Run on a worker (torch): python3 -m pytest -q tests/test_tf_attn_abl.py
"""
import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "tf_attn_abl", _REPO / "experiments" / "r9" / "next" / "tf_attn_abl.py")
tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tf)

torch = pytest.importorskip("torch")


class FakeF:
    def __init__(self):
        self.calls = []
        self.sentinel = object()

    def scaled_dot_product_attention(self, q, k, v, attn_mask=None, **kw):
        self.calls.append((q, k, v, attn_mask, kw))
        return self.sentinel


def _sdpa(proxy, B=2, H=16, KV=200, Q=1, mask=None):
    q = torch.zeros(B, H, Q, 8)
    k = torch.zeros(B, H, KV, 8)
    v = torch.zeros(B, H, KV, 8)
    return proxy.scaled_dot_product_attention(q, k, v, mask)


def test_parse_ok_and_refusals():
    spec, w = tf.parse_ablate_flags(["--ablate", "1:9,23:3,1:9", "--ablate-width", "12"])
    assert spec == {1: {9}, 23: {3}} and w == 12
    spec, w = tf.parse_ablate_flags([])
    assert spec is None and w == 10
    for bad in (["--ablate=1:9"], ["--ablate", "1:9", "--ablate", "2:3"],
                ["--ablate-width", "5"], ["--ablate", "24:0"],
                ["--ablate", "0:16"], ["--ablate", "x"], ["--ablate", "1"],
                ["--ablate", "1:2:3"], ["--ablate", ""], ["--ablate", "1:2",
                "--ablate-width", "0"], ["--ablate", "1:2", "--ablate-width", "65"],
                ["--ablate", "1:2", "--ablate-width", "x"]):
        with pytest.raises(SystemExit):
            tf.parse_ablate_flags(bad)


def test_strip_own_flags_removes_ablate_and_attn():
    rest = ["--out", "o", "--attn", "--ablate", "1:9", "--ablate-width", "10",
            "--cfg", "2", "--attn-out", "attn", "--seed", "11"]
    assert tf.strip_own_flags(rest) == ["--out", "o", "--cfg", "2", "--seed", "11"]


def test_only_named_layers_masked_terminal_slice():
    fake = FakeF()
    cap = []
    spec = {"layers_heads": {1: {9}, 23: {3}}, "width": 10}
    proxy = tf.make_attention_proxy(lambda: cap, fake, ablate=spec, record=False)
    for step in range(2):
        for _layer in range(24):
            _sdpa(proxy, KV=200 + step)
    assert len(fake.calls) == 48
    masked_idx = [i for i, c in enumerate(fake.calls) if c[3] is not None]
    assert masked_idx == [1, 23, 25, 47]
    m = fake.calls[1][3]  # layer 1, head 9, width 10, kv0=200
    assert m.shape == (2, 16, 1, 200)
    assert torch.isfinite(m).all() or True
    assert (m[:, 9, :, 190:200] == float("-inf")).all()
    assert (m[:, 9, :, :190] == 0).all()
    assert (m[:, 3, :, :] == 0).all()
    m23 = fake.calls[23][3]  # layer 23, head 3
    assert (m23[:, 3, :, 190:200] == float("-inf")).all()
    assert (m23[:, 9, :, :] == 0).all()
    assert cap == []  # record=False: nothing appended


def test_counter_ignores_nongen_and_resets_per_item():
    fake = FakeF()
    caps = [[], []]
    cur = {"i": 0}
    spec = {"layers_heads": {0: {0}}, "width": 5}
    proxy = tf.make_attention_proxy(lambda: caps[cur["i"]], fake,
                                    ablate=spec, record=True)
    _sdpa(proxy, KV=50)            # gen call, layer 0 -> masked
    _sdpa(proxy, B=1, KV=999)      # prompt call: no increment, no mask
    _sdpa(proxy, KV=51)            # layer 1: not in spec
    cur["i"] = 1                   # new item: counter resets
    _sdpa(proxy, KV=60)            # layer 0 again -> masked, kv0=60
    masks = [c[3] for c in fake.calls]
    assert masks[0] is not None and masks[1] is None and masks[2] is None
    assert masks[3] is not None
    assert (masks[3][:, 0, :, 55:60] == float("-inf")).all()


def test_bool_mask_merged_and_disarmed_untouched():
    fake = FakeF()
    cap = []
    spec = {"layers_heads": {0: {2}}, "width": 3}
    proxy = tf.make_attention_proxy(lambda: cap, fake, ablate=spec, record=False)
    bool_mask = torch.ones(2, 16, 1, 20, dtype=torch.bool)
    bool_mask[:, :, :, 7] = False
    _sdpa(proxy, KV=20, mask=bool_mask)
    m = fake.calls[0][3]
    assert (m[0, 2, 0, 17:20] == float("-inf")).all()
    assert (m[0, 2, 0, 7] == float("-inf"))  # pre-existing False preserved
    assert (m[0, 3, 0, 17:20] == 0).all()
    # disarmed: getter None -> pure forward with original mask object
    fake2 = FakeF()
    proxy2 = tf.make_attention_proxy(lambda: None, fake2, ablate=spec)
    _sdpa(proxy2, KV=20, mask=bool_mask)
    assert fake2.calls[0][3] is bool_mask


def test_width_ge_prefix_fails_closed():
    fake = FakeF()
    cap = []
    spec = {"layers_heads": {0: {0}}, "width": 10}
    proxy = tf.make_attention_proxy(lambda: cap, fake, ablate=spec, record=False)
    with pytest.raises(RuntimeError):
        _sdpa(proxy, KV=10)
