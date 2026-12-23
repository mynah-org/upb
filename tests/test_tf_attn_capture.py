"""Pure CPU tests for the D4 attention capture in experiments/r9/next/tf_attn.py.

No model, checkpoint or GPU: a mock SDPA function records its calls
and returns a sentinel; the mock attention namespace is a plain
object. Mutation targets:
(a) the proxy altering SDPA inputs/output (must forward identical
    args and return the identical object);
(b) captured weights differing from a hand-computed masked
    softmax(q.k/sqrt(d)) over the NEWEST query, per head;
(c) a disarmed capture recording anything (parity probe safety);
(d) an unexpected SDPA shape being silently accepted while armed.
"""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "tf_attn", _REPO / "experiments" / "r9" / "next" / "tf_attn.py")
tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tf)

torch = pytest.importorskip("torch")


class FakeF:
    """Mock torch.nn.functional-like namespace recording every call."""

    def __init__(self):
        self.calls = []
        self.sentinel = object()
        self.linear = object()  # any other attribute must forward unchanged

    def scaled_dot_product_attention(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.sentinel


def _t(shape, fill=0.0):
    return torch.full(shape, fill, dtype=torch.float32)


# --- (a) forwarding ----------------------------------------------------------

def test_proxy_forwards_identical_args_and_returns_identical_output():
    real = FakeF()
    cap = []
    proxy = tf.make_attention_proxy(lambda: cap, real)
    q, k, v = _t((1, 2, 3, 4), 0.1), _t((1, 2, 5, 4), 0.2), _t((1, 2, 5, 4), 0.3)
    mask = torch.ones(1, 2, 3, 5, dtype=torch.bool)
    out = proxy.scaled_dot_product_attention(q, k, v, mask, dropout_p=0.0,
                                             scale=2.0)
    assert out is real.sentinel
    (args, kwargs), = real.calls
    assert args[0] is q and args[1] is k and args[2] is v and args[3] is mask
    assert kwargs == {"dropout_p": 0.0, "scale": 2.0}
    assert len(cap) == 1  # armed: exactly one full per-head entry appended


def test_proxy_forwards_other_namespace_attributes():
    real = FakeF()
    proxy = tf.make_attention_proxy(lambda: None, real)
    assert proxy.linear is real.linear


def test_install_wraps_mock_attention_module():
    real = FakeF()
    att_mod = SimpleNamespace(F=real)
    cap_holder = {"cap": None}
    tf.install_attention_capture(att_mod, lambda: cap_holder["cap"])
    q, k, v = _t((1, 1, 1, 2)), _t((1, 1, 2, 2)), _t((1, 1, 2, 2))
    assert att_mod.F.scaled_dot_product_attention(q, k, v) is real.sentinel
    assert att_mod.F.linear is real.linear


# --- (b) hand-computed masked softmax, newest query, per head ---------------

def _hand_weights(q_new, k_heads, mask_new):
    """softmax(q.k/sqrt(d)) per head, False mask -> weight 0 (pure python)."""
    d = len(q_new[0])
    out = []
    for h, k_head in enumerate(k_heads):
        scores = [sum(a * b for a, b in zip(q_new[h], row)) / math.sqrt(d)
                  for row in k_head]
        live = [s if m else None for s, m in zip(scores, mask_new[h])]
        peak = max(s for s in live if s is not None)
        exps = [math.exp(s - peak) if s is not None else 0.0 for s in live]
        total = sum(exps)
        out.append([e / total for e in exps])
    return out


def _assert_close(got, expected):
    assert len(got) == len(expected)
    for g_row, e_row in zip(got, expected):
        assert g_row == pytest.approx(e_row, abs=1e-6)


def test_captured_weights_equal_hand_masked_softmax_newest_query():
    # heads=2, q_len=2 (row 0 is garbage on purpose), kv=3, d=2
    q_new = [[1.0, 0.0], [0.0, 1.0]]
    k_heads = [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
               [[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]]]
    mask_new = [[True, True, False], [True, True, True]]
    # q shape [batch=1, heads=2, q_len=2, d=2]; row 0 garbage, row 1 newest
    q = torch.tensor([[[[9.0, 9.0], q_new[0]],
                       [[9.0, 9.0], q_new[1]]]])
    k = torch.tensor([[k_heads[0], k_heads[1]]])
    v = _t((1, 2, 3, 2))
    mask = torch.ones(1, 2, 2, 3, dtype=torch.bool)
    mask[0, 0, -1] = torch.tensor(mask_new[0])
    mask[0, 1, -1] = torch.tensor(mask_new[1])
    cap = []
    proxy = tf.make_attention_proxy(lambda: cap, FakeF())
    proxy.scaled_dot_product_attention(q, k, v, mask)
    got = cap[0]
    expected = _hand_weights(q_new, k_heads, mask_new)
    assert got.shape == (1, 2, 3)  # [batch, heads, kv], full (not head-mean)
    _assert_close(got[0].tolist(), expected)
    assert got[0, 0, 2].item() == 0.0  # masked position carries no weight


def test_captured_weights_additive_float_mask():
    q_new = [[1.0, 0.0]]
    k_heads = [[[1.0, 0.0], [0.0, 1.0]]]
    add = [[0.0, -100.0]]  # effectively masks position 1
    q = torch.tensor([[q_new[0]]])[:, None]          # [1,1,1,2] newest only
    k = torch.tensor([[k_heads[0]]])                 # [1,1,2,2]
    v = _t((1, 1, 2, 2))
    mask = torch.tensor([[add[0]]])[:, None]         # [1,1,1,2]
    cap = []
    proxy = tf.make_attention_proxy(lambda: cap, FakeF())
    proxy.scaled_dot_product_attention(q, k, v, mask)
    expected = _hand_weights(q_new, k_heads, [[True, False]])
    _assert_close(cap[0][0].tolist(), expected)


def test_captured_weights_no_mask():
    q = _t((1, 1, 4, 2))
    q[0, 0, -1] = torch.tensor([1.0, 1.0])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    v = _t((1, 1, 2, 2))
    cap = []
    proxy = tf.make_attention_proxy(lambda: cap, FakeF())
    proxy.scaled_dot_product_attention(q, k, v)
    expected = _hand_weights([[1.0, 1.0]], [[[1.0, 0.0], [0.0, 1.0]]],
                             [[True, True]])
    _assert_close(cap[0][0].tolist(), expected)


def test_capture_batch2_cfg_rows_both_recorded():
    # Production CFG calls arrive batch=2 (conditional + unconditional).
    # Both rows must be captured independently, newest query per row.
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]],
                      [[[1.0, 0.0], [0.0, 1.0]]]])            # [2,1,2,2]
    v = _t((2, 1, 2, 2))
    q = torch.zeros(2, 1, 3, 2)
    q[0, 0, -1] = torch.tensor([1.0, 0.0])                    # row0 -> [e,1]/(e+1)
    q[1, 0, -1] = torch.tensor([0.0, 1.0])                    # row1 -> [1,e]/(e+1)
    cap = []
    proxy = tf.make_attention_proxy(lambda: cap, FakeF())
    proxy.scaled_dot_product_attention(q, k, v)
    e = math.exp(1 / math.sqrt(2))  # scores are q.k/sqrt(d), d=2
    assert cap[0].shape == (2, 1, 2)
    _assert_close(cap[0][0].tolist(), [[e / (e + 1), 1 / (e + 1)]])
    _assert_close(cap[0][1].tolist(), [[1 / (e + 1), e / (e + 1)]])


# --- (c) disarmed capture -----------------------------------------------------

def test_disarmed_capture_records_nothing_and_forwards():
    real = FakeF()
    cap = []
    armed = {"on": False}
    proxy = tf.make_attention_proxy(lambda: cap if armed["on"] else None, real)
    q, k, v = _t((1, 2, 3, 4)), _t((1, 2, 5, 4)), _t((1, 2, 5, 4))
    assert proxy.scaled_dot_product_attention(q, k, v) is real.sentinel
    assert cap == []
    armed["on"] = True
    proxy.scaled_dot_product_attention(q, k, v)
    assert len(cap) == 1
    armed["on"] = False
    proxy.scaled_dot_product_attention(q, k, v)
    assert len(cap) == 1  # disarming again stops recording at once


# --- (d) shape guard -----------------------------------------------------------

@pytest.mark.parametrize("qshape,kshape,vshape", [
    ((2, 4), (1, 2, 5, 4), (1, 2, 5, 4)),        # q ndim 3
    ((1, 2, 3, 4), (2, 5, 4), (1, 2, 5, 4)),     # k ndim 3
    ((1, 2, 3, 4), (1, 2, 5, 4), (5, 4)),        # v ndim 2
    ((2, 2, 3, 4), (1, 2, 5, 4), (1, 2, 5, 4)),  # q batch 2
    ((1, 2, 3, 4), (2, 2, 5, 4), (2, 2, 5, 4)),  # k/v batch 2
])
def test_shape_guard_raises_while_armed(qshape, kshape, vshape):
    real = FakeF()
    proxy = tf.make_attention_proxy(lambda: [], real)
    with pytest.raises(RuntimeError, match="unexpected SDPA"):
        proxy.scaled_dot_product_attention(
            _t(qshape), _t(kshape), _t(vshape))
    assert real.calls == []  # fail closed before the real call


def test_shape_guard_not_applied_while_disarmed():
    # parity-probe discipline: a disarmed proxy is a pure forward,
    # whatever the shapes (the real SDPA owns any complaint).
    real = FakeF()
    proxy = tf.make_attention_proxy(lambda: None, real)
    q, k, v = _t((2, 2, 3, 4)), _t((2, 2, 5, 4)), _t((2, 2, 5, 4))
    assert proxy.scaled_dot_product_attention(q, k, v) is real.sentinel


# --- flag parsing --------------------------------------------------------------

def test_parse_attn_flags_defaults_off():
    assert tf.parse_attn_flags(["--cfg", "2"]) == (False, "attn")
    assert tf.parse_attn_flags(["--attn"]) == (True, "attn")
    assert tf.parse_attn_flags(
        ["--attn", "--attn-out", "heads"]) == (True, "heads")
    assert tf.parse_attn_flags(
        ["--attn", "--attn-out", "/tmp/run/attn"]) == (True, "/tmp/run/attn")


@pytest.mark.parametrize("rest", [
    ["--attn=1"],
    ["--attn-out=attn"],
    ["--attn", "--attn"],
    ["--attn", "--attn-out", "a", "--attn-out", "b"],
    ["--attn-out", "attn"],                 # out without the gate
    ["--attn", "--attn-out", "../escape"],
    ["--attn", "--attn-out", ""],
    ["--attn", "--attn-out"],               # missing value
])
def test_parse_attn_flags_refusals(rest):
    with pytest.raises(SystemExit):
        tf.parse_attn_flags(rest)


# --- torch-free import (subprocess: blocked torch cannot pollute) -------------

def test_module_imports_and_disarmed_forwards_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('tf_attn', "
        f"{str(_REPO / 'experiments' / 'r9' / 'next' / 'tf_attn.py')!r})\n"
        "tf = importlib.util.module_from_spec(spec); spec.loader.exec_module(tf)\n"
        "assert tf.parse_attn_flags(['--attn']) == (True, 'attn')\n"
        "class Fake:\n"
        "    def scaled_dot_product_attention(self, *a, **k): return 'REAL'\n"
        "proxy = tf.make_attention_proxy(lambda: None, Fake())\n"
        "assert proxy.scaled_dot_product_attention(object(), object(), object()) == 'REAL'\n"
        "print('TORCH_FREE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=_REPO,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "TORCH_FREE_OK" in proc.stdout
