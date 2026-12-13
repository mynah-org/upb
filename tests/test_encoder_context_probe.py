"""experiments/r9/next/encoder_context_probe.py: the tensor helpers (torch; run on a worker's CPU)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("encoder_context_probe", REPO / "experiments/r9/next/encoder_context_probe.py")
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)


def world(shift_scale=3.0, leak=0.0, n=40, d=12, seed=0):
    """Four bases as well-separated centres; a marked token = its base + one shared modifier direction (+ a leak
    towards another base's centre, to model a modifier that destroys the base)."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(4, d, generator=g) * 4
    mod = torch.randn(d, generator=g); mod = mod / mod.norm() * shift_scale
    X, base, mk, sent = [], [], [], []
    for b in range(4):
        for i in range(n):
            X.append(centres[b] + 0.3 * torch.randn(d, generator=g)); base.append(f"b{b}"); mk.append(False); sent.append(i)
        for i in range(n // 2):
            X.append(centres[b] + mod + leak * (centres[(b + 1) % 4] - centres[b]) + 0.3 * torch.randn(d, generator=g)); base.append(f"b{b}"); mk.append(True); sent.append(i)
    return torch.stack(X), base, mk, sent


def test_ridge_reads_separated_classes_and_projection_removes_exactly_one_direction():
    X, base, mk, sent = world()
    y = torch.tensor([int(b[1]) for b in base])
    model = cp.ridge_fit(X, y, 4)
    assert float((cp.ridge_predict(model, X) == y).double().mean()) > 0.9
    u = torch.zeros(12); u[3] = 2.0
    P = cp.project_out(X, u)
    assert float(P[:, 3].abs().max()) < 1e-9 and torch.allclose(P[:, :3], X[:, :3].double())


def test_a_shared_modifier_direction_keeps_the_base_recoverable_whatever_its_size():
    """The point of the probe: a large shared shift lowers every cosine to the base and leaves the base separable."""
    for scale in (1.0, 6.0, 20.0):
        X, base, mk, sent = world(shift_scale=scale)
        r, _, _ = cp.analyse(X, base, mk, sent)
        assert r["plain_cv"] > 0.95
        for seg, e in r["base_recovered"].items():
            assert e["projected"] > 0.9, (scale, seg, e)                        # with the shared direction removed: always
            assert r["parallelogram"][seg]["error"] < 0.6 / scale + 0.05 and r["parallelogram"][seg]["cos"] > 0.85     # the error is noise over the shift's size


def test_a_modifier_that_moves_the_token_towards_another_base_is_seen_as_a_loss_of_the_base():
    X, base, mk, sent = world(leak=0.9)
    r, _, _ = cp.analyse(X, base, mk, sent)
    for seg, e in r["base_recovered"].items():
        assert e["projected"] < 0.3 and e["main_other"] is not None, (seg, e)


def test_the_direction_never_uses_the_segment_it_is_applied_to():
    X, base, mk, sent = world()
    reps = {}
    for i in range(len(base)):
        reps.setdefault((base[i], mk[i]), []).append(i)
    reps = {k: X[v] for k, v in reps.items()}
    d_all = cp.direction(reps, ["b0", "b1", "b2", "b3"], "none")
    d_wo = cp.direction(reps, ["b0", "b1", "b2", "b3"], "b0")
    own0 = reps[("b0", True)].double().mean(0) - reps[("b0", False)].double().mean(0)
    assert torch.allclose(d_all * 4 - own0, d_wo * 3, atol=1e-9) and cp.direction(reps, ["b0"], "b0") is None


def test_a_rare_base_is_read_as_well_as_a_frequent_one():
    """The defect of the first version: with class frequencies in the reader, a base with few plain tokens was never
    read, also for a marked token that sits on it. Equal priors: the rare base is read."""
    g = torch.Generator().manual_seed(1)
    centres = torch.randn(3, 10, generator=g) * 4
    X, base, mk, sent = [], [], [], []
    for b, n in ((0, 600), (1, 600), (2, 20)):                          # b2 is rare
        for i in range(n):
            X.append(centres[b] + 0.3 * torch.randn(10, generator=g)); base.append(f"b{b}"); mk.append(False); sent.append(i)
    for b in range(3):
        for i in range(30):
            X.append(centres[b] + 0.3 * torch.randn(10, generator=g)); base.append(f"b{b}"); mk.append(True); sent.append(i)   # marked = on its base (strength 0)
    r, _, _ = cp.analyse(torch.stack(X), base, mk, sent)
    for seg in ("b0ˤ", "b2ˤ"):
        assert r["base_recovered"][seg]["raw"] > 0.95 and r["base_recovered"][seg]["plain_cv_of_base"] > 0.9, (seg, r["base_recovered"][seg])
    assert r["base_recovered"]["b2ˤ"]["plain_tokens_of_base"] == 20
