"""upbn/resume_checks.finite_state_problem (needs torch: run on a worker, not on the development machine)."""
import pytest

torch = pytest.importorskip("torch")
from upbn import resume_checks as rc  # noqa: E402


def test_finite_state_problem_detects_nan_parameter():
    ok = [("w", torch.ones(3)), ("idx", torch.tensor([1, 2]))]
    assert rc.finite_state_problem(ok, {"w": torch.zeros(3)}, 10) is None and rc.finite_state_problem(ok, None, 10) is None
    msg = rc.finite_state_problem([("w", torch.tensor([1.0, float("nan")]))], None, 10)
    assert msg and "parameter" in msg and "step 10" in msg and "w" in msg
    msg = rc.finite_state_problem(ok, {"e": torch.tensor([float("inf")])}, 11)
    assert msg and "EMA" in msg and "not saving" in msg
