"""completion_calib.py: the pure parts (rules per control, the frame of a phone in a state path)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("completion_calib", ROOT / "experiments" / "r9" / "next" / "completion_calib.py")
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)


def test_rules_are_read_per_control_on_measured_items_only():
    r = lambda c, k, pm, st="MEASURED": {"control": c, "status": st, "k_hat": k, "L": 10, "p_missing_ge_m": pm}   # noqa: E731
    s = C.summarise([r("complete", 10, 0.01), r("complete", 9, 0.2), r("complete", 3, 0.9, "ABSTAINED"), r("cut_30", 7, 0.99), r("wrong_final", 9, 0.1)])
    assert s["complete"] == {"items": 3, "measured": 2, "exact": 0.5, "tolerant": 1.0, "coverage": 1.0}
    assert s["cut_30"]["tolerant"] == 0.0 and s["cut_30"]["coverage"] == 0.0 and s["wrong_final"]["exact"] == 0.0 and s["wrong_final"]["tolerant"] == 1.0
    assert s["cut_last"] == {"items": 0, "measured": 0, "exact": None, "tolerant": None, "coverage": None}


def test_the_frame_of_a_phone_is_its_first_frame_in_the_path():
    assert C.phone_frame([-1, 0, 0, -1, 1, 2, 2], 1) == 4 and C.phone_frame([-1, 0], 3) is None
