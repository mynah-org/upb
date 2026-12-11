"""identity_summary.py: counts of what the recogniser decodes at the probed position (pure)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("identity_summary", ROOT / "experiments" / "r9" / "next" / "identity_summary.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def test_marked_tokens_are_split_by_what_is_decoded_and_by_the_probe():
    t = lambda op, sym, score, s="zˤ": {"sym": s, "decode_op": op, "decode_symbol": sym, "scores": {"zˤ|z": score}}   # noqa: E731
    rows = [t("match", "z", 2.0), t("match", "z", -1.0), t("sub", "s", 3.0), t("del", None, 1.0), {"sym": "zˤː", "decode_op": None, "scores": {}}, t("match", "z", -2.0, "z")]
    r = S.summarise(rows, "zˤ", "z", "zˤ|z")
    assert r["tokens"] == 5 and r["read"] == 4 and r["decoded_as_base"] == 2 and r["share_decoded_as_base"] == 0.5
    assert r["other_decodings"] == {"s": 1, "deleted": 1}
    assert r["probe_by_decoding"] == {"marked_base": 1, "plain_base": 1, "marked_other": 2} and r["marked_and_base_over_all_tokens"] == 0.2
    assert S.summarise(rows, "z", "z", "zˤ|z")["tokens"] == 1
