"""experiments/nc1/paired_weights.py: paired discordance of two generations of the same items."""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paired_weights", REPO / "experiments/nc1/paired_weights.py")
pw = importlib.util.module_from_spec(spec); spec.loader.exec_module(pw)


def tok(f, j, sym, score=None, decode="z", op="match", pair="zˤ|z"):
    return {"filename": f, "j": j, "sym": sym, "scores": ({pair: score} if score is not None else {}), "decode_op": op, "decode_symbol": decode}


@pytest.mark.parametrize("b,c,p", [(0, 0, 1.0), (1, 0, 1.0), (5, 0, 0.0625), (8, 0, 0.0078125), (10, 2, 0.03857421875), (3, 3, 1.0), (0, 8, 0.0078125)])
def test_exact_mcnemar_against_hand_values(b, c, p):
    assert pw._mcnemar_local(b, c) == pytest.approx(p) and pw.mcnemar_exact(b, c) == pytest.approx(p)


def test_local_copy_equals_stit_when_stit_is_importable():
    rec = pytest.importorskip("stit.recurrence")
    for b in range(0, 14):
        for c in range(0, 14):
            assert pw._mcnemar_local(b, c) == pytest.approx(rec.mcnemar_exact(b, c))


def test_outcomes_follow_the_joint_table_definitions():
    rows = [tok("a", 0, "zˤ", 2.0, "z"),             # marked and decoded as the identity: joint
            tok("a", 3, "zˤ", 2.0, "s"),             # marked, wrong consonant: not joint
            tok("a", 5, "zˤː", -1.0, "z"),           # long: read as the same segment; not marked
            tok("a", 7, "zˤ", None, "z"),            # no probe score: not a joint token
            tok("a", 9, "zˤ", 2.0, None, op=None),   # not decoded: not read at all
            tok("b", 1, "z", 0.5, "z"),              # twin: false alarm, kept
            tok("b", 2, "z", None, "ʒ"),             # twin without a score: kept is still read
            tok("b", 4, "z", -3.0, None, op="del")]  # deleted twin: not kept
    o = pw.outcomes(rows, "zˤ", "z", "z")
    assert o[("a", 0, "zˤ")] == {"joint": True} and o[("a", 3, "zˤ")] == {"joint": False} and o[("a", 5, "zˤ")] == {"joint": False}
    assert ("a", 7, "zˤ") not in o and ("a", 9, "zˤ") not in o
    assert o[("b", 1, "z")] == {"twin_kept": True, "twin_marked": True} and o[("b", 2, "z")] == {"twin_kept": False}
    assert o[("b", 4, "z")] == {"twin_kept": False, "twin_marked": False}


def test_pairing_counts_discordance_and_unpaired_tokens():
    first = [tok("a", i, "zˤ", 2.0, "z") for i in range(10)] + [tok("only1", 0, "zˤ", 2.0, "z")]
    second = [tok("a", i, "zˤ", 2.0 if i >= 8 else -1.0, "z") for i in range(10)] + [tok("only2", 0, "zˤ", 2.0, "z"), tok("only3", 0, "zˤ", 2.0, "z")]
    r = pw.compare(pw.outcomes(first, "zˤ", "z", "z"), pw.outcomes(second, "zˤ", "z", "z"))["joint"]
    assert (r["paired"], r["first"], r["second"], r["first_only"], r["second_only"]) == (10, 10, 2, 8, 0)
    assert r["p"] == pytest.approx(0.0078125) and (r["unpaired_first"], r["unpaired_second"]) == (1, 2)


def test_the_same_marginal_counts_can_hide_or_show_discordance():
    # 5 of 10 on both sides: identical items -> no discordance; disjoint items -> 5 / 5
    a = [tok("a", i, "zˤ", 1.0 if i < 5 else -1.0, "z") for i in range(10)]
    b = [tok("a", i, "zˤ", 1.0 if i >= 5 else -1.0, "z") for i in range(10)]
    same = pw.compare(pw.outcomes(a, "zˤ", "z", "z"), pw.outcomes(a, "zˤ", "z", "z"))["joint"]
    diff = pw.compare(pw.outcomes(a, "zˤ", "z", "z"), pw.outcomes(b, "zˤ", "z", "z"))["joint"]
    assert (same["first_only"], same["second_only"]) == (0, 0) and (diff["first_only"], diff["second_only"]) == (5, 5) and diff["p"] == 1.0


def test_command_line_writes_per_arm_and_pooled_results_and_refuses_to_overwrite(tmp_path, capsys):
    def write(name, rows):
        p = tmp_path / name; p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); return str(p)
    raw = write("raw.jsonl", [tok("a", i, "zˤ", 2.0, "z") for i in range(6)] + [tok("t", i, "z", -1.0, "z") for i in range(4)])
    ema = write("ema.jsonl", [tok("a", i, "zˤ", -2.0, "z") for i in range(6)] + [tok("t", i, "z", -1.0, "z") for i in range(4)])
    out = tmp_path / "o.json"
    assert pw.main([str(out), "zˤ|z", f"X={raw}:{ema}", f"Y={raw}:{ema}"]) == 0
    d = json.loads(out.read_text())
    assert d["arms"]["X"]["zˤ|z"]["joint"]["first_only"] == 6 and d["arms"]["X"]["zˤ|z"]["twin_kept"]["first"] == 4
    ac = d["across_arms"]["zˤ|z"]["joint"]
    assert (ac["pooled_first_only"], ac["pooled_second_only"], ac["arms_second_lower"]) == (12, 0, 2) and ac["pooled_p"] == pytest.approx(2 / 2 ** 12)
    assert pw.main([str(out), "zˤ|z", f"X={raw}:{ema}"]) == 6
