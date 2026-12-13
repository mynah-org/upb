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
    assert o[("a", 0, "zˤ")] == {"identity": True, "marked": True, "joint": True}
    assert o[("a", 3, "zˤ")] == {"identity": False, "marked": True, "joint": False}
    assert o[("a", 5, "zˤ")] == {"identity": True, "marked": False, "joint": False}
    assert o[("a", 7, "zˤ")] == {"identity": True} and ("a", 9, "zˤ") not in o     # no score: the decode is still read; not decoded: not read
    assert o[("b", 1, "z")] == {"twin_kept": True, "twin_marked": True} and o[("b", 2, "z")] == {"twin_kept": False}
    assert o[("b", 4, "z")] == {"twin_kept": False, "twin_marked": False}


def test_counts_equal_the_joint_table_on_the_same_rows_also_for_a_three_part_contrast():
    jt_spec = importlib.util.spec_from_file_location("joint_table", REPO / "experiments/r9/next/joint_table.py")
    jt = importlib.util.module_from_spec(jt_spec); jt_spec.loader.exec_module(jt)
    rows = [tok("a", 0, "q", 1.0, "q", pair="q|k"), tok("a", 1, "q", 1.0, "k", pair="q|k"), tok("a", 2, "q", -1.0, "q", pair="q|k"), tok("a", 3, "qː", 2.0, "q", pair="q|k"),
            tok("a", 4, "q", 2.0, None, op="del", pair="q|k"), tok("a", 5, "q", None, "q", pair="q|k"), tok("a", 6, "q", 3.0, None, op=None, pair="q|k"),
            tok("b", 0, "k", 1.0, "k", pair="q|k"), tok("b", 1, "k", -1.0, "ɡ", pair="q|k"), tok("b", 2, "k", None, "k", pair="q|k"), tok("b", 3, "x", 1.0, "x", pair="q|k")]
    t = jt.read(rows, "q", "k", "q")
    r = pw.compare(pw.outcomes(rows, "q", "k", "q"), pw.outcomes(rows, "q", "k", "q"))
    assert (r["joint"]["first"], r["joint"]["paired"]) == (t["marked_and_identity"], t["target_scored"]) == (2, 5)
    assert (r["marked"]["first"], r["identity"]["first"], r["identity"]["paired"]) == (t["marked"], t["decoded_identity"], t["target_read"]) == (4, 4, 6)
    assert (r["twin_marked"]["first"], r["twin_marked"]["paired"]) == (t["twin_marked"], t["twin_scored"]) == (1, 2)
    assert (r["twin_kept"]["first"], r["twin_kept"]["paired"]) == (t["twin_decoded_twin"], t["twin_read"]) == (2, 3)


def test_a_token_twice_or_without_a_position_is_an_error():
    with pytest.raises(SystemExit, match="twice"):
        pw.outcomes([tok("a", 0, "zˤ", 1.0), tok("a", 0, "zˤː", 1.0)], "zˤ", "z", "z")       # e.g. two seeds in one export
    with pytest.raises(SystemExit, match="no filename or position"):
        pw.outcomes([tok("a", None, "zˤ", 1.0)], "zˤ", "z", "z")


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


def write(tmp_path, name, rows):
    p = tmp_path / name; p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); return str(p)


def test_an_empty_or_unmatched_side_is_reported_and_changes_the_exit_status(tmp_path, capsys):
    raw = write(tmp_path, "raw.jsonl", [tok("a", i, "zˤ", 2.0, "z") for i in range(6)] + [tok("t", 0, "z", -1.0, "z")])
    other = write(tmp_path, "other.jsonl", [tok("OTHER", i, "zˤ", 2.0, "z") for i in range(6)] + [tok("OTHER", 9, "z", -1.0, "z")])
    empty = write(tmp_path, "empty.jsonl", [])
    out = tmp_path / "o.json"
    assert pw.main([str(out), "zˤ|z", f"GOOD={raw}:{raw}", f"BAD={raw}:{other}", f"EMPTY={raw}:{empty}"]) == 4
    d = json.loads(out.read_text())
    assert sorted(d["unusable_pairs"]) == ["BAD zˤ|z joint", "BAD zˤ|z twin_kept", "EMPTY zˤ|z joint", "EMPTY zˤ|z twin_kept"]
    assert d["arms"]["BAD"]["zˤ|z"]["joint"]["unpaired_first"] == 6 and "NO PAIRED TOKEN" in capsys.readouterr().out
    assert d["across_arms"]["zˤ|z"]["joint"]["arms"] == 1                      # only the usable arm is pooled
    with pytest.raises(SystemExit, match="twice"):
        pw.main([str(tmp_path / "o2.json"), "zˤ|z", f"X={raw}:{raw}", f"X={raw}:{raw}"])


def test_only_files_several_contrasts_and_the_sign_pattern_with_a_tied_arm(tmp_path):
    def side(n_marked, files=("a", "b")):
        return [tok(f, i, "zˤ", 1.0 if i < n_marked else -1.0, "z") for f in files for i in range(6)] + [tok(f, 50 + i, "q", 1.0, "q", pair="q|k") for f in files for i in range(2)]
    base, up, same = write(tmp_path, "base.jsonl", side(2)), write(tmp_path, "up.jsonl", side(5)), write(tmp_path, "same.jsonl", side(2))
    out = tmp_path / "o.json"
    assert pw.main([str(out), "zˤ|z,q|k|q", f"UP1={base}:{up}", f"UP2={base}:{up}", f"TIE={base}:{same}"]) == 4     # no twin tokens at all: twin_kept unusable
    d = json.loads(out.read_text())
    ac = d["across_arms"]["zˤ|z"]["joint"]
    assert (ac["arms"], ac["arms_second_higher"], ac["arms_second_lower"]) == (3, 2, 0) and ac["all_arms_second_higher"] is False
    assert d["arms"]["UP1"]["q|k|q"]["joint"]["paired"] == 4 and d["arms"]["UP1"]["zˤ|z"]["marked"]["second_only"] == 6
    only = tmp_path / "only.txt"; only.write_text("a\n")
    out2 = tmp_path / "o2.json"
    pw.main([str(out2), "zˤ|z", f"UP1={base}:{up}", "--only-files", str(only)])
    assert json.loads(out2.read_text())["arms"]["UP1"]["zˤ|z"]["joint"]["paired"] == 6
