"""Unshared-modifier control map (research assessment of 2026-12-11, cheaper composition control). Pure Python."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "r9" / "next"))
import unshared_modifier as um  # noqa: E402
from shuffle_audit import _schema  # noqa: E402

F, LANE, CHARS = _schema()
P = "mod_pharyngealized"
INV = {k: 10 for k in "z zˤ zˤː s sˤ t tˤ ð ðˤ r rˤ q k a i u aː zː ħ ʕ m n l b d ɡ tː kʷ".split()}
mod = lambda s: um.lane(F(s), LANE, "modifier")      # noqa: E731
core = lambda s: um.lane(F(s), LANE, "core")         # noqa: E731


def test_every_marked_segment_keeps_its_core_and_gets_a_modifier_no_other_core_has():
    m, rep = um.build(P, INV, CHARS, F, LANE)
    assert rep["status"] == "COMPLETE" and set(m) == {"zˤ", "zˤː", "sˤ", "tˤ", "ðˤ", "rˤ"}
    used = set().union(*(mod(k) for k in INV))
    new = {}
    for k, img in m.items():
        assert core(img) == core(k) and P not in mod(img)
        extra = mod(img) - (mod(k) - {P})
        assert len(extra) == 1 and not (extra & used)                       # one modifier, trained by no corpus
        new.setdefault(next(iter(extra)), set()).add(core(k))
    assert all(len(v) == 1 for v in new.values()) and len(new) == 5         # nothing shared between cores
    assert mod(m["zˤː"]) - mod(m["zˤ"]) == mod("zː") - mod("z")             # the geminate keeps its length and follows its singleton
    assert all(F(img) != F(o) for img in m.values() for o in INV)           # no image is another segment's vector


def test_a_modifier_used_anywhere_in_the_inventory_is_not_a_candidate():
    c = um.candidates(P, INV, CHARS, F, LANE, "z")
    assert "ʷ" not in c and "ː" not in c and "ˤ" not in c and len(c) >= 5
    assert set(c.values()).isdisjoint(set().union(*(mod(k) for k in INV)))


def test_the_assignment_depends_on_the_seed_only():
    a, _ = um.build(P, INV, CHARS, F, LANE, 1)
    assert um.build(P, INV, CHARS, F, LANE, 1)[0] == a
    assert any(um.build(P, INV, CHARS, F, LANE, s)[0] != a for s in range(2, 8))


def test_refusals():
    assert um.build(P, {"z": 1, "zˤ": 1, "s": 1}, CHARS, F, LANE)[0] is None                    # one marked segment: nothing is shared
    assert um.build("mod_nonexistent", INV, CHARS, F, LANE)[0] is None
    few = {c: "x" for c in list(um.candidates(P, INV, CHARS, F, LANE, "z"))[:2]}
    crowded = {**INV, **{"m" + c: 1 for c in um.candidates(P, INV, CHARS, F, LANE, "z") if c not in few}}   # every other modifier is in use
    m, rep = um.build(P, crowded, CHARS, F, LANE)
    assert m is None and any("unused modifiers" in p for p in rep["problems"])


def test_a_partial_map_goes_on_a_hybrid_parent_only():
    src = open(os.path.join(ROOT, "experiments", "r9", "next", "derive_shuffle_ckpt.py"), encoding="utf-8").read()
    ns: dict = {}
    exec(src[src.index("def check_partial"):src.index("def main")], ns)
    cp = ns["check_partial"]
    m, _ = um.build(P, INV, CHARS, F, LANE)
    assert cp("hybrid_v3", {}, m) == []
    assert cp("hybrid_v3_shuffled", {}, m) and cp("flat_v2", {}, m)
    assert cp("hybrid_v3", {"z": "s"}, m) and cp("hybrid_v3", {}, {}) and cp("hybrid_v3", {}, {"z": "z"}) and cp("hybrid_v3", {}, {"z": ""})


def test_a_partial_map_must_be_the_one_its_report_describes(tmp_path):
    import json
    src = open(os.path.join(ROOT, "experiments", "r9", "next", "derive_shuffle_ckpt.py"), encoding="utf-8").read()
    ns: dict = {"json": json}
    exec(src[src.index("def check_report"):src.index("def main")], ns)
    cr = ns["check_report"]
    m, rep = um.build(P, INV, CHARS, F, LANE)
    rp = tmp_path / "m.json.report.json"
    assert cr(m, str(rp))                                               # no report
    rp.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    assert cr(m, str(rp)) == []
    assert cr({**m, "zˤ": "s"}, str(rp)) and cr({"not-a-segment": "x"}, str(rp))
    rp.write_text(json.dumps({**rep, "status": "REFUSED"}, ensure_ascii=False), encoding="utf-8")
    assert cr(m, str(rp))


def test_a_feature_outside_the_modifier_lane_or_one_shared_core_is_refused():
    tone = next(f for f in F("a˥") if LANE(f) == "tone")
    m0, rep0 = um.build(tone, {**INV, "a˥": 2, "i˥": 2}, CHARS, F, LANE)
    assert m0 is None and any("not a modifier-lane feature" in p for p in rep0["problems"])
    m, rep = um.build(P, {"s": 1, "sˤ": 1, "sˤː": 1, "z": 1, "t": 1}, CHARS, F, LANE)
    assert m is None and any("one core" in p for p in rep["problems"])
