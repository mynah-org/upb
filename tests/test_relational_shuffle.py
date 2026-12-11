"""Maps of the corrected shuffled-parent controls and the launcher's refusals (ledger NDR-01, NFR-04). Pure Python."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "r9" / "next"))
import relational_shuffle as rs  # noqa: E402
import train_parent_map as tp  # noqa: E402
from shuffle_audit import _schema  # noqa: E402

F, LANE, CHARS = _schema()
INV = {k: 10 for k in "z zˤ s sˤ t tˤ ð ðˤ q k a i u aː zː zˤː r rˤ ħ ʕ d͡z ʃ m n l b d ɡ e o tʷ kʷ".split()}
INV[" "] = 5
PAIRS = [("zˤ", "z"), ("sˤ", "s"), ("ðˤ", "ð")]
mod = lambda s: rs.lane(F(s), LANE, "modifier")      # noqa: E731
core = lambda s: rs.lane(F(s), LANE, "core")         # noqa: E731


@pytest.mark.parametrize("seed", [1, 7, 20261211])
def test_relational_keeps_the_modifier_lane_and_every_relation_and_no_true_core(seed):
    m, rep = rs.build(INV, "relational", seed, CHARS, F, LANE, PAIRS)
    assert rep["status"] == "COMPLETE" and set(m) == set(INV)
    for k in INV:
        if k == " ":
            assert m[k] == k
            continue
        assert mod(m[k]) == mod(k), k                               # modifier lane exactly true on every segment
        assert core(m[k]) != core(k), k                             # no phonetically true core
        assert ("is_vowel" in F(m[k])) == ("is_vowel" in F(k))      # within major class
    for marked, plain in PAIRS:
        assert core(m[marked]) == core(m[plain]) and mod(m[marked]) - mod(m[plain]) == mod(marked) - mod(plain)
    assert core(m["zˤː"]) == core(m["z"]) and core(m["zː"]) == core(m["z"])     # one image per core, whatever the modifiers
    assert rep["token_share_modifier_lane_true"] == 1.0 and rep["token_share_true_core"] == 0.0


@pytest.mark.parametrize("seed", [1, 7, 20261211])
def test_full_leaves_no_true_vector_and_breaks_every_declared_pair(seed):
    m, rep = rs.build(INV, "full", seed, CHARS, F, LANE, PAIRS)
    assert rep["status"] == "COMPLETE"
    assert all(F(m[k]) != F(k) for k in INV if k != " ")
    for x in rep["pairs"]:
        assert not x["relation_kept"] and not x["marked_keeps_its_modifier"]
    assert sorted(m.values()) == sorted(INV)                        # a permutation of whole segments


def test_segments_that_truth_does_not_distinguish_move_together_and_merge_nothing():
    assert F("g") == F("ɡ")
    inv = {**INV, "g": 3}
    for mode in rs.MODES:
        m, rep = rs.build(inv, mode, 2, CHARS, F, LANE, PAIRS)
        assert rep["status"] == "COMPLETE" and not rep["new_collisions"]
        assert F(m["g"]) == F(m["ɡ"]) != F("g")
        assert ["g", "ɡ"] in rep["units_truth_does_not_distinguish"]


def test_a_precomposed_marked_symbol_keeps_its_modifier_and_follows_its_plain_core():
    assert F("ɫ") == F("lˠ")
    inv = {**INV, "ɫ": 3, "ɫː": 2}
    m, rep = rs.build(inv, "relational", 2, CHARS, F, LANE, PAIRS + [("ɫ", "l")])
    assert rep["status"] == "COMPLETE"
    assert mod(m["ɫ"]) == mod("ɫ") and core(m["ɫ"]) == core(m["l"]) == core(m["ɫː"]) and mod(m["ɫː"]) == mod("ɫː")
    m, rep = rs.build({k: v for k, v in inv.items() if k != "l"}, "relational", 2, CHARS, F, LANE, PAIRS, tries=2)
    assert m is None and any("modifier lane changed" in p for p in rep["seeds_refused"][0]["problems"])      # no plain core declared: refused, not guessed


def test_an_affricate_is_one_core_and_a_geminate_emphatic_decomposes():
    assert rs.decompose("d͡z", CHARS, F, LANE) == ("", "d͡z", "")
    assert rs.decompose("zˤː", CHARS, F, LANE) == ("", "z", "ˤː")
    assert rs.decompose("z", CHARS, F, LANE) == ("", "z", "")


def test_marks_in_front_tone_marks_and_precomposed_letters_are_carried_not_deranged():
    """Found on the vectors, not on a character list: the parents hold prenasalised stops, nasal clicks and tones."""
    assert rs.decompose("ⁿd", CHARS, F, LANE) == ("ⁿ", "d", "")
    assert rs.decompose("ᵑǀ", CHARS, F, LANE) == ("ᵑ", "ǀ", "")
    pre, core_, suf = rs.decompose("ã", CHARS, F, LANE)
    assert core_ == "a" and pre == "" and suf
    inv = {**INV, "ⁿd": 4, "ᵑǀ": 4, "ǀ": 4, "ǃ": 4, "ã": 4, "a˥": 4, "aː˥": 4, "i˥": 4}
    for seed in (5, 6, 7):
        m, rep = rs.build(inv, "relational", seed, CHARS, F, LANE, PAIRS)
        assert rep["status"] == "COMPLETE" and not rep["seeds_refused"]       # found by matching, not by luck of the seed
        assert m["ǀ"] == "ǃ" and m["ᵑǀ"] == "ᵑǃ"                             # the nasal-click mark means that only on a click
    one_click = {k: v for k, v in inv.items() if k != "ǃ"}
    none, rep1 = rs.build(one_click, "relational", 5, CHARS, F, LANE, PAIRS, tries=2)
    assert none is None and "admissible image" in rep1["seeds_refused"][0]["problems"][0]      # refused with the reason, never approximated
    car = lambda s: rs.carried(F(s), LANE)                               # noqa: E731
    for k in ("ⁿd", "ᵑǀ", "ã", "a˥", "aː˥", "i˥"):
        assert car(m[k]) == car(k) and core(m[k]) != core(k), k           # the mark stays on the token, the core moves
    assert core(m["ⁿd"]) == core(m["d"]) and core(m["ᵑǀ"]) == core(m["ǀ"]) and core(m["ã"]) == core(m["a"]) == core(m["a˥"]) == core(m["aː˥"])


def test_check_names_what_a_wrong_map_does():
    ident = {k: k for k in INV}
    assert any("true vector" in p for p in rs.check(ident, INV, "full", PAIRS, F, LANE)["problems"])
    m, _ = rs.build(INV, "relational", 3, CHARS, F, LANE, PAIRS)
    broken = {**m, "zˤ": m["s"] + "ˤ"}                              # the marked member put on another core
    assert any("relation not kept" in p for p in rs.check(broken, INV, "relational", PAIRS, F, LANE)["problems"])
    stripped = {**m, "zˤ": m["z"]}                                  # the modifier dropped, and two segments merged
    probs = rs.check(stripped, INV, "relational", PAIRS, F, LANE)["problems"]
    assert any("modifier lane changed" in p for p in probs) and any("merges" in p for p in probs)
    assert any("relation survives" in p for p in rs.check(m, INV, "full", PAIRS, F, LANE)["problems"])   # a relational map is not the full control
    assert any("not in the inventory" in p for p in rs.check(m, INV, "relational", [("xˤ", "x")], F, LANE)["problems"])


def test_the_seed_search_is_recorded_and_a_hopeless_inventory_is_refused():
    m, rep = rs.build({"z": 1, " ": 1}, "full", 1, CHARS, F, LANE, tries=3)
    assert m is None and rep["status"] == "REFUSED" and len(rep["seeds_refused"]) == 3
    m, rep = rs.build(INV, "full", 5, CHARS, F, LANE, PAIRS)
    assert rep["seed_used"] - rep["seed_requested"] == len(rep["seeds_refused"])
    assert rs.build(INV, "full", 5, CHARS, F, LANE, PAIRS)[0] == m                  # deterministic


def test_cli_writes_map_and_report_and_never_overwrites(tmp_path):
    inv = tmp_path / "inv.json"; inv.write_text(json.dumps(INV, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "map.json"
    assert rs.main(["relational", "4", str(inv), str(out), "--pair", "zˤ|z"]) == 0
    assert tp.load_map(str(out))[1]["mode"] == "relational"
    assert rs.main(["relational", "4", str(inv), str(out)]) == 6


def test_launcher_refuses_what_would_not_be_the_declared_control(tmp_path):
    ok = {"--arm": "hybrid_v3_shuffled", "--out": "/x/new"}
    none = lambda p: False                                           # noqa: E731
    assert tp.refusals(ok, none) == []
    assert tp.refusals({**ok, "--arm": "hybrid_v3"}, none)
    assert tp.refusals({**ok, "--resume": "c.pt"}, none) and tp.refusals({**ok, "--init-from": "c.pt"}, none) and tp.refusals({**ok, "--res": "c.pt"}, none)
    assert tp.refusals(ok, lambda p: True) and tp.refusals({"--arm": "hybrid_v3_shuffled"}, none)
    assert tp.trainer_args(["--arm=hybrid_v3_shuffled", "--out", "o", "--flag", "--steps", "8000"]) == {"--arm": "hybrid_v3_shuffled", "--out": "o", "--flag": True, "--steps": "8000"}


def test_the_replacement_returns_the_whole_declared_map_and_refuses_an_uncovered_corpus_key():
    m, _ = rs.build(INV, "relational", 4, CHARS, F, LANE)
    log = {}
    fn = tp.declared_derangement(m, log)
    assert fn(["z", "s"], 123) == m and log == {"calls": 1, "corpus_keys": 2, "trainer_seed_ignored": 123}     # acquisition segments stay in the map
    with pytest.raises(SystemExit):
        fn(["z", "ɮ"], 1)


def test_checkpoint_check_compares_the_whole_map(tmp_path):
    m, _ = rs.build(INV, "relational", 4, CHARS, F, LANE)
    assert tp.check_checkpoint({"arm": "hybrid_v3_shuffled", "shuffle_map": dict(m)}, m) == []
    assert tp.check_checkpoint({"arm": "hybrid_v3_shuffled", "shuffle_map": {**m, "z": "s"}}, m)
    assert tp.check_checkpoint({"arm": "hybrid_v3_shuffled", "shuffle_map": {k: v for k, v in m.items() if k != "zˤ"}}, m)
    assert tp.check_checkpoint({"arm": "hybrid_v3", "shuffle_map": dict(m)}, m)


def test_a_map_whose_report_is_not_complete_is_not_loaded(tmp_path):
    import hashlib
    p = tmp_path / "m.json"; p.write_text(json.dumps({"z": "s", "s": "z"}), encoding="utf-8")
    good = {"status": "COMPLETE", "schema": "upb-shuffle-map/3", "segments": 2, "mode": "full", "seed_used": 1, "map_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    rp = tmp_path / "m.json.report.json"
    rp.write_text(json.dumps(good)); assert tp.load_map(str(p))[0] == {"z": "s", "s": "z"}
    for bad in ({"status": "REFUSED"}, {"schema": "upb-shuffle-map/2"}, {"segments": 3}, {"map_sha256": "0" * 64}):      # each alone, the rest right
        rp.write_text(json.dumps({**good, **bad}))
        with pytest.raises(SystemExit):
            tp.load_map(str(p))


def test_derange_itself_never_returns_an_image_with_the_same_vector():
    import random
    differ = lambda x, y: x != y and {x, y} != {"a", "b"}               # noqa: E731  a and b carry one vector
    for seed in range(40):
        m = rs.derange(["a", "b", "c", "d", "e"], random.Random(seed), differ)
        assert sorted(m.values()) == ["a", "b", "c", "d", "e"] and all(differ(k, v) for k, v in m.items())
    with pytest.raises(ValueError):
        rs.derange(["a", "b"], random.Random(1), differ)                 # no admissible derangement: refused, not approximated


def test_the_spread_of_the_pair_bases_is_reported_and_can_be_limited():
    m, rep = rs.build(INV, "relational", 7, CHARS, F, LANE, PAIRS)
    sp = rep["pair_bases_core_distance"]
    assert sp["bases"] == ["s", "z", "ð"] and sp["true"] > 0 and sp["stretch"] == round(sp["mapped"] / sp["true"] - 1, 3)
    tight, rep2 = rs.build(INV, "relational", 7, CHARS, F, LANE, PAIRS, max_base_stretch=0.0, tries=400)
    assert rep2["status"] == "COMPLETE" and rep2["pair_bases_core_distance"]["stretch"] <= 0.0
    far = {**tight, "z": "m", "zˤ": "mˤ", "zː": "mː", "zˤː": "mˤː"} if tight["z"] != "m" else tight
    assert rs.base_spread(far, PAIRS, INV, F, LANE)["mapped"] >= rs.base_spread(tight, PAIRS, INV, F, LANE)["mapped"]
    _, one = rs.build(INV, "relational", 7, CHARS, F, LANE, PAIRS[:1], max_base_stretch=0.0, tries=2)
    assert one["status"] == "REFUSED"                                   # a limit with one declared pair is not checkable: refused


def test_the_full_map_reports_the_modifier_bits_it_moves_into_pretraining():
    pre = {k: v for k, v in INV.items() if "ˤ" not in k}                # the parents never see an emphatic
    m, rep = rs.build(INV, "full", 3, CHARS, F, LANE, PAIRS, pretraining=pre)
    mp = rep["modifier_features_in_pretraining"]
    assert mp.get("mod_pharyngealized", {"true_tokens": 0})["true_tokens"] == 0
    moved = sum(v["mapped_tokens"] for f, v in mp.items()) - sum(v["true_tokens"] for f, v in mp.items())
    assert isinstance(moved, int) and all(set(v) == {"true_tokens", "mapped_tokens"} for v in mp.values())
    r, rrep = rs.build(INV, "relational", 3, CHARS, F, LANE, PAIRS, pretraining=pre)
    assert all(v["true_tokens"] == v["mapped_tokens"] for v in rrep["modifier_features_in_pretraining"].values())   # relational: the lane's history is the true one


def test_match_returns_a_permutation_within_the_admissible_images_or_refuses():
    import random
    ok = lambda u, v: u != v and (u in "ab") == (v in "ab")            # noqa: E731  two closed groups
    for seed in range(20):
        m = rs.match(list("abcde"), random.Random(seed), ok)
        assert sorted(m.values()) == list("abcde") and all(ok(u, v) for u, v in m.items()) and m["a"] == "b" and m["b"] == "a"
    with pytest.raises(ValueError):
        rs.match(list("abc"), random.Random(0), lambda u, v: u != v and v != "c" and u != "c")
    with pytest.raises(ValueError):
        rs.match(list("abc"), random.Random(0), lambda u, v: v == "a" and u != "a")            # two items want one image


def test_full_mode_refuses_a_plain_twin_or_an_undeclared_geminate_that_carries_the_modifier():
    m, _ = rs.build(INV, "full", 3, CHARS, F, LANE, PAIRS)
    swap = {**m, "z": m["z"], "s": "tˤ"} if "ˤ" not in m["s"] else m
    swap = {**m, "s": "tˤ"}
    assert any("plain member received" in p for p in rs.check(swap, INV, "full", PAIRS, F, LANE)["problems"])
    kept = {**m, "zˤː": "tˤ"}                                          # the geminate is not a declared pair: checked all the same
    assert any("keep a declared pair's modifier" in p for p in rs.check(kept, INV, "full", PAIRS, F, LANE)["problems"])
    odd = {**m, "q": "\u0001"}
    assert any("does not know" in p for p in rs.check(odd, INV, "full", PAIRS, F, LANE)["problems"]) or "unknown_symbol" not in F("\u0001")


def test_the_report_binds_the_map_file_and_the_launcher_refuses_another_file(tmp_path):
    inv = tmp_path / "inv.json"; inv.write_text(json.dumps(INV, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "map.json"
    assert rs.main(["full", "4", str(inv), str(out), "--pair", "zˤ|z"]) == 0
    assert tp.load_map(str(out))[0]
    m = json.loads(out.read_text(encoding="utf-8"))
    a, b = sorted(m)[:2]
    m[a], m[b] = m[b], m[a]                                            # same length, other content
    out.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit):
        tp.load_map(str(out))


def test_a_declared_pair_without_a_modifier_difference_is_refused_at_once():
    """q | k is a core contrast: there is no modifier relation to keep or to break (it made every relational seed fail)."""
    inv = {**INV}
    for mode in rs.MODES:
        m, rep = rs.build(inv, mode, 1, CHARS, F, LANE, PAIRS + [("q", "k")], tries=3)
        assert m is None and rep["status"] == "REFUSED" and len(rep["seeds_refused"]) == 1 and "do not differ by a modifier" in rep["seeds_refused"][0]["problems"][0]


def test_the_search_is_deterministic_for_a_seed():
    a = rs.build(INV, "relational", 11, CHARS, F, LANE, PAIRS)[0]
    assert all(rs.build(INV, "relational", 11, CHARS, F, LANE, PAIRS)[0] == a for _ in range(3))


def test_an_inventory_key_that_is_not_nfc_is_refused():
    import unicodedata
    m, rep = rs.build({**INV, unicodedata.normalize("NFD", "ã"): 2}, "full", 1, CHARS, F, LANE, PAIRS, tries=2)
    assert m is None and "not NFC" in rep["seeds_refused"][0]["problems"][0]


def test_a_short_run_is_never_recorded_as_a_parent():
    """The launcher's verdict (pure): COMPLETE only when the run was asked to go to the end and its record says it did."""
    full = tp.trainer_args(["--steps", "8000", "--save-every", "4000,8000"])
    canary = tp.trainer_args(["--steps", "8000", "--stop-at", "20"])
    assert tp.planned_steps(full) == (8000, None) and tp.planned_steps(canary) == (8000, 20) and tp.planned_steps(tp.trainer_args(["--steps=20", "--stop=5"])) == (20, 5)
    assert tp.verdict("COMPLETE", 8000, 8000, None) == "COMPLETE"
    assert tp.verdict("STOPPED", 20, 8000, 20) == "STOPPED_EARLY"
    assert tp.verdict("COMPLETE", 20, 8000, 20) == "FAILED_UNEXPECTED_STATUS"          # a trainer that called a stopped run complete
    assert tp.verdict("COMPLETE", 4000, 8000, None) == "FAILED_UNEXPECTED_STATUS"      # the record's step is not the planned one
    assert tp.verdict("COMPLETE", 8000, None, None) == "FAILED_UNEXPECTED_STATUS"      # the planned length is unknown
    assert tp.verdict(None, None, 8000, None) == "FAILED_NO_TRAINER_RESULT"
