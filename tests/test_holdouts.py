"""Tests of the holdout registry gate and of the plain-twin panel builder (experiments/r9/next)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import build_twin_panel as tw  # noqa: E402
import holdouts as ho  # noqa: E402

CAL = {"pairs": {"zˤ|z": {"cells": {"*": {"status": "validated"}, "medial": {"status": "validated"}}},
                 "sˤ|s": {"cells": {"*": {"status": "validated"}, "initial": {"status": "not_tested"}}},
                 "tˤ|t": {"cells": {"*": {"status": "rejected"}}}}}


def entry(**kw):
    ev = {"panel": {"marked_tokens": 150, "speakers": 122}, "twin_panel": {"plain_tokens": 140, "speakers": 60},
          "exposure": {"corpora": {"parent_training": {"rows": 11412, "rows_without_phone_field": 0, "hits": {"zˤ": 0}}, "acquisition_kept": {"rows": 900, "rows_without_phone_field": 0, "hits": {"zˤ": 0}}}},
          "identity": {"status": "validated", "segment": "zˤ"}, "mdd": 0.12,
          "feature_exposure": {"features_never_seen": [], "combination_seen_in": [], "neighbours": [["z", 1], ["sˤ", 1], ["ðˤ", 3]]}}
    e = {"name": "xz", "held_out": ["zˤ"], "scored_pair": "zˤ|z", "lane": "modifier", "probe_positions": ["*"], "acknowledged_neighbours": ["sˤ"], "evidence": ev}
    e.update(kw)
    return e


def test_ready_only_with_every_piece_of_evidence():
    g = ho.gate(entry(), CAL)
    assert g["status"] == "READY" and g["reasons"] == [] and g["base_model_exposure"] == "NOT VERIFIED"


@pytest.mark.parametrize("path,value,word", [
    (("panel", "marked_tokens"), 60, "marked tokens"), (("panel", "speakers"), 10, "speakers"), (("twin_panel", "plain_tokens"), 24, "plain-twin"),
    (("identity", "status"), "rejected", "identity"), (("mdd",), 0.3, "detectable"), (("mdd",), None, "detectable"),
])
def test_each_missing_piece_makes_it_inconclusive(path, value, word):
    e = entry()
    d = e["evidence"]
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value
    g = ho.gate(e, CAL)
    assert g["status"] == "INCONCLUSIVE" and len(g["reasons"]) == 1 and word in g["reasons"][0]


def test_probe_cells_are_checked_per_position_and_never_assumed():
    g = ho.gate(entry(scored_pair="sˤ|s", held_out=["sˤ"], probe_positions=["*", "initial"]), CAL)
    assert g["status"] == "INCONCLUSIVE" and "probe sˤ|s position initial: not_tested" in g["reasons"]
    assert ho.probe_status(CAL, "tˤ|t", ["*"]) == ["probe tˤ|t position *: rejected"]
    assert ho.probe_status(CAL, "q|k", ["*"]) == ["no calibrated probe for q|k"]
    assert ho.probe_status(CAL, "zˤ|z", ["final"]) == ["probe zˤ|z position final: not_tested"]


def test_exposure_must_have_read_every_corpus_and_searched_every_segment():
    e = entry(held_out=["zˤ", "ðˤ"])
    g = ho.gate(e, CAL)
    assert g["status"] == "INCONCLUSIVE" and sum("did not search ðˤ" in r for r in g["reasons"]) == 2
    e["evidence"]["exposure"]["corpora"]["parent_training"]["hits"] = {"zˤ": 0, "ðˤ": 0}
    e["evidence"]["exposure"]["corpora"]["acquisition_kept"]["hits"] = {"zˤ": 0, "ðˤ": 3}
    assert ho.gate(e, CAL)["reasons"] == ["3 occurrences of ðˤ in acquisition_kept"]
    del e["evidence"]["exposure"]["corpora"]["parent_training"]
    assert any("did not read parent_training" in r for r in ho.gate(e, CAL)["reasons"])
    e["evidence"]["exposure"] = None
    assert "no exposure audit" in ho.gate(e, CAL)["reasons"]


@pytest.mark.parametrize("bad", [
    {"held_out": []}, {"held_out": ["zˤ", "zˤ"]}, {"scored_pair": "zˤ"}, {"scored_pair": "sˤ|s"}, {"scored_pair": "zˤ|zˤ"},
    {"held_out": ["zˤ", "z"]}, {"lane": "place"}, {"probe_positions": []},
])
def test_invalid_entries_are_refused(bad):
    with pytest.raises(ho.RegistryError):
        ho.gate(entry(**bad), CAL)


def test_mdd_is_the_closed_form_and_never_zero():
    assert ho.mdd([1] * 100) == round(2.8 * (2 ** 0.5) * 0.05, 4)                # se = sqrt(.25 * 100) / 100 = .05
    assert ho.mdd([1] * 400) == round(ho.mdd([1] * 100) / 2, 4)
    assert ho.mdd([30] + [1] * 30) > ho.mdd([2] * 30)                             # one dominant speaker costs power
    assert ho.mdd([1] * 30, 0.05) > 0                                             # a rare rate does not collapse to zero
    assert ho.mdd([], 0.5) is None and ho.mdd([5], 0.5) is None and ho.mdd([1, 2], 1.0) is None and ho.mdd([1, 2], 0.0) is None


def test_neighbours_and_feature_exposure():
    f = {"zˤ": {"alv", "fric", "voiced", "sib", "phar"}, "z": {"alv", "fric", "voiced", "sib"}, "ðˤ": {"dent", "fric", "voiced", "phar"},
         "sˤ": {"alv", "fric", "sib", "phar"}, "k": {"vel", "stop"}}
    seen = {k: v for k, v in f.items() if k != "zˤ"}
    assert ho.neighbours(f["zˤ"], seen, 1) == [("sˤ", 1), ("z", 1)]
    assert ho.neighbours(f["zˤ"], seen, 3) == [("sˤ", 1), ("z", 1), ("ðˤ", 3)]
    assert ho.feature_exposure(f["zˤ"], seen) == {"features_never_seen": [], "combination_seen_in": []}
    assert ho.feature_exposure({"uvular", "stop"}, seen)["features_never_seen"] == ["uvular"]


def rows():
    mk = lambda i, spk, ipa: {"filename": f"f{i}", "language": "kab", "speaker": spk, "audio": f"/a/{i}.wav", "ipa": ipa}  # noqa: E731
    return [mk(0, "A", "aza ula"), mk(1, "A", "iri"), mk(2, "B", "azˤa z"), mk(3, "B", "ama"), mk(4, "C", "tˤaz ini"),
            mk(5, "C", "sˤa"), mk(6, "D", "za tˤa"), mk(7, "D", "olo"), mk(8, "E", "zi")]


def test_twin_panel_excludes_marked_rows_and_tags_strata():
    sel, st = tw.build_twin(rows(), "z", ["zˤ"])
    assert [r["filename"] for r in sel] == ["f0", "f4", "f6"]             # f2 holds zˤ; f8's speaker has no other recording
    by = {r["filename"]: r for r in sel}
    assert by["f4"]["emphatic_in_token_word"] and not by["f6"]["emphatic_in_token_word"] and by["f6"]["emphatic_in_sentence"]
    assert by["f4"]["emphatic_in_prompt"] and not by["f0"]["emphatic_in_sentence"]
    assert st["plain_tokens"] == 3 and st["speakers"] == 3 and st["left_out_no_independent_prompt"] == ["f8"]
    assert all(r["prompt_audio"] != r["audio"] for r in sel)


def test_twin_panel_subset_is_model_independent_and_keeps_manifest_order():
    a, _ = tw.build_twin(rows(), "z", ["zˤ"], max_rows=2)
    b, _ = tw.build_twin(list(rows()), "z", ["zˤ"], max_rows=2)
    assert [r["filename"] for r in a] == [r["filename"] for r in b] and len(a) == 2
    full = [r["filename"] for r in tw.build_twin(rows(), "z", ["zˤ"])[0]]
    assert [f for f in full if f in {r["filename"] for r in a}] == [r["filename"] for r in a]


# ---- regressions from the implementation review (2026-12-11)
def test_feature_level_exposure_is_required_and_read_by_lane():
    e = entry(); e["evidence"]["feature_exposure"] = None
    assert ho.gate(e, CAL)["reasons"] == ["no feature-level exposure evidence"]
    e = entry(); e["evidence"]["feature_exposure"]["features_never_seen"] = ["mod_pharyngealized"]
    assert "modifier-lane holdout with features never seen" in ho.gate(e, CAL)["reasons"][0]
    e = entry(); e["evidence"]["feature_exposure"]["combination_seen_in"] = ["zˤː"]
    assert "combination of the marked member was seen" in ho.gate(e, CAL)["reasons"][0]
    e = entry(acknowledged_neighbours=[])
    assert ho.gate(e, CAL)["reasons"] == ["seen segments one feature away are not acknowledged: ['sˤ']"]
    e = entry(held_out=["zˤ", "sˤ"], acknowledged_neighbours=[])                 # a held-out neighbour needs no acknowledgement
    for c in e["evidence"]["exposure"]["corpora"].values():
        c["hits"]["sˤ"] = 0
    assert ho.gate(e, CAL)["status"] == "READY"


def test_core_lane_holdout_must_declare_its_new_features():
    cal = {"pairs": {"q|k": {"cells": {"*": {"status": "validated"}}}}}
    e = entry(name="q", held_out=["q"], scored_pair="q|k", lane="core", acknowledged_neighbours=[])
    for c in e["evidence"]["exposure"]["corpora"].values():
        c["hits"] = {"q": 0}
    e["evidence"]["feature_exposure"] = {"features_never_seen": ["e1_place_uvular", "e2_place_uvular"], "combination_seen_in": [], "neighbours": [["k", 2]]}
    e["evidence"]["identity"]["segment"] = "q"
    assert "differ from the declared new features" in ho.gate(e, cal)["reasons"][0]
    e["new_features"] = ["e2_place_uvular", "e1_place_uvular"]
    assert ho.gate(e, cal)["status"] == "READY"


def test_mdd_does_not_depend_on_speaker_order_and_refuses_bad_input():
    assert ho.mdd([5, 1, 3, 1, 9, 2] * 6) == ho.mdd(sorted([5, 1, 3, 1, 9, 2] * 6))
    assert ho.mdd([1, 0, 2]) is None and ho.mdd([1.5, 2]) is None and ho.mdd([True, 2]) is None


def test_twin_panel_counts_segments_not_substrings():
    mk = lambda i, spk, ipa: {"filename": f"g{i}", "language": "kab", "speaker": spk, "audio": f"/b/{i}.wav", "ipa": ipa}  # noqa: E731
    rows_ = [mk(0, "A", "ad͡za ula"), mk(1, "A", "iri"), mk(2, "B", "azːa"), mk(3, "B", "ama"), mk(4, "C", "azˤːa za"), mk(5, "C", "olo")]
    sel, st = tw.build_twin(rows_, "z", ["zˤ"])
    assert [r["filename"] for r in sel] == ["g2"] and st["plain_tokens"] == 1    # d͡z is not z; the geminate zː is; zˤː excludes its row


# ---- regressions from the final review (2026-12-11)
def test_gate_needs_twin_speakers_the_right_identity_rule_and_a_positive_mdd():
    e = entry(); e["evidence"]["twin_panel"]["speakers"] = 1
    assert ho.gate(e, CAL)["reasons"] == ["plain-twin speakers 1 < 20"]
    e = entry(); e["evidence"]["identity"]["segment"] = "sˤ"
    assert "not for 'zˤ'" in ho.gate(e, CAL)["reasons"][0]
    for bad in (0.0, -0.1, True, "0.1"):
        e = entry(); e["evidence"]["mdd"] = bad
        assert ho.gate(e, CAL)["status"] == "INCONCLUSIVE"
    e = entry(); e["evidence"]["exposure"]["corpora"]["parent_training"]["hits"]["zˤ"] = None
    assert "is not a number" in ho.gate(e, CAL)["reasons"][0]
    assert ho.gate(entry(), CAL)["acknowledged_neighbours"] == ["sˤ"]
