"""Tests of the shuffled-control audit and of the corrected maps (experiments/r9/next/shuffle_audit.py), on the real
feature schema (pure Python) and a small map shaped like the measured one (z -> ʁ, emphatics not covered)."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "r9", "next"))
import shuffle_audit as sa  # noqa: E402

FEATS, LANE, CHARS = sa._schema()
MAP = {"z": "ʁ", "s": "x", "t": "a", "a": "t", "ʁ": "s", "x": "z", "k": "q", "q": "k"}
INV = {"z": 100, "s": 100, "t": 80, "a": 300, "zˤ": 20, "sˤ": 10, "tˤ": 10, "zˤː": 5, "ħ": 30, "β": 25, "ʕ": 20, "lː": 10, "q": 40}


def test_coverage_counts_what_keeps_its_true_vector():
    c = sa.coverage(MAP, INV)
    assert c["types_true_vector"] == 8 and c["tokens_true_vector"] == 130 and c["token_share_true_vector"] == round(130 / 750, 4)
    assert list(c["true_vector_segments"])[:2] == ["ħ", "β"] and c["identity_entries"] == []
    assert sa.coverage({"z": "z"}, {"z": 1})["identity_entries"] == ["z"]


def test_the_pharyngeal_modifier_survives_and_the_core_does_not():
    t = sa.feature_table(MAP, INV, FEATS, LANE)
    ph = t["mod_pharyngealized"]
    assert ph["lane"] == "modifier" and ph["tokens_true"] == 45 and ph["retained"] == 1.0 and ph["spurious"] == 0.0
    sib = t["e1_sibilant"]
    assert sib["lane"] == "core" and sib["retained"] < 0.5                       # z -> ʁ, s -> x lose it; zˤ, sˤ keep it
    assert t["mod_long"]["retained"] == 1.0


def test_pair_status_shows_the_broken_minimal_pair():
    p = sa.pair_status(MAP, "zˤ", "z", FEATS)
    assert p["true_difference"] == ["mod_pharyngealized"] and not p["minimal_pair_survives"]
    assert p["marked_keeps_true_vector"] and not p["plain_keeps_true_vector"] and p["plain_effective"] == "ʁ"
    assert sa.pair_status({}, "zˤ", "z", FEATS)["minimal_pair_survives"]
    assert not sa.pair_status(MAP, "q", "k", FEATS)["marked_keeps_true_vector"]   # a covered contrast IS deranged


def test_core_donors_name_the_sound_trained_on_the_targets_core():
    d = sa.core_donors(MAP, "zˤ", INV, FEATS, LANE)
    assert d["segments_with_that_effective_core"] == ["x", "zˤː"]                 # x is given z's vector; the geminate shares the core
    assert "e1_sibilant" in d["true_core"] and "mod_pharyngealized" not in d["true_core"]


def test_consistent_extension_keeps_the_modifier_relation_in_the_deranged_space():
    new, rep = sa.extend(MAP, INV, "consistent", 7, CHARS, FEATS)
    assert rep["old_entries_unchanged"] and all(new[k] == v for k, v in MAP.items())
    assert new["zˤ"] == "ʁˤ" and new["sˤ"] == "xˤ" and new["tˤ"] == "aˤ" and new["zˤː"] == "ʁˤː"
    assert sa.pair_status(new, "zˤ", "z", FEATS)["minimal_pair_survives"] and sa.pair_status(new, "sˤ", "s", FEATS)["minimal_pair_survives"]
    assert set(rep["added"]) == {"zˤ", "sˤ", "tˤ", "zˤː", "ħ", "β", "ʕ", "lː"}
    assert new["ħ"] in {"β", "ʕ", "l"} and new["ħ"] != "ħ" and new["lː"].endswith("ː") and new["lː"] != "lː"
    assert rep["new_segments_with_their_true_vector"] == []
    assert sa.feature_table(new, INV, FEATS, LANE)["mod_pharyngealized"]["retained"] == 1.0


def test_scrambled_extension_deranges_whole_segments_and_is_deterministic():
    a, ra = sa.extend(MAP, INV, "scrambled", 3, CHARS, FEATS)
    b, _ = sa.extend(dict(MAP), dict(INV), "scrambled", 3, CHARS, FEATS)
    assert a == b and ra["entries_added"] == 8
    added = {k: a[k] for k in ra["added"]}
    assert sorted(added.values()) == sorted(added) and all(k != v for k, v in added.items())
    assert sa.extend(MAP, INV, "scrambled", 4, CHARS, FEATS)[0] != a
    assert sa.coverage(a, INV)["types_true_vector"] == 0


def test_extension_refusals_and_collision_report():
    with pytest.raises(ValueError):
        sa.extend(MAP, INV, "other", 1, CHARS, FEATS)
    with pytest.raises(ValueError):
        sa.extend(MAP, {"z": 1, "ħ": 1}, "consistent", 1, CHARS, FEATS)          # one uncovered core: no derangement
    with pytest.raises(ValueError):
        sa.extend(MAP, {"z": 1, "ħ": 1}, "scrambled", 1, CHARS, FEATS)
    _, rep = sa.extend({"l": "lː", "lː": "l"}, {"l": 1, "lːː": 1, "ħ": 1, "β": 1}, "consistent", 1, {"ː"}, FEATS)
    assert any("lːː" in c for c in rep["collisions_involving_new_segments"])      # image lːːː has the vector of another segment


def test_split_core():
    assert sa.split_core("zˤː", {"ˤ", "ː"}) == ("z", "ˤː") and sa.split_core("ħ", {"ˤ", "ː"}) == ("ħ", "")


def test_check_extension_refuses_changed_or_empty_extensions():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dsc", os.path.join(ROOT, "experiments", "r9", "next", "derive_shuffle_ckpt.py"))
    src = open(spec.origin, encoding="utf-8").read()
    ns: dict = {}
    exec(src[src.index("def check_extension"):src.index("def main")], ns)          # the pure function only: the module imports torch lazily but its sibling at import
    ce = ns["check_extension"]
    assert ce({"z": "ʁ"}, {"z": "ʁ", "zˤ": "ʁˤ"}) == []
    assert ce({"z": "ʁ"}, {"z": "s", "zˤ": "ʁˤ"}) == ["entry 'z' changed"]
    assert ce({"z": "ʁ"}, {"zˤ": "ʁˤ"}) == ["entry 'z' changed", "nothing added"]
    assert "nothing added" in ce({"z": "ʁ"}, {"z": "ʁ"}) and ce({}, {"z": ""}) == ["entry 'z' is not a string pair"]


# ---- regressions from the final review (2026-12-11)
def test_extension_reports_what_each_image_loses_and_geminate_collisions():
    m = {"t": "aː", "aː": "t", "a": "s", "s": "a"}                             # the image of t already carries length
    _, rep = sa.extend(m, {"t": 5, "tː": 2, "ħ": 1, "β": 1}, "consistent", 1, CHARS, FEATS)
    assert rep["added"]["tː"] == "aːː" and any(set(c) >= {"t", "tː"} for c in rep["collisions_involving_new_segments"])   # the geminate has its singleton's vector
    _, rep = sa.extend(MAP, INV, "scrambled", 3, CHARS, FEATS)
    lost = rep["modifiers_lost_by_the_image"]
    assert all("mod_pharyngealized" in lost[k] for k in ("zˤ", "sˤ", "tˤ", "zˤː") if "ˤ" not in rep["added"][k])
    assert all(k not in lost or "mod_pharyngealized" not in lost[k] for k in ("zˤ", "sˤ", "tˤ", "zˤː") if "ˤ" in rep["added"][k])
    _, rep = sa.extend(MAP, INV, "consistent", 7, CHARS, FEATS)
    assert rep["modifiers_lost_by_the_image"] == {}                              # the relation-preserving map keeps every modifier


def test_merge_sums_inventories_and_the_command_refuses_collisions(tmp_path):
    import json
    assert sa.merge([{"z": 1, "a": 2}, {"z": 3, "ħ": 1}]) == {"z": 4, "a": 2, "ħ": 1}
    (tmp_path / "m.json").write_text(json.dumps({"t": "aː", "aː": "t", "a": "s", "s": "a"}))
    (tmp_path / "i1.json").write_text(json.dumps({"t": 5, "tː": 2}))
    (tmp_path / "i2.json").write_text(json.dumps({"ħ": 1, "β": 1}))
    inv = f"{tmp_path / 'i1.json'},{tmp_path / 'i2.json'}"
    assert sa.main(["extend", str(tmp_path / "m.json"), inv, "consistent", "1", str(tmp_path / "out.json")]) == 3
    assert not (tmp_path / "out.json").exists() and json.loads((tmp_path / "out.json.report.json").read_text())["status"] == "REFUSED"
    assert sa.main(["extend", str(tmp_path / "m.json"), inv, "consistent", "1", str(tmp_path / "out2.json"), "--allow-collisions"]) == 0
    assert json.loads((tmp_path / "out2.json.report.json").read_text())["status"] == "WRITTEN_WITH_COLLISIONS"
