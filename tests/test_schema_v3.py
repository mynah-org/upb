"""Structural tests of feature schema v3 against the known v2 collision fixtures (pure Python)."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402

V2_SHA = "de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f"
f2 = lambda s: v2.segment_feature_vector(s, version=2)  # noqa: E731
f3 = lambda s, **k: v3.segment_feature_vector(s, **k)  # noqa: E731
on = lambda vec: {v3.FEATURE_NAMES[i] for i, x in enumerate(vec) if x}  # noqa: E731


def test_vendored_v2_is_the_trained_source():
    assert hashlib.sha256((Path(v2.__file__)).read_bytes()).hexdigest() == V2_SHA


def test_v2_collision_fixtures_are_resolved():
    for a, b in [("p͡f", "t͡f"), ("t͡ʃ", "c͡ʃ"), ("d͡ʒ", "ɟ͡ʒ"), ("t͡ʂ", "ʈ͡ʂ"), ("ᵑǀ", "ǀ̃"), ("ᵑǃ", "ǃ̃"),
                 ("a˥˧˩", "a˥˩"), ("a͡ɪ", "a"), ("a͡ɪ", "a͡ʊ")]:
        assert f2(a) == f2(b) or (a, b) == ("a͡ɪ", "a͡ʊ"), (a, b)
        assert f3(a) != f3(b), (a, b)


def test_affricate_keeps_closure_and_release():
    a = on(f3("p͡f"))
    assert {"e1_place_bilabial", "e1_manner_stop", "e2_place_labiodental", "e2_manner_fricative", "two_phase"} <= a
    assert "e1_place_labiodental" not in a and "e2_manner_stop" not in a


def test_double_articulation_is_order_free_and_not_a_sequence():
    assert f3("k͡p") == f3("p͡k") and f3("ɡ͡b") == f3("b͡ɡ")
    a = on(f3("k͡p"))
    assert "double_articulation" in a and "two_phase" not in a and {"e1_place_velar", "e1_place_bilabial"} <= a
    assert f3("k͡p") != f3("k") and f3("k͡p") != f3("p")


def test_click_accompaniment():
    assert "mod_click_nasal" in on(f3("ᵑǀ")) and "mod_nasalized" not in on(f3("ᵑǀ"))
    assert "mod_prenasalized" in on(f3("ᵑɡ")) and "mod_click_nasal" not in on(f3("ᵑɡ"))
    assert "mod_voiced_diacritic" in on(f3("ᶢǁ")) and f3("ᶢǁ") != f3("ǁ")
    assert f3("b̥") != f3("p̥") and f2("b̥") == f2("p̥")
    assert len({tuple(f3(s)) for s in ("ǁ", "ᵑǁ", "ᶢǁ", "ǁʰ", "ᵑǁʰ", "ᶢǁʱ")}) == 6


def test_simple_segment_repeats_one_event():
    a = on(f3("ɖ"))
    assert {n[3:] for n in a if n.startswith("e1_")} == {n[3:] for n in a if n.startswith("e2_")}
    assert "two_phase" not in a


def test_four_states():
    known = {"stress": v3.KNOWN, "tone": v3.KNOWN, "quantity": v3.KNOWN}
    unann = {"stress": v3.UNKNOWN, "tone": v3.UNKNOWN, "quantity": v3.UNKNOWN}
    absent, unknown = on(f3("a", profile=known)), on(f3("a", profile=unann))
    assert "state_tone_known" in absent and "state_tone_known" not in unknown          # absent != unknown
    assert "state_tone_applicable" in unknown and "state_tone_applicable" not in on(f3("t", profile=known))
    assert "state_tone_applicable" in on(f3("m̩", profile=known))                       # syllabic nasal bears tone
    assert f3("a", profile=None) == f3("a", profile=v3.NULL_PROFILE)
    # an explicit mark makes the group known for that segment even under an unannotated profile
    marked = on(f3("a˥", profile=unann))
    assert {"state_tone_known", "tone_start_5", "tone_end_5"} <= marked
    assert "mod_long" in on(f3("aː", profile=unann)) and "state_quantity_known" in on(f3("aː", profile=unann))


def test_tone_marks_share_the_contour_lane():
    assert v3.lane(f3("á"), "tone") == v3.lane(f3("a˥"), "tone")
    assert v3.lane(f3("â"), "tone") == v3.lane(f3("a˥˩"), "tone") != v3.lane(f3("a˥˧˩"), "tone")


def test_profiles_from_labels():
    assert v3.profile_from_rows("en", ["hɛlˈoʊ wˈɜːld"] * 5) == {"stress": "known", "tone": "inapplicable", "quantity": "known"}
    assert v3.profile_from_rows("ha", ["sannu da zuwa"] * 5) == {"stress": "unknown", "tone": "unknown", "quantity": "unknown"}
    assert v3.profile_from_rows("yo", ["bá wò ni"] * 5)["tone"] == "known"
    assert v3.profile_from_rows("zz", ["a b"] * 3)["tone"] == "unknown"                 # undeclared language: never a false absent


def test_v3_refines_v2_on_a_broad_inventory():
    bases = [b for b in v2.BASES_V2 if b != "g"]
    mods = ["", "ː", "ʰ", "ʱ", "ʷ", "ʲ", "ˤ", "ʼ", "̃", "̥", "̩"]
    inv = [b + m for b in bases for m in mods] + [a + "͡" + b for a in "ptkbdɡcɟʈɖ" for b in "fsʃzʒʂɬpbkɡ"
                                                  if a != b and v2.BASES[a]["voice"] == v2.BASES[b]["voice"]] \
        + ["ᵑ" + c + m for c in "ʘǀǃǂǁ" for m in ("", "ʰ")] + ["ᶢ" + c for c in "ʘǀǃǂǁ"]
    by3 = {}
    for s in inv:
        by3.setdefault(tuple(f3(s)), []).append(s)
    for group in by3.values():
        assert len({tuple(f2(s)) for s in group}) == 1, group
    assert len(v3.collisions(inv, f3)) < len(v3.collisions(inv, f2))
    # remaining v3 collisions are only the documented order-free double articulations
    for group in v3.collisions(inv, f3):
        assert all("͡" in s for s in group) and len({frozenset(s.replace("͡", "")) for s in group}) == 1, group


def test_boundaries_and_dimension():
    assert {"word_initial", "word_final"} <= on(f3("a", word_initial=True, word_final=True))
    assert v3.FEATURE_DIM == sum(b - a for a, b in v3.LANES.values())
