"""Pure argument checks of the acquisition trainer (upbn/argcheck.py; trainer revision 7). The exclusion tests use
the trainer's REAL segmenter (upbn/phonetics_v2.py, pure Python): an earlier version of this file used a stand-in
that did not normalise as the segmenter does, and so passed while a precomposed short vowel leaked."""
import argparse
import os
import sys
import unicodedata

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from upbn import argcheck as AC  # noqa: E402
from upbn import phonetics_v2 as v2  # noqa: E402

CFG = v2.SegmenterConfig()
CFG2 = v2.SegmenterConfig(feature_version=2)
BREVE, TIE = "\u0306", "\u0361"


def seg(text, cfg=CFG):
    return [t.text for t in v2.segment_utterance(text, cfg)]


def sets(spec, cfg=CFG):
    return AC.exclusion_sets(spec, cfg)


def out(spec, text, cfg=CFG):
    return AC.row_exclusion(seg(text, cfg), sets(spec, cfg), cfg.feature_version)


def test_a_long_segment_is_excluded_exactly_and_the_short_one_stays():
    assert out("tː", "atːa") == "segment" and out("tː", "ata") is None and out("tː", "atˑa") is None
    assert out("tˑ", "atˑa") == "segment" and out("tˑ", "atːa") is None


def test_every_length_is_asked_for_explicitly_and_covers_long_half_long_short_and_doubled():
    for row in ("ata", "atːa", "atˑa", "atta", "at ta", "ˈta"):
        assert out("t*", row) == "segment", row
    assert out("t*", "ada") is None and out("t*", "atˤa") is None            # another segment: a modifier makes a different core


def test_the_short_segment_alone_can_be_held_out_and_long_and_short_do_not_collapse():
    assert out("t!", "ata") == "segment" and out("t!", "atːa") is None
    assert out("t!", "atta") == "segment"                                    # a doubled form is two short tokens: it goes too
    s = sets("t!,dː")
    assert s["exact"] == {(AC.canonical("t")[0], ()), (AC.canonical("d")[0], ("ː",))} and s["any"] == set()


def test_a_precomposed_short_vowel_is_read_after_decomposition():
    """U+0103 is a + breve in ONE code point: the segmenter returns it composed, and a check on the composed string
    saw no length mark — 'a*' let it through and the item 'ă' was refused."""
    composed = unicodedata.normalize("NFC", "a" + BREVE)
    assert len(composed) == 1 and seg("m" + composed) == ["m", composed]
    assert AC.canonical(composed) == AC.canonical("a" + BREVE) == ((("a",), (), (), ()), (BREVE,))
    assert out("a*", "m" + composed) == "segment" and out("a*", "ma" + BREVE) == "segment"
    assert out(composed, "m" + composed) == "segment" and out("a" + BREVE, "m" + composed) == "segment"
    assert out(composed, "ma") is None and out("a!", "m" + composed) is None and out("a!", "ma") == "segment"
    for contradictory in (composed + "*", composed + "!", "a" + BREVE + "*"):
        with pytest.raises(ValueError):
            sets(contradictory)


def test_a_length_mark_is_the_same_before_or_after_a_tie_or_a_secondary_articulation():
    assert seg("t" + "ː" + TIE + "s") == ["t" + "ː" + TIE + "s"] and seg("t" + TIE + "sː") == ["t" + TIE + "sː"]
    for item, row in (("t" + TIE + "sː", "at" + "ː" + TIE + "sa"), ("t" + "ː" + TIE + "s", "at" + TIE + "sːa"), ("zˤː", "azːˤa"), ("zːˤ", "azˤːa"), ("tʰː", "atːʰa")):
        assert out(item, row) == "segment", (item, row)
    assert out("zˤː", "azˤa") is None and out("zˤː", "azːa") is None        # the short one, and the long PLAIN one, stay
    assert AC.canonical("tʷˤ")[0] == AC.canonical("tˤʷ")[0] and AC.canonical("zˤ")[0] == AC.canonical("zˁ")[0]     # modifier order, two spellings of one modifier
    assert AC.canonical("zˤ")[0] != AC.canonical("z")[0] and AC.canonical("t" + TIE + "s")[0] != AC.canonical("t")[0]
    assert AC.canonical("tːː")[1] == ("ː", "ː") and out("tː", "atːːa") is None and out("t*", "atːːa") == "segment"   # overlong is its own quantity


def test_a_long_item_also_excludes_the_segment_written_doubled_inside_a_word_or_across_a_boundary():
    assert out("zˤː", "azˤzˤa") == "doubled" and out("zˤː", "azˤ zˤa") == "doubled" and out("tː", "ˈatˈta") == "doubled"
    assert out("zˤː", "azˤazˤa") is None and out("zˤː", "azˤzˁa") == "doubled"   # not adjacent: two short ones; adjacency is on the canonical core
    assert out("zˤː", "azzˤa") is None and out("tˑ", "atta") is None            # different segments; a half-long item is not a doubled one
    assert out("zˤː", "azˤːzˤa") == "segment"


@pytest.mark.parametrize("item", ["t", "zˤ", "a"])
def test_a_bare_item_is_refused_because_its_meaning_changed(item):
    with pytest.raises(ValueError, match="does not say which lengths"):
        sets(item)
    with pytest.raises(ValueError, match="does not say which lengths"):
        sets("q*," + item)


@pytest.mark.parametrize("item", ["tt*", "tt", "t t*", "a:", ".*", ",*", "Q*", "7*", "t" + TIE + "*", "\u0303*", "ː*", "ˈa*", "ˌtː", "ᵑ*", "*", "!", "aː*", "aː!", "tˑ!"])
def test_items_that_are_not_exactly_one_real_segment_or_contradict_their_suffix_are_refused(item):
    for cfg in (CFG, CFG2):
        with pytest.raises(ValueError):
            sets(item, cfg)


def test_real_segments_with_ties_modifiers_and_a_cedilla_are_accepted_and_recorded_as_written():
    s = sets("q*, ħ* ,zˤː,t!,t" + TIE + "s*,ç*,g*")
    assert s["as_written"] == sorted(["q*", "ħ*", "zˤː", "t!", "t" + TIE + "s*", "ç*", "ɡ*"])        # short-only stays 't!'; ASCII g is the segmenter's ɡ
    assert out("ç*", "iç") == "segment" and out("ç*", "ic") is None and out("ç*", "iç", CFG2) == "segment"
    assert out("g*", "aɡa") == "segment" and out("g*", "aga") == "segment"
    assert sets("") == {"any": set(), "exact": set(), "as_written": []} and out("", "atta") is None
    assert out("q*,ħ*", "aqːa") == "segment" and out("q*,ħ*", "aka") is None


def test_one_segment_alone_for_the_vocabulary_rows():
    s = sets("t*,dː,z!")
    assert AC.token_excluded("tː", s) and AC.token_excluded("ˈt", s) and AC.token_excluded("dː", s) and AC.token_excluded("z", s)
    assert not AC.token_excluded("d", s) and not AC.token_excluded("zː", s) and not AC.token_excluded("s", s)


def test_the_rows_of_the_revision_6_holdouts_are_the_same_under_the_star_form():
    """Up to revision 6 a bare item removed every row holding the segment at any length (the long mark was stripped
    before the comparison). 'X*' must remove exactly those rows."""
    rows = ["aħa", "aħːa", "aʕa", "aqa", "aqːa", "azˤa", "azˤːa", "ata", "ˈħa", "ah a", "aχa"]
    def rev6(items, row):
        excl = {v2.base_segment_key(v2.normalize_ipa(x, CFG)) for x in items}
        return any(v2.base_segment_key(t.text).replace("ː", "") in excl for t in v2.segment_utterance(row, CFG))
    for items in (["ħ", "ʕ"], ["q", "ħ", "ʕ"], ["ðˤ", "tˤ", "rˤ", "zˤ", "sˤ"]):
        star = sets(",".join(i + "*" for i in items))
        for row in rows:
            assert AC.is_excluded(seg(row), star) == rev6(items, row), (items, row)


def test_case_nan_and_infinite_arguments_are_named():
    a = argparse.Namespace(twin_keep_weight=float("nan"), ema_decay=float("nan"), twin_weight=1.0, history_noise=float("inf"), clip=-float("inf"), steps=1000, twin_pairs="q:k", lr=None)
    assert AC.non_finite(a) == ["clip", "ema_decay", "history_noise", "twin_keep_weight"]
    assert AC.non_finite(argparse.Namespace(x=0.0, y=-1.5, n=3, s="nan")) == []


def test_case_a_resume_must_use_the_manifests_the_run_started_with_in_the_same_roles():
    now = {r: (f"/data/{r}.jsonl", f"{i}" * 64) for i, r in enumerate(AC.MANIFEST_ROLES)}
    by_role = {"by_role": {r: sha for r, (_, sha) in now.items()}}
    assert AC.manifest_problem(by_role, now) is None
    swapped = {**now, "donor_manifest": ("/data/other.jsonl", "9" * 64)}
    assert "donor_manifest" in AC.manifest_problem(by_role, swapped)
    roles_swapped = {**now, "donor_manifest": now["donor_dev_manifest"], "donor_dev_manifest": now["donor_manifest"]}
    assert "donor_manifest" in AC.manifest_problem(by_role, roles_swapped)
    old = {p: sha for p, sha in now.values()}                                # a record of revision 6: path -> hash, in role order
    assert AC.manifest_problem(old, now) is None
    assert AC.manifest_problem(old, {r: (p + ".moved", sha) for r, (p, sha) in now.items()}) is None   # moved, same contents, same roles
    assert AC.manifest_problem(old, swapped) is not None
    assert "donor_manifest" in AC.manifest_problem(old, roles_swapped)       # the old record sees a swap of roles too
    shared = dict(list(old.items())[:3])                                     # two roles shared a path: three keys, no roles
    assert "roles" in AC.manifest_problem(shared, now)
    for bad in (None, {}, [], "x", {"by_role": {}}):
        assert AC.manifest_problem(bad, now) is not None


def test_a_damaged_or_malformed_manifest_record_is_refused():
    now = {r: (f"/data/{r}.jsonl", f"{i}" * 64) for i, r in enumerate(AC.MANIFEST_ROLES)}
    old = {p: sha for p, sha in now.values()}
    assert AC.manifest_problem(old, now) is None
    for by_role in (None, "bad", [], 3):
        assert "damaged" in AC.manifest_problem({**old, "by_role": by_role}, now)            # a broken by_role must not fall back to the four paths
    assert AC.manifest_problem({**old, "/data/fifth.jsonl": "5" * 64}, now) is not None           # five paths: no roles can be read
    assert AC.manifest_problem({**dict(list(old.items())[:3]), "/x": None}, now) is not None      # a hash that is not a string
