"""Pure argument checks of the acquisition trainer (upbn/argcheck.py; trainer revision 7). The exclusion tests use
the trainer's REAL segmenter (upbn/phonetics_v2.py, pure Python) in the configuration every UPB encoder gives it:
an earlier version of this file used a stand-in that did not normalise as the segmenter does, and so passed while
a precomposed short vowel leaked."""
import argparse
import os
import sys
import unicodedata

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from upbn import argcheck as AC  # noqa: E402
from upbn import phonetics_v2 as v2  # noqa: E402

CFG = v2.SegmenterConfig(feature_version=2)                       # stress attached (the default of the encoders)
SEP = v2.SegmenterConfig(stress="separate", feature_version=2)    # stress as its own token
BREVE, TIE = "\u0306", "\u0361"


def seg(text, cfg=CFG):
    return [t.text for t in v2.segment_utterance(text, cfg)]


def sets(spec, cfg=CFG):
    return AC.exclusion_sets(spec, cfg)


def out(spec, text, cfg=CFG):
    return AC.row_exclusion(seg(text, cfg), sets(spec, cfg))


def test_a_long_segment_is_excluded_exactly_and_the_short_one_stays():
    assert out("tː", "atːa") == "segment" and out("tː", "ata") is None and out("tː", "atˑa") is None
    assert out("tˑ", "atˑa") == "segment" and out("tˑ", "atːa") is None


def test_every_length_is_asked_for_explicitly_and_covers_long_half_long_short_and_doubled():
    for row in ("ata", "atːa", "atˑa", "atta", "at ta", "ˈta", "at" + BREVE + "a"):
        assert out("t*", row) == "segment", row
    assert out("t*", "ada") is None and out("t*", "atˤa") is None            # another segment: a modifier makes a different core


def test_the_short_segment_alone_can_be_held_out_and_long_and_short_do_not_collapse():
    assert out("t!", "ata") == "segment" and out("t!", "atːa") is None
    assert out("t!", "atta") == "segment"                                    # a doubled form is two short tokens: it goes too
    s = sets("t!,dː")
    assert s["any"] == (set(), set()) and len(s["exact"][0]) == len(s["exact"][1]) == 2 and len(s["long"][1]) == 1
    assert AC.same_segment("t", "tː") and not AC.same_segment("t", "tː", quantity=True) and AC.same_segment("ˈtː", "tː", quantity=True)


def test_a_precomposed_short_vowel_is_read_after_decomposition():
    """U+0103 is a + breve in ONE code point: the segmenter returns it composed, and a check on the composed string
    saw no length mark — 'a*' let it through and the item 'ă' was refused."""
    composed = unicodedata.normalize("NFC", "a" + BREVE)
    assert len(composed) == 1 and seg("m" + composed) == ["m", composed]
    assert AC.identity(composed) == AC.identity("a" + BREVE) and AC.same_segment(composed, "a") and not AC.same_segment(composed, "a", quantity=True)
    assert out("a*", "m" + composed) == "segment" and out("a*", "ma" + BREVE) == "segment"
    assert out(composed, "m" + composed) == "segment" and out("a" + BREVE, "m" + composed) == "segment"
    assert out(composed, "ma") is None and out("a!", "m" + composed) is None and out("a!", "ma") == "segment"
    for contradictory in (composed + "*", composed + "!", "a" + BREVE + "*"):
        with pytest.raises(ValueError):
            sets(contradictory)


def test_ascii_g_is_the_segmenters_g_also_inside_a_precomposed_letter():
    """The segmenter replaces ASCII g AFTER composing: g + breve becomes U+011F first and keeps its ASCII base."""
    composed = unicodedata.normalize("NFC", "g" + BREVE)
    assert len(composed) == 1 and seg("a" + composed + "a")[1] == composed
    for item in ("g*", "ɡ*"):
        for row in ("aga", "aɡa", "a" + composed + "a", "aɡ" + BREVE + "a", "ag\u032aa"):       # the last: g with a dental mark, precomposable or not
            assert out(item, row) == ("segment" if "\u032a" not in row else None), (item, row)     # a modifier makes another segment; a length mark does not
        assert AC.token_excluded("g", sets(item)) and AC.token_excluded("ɡ", sets(item)) and AC.token_excluded(composed, sets(item))
    assert out(composed, "aɡ" + BREVE + "a") == "segment" and out("ɡ" + BREVE, "a" + composed + "a") == "segment" and out(composed, "aga") is None


def test_a_length_mark_is_the_same_before_or_after_a_tie_or_a_secondary_articulation():
    assert seg("t" + "ː" + TIE + "s") == ["t" + "ː" + TIE + "s"] and seg("t" + TIE + "sː") == ["t" + TIE + "sː"]
    for item, row in (("t" + TIE + "sː", "at" + "ː" + TIE + "sa"), ("t" + "ː" + TIE + "s", "at" + TIE + "sːa"), ("zˤː", "azːˤa"), ("zːˤ", "azˤːa"), ("tʰː", "atːʰa")):
        assert out(item, row) == "segment", (item, row)
    assert out("zˤː", "azˤa") is None and out("zˤː", "azːa") is None        # the short one, and the long PLAIN one, stay
    assert AC.same_segment("tʷˤ", "tˤʷ") and AC.same_segment("tˤʷ", "tˤʷˤ") and AC.same_segment("zˤ", "zˁ")       # order, repetition, two spellings
    assert not AC.same_segment("zˤ", "z") and not AC.same_segment("t" + TIE + "s", "t") and not AC.same_segment("t" + TIE + "s", "s")
    assert out("tː", "atːːa") == "segment" and out("t*", "atːːa") == "segment"          # the encoders hold "long" once: a repeated mark is the long segment


def test_a_row_with_a_token_that_is_not_one_well_formed_segment_is_removed_not_repaired():
    """A mark right after the tie bar makes the segmenter cut a tied segment ('t͡ːs' -> 't͡ː', 's'); a tie at the end
    of a word, a doubled tie, a lone tie, an unknown mark on a base cannot be read either. An earlier version joined
    the pieces and, in doing so, glued words together and lost excluded segments. With an exclusion active such a
    row is removed whatever the item: it cannot be shown clean."""
    assert seg("at" + TIE + "ːsa") == ["a", "t" + TIE + "ː", "s", "a"]
    rows = ["at" + TIE + "ːsa", "at" + TIE + " sa", "t" + TIE + TIE + "sa", TIE + "sa", "at" + TIE + "ː t" + TIE + "sa", "at" + TIE + "ː k" + TIE + "ː sa",
            "at" + TIE + ".sa", "at" + TIE + "ː.sa", "at" + TIE, "at\u0307a", "t" + TIE + "7a", "ma\u0301˩", "ma\u0300\u0301"]
    for row in rows:
        for item in ("q*", "s*", "a*", "t*", "t" + TIE + "s*", "t" + TIE + "sː", "kː"):
            assert out(item, row) in ("segment", "doubled", "unreadable"), (item, row)      # never kept
        assert out("q*", row) == "unreadable", row                                          # nothing of q in it: removed as unreadable, and said so
        assert out("", row) is None                                                         # no exclusion: no row is touched
    for row in ("at" + TIE + "ːˈsa", "at" + TIE + "ˈsa"):
        assert out("q*", row, SEP) == "unreadable" and out("s*", row, SEP) == "segment"
    assert out("q*", "at" + TIE + "sa") is None and out("q*", "ata.ta ˈma") is None        # well-formed rows stay
    assert AC.unreadable("t" + TIE + "s") is None and AC.unreadable("ç") is None and AC.unreadable("a˥˩") is None and AC.unreadable("a\u0301") is None
    s_ = sets("q*")
    assert AC.token_excluded("t" + TIE, s_) and AC.token_excluded("t\u0307", s_) and not AC.token_excluded("t", s_) and not AC.token_excluded(".", s_)
    assert not AC.token_excluded("t" + TIE, sets(""))


def test_a_long_item_also_excludes_the_segment_written_doubled():
    assert out("zˤː", "azˤzˤa") == "doubled" and out("zˤː", "azˤ zˤa") == "doubled" and out("tː", "ˈatˈta") == "doubled"
    assert out("zˤː", "azˤazˤa") is None and out("zˤː", "azˤzˁa") == "doubled"   # not adjacent: two short ones; adjacency is on the canonical core
    assert out("zˤː", "azzˤa") is None                                           # different segments
    assert out("tˑ", "atta") is None and out("tː", "atˑta") is None and out("tː", "attˑa") is None   # doubled means two SHORT ones, of a LONG item
    assert out("tː", "attta") == "doubled" and out("zˤː", "azˤːzˤa") == "segment"


def test_stress_as_its_own_token_and_punctuation_do_not_hide_a_doubled_segment():
    assert seg("atˈta", SEP) == ["a", "t", "ˈ", "t", "a"]
    assert out("tː", "atˈta", SEP) == "doubled" and out("tː", "at ˈta", SEP) == "doubled" and out("t*", "ˈta", SEP) == "segment"
    assert seg("at.ta") == ["a", "t", ".", "t", "a"] and out("tː", "at.ta") == "doubled" and out("tː", "at,ta") == "doubled"
    assert out("tː", "at.da") is None and out("tː", "ata.ta") is None
    for row in ("at. ta", "at? ta", "at; ta", "a(t) (t)a"):                    # also across a sentence end: deliberate over-removal, stated in the rule
        assert out("tː", row) == "doubled", row
    assert not AC._is_filler(".˥") and out("q*", "at.˥ta") == "unreadable" and out("tː", "at.˥ta") == "unreadable"   # a tone letter on punctuation is not a filler; nothing is doubled ACROSS an unreadable token


def test_tone_notations_of_one_tone_are_one_segment_and_another_tone_is_another():
    high_mark, high_letter = "a\u0301", "a˥"
    assert AC.same_segment(high_mark, high_letter) and AC.same_segment(high_letter, "a˥˥")
    assert not AC.same_segment("a˥", "a˩") and not AC.same_segment("a˥", "a") and not AC.same_segment("a˥˩", "a˩˥")
    assert AC.same_segment("a\u0302", "a˥˩") and AC.same_segment("a\u030c", "a˩˥") and not AC.same_segment("a\u0302", "a\u030c")     # falling, rising
    assert out(high_mark + "*", "ma˥") == "segment" and out("a˥*", "ma˥˥") == "segment" and out("a˥*", "ma") is None and out("a˥*", "ma˩") is None
    assert out("a\u0302*", "ma˥˩") == "segment" and out("a\u0302*", "ma˩˥") is None
    for ambiguous in ("a\u0301˩*", "a\u0300\u0301*"):                        # a mark AND a letter, or two marks: which tone is meant is not decidable
        with pytest.raises(ValueError, match="tone"):
            sets(ambiguous)
    assert AC.same_segment("tːˑ", "tˑː", quantity=True)


@pytest.mark.parametrize("item", ["t", "zˤ", "a"])
def test_a_bare_item_is_refused_because_its_meaning_changed(item):
    with pytest.raises(ValueError, match="does not say which lengths"):
        sets(item)
    with pytest.raises(ValueError, match="does not say which lengths"):
        sets("q*," + item)


@pytest.mark.parametrize("item", ["tt*", "tt", "t t*", "t *", "t !", "a:", "a:*", "a:ː", "(t)ː", "t!!", "t!*", ".*", ",*", "Q*", "7*", "t" + TIE + "*", "t" + TIE + "s" + TIE + "*",
                                  "\u0303*", "ː*", "ˈa*", "ˌtː", "ᵑ*", "*", "!", "aː*", "aː!", "tˑ!", "t\u0327*", "t\u0307*", "a\u0336*"])
def test_items_that_are_not_exactly_one_real_segment_or_contradict_their_suffix_are_refused(item):
    for cfg in (CFG, SEP):
        with pytest.raises(ValueError):
            sets(item, cfg)


@pytest.mark.parametrize("cfg", [v2.SegmenterConfig(), v2.SegmenterConfig(sequential_modifiers=("ː",), feature_version=2), v2.SegmenterConfig(keep_punctuation=False, feature_version=2),
                                 v2.SegmenterConfig(canonicalize_ascii_g=False, feature_version=2)])
def test_a_segmenter_configuration_the_exclusion_is_not_defined_for_is_refused(cfg):
    with pytest.raises(ValueError, match="not supported"):
        sets("t*", cfg)
    assert not AC.active(sets("", cfg)) and sets("", cfg)["as_written"] == []       # no exclusion asked: nothing to refuse


def test_real_segments_are_accepted_recorded_as_written_and_the_record_reads_back_the_same():
    spec = "q*, ħ* ,zˤː,t!,t" + TIE + "s*,ç*,g*,ᵻ*,ᵑǁ*"
    s = sets(spec)
    assert s["as_written"] == sorted(["q*", "ħ*", "zˤː", "t!", "t" + TIE + "s*", "ç*", "ɡ*", "ᵻ*", "ᵑǁ*"])        # short-only stays 't!'; ASCII g is the segmenter's ɡ
    again = sets(",".join(s["as_written"]))
    assert AC.same_exclusion(again, s) and again["as_written"] == s["as_written"]
    assert sets("g" + BREVE)["as_written"] == sets("ɡ" + BREVE)["as_written"] and sets("t*,t*, t* ,")["as_written"] == ["t*"]     # g out of a precomposed letter; repeats and empty items
    for spelling_a, spelling_b in (("zˤ*", "zˁ*"), ("tʷˤ*", "tˤʷ*"), ("tː" + TIE + "s", "t" + TIE + "sː"), ("g*", "ɡ*")):
        assert AC.same_exclusion(sets(spelling_a), sets(spelling_b)), (spelling_a, spelling_b)
    assert not AC.same_exclusion(sets("a\u0301*"), sets("a˥*"))       # one segment for the structured featuriser, two notations for the flat one: a resume gives the item as recorded (a refusal, never a wrong acceptance)
    assert not AC.same_exclusion(sets("t*"), sets("t!")) and not AC.same_exclusion(sets("t*"), sets("t*,d*"))
    for nothing in (",", " , ,"):
        with pytest.raises(ValueError, match="names no segment"):
            sets(nothing)
    assert out("ç*", "iç") == "segment" and out("ç*", "ic") is None and out("ᵻ*", "tᵻ") == "segment" and out("ᵑǁ*", "aᵑǁa") == "segment" and out("ᵑǁ*", "aǁa") is None
    assert out("", "atta") is None and out("q*,ħ*", "aqːa") == "segment" and out("q*,ħ*", "aka") is None


def test_each_featuriser_alone_ignores_position_stress_state_and_keeps_quantity_apart():
    """The match is an OR over the two featurisers, which would hide a bit wrongly kept in one of them: each is
    checked by itself here (flat = index 0, structured = index 1)."""
    for k in (0, 1):
        t = AC.identity("t")[k]
        for variant in ("ˈt", "ˌt"):
            assert AC.identity(variant)[k] == t, (k, variant)                   # stress
        for variant in ("tː", "tˑ", "t" + BREVE):
            v = AC.identity(variant)[k]
            assert v[0] == t[0] and v[1] != t[1], (k, variant)                  # same core (annotation-state bits included), another quantity
        assert AC.identity("tˤ")[k][0] != t[0] and AC.identity("d")[k][0] != t[0]
    a_first = [x.text for x in v2.segment_utterance("ta at", CFG)]
    assert a_first == ["t", "a", "a", "t"]                                      # position in the word is not in the identity (computed without it)


def test_whatever_the_encoders_read_as_one_segment_is_one_segment_here():
    """The classes a hand-written canonical form missed (final independent pass on the branch): each pair below has
    the same feature vector under the flat or the structured featuriser, so an item written one way removes a row
    written the other way."""
    for item, row in (("a*", "ma" + TIE + "a"), ("p" + TIE + "k*", "ak" + TIE + "pa"), ("ɫ*", "alˠa"), ("ɫ*", "al\u0334a"), ("tː", "atːːa"), ("pⁿ*", "aᵑpa"),
                      ("k" + TIE + "p*", "ak" + TIE + "ba"), ("p" + TIE + "f*", "at" + TIE + "fa")):
        assert out(item, row) == "segment", (item, row)
    assert out("ɫː", "alˠlˠa") == "doubled" and out("tː", "at" + TIE + "ta") == "doubled" and out("tː", "at\u200dta") == "doubled"   # doubled by the same identity; one tied token of the two
    assert out("tː", "at" + TIE + "sa") is None and out("t*", "at" + TIE + "sa") is None and out("dː", "at" + TIE + "ta") is None
    assert AC.token_excluded("t" + TIE + "t", sets("tː")) and AC.token_excluded("a" + TIE + "a", sets("a*")) and not AC.token_excluded("t" + TIE + "s", sets("tː"))


def test_one_segment_alone_for_the_vocabulary_rows():
    s = sets("t*,dː,z!,ç*")
    assert AC.token_excluded("tː", s) and AC.token_excluded("ˈt", s) and AC.token_excluded("dː", s) and AC.token_excluded("z", s) and AC.token_excluded("ç", s)
    assert not AC.token_excluded("d", s) and not AC.token_excluded("zː", s) and not AC.token_excluded("s", s) and not AC.token_excluded("c", s)


def test_the_star_form_removes_every_row_revision_6_removed_and_the_rows_it_let_through():
    """Up to revision 6 a bare item removed a row when a token's key, with stress and the LONG mark stripped, equalled
    the item as a string. On rows whose tokens are all well-formed segments 'X*' removes those rows (never fewer)
    and also the half-long and extra-short forms, the second spelling of a modifier and another order of the
    modifiers, which that comparison let through. A row with a malformed token is removed by revision 7 whatever
    the item (another test), which revision 6 did not do: the two are not comparable there."""
    def rev6(items, row):
        excl = {v2.base_segment_key(v2.normalize_ipa(x, CFG)) for x in items}
        return any(v2.base_segment_key(t.text).replace("ː", "") in excl for t in v2.segment_utterance(row, CFG))
    same = ["aħa", "aħːa", "aʕa", "aqa", "aqːa", "azˤa", "azˤːa", "ata", "ˈħa", "ah a", "aχa", "asˤːa", "azˤzˤa"]
    more = {"aħˑa": ["ħ", "ʕ"], "aħ" + BREVE + "a": ["ħ", "ʕ"], "azˁa": ["ðˤ", "tˤ", "rˤ", "zˤ", "sˤ"], "atʷˤa": ["tˤʷ"]}
    for items in (["ħ", "ʕ"], ["q", "ħ", "ʕ"], ["ðˤ", "tˤ", "rˤ", "zˤ", "sˤ"], ["zˤ", "sˤ"]):
        star = sets(",".join(i + "*" for i in items))
        for row in same:
            assert AC.is_excluded(seg(row), star) == rev6(items, row), (items, row)
        for row in list(same) + list(more):
            assert AC.is_excluded(seg(row), star) or not rev6(items, row), (items, row)      # never fewer than revision 6
    for row, items in more.items():
        assert not rev6(items, row) and AC.is_excluded(seg(row), sets(",".join(i + "*" for i in items))), row


def test_pairs_of_an_option_are_parsed_and_malformed_ones_refused():
    assert AC.parse_pairs("q:k, ħ : h ,zˤ:z", "--twin-pairs") == {"q": "k", "ħ": "h", "zˤ": "z"}
    assert AC.parse_pairs("q:k,,", "--twin-pairs") == {"q": "k"}
    for bad in ("", " , ", "q", "q:", ":k", "q:k:x", "q:q", "q:k,q:g", " : "):
        with pytest.raises(ValueError):
            AC.parse_pairs(bad, "--twin-pairs")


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
