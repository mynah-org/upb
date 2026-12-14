import importlib.util
import re
from collections import Counter
from pathlib import Path
import unicodedata


MODULE_PATH = Path(__file__).parents[1] / "experiments/prosody/compare_g1_ipa_frontends.py"
SPEC = importlib.util.spec_from_file_location("compare_g1_ipa_frontends", MODULE_PATH)
compare = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(compare)


class FakeRuleG2P:
    @staticmethod
    def norm_word(word, pre=None):
        return word


class PartialHyphenRuleG2P:
    @staticmethod
    def norm_word(word, pre=None):
        return word.replace("-", "", 1)


class LossyNormRuleG2P:
    @staticmethod
    def norm_word(word, pre=None):
        return "c" if word == "ab" else word


class EqualLengthLossyNormRuleG2P:
    @staticmethod
    def norm_word(word, pre=None):
        return "a" if word == "á" else word


class FakeBackend:
    rules = {"a": "a", "b": "b", "c": "c", "x": "x"}
    rewrites = [(re.compile("ab"), "x")]

    def phonemize(self, words):
        out = []
        for word in words:
            value = "".join(self.rules.get(ch, ch) for ch in word).replace("'", "")
            value = self.rewrites[0][0].sub(self.rewrites[0][1], value)
            out.append(unicodedata.normalize("NFC", value))
        return out


class EmitsApostropheBackend(FakeBackend):
    rules = {"a": "a'"}

    def phonemize(self, words):
        return [unicodedata.normalize("NFC", "a") for _ in words]


class FakeIpaWords:
    STRESS = re.compile("[ˈˌ]")

    @staticmethod
    def tie(ipa):
        return ipa.replace("ts", "t͡s")

    @staticmethod
    def clean(ipa, keep_stress=False):
        value = ipa.strip().replace(" ", "").replace("-", "")
        if not keep_stress:
            value = FakeIpaWords.STRESS.sub("", value)
        return FakeIpaWords.tie(value)


def test_trace_matches_regex_rewrite_and_nfc():
    traced, events, matches = compare.trace_rule_word("ab", FakeBackend(), FakeRuleG2P)
    assert matches
    assert traced == "x"
    assert not events.get("trace_implementation_mismatch")


def test_unexpected_equal_length_normalization_is_fail_closed():
    _traced, events, _matches = compare.trace_rule_word("á", FakeBackend(), EqualLengthLossyNormRuleG2P)
    assert events["input_unexpected_norm_mutation"] == 1
    selected = compare.unsafe_input_mutations(events)
    assert compare.classify_route({}, selected, historical_unknown=0, alignment_ok=True) == "UNSAFE_TRANSFORM"


def test_words_of_cleanup_is_explicitly_audited():
    events = compare.audit_words_of('"hello, world"', ["hello", "world"])
    assert events["orthography_edge_punctuation_stripped"] == 2
    unexpected = compare.audit_words_of("$hello", ["hello"])
    assert unexpected["orthography_edge_unexpected_stripped"] == 1
    assert compare.classify_route({}, compare.unsafe_input_mutations(unexpected), 0, True) == "UNSAFE_TRANSFORM"
    assert compare.audit_words_of("one two", ["one", "two"]) == {}


def test_schema_lanes_canonicalize_tone_but_retain_modifiers():
    from upbn import schema_v3

    level = compare.schema_metrics("a˥", schema_v3)
    combining = compare.schema_metrics("á", schema_v3)
    assert level["tone_signature"] == combining["tone_signature"]

    click_plain = compare.schema_metrics("ǀa", schema_v3)
    click_nasal = compare.schema_metrics("ᵑǀa", schema_v3)
    assert click_plain["modifier_signature"] != click_nasal["modifier_signature"]


def test_v2_bearer_table_and_nonbearer_anchor_are_used():
    from upbn import schema_v3

    vowel = compare.schema_metrics("ᵻ", schema_v3)
    assert vowel["bearer_signature"]
    assert vowel["quantity_events"] == 0
    assert compare.schema_metrics("ˈkpa", schema_v3)["stress_active_signature"] != compare.schema_metrics("kˈpa", schema_v3)["stress_active_signature"]


def test_lane_identity_is_anchored_to_segment_positions():
    from upbn import schema_v3

    assert compare.schema_metrics("kóko", schema_v3)["tone_anchor_signature"] != compare.schema_metrics("kokó", schema_v3)["tone_anchor_signature"]
    assert compare.schema_metrics("ˈbaba", schema_v3)["stress_anchor_signature"] != compare.schema_metrics("baˈba", schema_v3)["stress_anchor_signature"]
    assert compare.schema_metrics("baːba", schema_v3)["quantity_anchor_signature"] != compare.schema_metrics("babaː", schema_v3)["quantity_anchor_signature"]
    assert compare.schema_metrics("kpá", schema_v3)["tone_active_signature"] == compare.schema_metrics("k͡pá", schema_v3)["tone_active_signature"]
    assert compare.schema_metrics("kpaˈta", schema_v3)["stress_active_signature"] == compare.schema_metrics("k͡paˈta", schema_v3)["stress_active_signature"]
    assert compare.schema_metrics("kpaː", schema_v3)["quantity_active_signature"] == compare.schema_metrics("k͡paː", schema_v3)["quantity_active_signature"]
    assert compare.schema_metrics("kpá", schema_v3)["bearer_signature"] == compare.schema_metrics("k͡pá", schema_v3)["bearer_signature"]
    assert len(compare.schema_metrics("babak", schema_v3)["bearer_signature"]) != len(compare.schema_metrics("bak", schema_v3)["bearer_signature"])
    assert compare.schema_metrics("ˈbaba", schema_v3)["stress_active_signature"] != compare.schema_metrics("baba", schema_v3)["stress_active_signature"]
    assert compare.schema_metrics("atːa", schema_v3)["quantity_active_signature"] != compare.schema_metrics("ata", schema_v3)["quantity_active_signature"]
    assert compare.schema_metrics("ńa", schema_v3)["tone_active_signature"] != compare.schema_metrics("na", schema_v3)["tone_active_signature"]
    assert compare.schema_metrics("m̩toto", schema_v3)["syllabic_active_signature"] != compare.schema_metrics("mtoto", schema_v3)["syllabic_active_signature"]
    assert compare.schema_metrics("ˈkpa", schema_v3)["stress_active_signature"] == compare.schema_metrics("ˈk͡pa", schema_v3)["stress_active_signature"]


def test_clean_trace_matches_the_pinned_clean_contract():
    for keep_stress in (True, False):
        traced, _ = compare.trace_ipa_clean(" ˈts- ", keep_stress, FakeIpaWords)
        assert traced == FakeIpaWords.clean(" ˈts- ", keep_stress)


def test_route_status_predicate_does_not_promote_zero_events():
    assert compare.classify_route({"trace_implementation_mismatch": 0}, {}, historical_unknown=0, alignment_ok=True) == compare.CANDIDATE_CLEAN_ROUTE
    assert compare.classify_route({}, {"affricate_tie_normalized": 1}, historical_unknown=0, alignment_ok=True) == "TRANSFORM_NON_IDENTITY"
    assert compare.classify_route({}, {"punctuation_passthrough_cleaned": 1}, historical_unknown=0, alignment_ok=True) == "UNSAFE_TRANSFORM"
    assert compare.classify_route({}, {}, historical_unknown=1, alignment_ok=True) == "UNSAFE_TRANSFORM"
    assert compare.classify_route({}, {}, historical_unknown=0, alignment_ok=True, control_cleanup={"schema_unknown": 1}) == "UNSAFE_TRANSFORM"
    assert compare.classify_route({}, {}, historical_unknown=0, alignment_ok=False) == "WORD_ALIGNMENT_MISMATCH"


def test_rule_trace_records_apostrophe_stripping_as_unsafe():
    traced, events, matches = compare.trace_rule_word("a", EmitsApostropheBackend(), FakeRuleG2P)
    assert matches
    assert events["apostrophe_stripped"] == 1
    assert compare.classify_route(events, {}, historical_unknown=0, alignment_ok=True) == "UNSAFE_TRANSFORM"


def test_partial_hyphen_loss_is_audited():
    _traced, events, _matches = compare.trace_rule_word("a--", FakeBackend(), PartialHyphenRuleG2P)
    assert events["input_hyphen_removed"] == 1
    assert compare.classify_route({}, events, historical_unknown=0, alignment_ok=True) == "UNSAFE_TRANSFORM"


def test_net_loss_inside_replacement_is_audited():
    _traced, events, _matches = compare.trace_rule_word("ab", FakeBackend(), LossyNormRuleG2P)
    assert events["input_lossy_norm_deletion"] == 1
    selected = compare.unsafe_input_mutations(events)
    assert selected["input_lossy_norm_deletion"] == 1
    assert compare.classify_route({}, selected, historical_unknown=0, alignment_ok=True) == "UNSAFE_TRANSFORM"


def test_production_stats_use_active_all_segment_events():
    from upbn import schema_v3

    historical = compare.schema_metrics("ˈbaba", schema_v3)
    mit = compare.schema_metrics("baba", schema_v3)
    stats = Counter()
    compare.update_comparison_stats(
        stats, historical, mit, historical, mit,
        ["ˈbaba"], ["baba"], ["baba"], schema_v3,
    )
    assert stats["stress_identity_rows"] == 0
    assert stats["syllabic_identity_rows"] == 1
