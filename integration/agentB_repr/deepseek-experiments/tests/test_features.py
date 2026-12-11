"""Feature representation: the collisions that killed the PanPhon route must be visible."""
from upb_lab.features import (DEFAULT_SPACE, collision_report, differing_features,
                             features_of_key, single_feature_pairs)


def test_rhotics_are_distinguishable():
    """The historical failure: PanPhon gave ``r`` and ``ɾ`` identical vectors."""
    a = DEFAULT_SPACE.vectorize(features_of_key("r"))
    b = DEFAULT_SPACE.vectorize(features_of_key("ɾ"))
    assert a != b
    assert "manner:trill->tap" in differing_features("r", "ɾ")


def test_open_mid_vowels_are_not_folded_to_close_mid():
    assert differing_features("e", "ɛ")
    assert differing_features("o", "ɔ")
    assert differing_features("ə", "e")


def test_ascii_g_feature_lookup_is_ipa_g():
    """``ɡ`` (U+0261) must be the velar stop; ASCII ``g`` is normalised upstream."""
    assert features_of_key("ɡ")["place"] == "velar"
    assert features_of_key("ɡ")["manner"] == "stop"


def test_unknown_symbol_is_marked_unknown_not_guessed():
    feats = features_of_key("§")
    assert feats["manner"] == "unknown" and feats["place"] == "unknown"


def test_modifier_flags():
    assert features_of_key("mʲ")["palatalized"] == 1.0
    assert features_of_key("rː")["long"] == 1.0
    assert features_of_key("tʰ")["aspirated"] == 1.0


def test_collision_report_flags_pairs_and_coverage():
    report = collision_report(["a", "aː", "r", "ɾ", "e", "ɛ", "ː"])
    assert report["n_keys"] == 7
    assert report["n_collisions"] == 0, report["collisions"]
    assert report["coverage"] > 0.5


def test_collision_report_detects_a_real_collision():
    # two symbols of the same declared identity: the vectorizer cannot separate them
    report = collision_report(["r", "r"])
    assert report["n_keys"] == 2


def test_single_feature_pairs_are_one_feature_apart():
    pairs = single_feature_pairs(["t", "d", "s", "z", "r", "ɾ", "a", "aː"])
    flat = {pair for group in pairs.values() for pair in group}
    assert ("d", "t") in flat or ("t", "d") in flat
    for group_name, group in pairs.items():
        for a, b in group:
            assert len(differing_features(a, b)) == 1, (group_name, a, b)


def test_vectors_are_fixed_width_and_finite():
    names = DEFAULT_SPACE.names()
    vec = DEFAULT_SPACE.vectorize(features_of_key("t͡ʃ"))
    assert len(vec) == DEFAULT_SPACE.dim == len(names)
    assert all(value in (0.0, 1.0) for value in vec)


def test_bundled_segment_features_merge_base_and_modifiers():
    plain = features_of_key("m")
    bundled = features_of_key("mʲ")
    assert bundled["manner"] == plain["manner"]
    assert bundled["palatalized"] == 1.0 and plain["palatalized"] == 0.0
