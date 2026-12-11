"""IPA normalization / segmentation contracts."""
from upb_lab import ipa


def test_normalize_folds_ascii_g_and_merges_space():
    assert ipa.normalize_ipa("  a  b ") == "a b"
    assert ipa.normalize_ipa("ga") == "ɡa"
    # composed vs decomposed tilde must agree (NFC)
    composed = "ã"
    decomposed = "a\u0303"
    assert ipa.normalize_ipa(composed) == ipa.normalize_ipa(decomposed)


def test_segment_splits_stress_and_length():
    segs = ipa.segments("ˈperːo")
    assert [s.base for s in segs] == ["p", "e", "r", "o"]
    assert segs[0].stress == "ˈ"
    assert segs[0].word_initial is True
    assert segs[2].modifiers == ("ː",)


def test_tie_bar_is_one_segment():
    segs = ipa.segments("t͡ʃa")
    assert [s.base for s in segs] == ["t͡ʃ", "a"]
    assert segs[0].bundled == "t͡ʃ"


def test_modifiers_attach_to_their_base():
    segs = ipa.segments("mʲa")
    assert segs[0].base == "m"
    assert segs[0].modifiers == ("ʲ",)
    assert segs[0].bundled == "mʲ"


def test_fused_scheme_glues_the_marker():
    fused = ipa.symbols("ˈma ma", "seg_comp_fused")
    assert fused[0] == "▁ˈ" and "▁m" in fused
    assert ipa.WORD_START not in fused
    assert ipa.word_initial_positions("ma", "seg_seq") == [0]


def test_word_marker_only_at_word_start():
    keys = ipa.symbols("ˈma ma", "seg_seq")
    assert keys[0] == ipa.WORD_START
    assert keys.count(ipa.WORD_START) == 2
    # the second word's marker sits right after the first word's last symbol
    second = [i for i, k in enumerate(keys) if k == ipa.WORD_START][1]
    assert keys[second - 1] == "a"
    assert keys[second + 1] == "m"


def test_roles_line_up_with_symbols():
    for scheme in ipa.SCHEMES:
        keys = ipa.symbols("ˈperːo aˈra", scheme)
        roles = ipa.symbol_roles("ˈperːo aˈra", scheme)
        assert len(keys) == len(roles)
        for key, role in zip(keys, roles, strict=True):
            if role == "marker":
                assert key == ipa.WORD_START
            if role == "marker+first":
                assert key.startswith(ipa.WORD_START) and len(key) > 1


def test_scheme_differences():
    seq = ipa.symbols("mʲa", "seg_seq")
    comp = ipa.symbols("mʲa", "seg_comp")
    base = ipa.symbols("mʲa", "seg_base")
    assert seq == [ipa.WORD_START, "m", "ʲ", "a"]
    assert comp == [ipa.WORD_START, "mʲ", "a"]
    assert base == [ipa.WORD_START, "m", "a"], "seg_base is the deliberate information-losing arm"


def test_unknown_scheme_raises():
    try:
        ipa.symbols("a", "nope")
    except ValueError:
        return
    raise AssertionError("unknown scheme must raise")


def test_inventory_counts():
    report = ipa.inventory(["aˈra", "aˈɾa"])
    assert report["words"] == 2
    assert report["segments"] == 6
    assert report["bases"]["a"] == 4
    assert "ː" not in report["modifiers"]


def test_stray_length_is_not_dropped():
    keys = ipa.symbols("aːː", "seg_seq")
    assert keys.count("ː") == 2 and keys.count("a") == 1, "no mark may be dropped"
    # a leading length mark becomes its own segment rather than vanishing
    assert "ː" in ipa.symbols("ːa", "seg_seq")
