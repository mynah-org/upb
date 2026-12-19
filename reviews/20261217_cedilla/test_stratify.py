"""Pure tests for stratify.py (no audio, no STIT): fake char segmenter injected."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stratify  # noqa: E402


def fake_segmenter(word):
    # stress marks belong to the word string, not phones; phones are single chars here
    return [c for c in word if c not in "ˈˌ"]


def row(ipa, fn="f1", sp="de-1"):
    return {"filename": fn, "speaker": sp, "language": "de", "ipa": ipa}


def test_plan_contexts():
    r = row("ɪçɪçt axt")
    pbw = [fake_segmenter(w) for w in r["ipa"].split()]
    toks = stratify.plan_tokens(r, pbw, {"ç", "x"})
    assert [t["seg"] for t in toks] == ["ç", "ç", "x"]
    assert toks[0]["prev_word_class"] == "vowel_front" and toks[0]["prev_base"] == "ɪ"
    assert toks[0]["next_word_class"] == "vowel_front"
    assert toks[0]["position"] == "medial" and toks[0]["syllable_proxy"] == "onset"
    assert toks[1]["next_word_class"] == "other_cons" and toks[1]["syllable_proxy"] == "coda"
    assert toks[2]["prev_word_class"] == "vowel_back" and toks[2]["prev_base"] == "a"


def test_word_start_and_final():
    r = row("çɪnɪç")
    pbw = [fake_segmenter(w) for w in r["ipa"].split()]
    toks = stratify.plan_tokens(r, pbw, {"ç", "x"})
    assert toks[0]["prev_word_class"] == "word_start" and toks[0]["position"] == "initial"
    assert toks[0]["prev_utt_class"] == "utt_start"
    assert toks[1]["next_word_class"] == "word_end" and toks[1]["position"] == "final"
    assert toks[1]["syllable_proxy"] == "coda"


def test_geminate_and_word_seen():
    r = row("ɪççɪ")
    pbw = [fake_segmenter(w) for w in r["ipa"].split()]
    toks = stratify.plan_tokens(r, pbw, {"ç", "x"}, word_seen_all={"ɪççɪ"})
    assert all(t["geminate_neighbour"] for t in toks)
    assert all(t["word_seen_all"] for t in toks)
    assert toks[0]["word_type"] == "ɪççɪ"


def test_feature_replicates_one_vs_rest():
    # p below floor -> NO_EVIDENCE (never positive), even with no rivals
    r1 = {"max_post": {"x": 0.9}, "max_post_floor": 0.001}
    assert stratify.feature_one_vs_rest(r1) == stratify.NO_EVIDENCE
    r2 = {"max_post": {"ç": 0.8, "x": 0.1}, "max_post_floor": 0.001}
    assert abs(stratify.feature_one_vs_rest(r2) - (math.log(0.8) - math.log(0.1))) < 1e-12
    # rival is best of EVERY other symbol, not only x
    r3 = {"max_post": {"ç": 0.3, "ʃ": 0.4, "x": 0.05}, "max_post_floor": 0.001}
    assert abs(stratify.feature_one_vs_rest(r3) - (math.log(0.3) - math.log(0.4))) < 1e-12
    assert stratify.feature_one_vs_rest({"max_post": None}) is None


def test_rate_block_and_bins():
    toks = [{"judged": True}] * 3 + [{"judged": False}, {"judged": None}]
    blk = stratify.rate_block(toks, -3.85)
    assert blk["n_selected"] == 5 and blk["n_read"] == 4 and blk["n_judged_positive"] == 3
    assert blk["rate"] == 0.75 and blk["insufficient_data"] is True
    assert stratify.bin_train(0) == "absent_in_train"
    assert stratify.bin_train(19) == "rare_in_train_1_19"
    assert stratify.bin_train(20) == "common_in_train_ge20"


def test_judged_of_unread_stays_none():
    # regression: abstained/unread tokens (feature None) must not be
    # counted as judged-negative (PT xling first pass bug, 2026-12-17)
    assert stratify.judged_of(None, -3.85) is None
    assert stratify.judged_of(-3.85, -3.85) is True
    assert stratify.judged_of(-10.0, -3.85) is False
    assert stratify.judged_of(stratify.NO_EVIDENCE, -3.85) is False


def test_wilson_bounds():
    lo, hi = stratify.wilson(9, 10)
    assert 0.5 < lo < 0.9 and hi > 0.9
    assert stratify.wilson(0, 0) == [None, None]
