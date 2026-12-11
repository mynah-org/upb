"""Tests of the base-consonant identity decision (experiments/r9/next/identity.py)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import identity as idn  # noqa: E402

CLASSES = {"z": ["z"], "s": ["s"], "ð": ["ð", "d"], "vowel": ["a", "i"]}


def test_window_is_inter_spike_clamped_and_always_holds_the_centre():
    assert idn.window([10, 20, 30], 1, 100) == (16, 24)                  # midpoints 15 / 25 -> 16..24
    assert idn.window([10, 20, 30], 1, 100, half=2) == (18, 22)
    assert idn.window([None, 20, None], 1, 100) == (14, 26)              # no neighbour located: the clamp only
    assert idn.window([19, 20, 21], 1, 100) == (20, 20)                  # dense spikes: never empty, never past a neighbour's half
    assert idn.window([10, 20, 30], 0, 100) == (4, 14) and idn.window([10, 20, 97], 2, 100) == (91, 99)
    assert idn.window([10, None, 30], 1, 100) is None and idn.window([10, 200], 1, 100) is None


def test_align_ops_and_deterministic_ties():
    assert idn.align(list("azb"), list("azb")) == [("match", "a"), ("match", "z"), ("match", "b")]
    assert idn.align(list("azb"), list("asb")) == [("match", "a"), ("sub", "s"), ("match", "b")]
    assert idn.align(list("azb"), list("ab")) == [("match", "a"), ("del", None), ("match", "b")]
    assert idn.align(list("azb"), list("axzyb")) == [("match", "a"), ("match", "z"), ("match", "b")]
    assert idn.align(list("az"), []) == [("del", None), ("del", None)] and idn.align([], list("a")) == []


def test_align_cost_is_the_edit_distance_on_random_strings():
    rng = random.Random(1)

    def lev(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            p, d[0] = d[0], i
            for k, y in enumerate(b, 1):
                p, d[k] = d[k], min(p + (x != y), d[k] + 1, d[k - 1] + 1)
        return d[-1]
    for _ in range(300):
        a = [rng.choice("abz") for _ in range(rng.randint(0, 7))]
        b = [rng.choice("abz") for _ in range(rng.randint(0, 7))]
        ops = idn.align(a, b)
        assert len(ops) == len(a)
        matched = sum(o == "match" for o, _ in ops)
        subs = sum(o == "sub" for o, _ in ops)
        dels = sum(o == "del" for o, _ in ops)
        assert subs + dels + (len(b) - matched - subs) == lev(a, b)


def test_word_error_is_local_to_the_word():
    ops = [("match", "a"), ("sub", "s"), ("del", None), ("match", "b")]
    assert idn.word_error(ops, [0, 0, 1, 1], 1) == 0.5 and idn.word_error(ops, [0, 0, 0, 1], 3) == 0.0


def tok(z=0.0, s=0.0, dh=0.0, op="match", sym="z", we=0.0, **kw):
    return {"max_post": {"z": z, "s": s, "ð": dh}, "decode_op": op, "decode_symbol": sym, "word_error": we, **kw}


def test_decide_needs_both_readings():
    d = lambda t: idn.decide(t, "z", CLASSES, 0.3)                        # noqa: E731
    assert d(tok(z=0.8))["identity"] is True
    assert d(tok(z=0.2))["identity"] is False                             # below the threshold
    assert d(tok(z=0.5, s=0.6)) == {"window_ok": False, "decode_ok": True, "identity": False, "rival": "s", "word_garbled": False}
    assert d(tok(z=0.8, op="sub", sym="s"))["rival"] == "decoded:s" and d(tok(z=0.8, op="del", sym=None))["rival"] == "deleted"
    assert d(tok(z=0.8, op="sub", sym="s"))["identity"] is False          # the decoder heard another consonant
    assert d(tok(z=0.8, op="del", sym=None))["identity"] is False
    assert d(tok(z=0.8, we=0.75))["word_garbled"] is True
    assert d({"max_post": None, "decode_op": None})["identity"] is None
    assert idn.decide(tok(dh=0.2, z=0.0, op="sub", sym="d"), "ð", CLASSES, 0.1)["identity"] is True   # substitution inside the class


def test_auc_with_ties():
    assert idn.auc([2, 3], [0, 1]) == 1.0 and idn.auc([0, 1], [2, 3]) == 0.0 and idn.auc([1, 1], [1, 1]) == 0.5
    assert idn.auc([], [1]) is None


def real(n_t=40, n_d=40, bad_copy=False):
    rng = random.Random(0)
    out = []
    for cond in ("original", "copy_synthesis"):
        for _ in range(n_t):
            out.append(tok(z=rng.uniform(0.5, 0.9), s=rng.uniform(0, 0.2), truth="z", condition=cond))
        for _ in range(n_d):
            leak = cond == "copy_synthesis" and bad_copy
            out.append(tok(z=rng.uniform(0.6, 0.9) if leak else rng.uniform(0, 0.2), s=rng.uniform(0.3, 0.5), op="match" if leak else "sub", sym="z" if leak else "s", truth="s", condition=cond))
    return out


def test_calibration_validates_and_reports_per_condition():
    c = idn.calibrate(real(), "z", CLASSES, required_distractors=["s"])
    assert c["status"] == "validated" and 0.5 <= c["tau"] <= 0.9
    assert c["per_condition"]["copy_synthesis"]["rejection"]["s"] == {"n": 40, "rejected": 1.0}
    assert c["per_condition"]["original"]["recall"] >= 0.8


def test_calibration_fails_closed():
    assert idn.calibrate(real(n_t=5), "z", CLASSES, required_distractors=["s"])["status"] == "not_tested"
    c = idn.calibrate(real(bad_copy=True), "z", CLASSES, required_distractors=["s"])                  # the codec makes s look like z: rejected, and the cells refuse
    assert c["status"] == "rejected" and any("copy_synthesis" in r for r in c["reasons"])
    assert idn.cells([tok(z=0.9, marked=True)], c, "z", CLASSES)["status"] == "INCONCLUSIVE"
    one = [t for t in real() if t["condition"] == "original"]             # the copy-synthesis condition is missing
    assert idn.calibrate(one, "z", CLASSES, required_distractors=["s"])["status"] == "rejected"


def test_cells_and_both_recalls():
    c = {**idn.calibrate(real(), "z", CLASSES, required_distractors=["s"]), "as_if_target_alignment": True}
    toks = [tok(z=0.9, marked=True), tok(z=0.9, marked=True), tok(z=0.0, s=0.9, op="sub", sym="s", marked=True), tok(z=0.9, marked=False),
            tok(z=0.0, dh=0.7, op="sub", sym="ð", marked=False), tok(z=0.9, marked=None), {"max_post": None, "decode_op": None, "marked": True}]
    r = idn.cells(toks, c, "z", CLASSES)
    assert r["cells"] == {"marked_identity": 2, "marked_other": 1, "plain_identity": 1, "plain_other": 1, "unread": 2}
    assert r["recall_probe_only"] == round(3 / 7, 4) and r["recall_probe_and_identity"] == round(2 / 7, 4)
    assert r["identity_given_marked"] == round(2 / 3, 4) and r["rivals_of_marked_other"] == {"s": 1}


def test_local_error_window():
    ops = [("match", "a")] * 3 + [("sub", "s"), ("del", None)] + [("match", "b")] * 3
    assert idn.local_error(ops, 3, radius=1) == 2 / 3 and idn.local_error(ops, 0, radius=1) == 0.0 and idn.local_error(ops, 7, radius=3) == 0.25


# ---- regressions from the implementation review (2026-12-11)
def test_a_match_on_a_symbol_outside_the_class_is_not_identity():
    assert idn.decide(tok(z=0.9, op="match", sym="s"), "z", CLASSES, 0.3)["identity"] is False
    assert idn.decide(tok(z=0.9, op="match", sym=None), "z", CLASSES, 0.3)["identity"] is False


def test_every_required_distractor_class_needs_its_own_read_tokens():
    r = real()
    c = idn.calibrate(r, "z", CLASSES, required_distractors=["s", "ð"])           # no ð token at all: not validated on the pooled count
    assert c["status"] == "rejected" and "ð" in c["reasons"][0]
    for cond in ("original", "copy_synthesis"):                                   # ð tokens that the rule ACCEPTS as z
        r += [tok(z=0.9, dh=0.1, truth="ð", condition=cond) for _ in range(20)]
    c = idn.calibrate(r, "z", CLASSES, required_distractors=["s", "ð"])
    assert c["status"] == "rejected" and any("not rejected: ['ð']" in x for x in c["reasons"])
    assert idn.calibrate(real(), "z", CLASSES, required_distractors=[])["status"] == "rejected"
    assert idn.calibrate(real(), "z", CLASSES, required_distractors=["z"])["status"] == "rejected"


def test_unread_distractors_are_not_counted_as_rejected():
    r = [t for t in real() if t["truth"] == "z"]
    for cond in ("original", "copy_synthesis"):
        r += [{"max_post": None, "decode_op": None, "truth": "s", "condition": cond} for _ in range(40)]
    c = idn.calibrate(r, "z", CLASSES, required_distractors=["s"])
    assert c["status"] == "rejected" and c["per_condition"]["original"]["unread"] == 40


def test_threshold_is_the_largest_that_keeps_the_required_share():
    r = []
    for n, cond in enumerate(("original", "copy_synthesis")):
        r += [tok(z=(2 * i + 1 + n) / 200.0, truth="z", condition=cond) for i in range(50)]    # 100 DISTINCT scores .005 .. .500
        r += [tok(z=0.0, s=0.9, op="sub", sym="s", truth="s", condition=cond) for _ in range(20)]
    c = idn.calibrate(r, "z", CLASSES, required_distractors=["s"], min_recall=0.85, min_auc=0.0)
    kept = sum(t["truth"] == "z" and t["max_post"]["z"] >= c["tau"] for t in r)
    assert c["tau"] == 0.08 and kept == 85                                                    # exactly ceil(.85 * 100); one step lower would keep 86, one higher 84


# ---- regressions from the final review (2026-12-11)
def test_class_score_is_bounded_whatever_the_size_of_the_class():
    sc = idn.class_scores({"ð": 0.6, "d": 0.6, "z": 0.9}, CLASSES)
    assert sc["ð"] == 0.6 and sc["z"] == 0.9 and sc["vowel"] == 0.0                # two symbols at 0.6 do not beat one at 0.9
    assert idn.decide({"max_post": {"ð": 0.6, "d": 0.6, "z": 0.9}, "decode_op": "match", "decode_symbol": "z", "word_error": 0}, "z", CLASSES, 0.3)["identity"] is True


def test_too_many_unread_tokens_fail_the_calibration():
    r = real()
    r += [{"max_post": None, "decode_op": None, "truth": "z", "condition": "copy_synthesis"} for _ in range(40)]   # a third of the condition could not be read
    c = idn.calibrate(r, "z", CLASSES, required_distractors=["s"])
    assert c["status"] == "rejected" and "unread share" in c["reasons"][0]
    assert idn.calibrate(r, "z", CLASSES, required_distractors=["s"], max_unread_share=0.5)["status"] == "validated"


def test_cells_refuse_a_calibration_without_as_if_target_alignment():
    c = idn.calibrate(real(), "z", CLASSES, required_distractors=["s"])
    assert c["status"] == "validated" and c["threshold_fitted_in_sample"] is True
    assert idn.cells([tok(z=0.9, marked=True)], c, "z", CLASSES)["status"] == "INCONCLUSIVE"


def test_a_rejected_rule_is_never_used_even_when_the_alignment_is_recorded():
    c = {**idn.calibrate(real(bad_copy=True), "z", CLASSES, required_distractors=["s"]), "as_if_target_alignment": True}
    assert c["status"] == "rejected" and idn.cells([tok(z=0.9, marked=True)], c, "z", CLASSES)["status"] == "INCONCLUSIVE"


def test_every_condition_needs_its_own_target_tokens():
    r = [t for t in real() if not (t["condition"] == "copy_synthesis" and t["truth"] == "z")]
    r += [tok(z=0.8, truth="z", condition="copy_synthesis") for _ in range(5)]            # 5 targets in one condition, distractors plentiful
    c = idn.calibrate(r, "z", CLASSES, required_distractors=["s"])
    assert c["status"] == "rejected" and c["reasons"][0].startswith("copy_synthesis: 5 read target tokens")
