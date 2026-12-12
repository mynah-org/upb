"""Pure argument checks of the acquisition trainer (upbn/argcheck.py; trainer revision 7)."""
import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from upbn import argcheck as AC  # noqa: E402

MARKS = "ˤʼʰʷʲːˑ̆"


def keys_of(text):
    """Stands for the trainer's segmenter: one key per base letter with the marks that follow it (stress removed,
    length KEPT); an ASCII colon is its own token, as anything that is not part of a segment."""
    out = []
    for ch in text.replace("ˈ", ""):
        if ch in MARKS and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def sets(spec):
    return AC.exclusion_sets(spec, keys_of)


def test_case_a_long_segment_is_excluded_exactly_and_the_short_one_stays():
    """The reviewer's probe: excluding "aː" excluded nothing (length was stripped from the rows, not from the item)."""
    s = sets("aː")
    assert s == (set(), {"aː"})
    assert AC.is_excluded(["b", "aː", "b", "a"], s) and not AC.is_excluded(["b", "a", "b", "a"], s) and not AC.is_excluded(["aˑ"], s)


def test_every_length_is_asked_for_explicitly_and_covers_the_geminates_of_a_holdout():
    s = sets("zˤ*, sˤ*")
    assert s == ({"zˤ", "sˤ"}, set())
    for k in ("zˤ", "zˤː", "zˤˑ", "sˤː"):
        assert AC.is_excluded(["a", k], s), k
    assert not AC.is_excluded(["z", "s", "zː", "a"], s)                     # the plain twins and their geminates stay


def test_the_short_segment_alone_can_be_held_out_and_long_and_short_do_not_collapse():
    s = sets("a!,tː,d*")
    assert s == ({"d"}, {"a", "tː"})
    assert AC.is_excluded(["a"], s) and not AC.is_excluded(["aː"], s)        # short a out, long a in
    assert AC.is_excluded(["tː"], s) and not AC.is_excluded(["t"], s)        # long t out, short t in
    assert AC.is_excluded(["d"], s) and AC.is_excluded(["dː"], s)
    assert sets("") == (set(), set()) and not AC.is_excluded(["a"], (set(), set()))


def test_case_a_bare_item_is_refused_because_its_meaning_changed():
    """Up to revision 6 a bare item excluded every length; read as "exactly this" it would let the geminates of an old
    holdout back in without a word. It must be rewritten as X* or X!."""
    for spec in ("zˤ", "ðˤ,tˤ,rˤ,zˤ,sˤ", "a"):
        with pytest.raises(ValueError) as e:
            sets(spec)
        assert "*" in str(e.value) and "!" in str(e.value)


def test_case_items_that_are_not_exactly_one_segment_or_contradict_their_suffix_are_refused():
    for spec in ("tt*", "tt!", "ttː", "a:", "a:*", "ː", "*", "!", "ˈ*", "aː*", "aː!", "za*"):
        with pytest.raises(ValueError):
            sets(spec)
    assert sets("aˑ") == (set(), {"aˑ"}) and sets("ă") == (set(), {"ă"})    # half-long and extra-short are quantities too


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
