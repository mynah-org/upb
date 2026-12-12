"""Pure argument checks of the acquisition trainer (upbn/argcheck.py; trainer revision 7)."""
import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from upbn import argcheck as AC  # noqa: E402


def key(item):
    return item.replace("ˈ", "")          # stands for the trainer's normalisation: stress removed, length KEPT


def test_case_an_item_with_a_length_mark_excludes_the_long_segment_and_only_it():
    """The reviewer's probe: excluding "aː" excluded nothing (length was stripped from the rows, not from the item)."""
    sets = AC.exclusion_sets("aː", key)
    assert sets == (set(), {"aː"})
    assert AC.is_excluded(["b", "aː", "b", "a"], sets) and not AC.is_excluded(["b", "a", "b", "a"], sets)


def test_an_item_without_a_length_mark_excludes_every_length_as_every_holdout_so_far_did():
    sets = AC.exclusion_sets("zˤ, sˤ", key)
    assert sets == ({"zˤ", "sˤ"}, set())
    assert AC.is_excluded(["a", "zˤ"], sets) and AC.is_excluded(["a", "zˤː"], sets) and AC.is_excluded(["sˤː"], sets)
    assert not AC.is_excluded(["z", "s", "zː", "a"], sets)             # the plain twins and their geminates stay


def test_short_and_long_can_be_held_out_apart_and_together():
    both = AC.exclusion_sets("tː,d", key)
    assert AC.is_excluded(["tː"], both) and not AC.is_excluded(["t"], both) and AC.is_excluded(["dː"], both) and AC.is_excluded(["d"], both)
    assert AC.exclusion_sets("", key) == (set(), set()) and not AC.is_excluded(["a"], (set(), set()))
    for bad in ("ː", "ˈ"):
        with pytest.raises(ValueError):
            AC.exclusion_sets(bad, key)


def test_case_nan_and_infinite_arguments_are_named():
    a = argparse.Namespace(twin_keep_weight=float("nan"), ema_decay=float("nan"), twin_weight=1.0, history_noise=float("inf"), clip=-float("inf"), steps=1000, twin_pairs="q:k", lr=None)
    assert AC.non_finite(a) == ["clip", "ema_decay", "history_noise", "twin_keep_weight"]
    assert AC.non_finite(argparse.Namespace(x=0.0, y=-1.5, n=3, s="nan")) == []


def test_case_a_resume_must_use_the_manifests_the_run_started_with():
    now = {r: (f"/data/{r}.jsonl", f"{i}" * 64) for i, r in enumerate(AC.MANIFEST_ROLES)}
    by_role = {"by_role": {r: sha for r, (_, sha) in now.items()}}
    assert AC.manifest_problem(by_role, now) is None
    swapped = {**now, "donor_manifest": ("/data/other.jsonl", "9" * 64)}
    assert "donor_manifest" in AC.manifest_problem(by_role, swapped)
    roles_swapped = {**now, "donor_manifest": now["replay_manifest"], "replay_manifest": now["donor_manifest"]}
    assert "donor_manifest" in AC.manifest_problem(by_role, roles_swapped)          # the same files in other roles is another run
    old = {p: sha for p, sha in now.values()}                                        # a record of revision 6 and before: path -> hash
    assert AC.manifest_problem(old, now) is None
    assert AC.manifest_problem(old, {r: (p + ".moved", sha) for r, (p, sha) in now.items()}) is None   # moved, same contents
    assert AC.manifest_problem(old, swapped) is not None
    assert AC.manifest_problem(None, now) is not None and AC.manifest_problem({}, now) is not None
