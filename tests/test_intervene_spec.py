"""Pure-Python tests of the intervention specification and token selection (experiments/r9/next/intervene.py).
The tensor part is tested in tests/test_intervene_torch.py (runs where torch model code may run)."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import intervene as iv  # noqa: E402

BASE = {"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": ["zˤ"]}}


def spec(**kw):
    return {**BASE, **kw}


def test_minimal_spec_is_normalised_and_null():
    s = iv.validate(spec())
    assert s["select"] == {"segments": ["zˤ"], "match": "exact"} and s["features"] == {}
    assert iv.is_null(s)                                            # no operation


def test_operation_makes_it_non_null_and_empty_selection_null_again():
    assert not iv.is_null(iv.validate(spec(features={"mod_pharyngealized": 0})))
    assert not iv.is_null(iv.validate(spec(interaction_scale=0)))
    assert iv.is_null(iv.validate(spec(select={"segments": []}, features={"mod_pharyngealized": 0})))
    assert not iv.is_null(iv.validate(spec(select={"all": True}, gate=1)))


@pytest.mark.parametrize("bad", [
    {"schema": "x"}, {"name": ""}, {"arms": []}, {"arms": ["atomic_fixed"]}, {"select": None}, {"select": {"all": True, "segments": ["z"]}},
    {"select": {"segments": "z"}}, {"select": {"segments": ["z"], "match": "prefix"}}, {"select": {"segments": [""]}},
    {"features": {"mod_pharyngealized": "0"}}, {"features": {"mod_pharyngealized": True}}, {"gate": 1.5}, {"gate": -0.1},
    {"modifier_scale": "2"}, {"extra": 1}, {"select": {"segments": ["z"], "positions": [0]}},
])
def test_invalid_specifications_are_refused(bad):
    with pytest.raises(iv.SpecError):
        iv.validate(spec(**bad))


def test_component_operations_are_refused_for_the_flat_arm():
    iv.validate(spec(arms=["flat_v2"], features={"pharyngealized": 0}))
    for k in ("modifier_scale", "interaction_scale", "gate"):
        with pytest.raises(iv.SpecError):
            iv.validate(spec(arms=["flat_v2"], **{k: 0.5}))


def test_selection_exact_and_ignore_length():
    ex, il = {"segments": ["zˤ"], "match": "exact"}, {"segments": ["zˤ"], "match": "ignore_length"}
    assert iv.selected("zˤ", ex) and not iv.selected("zˤː", ex) and not iv.selected("z", ex)
    assert iv.selected("zˤː", il) and iv.selected("zˤ", il) and not iv.selected("zː", il) and not iv.selected("sˤ", il)
    assert iv.selected("anything", {"all": True})


def test_token_mask_uses_the_stress_free_key():
    seg = lambda t: [SimpleNamespace(text=x) for x in t.split()]               # noqa: E731
    strip = lambda s: ("ˈ" if s.startswith("ˈ") else "", s.lstrip("ˈ"))        # noqa: E731
    m = iv.token_mask(["a ˈzˤ z zˤː", "z"], seg, strip, {"segments": ["zˤ"], "match": "exact"})
    assert m == [[False, True, False, False], [False]]


def test_feature_columns_refuse_unknown_names():
    s = iv.validate(spec(features={"mod_pharyngealized": 0, "nope": 1}))
    with pytest.raises(iv.SpecError):
        iv.feature_columns(s, {"mod_pharyngealized": 3})
    assert iv.feature_columns(iv.validate(spec(features={"mod_pharyngealized": 0})), {"mod_pharyngealized": 3}) == [(3, 0.0)]


def test_spec_hash_is_stable_under_key_order():
    a = iv.validate(spec(features={"b": 1, "a": 0}))
    b = iv.validate({**spec(features={"a": 0, "b": 1})})
    assert iv.spec_sha(a) == iv.spec_sha(b) and iv.spec_sha(a) != iv.spec_sha(iv.validate(spec(features={"a": 1, "b": 1})))


def test_new_operations_validate_and_are_not_null():
    s = iv.validate(spec(random_vector={"seed": 3, "norm_like_feature": "mod_pharyngealized"}))
    assert not iv.is_null(s)
    s = iv.validate(spec(select={"segments": []}, out_patch={"substitute": {"zˤ": "z"}}))
    assert s["out_patch"] == {"substitute": {"zˤ": "z"}, "positions": "target", "radius": 0, "alpha": 1.0} and not iv.is_null(s)
    assert not iv.is_null(iv.validate(spec(select={"segments": []}, language=None)))
    assert iv.validate(spec(language="kab"))["language"] == "kab"


@pytest.mark.parametrize("bad", [
    {"random_vector": {"seed": 1}}, {"random_vector": {"seed": True, "norm_like_feature": "x"}}, {"random_vector": {"seed": 1, "norm_like_feature": "x", "k": 1}},
    {"out_patch": {"substitute": {}}}, {"out_patch": {"substitute": {"z": "z"}}}, {"out_patch": {"substitute": {"zˤ": "z"}, "positions": "neighbours"}},
    {"out_patch": {"substitute": {"zˤ": "z"}, "positions": "target", "radius": 2}}, {"out_patch": {"substitute": {"zˤ": "z"}, "alpha": 2}},
    {"out_patch": {"substitute": {"zˤ": "z"}, "site": "front"}}, {"language": ""}, {"language": 3},
])
def test_invalid_new_operations_are_refused(bad):
    with pytest.raises(iv.SpecError):
        iv.validate(spec(**bad))


def test_random_vector_refused_for_flat():
    with pytest.raises(iv.SpecError):
        iv.validate(spec(arms=["flat_v2"], random_vector={"seed": 1, "norm_like_feature": "mod_pharyngealized"}))


SEG = lambda w: __import__("re").findall(r"[ˈˌ]?(?:d͡z|.)[ˤː]*", w)                        # noqa: E731  a toy segmenter: optional stress, one base, modifiers
STRIP = lambda s: ("ˈ" if s.startswith("ˈ") else "", s.lstrip("ˈˌ"))                        # noqa: E731


def test_substitute_text_replaces_segments_not_substrings():
    sub = lambda t, m: iv.substitute_text(t, m, SEG, STRIP)                                  # noqa: E731
    assert sub("azˤa ˈzˤːi z", {"zˤ": "z"}) == "aza ˈzːi z"                                  # stress and length kept
    assert sub("aza zˤ d͡za", {"z": "zˤ"}) == "azˤa zˤ d͡za"                                  # the z of zˤ and of d͡z is not a z
    assert sub("ab", {"a": "b", "b": "a"}) == "ba" and sub("zˤ z", {"z": "s", "zˤ": "sˤ"}) == "sˤ s"


def test_check_substitution_accepts_only_the_declared_change():
    sub = {"zˤ": "z"}
    assert iv.check_substitution(["a", "zˤ", "zˤː", "z"], ["a", "z", "zː", "z"], sub) == [False, True, True, False]
    with pytest.raises(ValueError):
        iv.check_substitution(["a", "zˤ"], ["a"], sub)                             # token count changed
    with pytest.raises(ValueError):
        iv.check_substitution(["a", "zˤ"], ["a", "zˤ"], sub)                       # not substituted
    with pytest.raises(ValueError):
        iv.check_substitution(["a", "zˤ"], ["e", "z"], sub)                        # another token changed


def test_patch_positions_target_and_neighbours():
    t = [False, False, True, False, False, False, True]
    assert iv.patch_positions(t, "target", 0) == t
    assert iv.patch_positions(t, "neighbours", 1) == [False, True, False, True, False, True, False]
    assert iv.patch_positions(t, "neighbours", 2) == [True, True, False, True, True, True, False]
    assert iv.patch_positions([False] * 3, "neighbours", 3) == [False] * 3


def test_standard_readout_guard(tmp_path):
    iv.standard_readout_guard(str(tmp_path))
    (tmp_path / iv.MARKER).write_text("{}")
    with pytest.raises(RuntimeError):
        iv.standard_readout_guard(str(tmp_path))


def test_upbn_root_follows_the_evaluators_precedence(tmp_path):
    mk = lambda d: (os.makedirs(d / "upbn"), (d / "upbn" / "encoder.py").write_text(""))       # noqa: E731
    ev, cpe, pho, poc = (tmp_path / n for n in ("v2", "cpe", "pho", "poc"))
    for d in (ev, cpe, pho, poc):
        os.makedirs(d)
    args = (str(ev / "eval.py"), str(cpe), str(pho), str(poc))
    assert iv.upbn_root(*args) is None
    mk(ev)
    assert iv.upbn_root(*args) == str(ev)                                # standard readouts: next to the evaluator
    mk(cpe)
    assert iv.upbn_root(*args) == str(cpe)                               # an import root that holds the package wins over it
    mk(poc)
    assert iv.upbn_root(*args) == str(poc)                               # inserted last by the evaluator: first on the path


# ---- regressions from the implementation review (2026-12-11)
@pytest.mark.parametrize("bad", [
    {"features": {"mod_pharyngealized": float("nan")}}, {"features": {"mod_pharyngealized": float("inf")}}, {"modifier_scale": float("nan")},
    {"interaction_scale": float("-inf")}, {"gate": float("nan")}, {"out_patch": {"substitute": {"zˤ": "z"}, "alpha": float("nan")}},
    {"out_patch": {"substitute": {"zˤː": "zː"}}}, {"out_patch": {"substitute": {"zˤ": "zː"}}},
])
def test_non_finite_values_and_length_marks_in_substitutions_are_refused(bad):
    with pytest.raises(iv.SpecError):
        iv.validate(spec(**bad))


# ---- regressions from the final review (2026-12-11)
@pytest.mark.parametrize("bad", [
    {"select": {"segments": ["ˈzˤ"]}}, {"out_patch": {"substitute": {"ˈzˤ": "z"}}}, {"modifier_feature_scale": {}}, {"modifier_feature_scale": {"mod_pharyngealized": float("nan")}},
    {"modifier_feature_scale": {"mod_pharyngealized": "0"}},
])
def test_stress_marks_and_bad_feature_scales_are_refused(bad):
    with pytest.raises(iv.SpecError):
        iv.validate(spec(**bad))


def test_modifier_feature_scale_is_an_operation_and_hybrid_only():
    assert not iv.is_null(iv.validate(spec(modifier_feature_scale={"mod_pharyngealized": 0})))
    with pytest.raises(iv.SpecError):
        iv.validate(spec(arms=["flat_v2"], modifier_feature_scale={"mod_pharyngealized": 0}))


def test_arg_refuses_repeated_and_equals_forms():
    assert iv._arg(["--out", "x", "--cfg", "2"], "--out") == "x"
    for bad in (["--out", "x", "--out", "y"], ["--out=x"], ["--cfg", "2"], ["--out"]):
        with pytest.raises(SystemExit):
            iv._arg(bad, "--out")


# ---- completion of the final review (the evaluator, the specifications): reviews/20261211_afternoon/NEON_FINAL_PART2.md

SPEC_DIR = os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next", "validation", "specs")


def test_every_declared_specification_validates_and_only_the_null_ones_are_null():
    import glob
    import json
    names = sorted(glob.glob(os.path.join(SPEC_DIR, "*.json")))
    assert len(names) == 35
    for n in names:
        s = iv.validate(json.load(open(n, encoding="utf-8")))
        assert iv.is_null(s) == (os.path.basename(n) == "null.json"), n
        assert os.path.basename(n)[:-5] == s["name"].split(" ")[0], n


def test_the_base_swap_specification_gives_exactly_the_vector_of_the_voiceless_emphatic():
    import json
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from upbn import schema_v3 as v3
    spec = iv.validate(json.load(open(os.path.join(SPEC_DIR, "zx_base_swap_voiceless.json"), encoding="utf-8")))
    vec = list(v3.segment_feature_vector("zˤ"))
    for name, value in spec["features"].items():
        vec[v3.FEATURE_INDEX[name]] = value
    assert vec == list(v3.segment_feature_vector("sˤ"))             # voicing is privative in the schema: no other bit differs
    inj = iv.validate(json.load(open(os.path.join(SPEC_DIR, "z_inject_pharyngeal.json"), encoding="utf-8")))
    vec = list(v3.segment_feature_vector("z"))
    for name, value in inj["features"].items():
        vec[v3.FEATURE_INDEX[name]] = value
    assert vec == list(v3.segment_feature_vector("zˤ"))


def test_a_length_mark_under_ignore_length_is_refused_and_keys_are_normalised():
    import unicodedata
    base = {"schema": iv.SCHEMA, "name": "n", "arms": ["hybrid_v3"]}
    with pytest.raises(iv.SpecError):
        iv.validate({**base, "select": {"segments": ["zˤː"], "match": "ignore_length"}})
    assert iv.validate({**base, "select": {"segments": ["zˤː"], "match": "exact"}})["select"]["segments"] == ["zˤː"]
    nfd = unicodedata.normalize("NFD", "ã")
    assert iv.validate({**base, "select": {"segments": [nfd]}})["select"]["segments"] == [unicodedata.normalize("NFC", nfd)]


def test_runs_that_could_not_be_read_are_refused_before_anything_is_written():
    plain = {"schema": iv.SCHEMA, "name": "n", "arms": ["hybrid_v3"], "select": {"segments": []}}
    assert iv.run_refusals(plain, ["--lang-mode", "true", "--lang-mode", "null"]) == []
    assert iv.run_refusals(plain, ["--base-text-control"])
    for lang in ("sw", None):                                        # an explicit null tag is an override too
        over = {**plain, "language": lang}
        assert iv.run_refusals(over, ["--lang-mode", "true"]) == []
        assert iv.run_refusals(over, ["--lang-mode", "true", "--lang-mode", "null"])
        assert iv.run_refusals(over, ["--lang-mode=true", "--lang-mode", "null"])
        assert iv.run_refusals(over, [])


def test_the_evaluators_result_is_kept_under_another_schema_and_the_guard_sees_every_marker(tmp_path):
    import hashlib
    import json
    res = tmp_path / "results.json"
    raw = json.dumps({"schema": "upb-native-eval/2", "status": "COMPLETE", "contract": {"checks": {}}}).encode()
    res.write_bytes(raw)
    iv.quarantine(str(res), str(tmp_path / iv.QUARANTINE))
    kept = json.loads((tmp_path / iv.QUARANTINE).read_text())
    assert not res.exists() and kept["schema"] == "upb-quarantined-evaluator-output/1" and "status" not in kept
    assert kept["sha256_of_original"] == hashlib.sha256(raw).hexdigest() and kept["original"]["schema"] == "upb-native-eval/2"
    with pytest.raises(RuntimeError):
        iv.standard_readout_guard(str(tmp_path))
    bad = tmp_path / "b"; bad.mkdir(); (bad / "results.json").write_bytes(b"{not json")
    iv.quarantine(str(bad / "results.json"), str(bad / iv.QUARANTINE))
    assert not (bad / "results.json").exists() and (bad / (iv.QUARANTINE + ".unreadable")).read_bytes() == b"{not json"
    for i, marker in enumerate(("EOS_DUMP.json", "eos_dump.json", "INTERVENED.json", "results.intervened.json")):
        d = tmp_path / f"m{i}"; d.mkdir(); (d / marker).write_text("{}")
        with pytest.raises(RuntimeError):
            iv.standard_readout_guard(str(d))
    clean = tmp_path / "clean"; clean.mkdir(); (clean / "results.json").write_text("{}")
    iv.standard_readout_guard(str(clean))
