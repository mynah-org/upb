"""Contract check of an end-to-end evaluator run against the training record (pure Python)."""
import copy
import importlib.util
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "experiments" / "r9" / "acq" / "eval_contract_check.py"
spec = importlib.util.spec_from_file_location("ecc", P)
ecc = importlib.util.module_from_spec(spec); spec.loader.exec_module(ecc)
H = {n: f"h{i}" for i, n in enumerate(ecc.UPBN)}


def case(held=()):
    added = ["ħ", "q"] + ([] if held else ["zˤ"])
    recs = [{"filename": "a", "seed": 11, "condition": "c", "ipa": "aħa", "frames": 9, "wav_file": "a.wav", "unknown_atomic_segments": 0},
            {"filename": "b", "seed": 11, "condition": "c", "ipa": "azˤa", "frames": 9, "wav_file": "b.wav", "unknown_atomic_segments": 1 if held else 0}]
    gen = {"status": "COMPLETE", "arm": "atomic_fixed", "checkpoint_step": 1000, "effective_config": {"cfg": [2.0], "seed": [11], "out": "x"}, "records": recs,
           "contract": {"checks": {"parent_identity": "PASS", "training_source_identity": "PASS"}, "sources": dict(H),
                        "checkpoint": {"sha256": "S", "step": 1000, "arm": "atomic_fixed"}, "rows": {"admissible": 2},
                        "encoder": {"arm": "atomic_fixed", "atomic_vocab": 7, "languages": ["en", "kab"], "feature_version": 2},
                        "backbone": {"tensors": 5, "differing_from_checkpoint": 0}}}
    cfg = {"sources": dict(H), "atomic_vocab_size": 7, "languages": ["en", "kab"], "feature_version": 2, "atomic_segments_added": added, "excluded_segments": list(held)}
    index = {"full_sha256": "S", "step": 1000, "parent": {"arm": "atomic_fixed"}}
    ref = {"effective_config": {"cfg": [2.0], "seed": [11], "out": "y"}}
    return gen, cfg, index, ref


def run(gen, cfg, index, ref, hashes=H, before="S", after="S", wav=lambda r: True):
    return {n: o for n, o, _ in ecc.check(gen, cfg, index, hashes, ref, before, after, wav)}


def test_a_consistent_run_passes_for_a_seen_and_for_a_held_out_arm():
    assert all(run(*case()).values())
    r = run(*case(held=("zˤ",)))
    assert all(r.values()) and "held_out_zˤ_on_unknown_row" in r


def test_each_departure_from_the_training_record_fails_its_own_check():
    def broken(edit, **kw):
        g, c, i, r = (copy.deepcopy(x) for x in case(held=kw.pop("held", ())))
        edit(g, c, i, r)
        return sorted(n for n, o in run(g, c, i, r, **kw).items() if not o)
    assert broken(lambda g, c, i, r: g["contract"]["sources"].update({"upbn/encoder.py": "other"})) == ["imported_sources_equal_expected_package", "imported_sources_equal_training_record"]
    assert broken(lambda g, c, i, r: c.update(sources={})) == ["imported_sources_equal_training_record", "sources_recorded_by_training"]
    assert broken(lambda g, c, i, r: g["contract"]["checks"].update(training_source_identity="NOT_RECORDED")) == ["evaluator_checks_all_pass"]
    assert broken(lambda g, c, i, r: None, after="T") == ["checkpoint_identity_and_unchanged"]
    assert broken(lambda g, c, i, r: c.update(atomic_vocab_size=8)) == ["vocabulary_size"]
    assert broken(lambda g, c, i, r: c.update(languages=["en"])) == ["language_schema"]
    assert broken(lambda g, c, i, r: g["contract"]["backbone"].update(differing_from_checkpoint=1)) == ["backbone_equals_checkpoint"]
    assert broken(lambda g, c, i, r: r["effective_config"].update(cfg=[1.0])) == ["inference_configuration_equals_reference"]
    assert broken(lambda g, c, i, r: g["records"].pop()) == ["one_recording_per_admissible_row"]
    assert broken(lambda g, c, i, r: None, wav=lambda r: False) == ["recordings_exist_and_non_empty"]
    assert broken(lambda g, c, i, r: g["records"][1].update(unknown_atomic_segments=0), held=("zˤ",)) == ["held_out_zˤ_on_unknown_row"]
    assert broken(lambda g, c, i, r: [x.update(unknown_atomic_segments=2) for x in g["records"]]) == ["added_segments_use_their_own_rows"]
    assert broken(lambda g, c, i, r: c["atomic_segments_added"].append("zˤ"), held=("zˤ",)) == ["held_out_zˤ_not_in_vocabulary"]
