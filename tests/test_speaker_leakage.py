"""Pure tests for experiments/prosody/speaker_leakage.py (F6 speaker-leakage check).

No audio, no models: synthetic embeddings in R^6 with known geometry
(prompt speaker = e0, donor speaker = e1, other donor = e2, noise = e3..e5).
Mutation-style tests included: swapping the prompt/donor embedding labels
must flip the verdict, and swapping condition labels must swap the
per-condition verdicts.
"""
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import speaker_leakage as sl

REPO = Path(__file__).resolve().parents[1]


def v(*coeffs):
    out = [0.0] * 6
    for i, c in enumerate(coeffs):
        out[i] = float(c)
    return out


P_WAV = v(1, 0, 0, 0.1)
P_OTHER = v(1, 0, 0, 0, 0.1)
D1 = v(0, 1, 0, 0.1)
D2 = v(0, 1, 0, 0, 0.1)
X1 = v(0, 0, 1, 0.1)
GEN_FAITHFUL = v(1, 0, 0, 0, 0, 0.05)   # sits on the prompt speaker
GEN_LEAKY = v(0, 1, 0, 0, 0, 0.05)      # sits on the donor speaker


def base_rows():
    return [
        {"key": "P.wav", "role": "prompt", "speaker": "P", "pool": "parent", "embedding": P_WAV},
        {"key": "P_other.wav", "role": "reference", "speaker": "P", "pool": "parent", "embedding": P_OTHER},
        {"key": "D1.wav", "role": "reference", "speaker": "D", "embedding": D1},
        {"key": "D2.wav", "role": "reference", "speaker": "D", "embedding": D2},
        {"key": "X1.wav", "role": "reference", "speaker": "X", "embedding": X1},
    ]


def gen_row(vec, condition="parent", key="gen1.wav", item="t1", prompt_key="P.wav"):
    return {"key": key, "role": "generated", "condition": condition,
            "prompt_key": prompt_key, "target_speaker": "D", "item": item, "embedding": vec}


def analyze(rows, **kw):
    kw.setdefault("margin", 0.05)
    return sl.analyze(sl.validate_rows(rows), **kw)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# --- geometry primitives ----------------------------------------------------

def test_cosine_known_geometry():
    assert sl.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert sl.cosine([1, 0], [0, 1]) == pytest.approx(0.0, abs=1e-12)
    assert sl.cosine([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert sl.cosine([3, 4], [4, 3]) == pytest.approx(0.96)


def test_centroid_direction():
    c = sl.centroid([[1, 0], [0, 1]])
    assert c == pytest.approx([2 ** -0.5, 2 ** -0.5])
    with pytest.raises(sl.SpeakerLeakageError):
        sl.centroid([[1, 0], [-1, 0]])


def test_unit_rejects_zero_and_nonfinite():
    with pytest.raises(sl.SpeakerLeakageError):
        sl.unit([0.0, 0.0])
    with pytest.raises(sl.SpeakerLeakageError):
        sl.unit([float("nan"), 0.0])
    with pytest.raises(sl.SpeakerLeakageError):
        sl.unit([])


# --- per-item verdicts -------------------------------------------------------

def test_prompt_faithful_generation():
    rep = analyze(base_rows() + [gen_row(GEN_FAITHFUL)])
    item = rep["items"][0]
    assert item["verdict"] == sl.VERDICT_FAITHFUL
    assert item["sim_prompt_wav"] > 0.99
    assert item["donor_best_speaker"] == "D"
    assert item["gap"] > 0.9
    assert item["sim_prompt_other"]["n"] == 1
    assert item["prompt_self_sim_other"]["mean"] > 0.99
    assert rep["conditions"]["parent"]["verdict"] == sl.COND_CLEAN
    assert sl.overall_exit_code(rep) == 0


def test_leaky_generation_is_leakage_suspected():
    rep = analyze(base_rows() + [gen_row(GEN_LEAKY)])
    item = rep["items"][0]
    assert item["verdict"] == sl.VERDICT_LEAKAGE
    assert item["gap"] < -0.9
    assert item["sim_target_centroid"] > 0.99
    assert item["gap_target"] < -0.9
    assert rep["conditions"]["parent"]["verdict"] == sl.COND_LEAKAGE
    assert sl.overall_exit_code(rep) == 1


def test_mutation_swapped_prompt_donor_labels_flip_verdict():
    """Swap the prompt wav's embedding with a donor reference's: a faithful
    generation must flip to LEAKAGE_SUSPECTED (labels, not geometry, drove it)."""
    rows = base_rows() + [gen_row(GEN_FAITHFUL)]
    assert analyze(rows)["items"][0]["verdict"] == sl.VERDICT_FAITHFUL
    mutated = [dict(r) for r in rows]
    by_key = {r["key"]: r for r in mutated}
    by_key["P.wav"]["embedding"], by_key["D1.wav"]["embedding"] = D1, P_WAV
    item = analyze(mutated)["items"][0]
    assert item["verdict"] == sl.VERDICT_LEAKAGE
    assert item["gap"] < -0.05


def test_prompt_speaker_never_competes_against_itself():
    """Donor-condition shape: prompt speaker is in the donor pool; it is
    excluded from competitors even when its refs are tagged donor."""
    rows = base_rows()
    for r in rows:
        if r["speaker"] == "P":
            r["pool"] = "donor"
    rep = analyze(rows + [gen_row(GEN_FAITHFUL, condition="donor")])
    item = rep["items"][0]
    assert item["donor_best_speaker"] == "D"
    assert item["verdict"] == sl.VERDICT_FAITHFUL


def test_parent_tagged_references_are_not_donor_competitors():
    rows = base_rows() + [
        {"key": "Q1.wav", "role": "reference", "speaker": "Q", "pool": "parent",
         "embedding": v(1, 0, 0, 0, 0, 0.1)}]  # Q speaks like P but is parent-tagged
    rep = analyze(rows + [gen_row(GEN_FAITHFUL)])
    assert rep["items"][0]["donor_best_speaker"] == "D"


def test_ambiguous_within_margin():
    rows = base_rows() + [gen_row(v(1, 1, 0, 0, 0, 0))]  # equidistant P and D
    item = analyze(rows)["items"][0]
    assert item["verdict"] == sl.VERDICT_AMBIGUOUS


def test_missing_donor_references_is_inconclusive_not_crash():
    rows = [r for r in base_rows() if r["speaker"] == "P"] + [gen_row(GEN_FAITHFUL)]
    rep = analyze(rows)
    assert rep["items"][0]["verdict"] == sl.VERDICT_INCONCLUSIVE
    assert rep["conditions"]["parent"]["verdict"] == sl.COND_INCONCLUSIVE
    assert sl.overall_exit_code(rep) == 4


def test_missing_prompt_other_control_blocks_clean_condition():
    rows = [r for r in base_rows() if r["key"] != "P_other.wav"] + [gen_row(GEN_FAITHFUL)]
    rep = analyze(rows)
    assert rep["items"][0]["verdict"] == sl.VERDICT_FAITHFUL  # primary gap still computed
    cond = rep["conditions"]["parent"]
    assert cond["prompt_other_control_coverage"] == 0.0
    assert cond["verdict"] == sl.COND_INCONCLUSIVE
    assert "no_same_speaker_other_utterance_prompt_control" in cond["reasons"]


# --- per-condition aggregation ----------------------------------------------

def test_condition_labels_swap_swaps_verdicts():
    rows = base_rows() + [
        gen_row(GEN_FAITHFUL, condition="donor", key="g_donor.wav", item="t1"),
        gen_row(GEN_LEAKY, condition="parent", key="g_parent.wav", item="t1"),
    ]
    rep = analyze(rows)
    assert rep["conditions"]["donor"]["verdict"] == sl.COND_CLEAN
    assert rep["conditions"]["parent"]["verdict"] == sl.COND_LEAKAGE
    swapped = [dict(r) for r in rows]
    for r in swapped:
        if r.get("condition") == "donor":
            r["condition"] = "parent"
        elif r.get("condition") == "parent":
            r["condition"] = "donor"
    rep2 = analyze(swapped)
    assert rep2["conditions"]["donor"]["verdict"] == sl.COND_LEAKAGE
    assert rep2["conditions"]["parent"]["verdict"] == sl.COND_CLEAN
    # paired common item t1 present in both conditions
    assert rep["conditions"]["donor"]["common_items_n"] == 1
    assert rep["conditions"]["donor"]["common_item_gap_mean"] > 0.9
    assert rep["conditions"]["parent"]["common_item_gap_mean"] < -0.9


def test_condition_aliases_normalize():
    for alias, canon in [("unseen", "unseen_speaker"), ("unseen-donor-speaker", "unseen_speaker"),
                         ("parent_cross_language", "parent"), ("seen_donor", "donor")]:
        rep = analyze(base_rows() + [gen_row(GEN_FAITHFUL, condition=alias)])
        assert list(rep["conditions"]) == [canon]


# --- calibration --------------------------------------------------------------

def test_failed_calibration_forces_inconclusive():
    cal = {"auc": 0.5, "same_pairs": 100, "different_pairs": 100}
    rep = analyze(base_rows() + [gen_row(GEN_FAITHFUL)], calibration=cal)
    assert rep["calibration_status"] == "supplied_fail"
    assert rep["conditions"]["parent"]["verdict"] == sl.COND_INCONCLUSIVE


def test_passing_pair_cell_calibration_labels_evidence():
    cal = {"lang": "fr", "tests": {"real_speech": {"auc": 0.97, "same_pairs": 200,
                                                   "different_pairs": 200, "eer": 0.12}},
           "threshold": 0.42}
    rep = analyze(base_rows() + [gen_row(GEN_FAITHFUL)], calibration=cal)
    assert rep["calibration_status"] == "supplied_pass"
    cond = rep["conditions"]["parent"]
    assert cond["evidence_level"] == "CALIBRATED_PAIR_CELL"
    assert cond["verdict"] == sl.COND_CLEAN


def test_no_calibration_is_descriptive():
    rep = analyze(base_rows() + [gen_row(GEN_FAITHFUL)])
    assert rep["calibration_status"] == "none_supplied"
    assert rep["conditions"]["parent"]["evidence_level"] == "DESCRIPTIVE_UNCALIBRATED"


# --- validation (fail closed) -------------------------------------------------

def test_validation_errors():
    good = base_rows() + [gen_row(GEN_FAITHFUL)]
    with pytest.raises(sl.SpeakerLeakageError, match="duplicate key"):
        sl.validate_rows(good + [dict(good[0])])
    bad = [dict(r) for r in good]
    bad[0]["embedding"] = [0.0] * 6
    with pytest.raises(sl.SpeakerLeakageError):
        sl.validate_rows(bad)
    bad = [dict(r) for r in good]
    bad[1]["embedding"] = [1.0, 2.0]  # dimension mismatch
    with pytest.raises(sl.SpeakerLeakageError, match="dimension"):
        sl.validate_rows(bad)
    bad = [dict(r) for r in good]
    bad[-1]["prompt_speaker"] = "D"  # disagrees with prompt row speaker P
    with pytest.raises(sl.SpeakerLeakageError, match="prompt_speaker"):
        sl.validate_rows(bad)
    bad = [dict(r) for r in good]
    bad[-1]["condition"] = "covert"
    with pytest.raises(sl.SpeakerLeakageError, match="unknown condition"):
        sl.validate_rows(bad)
    bad = [dict(r) for r in good]
    bad[-1]["prompt_key"] = "nowhere.wav"
    with pytest.raises(sl.SpeakerLeakageError, match="not in manifest"):
        sl.validate_rows(bad)
    bad = [dict(r) for r in good]
    bad[0]["embedder"] = "ecapa@1"
    bad[1]["embedder"] = "rawnet3@1"  # mixed embedders are incomparable
    with pytest.raises(sl.SpeakerLeakageError, match="mixed embedder"):
        sl.validate_rows(bad)
    bad = [dict(r) for r in good]
    bad[2]["condition"] = "donor"  # condition on a reference row
    with pytest.raises(sl.SpeakerLeakageError, match="only belongs"):
        sl.validate_rows(bad)


# --- loaders: JSONL / JSON / NPZ ----------------------------------------------

def test_jsonl_and_json_object_roundtrip(tmp_path):
    rows = base_rows() + [gen_row(GEN_LEAKY)]
    for r in rows:
        r["embedder"] = "fake-embedder@1"
    f = write_jsonl(tmp_path / "emb.jsonl", rows)
    rep = sl.build_report(embeddings_path=str(f))
    assert rep["embedder"]["identity"] == "fake-embedder@1"
    assert rep["items"][0]["verdict"] == sl.VERDICT_LEAKAGE

    obj = {"embedder": "fake-embedder@1",
           "calibration": {"auc": 0.99, "same_pairs": 50, "different_pairs": 50},
           "rows": rows}
    f2 = tmp_path / "emb.json"
    f2.write_text(json.dumps(obj))
    rep2 = sl.build_report(embeddings_path=str(f2))
    assert rep2["calibration_status"] == "supplied_pass"
    assert rep2["items"][0]["gap"] == rep["items"][0]["gap"]


def test_npz_roundtrip(tmp_path):
    rows = base_rows() + [gen_row(GEN_LEAKY)]
    emb = np.array([r["embedding"] for r in rows], dtype=np.float64)
    f = tmp_path / "emb.npz"
    np.savez(f, embeddings=emb,
             keys=np.array([r["key"] for r in rows]),
             speakers=np.array([r.get("speaker", "") for r in rows]),
             roles=np.array([r["role"] for r in rows]),
             conditions=np.array([r.get("condition", "") for r in rows]),
             prompt_keys=np.array([r.get("prompt_key", "") for r in rows]),
             target_speakers=np.array([r.get("target_speaker", "") for r in rows]),
             pools=np.array([r.get("pool", "") for r in rows]),
             embedder=np.array("fake@1"))
    rep = sl.build_report(embeddings_path=str(f))
    assert rep["embedder"]["identity"] == "fake@1"
    assert rep["items"][0]["verdict"] == sl.VERDICT_LEAKAGE
    assert rep["items"][0]["gap"] < -0.9


# --- embedder mode --------------------------------------------------------------

FAKE_EMBEDDER_SRC = '''
VECS = {"P.wav": [1,0,0,0.1,0,0], "P_other.wav": [1,0,0,0,0.1,0],
        "D1.wav": [0,1,0,0.1,0,0], "D2.wav": [0,1,0,0,0.1,0], "X1.wav": [0,0,1,0.1,0,0],
        "gen1.wav": [1,0,0,0,0,0.05]}
def embed(path):
    return VECS[path.rsplit("/", 1)[-1]]
embed.embedder_id = "fake-function-embedder@1"
class FakeObjectEmbedder:
    embedder_id = "fake-object-embedder@1"
    def embed(self, path):
        return embed(path)
'''


def test_embedder_mode_function_and_class(tmp_path, monkeypatch):
    mod = tmp_path / "fake_embedder.py"
    mod.write_text(FAKE_EMBEDDER_SRC)
    monkeypatch.syspath_prepend(str(tmp_path))

    def manifest_rows():
        rows = []
        for r in base_rows():
            rows.append({k: val for k, val in r.items() if k != "embedding"})
        g = gen_row(GEN_FAITHFUL)
        g.pop("embedding")
        rows.append(g)
        return rows

    mf = write_jsonl(tmp_path / "rows.jsonl", manifest_rows())
    rep = sl.build_report(manifest_path=str(mf), embedder_spec="fake_embedder:embed")
    assert rep["embedder"]["identity"] == "fake-function-embedder@1"
    assert rep["embedder"]["source"] == "embedder:fake_embedder:embed"
    assert rep["items"][0]["verdict"] == sl.VERDICT_FAITHFUL

    rep2 = sl.build_report(manifest_path=str(mf), embedder_spec="fake_embedder:FakeObjectEmbedder")
    assert rep2["embedder"]["identity"] == "fake-object-embedder@1"


def test_embedder_failure_names_row(tmp_path, monkeypatch):
    (tmp_path / "bad_embedder.py").write_text(
        "def embed(path):\n    raise RuntimeError('no model here')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    mf = write_jsonl(tmp_path / "rows.jsonl", [{"key": "a.wav", "role": "reference", "speaker": "P"}])
    with pytest.raises(sl.SpeakerLeakageError, match="embedder failed on row 'a.wav'"):
        sl.build_report(manifest_path=str(mf), embedder_spec="bad_embedder:embed")


def test_builtin_rawnet3_adapter_with_faked_stacks(monkeypatch):
    captured = {}

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float64)

        def detach(self):
            return self

        def cpu(self):
            return self

        def squeeze(self, axis=None):
            return self._arr.reshape(-1) if axis == 0 else self._arr

        def numpy(self):
            return self._arr

    def fake_model(y):
        assert np.asarray(y).dtype == np.float64
        return FakeTensor([1.0, 0.0, 0.0])

    def speaker_model_setup(model_tag=None, cache_dir=None, use_gpu=None):
        captured.update(model_tag=model_tag, cache_dir=cache_dir, use_gpu=use_gpu)
        return fake_model

    versa = types.ModuleType("versa")
    um = types.ModuleType("versa.utterance_metrics")
    spk = types.ModuleType("versa.utterance_metrics.speaker")
    spk.speaker_model_setup = speaker_model_setup
    sf = types.ModuleType("soundfile")
    sf.read = lambda path, dtype=None, always_2d=True: (np.zeros((16000, 2), dtype=np.float32), 16000)
    monkeypatch.setitem(sys.modules, "versa", versa)
    monkeypatch.setitem(sys.modules, "versa.utterance_metrics", um)
    monkeypatch.setitem(sys.modules, "versa.utterance_metrics.speaker", spk)
    monkeypatch.setitem(sys.modules, "soundfile", sf)

    fn, identity = sl.resolve_embedder("builtin:rawnet3", rawnet3_cache_dir="/cache")
    assert captured["model_tag"] == sl.RAWNET3_MODEL_TAG
    assert captured["cache_dir"] == "/cache"
    assert captured["use_gpu"] is False
    assert identity.startswith("rawnet3:")
    assert np.asarray(fn("any.wav")).reshape(-1).tolist() == [1.0, 0.0, 0.0]


# --- CLI ------------------------------------------------------------------------

def test_cli_exit_codes_and_overwrite_refusal(tmp_path):
    clean = write_jsonl(tmp_path / "clean.jsonl", base_rows() + [gen_row(GEN_FAITHFUL)])
    leaky = write_jsonl(tmp_path / "leaky.jsonl", base_rows() + [gen_row(GEN_LEAKY)])
    out = tmp_path / "rep.json"
    assert sl.main(["--embeddings", str(clean), "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["schema"] == sl.SCHEMA
    assert rep["conditions"]["parent"]["verdict"] == sl.COND_CLEAN
    assert out.read_text().count("P.wav") >= 1  # per-item records present by default
    assert sl.main(["--embeddings", str(clean), "--out", str(out)]) == 6  # refuse overwrite
    assert sl.main(["--embeddings", str(leaky)]) == 1
    nodonor = write_jsonl(tmp_path / "nodonor.jsonl",
                          [r for r in base_rows() if r["speaker"] == "P"] + [gen_row(GEN_FAITHFUL)])
    assert sl.main(["--embeddings", str(nodonor)]) == 4
    bad = write_jsonl(tmp_path / "bad.jsonl", [{"key": "x.wav", "role": "reference",
                                                "speaker": "P", "embedding": [0, 0]}])
    assert sl.main(["--embeddings", str(bad)]) == 2


def test_cli_help_lists_flags():
    proc = subprocess.run([sys.executable, str(REPO / "experiments/prosody/speaker_leakage.py"), "--help"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--embeddings", "--manifest", "--embedder", "--calibration", "--margin",
                 "--max-leakage-fraction", "--out", "--no-items"):
        assert flag in proc.stdout, flag


def test_module_imports_without_optional_stacks():
    code = ("import sys; from experiments.prosody import speaker_leakage; "
            "assert 'torch' not in sys.modules; assert 'versa' not in sys.modules; "
            "assert 'soundfile' not in sys.modules; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout
