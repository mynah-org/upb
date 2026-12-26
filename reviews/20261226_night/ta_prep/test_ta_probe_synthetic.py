"""Synthetic tests for ta_probe_extract / ta_probe_multiclass (no model, no
network). Planted separable h12 must pass the plan S2 gates; a label-shuffled
control (identical feature distributions) must fail them.

Run: python3 -m pytest -q reviews/20261226_night/ta_prep/test_ta_probe_synthetic.py
or:  python3 reviews/20261226_night/ta_prep/test_ta_probe_synthetic.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import ta_probe_extract as E  # noqa: E402
import ta_probe_multiclass as M  # noqa: E402


# --- extract: segmentation / collapse / contexts / localisation ------------

def test_segmenter_matches_phonetics_v2():
    from upbn.phonetics_v2 import SegmenterConfig, segment_word
    cfg = SegmenterConfig()
    for t in ["aɪ", "aʊ", "ʈː", "aː", "dʒ", "ɳ", "kː"]:
        assert E.segment_ipa_token(t) == segment_word(t, cfg), t
    # the verified diphthong behaviour the plan depends on:
    assert E.segment_ipa_token("aɪ") == ["a", "ɪ"]
    assert "aɪ" not in __import__("upbn.phonetics_v2", fromlist=["BASES"]).BASES


def test_collapse_and_classify():
    assert E.collapse_token("ʈː") == "t"
    assert E.collapse_token("ɳ") == "n"
    assert E.collapse_token("ɭ") == "l"
    assert E.collapse_token("ɻ") == "r"
    assert E.collapse_token("t") == "t"
    assert E.classify("ʈ", "ta") == ("stop_voiceless", "RET", "retroflex")
    assert E.classify("ʈː", "ta")[1] == "RET"
    assert E.classify("t", "hull") == ("stop_voiceless", "HULLPLAIN", "alveolar")
    assert E.classify("p", "hull")[2] == "labial"
    assert E.classify("a", "ta") is None


def test_context_table():
    segs = ["a", "ʈ", "a", "|", "ʈ", "a", "|", "a", "ɭ", "|", "a", "ʈː", "a",
            "k", "ʈ", "a"]
    expect = {1: "intervocalic", 4: "initial", 8: "final", 11: "geminate",
              14: "other"}
    for idx, ctx in expect.items():
        got, _p, _n = E.ctx_of(segs, idx)
        assert got == ctx, (idx, got, ctx)


def test_localisation_on_fake_viterbi():
    vit = [0, 0, 1, 1, 1, 2, 2, -1, 3]  # blank=-1 conventions aside, idx membership
    assert E.frames_of(vit, 1) == [2, 3, 4]
    assert E.frames_of(vit, 2) == [5, 6]
    h = np.arange(20, dtype="float32").reshape(10, 2)
    # span+-1 frame, clipped at both edges
    assert E.span_mean(h, 3, 4).tolist() == [7.0, 8.0]           # rows 2..5
    assert E.span_mean(h, 0, 0).tolist() == [1.0, 2.0]           # rows 0..1 (clip)
    assert E.span_mean(h, 9, 9).tolist() == [17.0, 18.0]         # rows 8..9 (clip)


def test_word_segments_with_letter_route():
    import ta_donor_prep as D
    row = {"text": "அடி அள்", "ipa": "a ʈ i a ɭ"}  # flat ipa has no boundaries
    segs, mode = E.load_word_segments(row, D.to_ipa)
    assert mode == "per_word_letter_route" and "|" in segs
    segs2, mode2 = E.load_word_segments(row, None)
    assert mode2 == "flat_manifest_ipa" and "|" not in segs2


# --- multiclass: gate arithmetic -------------------------------------------

def test_auc_q_known_values():
    assert M.auc_q(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert M.auc_q(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5  # ties
    assert M.auc_q(np.array([1.0]), np.array([2.0])) == 0.0


def test_gate_verdict_table():
    ok = {"gates_real": {"auc": True, "ba": True, "fa_twin": True,
                         "fa_hull": True, "place_identity": True},
          "codec": {"status": "NOT_RUN"}}
    assert M.gate_verdict(dict(ok)) == "CALIBRATED_REAL_ONLY"
    bad = json.loads(json.dumps(ok)); bad["gates_real"]["ba"] = False
    assert M.gate_verdict(bad) == "FAIL_REAL"
    pi = json.loads(json.dumps(ok)); pi["gates_real"]["place_identity"] = False
    assert M.gate_verdict(pi) == "MARKING_LEVEL"
    rt = json.loads(json.dumps(ok))
    rt["codec"] = {"status": "RUN", "gates": {"auc_lo95": True, "ba": True,
                                               "fa_twin": True, "fa_hull": True}}
    assert M.gate_verdict(rt) == "JOINT_CALIBRATED"
    rt["codec"]["gates"]["auc_lo95"] = False
    assert M.gate_verdict(rt) == "MARKING_LEVEL_RT_FAIL"
    assert M.gate_verdict({"skipped": "small"}) == "small"
    assert M.gate_verdict({"blocked": "BLOCKED_NO_SOURCE"}) == "BLOCKED_NO_SOURCE"


def make_tokens(path, separable=True, prefix="syn"):
    rng = np.random.default_rng(7)
    rows = []

    def h12(ret):
        v = rng.normal(0, 0.3, 8)
        if ret and separable:
            v[0] += 3.0
        return v.tolist()

    spec = [  # (cls, tok, place, family, source, is_ret_like)
        ("RET", "ʈ", "retroflex", "stop_voiceless", "ta", True),
        ("TWIN", "t", "alveolar", "stop_voiceless", "ta", False),
        ("HULLPLAIN", "t", "alveolar", "stop_voiceless", "hull", False),
        ("HULLPLAIN", "p", "labial", "stop_voiceless", "hull", False),
        ("RET", "ɭ", "retroflex", "lateral", "ta", True),
        ("TWIN", "l", "alveolar", "lateral", "ta", False),
    ]
    ac = {k: 0.0 for k in M.ACOUSTIC}
    for cls, tok, place, fam, src, ret in spec:
        for i in range(240):
            rows.append({
                "filename": f"{prefix}_{fam}_{cls}_{tok}_{i}.wav",
                "speaker": "male_train", "gender": "male", "split": "train",
                "source": src, "cls": cls, "tok": tok, "segment": tok,
                "family": fam, "place": place, "ctx": "intervocalic",
                "prev": "a", "next": "a", "geminate": False, "prov": False,
                "frame0": 5, "frame1": 6, "h12": h12(ret), **ac,
            })
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def run_probe(tokens, out, extra):
    cmd = [sys.executable, str(HERE / "ta_probe_multiclass.py"),
           str(tokens), str(out)] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(Path(out).read_text(encoding="utf-8"))


def test_planted_separable_passes_gates():
    with tempfile.TemporaryDirectory() as td:
        tok = make_tokens(Path(td) / "tok.jsonl", separable=True)
        res = run_probe(tok, Path(td) / "out.json", [])
        cell = res["results"]["sentence"]["h12"]["stop_voiceless"]["intervocalic"]
        assert cell["auc_pooled"] == 1.0, cell
        assert cell["ba_pooled"] == 1.0, cell
        assert cell["fa_by_class"]["TWIN"]["fa"] == 0.0
        assert cell["fa_by_class"]["HULL"]["fa"] == 0.0
        assert cell["gates_real"] == {"auc": True, "ba": True, "fa_twin": True,
                                       "fa_hull": True, "place_identity": True}
        assert cell["verdict"] == "CALIBRATED_REAL_ONLY"  # no RT tier given
        assert cell["codec"]["status"] == "NOT_RUN"
        lat = res["results"]["sentence"]["h12"]["lateral"]["intervocalic"]
        assert lat["verdict"] == "CALIBRATED_REAL_ONLY", lat
        blocked = res["results"]["sentence"]["h12"]["stop_voiced"]["intervocalic"]
        assert blocked["blocked"] == "BLOCKED_NO_SOURCE"
        # speaker-proxy honesty: one constant tag -> hash pins one part -> small
        prox = res["results"]["speaker-proxy"]["h12"]["stop_voiceless"]["intervocalic"]
        assert prox.get("skipped") == "small", prox
        assert "PROXY ONLY" in res["ceilings"]["speaker-proxy"]
        # codec tier with identical separable RT tokens -> JOINT_CALIBRATED
        rt = make_tokens(Path(td) / "rt.jsonl", separable=True, prefix="syn")
        res2 = run_probe(tok, Path(td) / "out2.json",
                         ["--split", "sentence", "--rt-tokens", str(rt),
                          "--arms", "h12"])
        c2 = res2["results"]["sentence"]["h12"]["stop_voiceless"]["intervocalic"]
        assert c2["codec"]["status"] == "RUN" and c2["codec"]["auc_lo95_utterance"] >= 0.80, c2["codec"]
        assert c2["verdict"] == "JOINT_CALIBRATED", c2


def test_shuffled_control_fails_gates():
    with tempfile.TemporaryDirectory() as td:
        tok = make_tokens(Path(td) / "tok.jsonl", separable=False)
        res = run_probe(tok, Path(td) / "out.json",
                        ["--split", "sentence", "--arms", "h12"])
        cell = res["results"]["sentence"]["h12"]["stop_voiceless"]["intervocalic"]
        assert cell["verdict"] == "FAIL_REAL", cell
        assert cell["auc_pooled"] < 0.90, cell


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print("ALL_SYNTHETIC_OK", len(fns))

