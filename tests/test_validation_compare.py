"""Tests of the validation comparison tools (experiments/r9/next/validation)."""
import hashlib
import json
import os
import sys

V = os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next", "validation")
sys.path.insert(0, V)
import eos_dump_check as dc  # noqa: E402
import iv_compare as ic  # noqa: E402


def run(tmp, name, wavs, traces=None, result="results.json", status="COMPLETE"):
    d = tmp / name
    os.makedirs(d / "wav")
    recs = []
    for i, (ipa, data) in enumerate(wavs):
        (d / "wav" / f"{i}.wav").write_bytes(data)
        recs.append({"condition": "c", "filename": f"f{i}", "seed": 11, "frames": len(data), "hit_max_frames": False, "ipa": ipa, "wav_file": f"wav/{i}.wav"})
    (d / result).write_text(json.dumps({"status": status, "records": recs}))
    (d / "eos_traces.jsonl").write_text("".join(json.dumps({"condition": "c", "filename": f"f{i}", "seed": 11, "eos": (traces or {}).get(i, [-5.0, 0.0])}) + "\n" for i in range(len(wavs))))
    return str(d)


def test_parity_needs_identical_audio_trace_and_record_set(tmp_path):
    a = run(tmp_path, "a", [("aza", b"xx"), ("ala", b"yy")])
    assert ic.parity(ic.load(a), ic.load(run(tmp_path, "b", [("aza", b"xx"), ("ala", b"yy")], result="results.intervened.json")))["status"] == "COMPLETE"
    assert ic.parity(ic.load(a), ic.load(run(tmp_path, "c", [("aza", b"xx"), ("ala", b"yz")])))["n_differing"] == 1
    assert ic.parity(ic.load(a), ic.load(run(tmp_path, "d", [("aza", b"xx"), ("ala", b"yy")], traces={1: [-5.0, 0.1]})))["status"] == "FAILED"
    assert ic.parity(ic.load(a), ic.load(run(tmp_path, "e", [("aza", b"xx")])))["missing"] == [["c", "f1", 11]]
    assert ic.parity(ic.load(a), ic.load(run(tmp_path, "f", [("aza", b"xx"), ("ala", b"yy")], status="FAILED")))["status"] == "FAILED"
    os.remove(os.path.join(a, "wav", "0.wav"))                               # a missing recording is never "equal"
    assert ic.parity(ic.load(a), ic.load(a))["status"] == "FAILED"


def rec(texts, null=False, spec=None):
    return {"status": "COMPLETE", "null": null, "specification": spec or {"select": {"segments": ["zˤ"]}}, "tokens_selected_total": 1,
            "texts": {hashlib.sha256(t.encode()).hexdigest(): {"selected": n, "segments": 3, "calls": 4} for t, n in texts.items()}}


def test_effect_requires_locality_and_a_real_change(tmp_path):
    base = ic.load(run(tmp_path, "a", [("azˤa", b"xx"), ("ala", b"yy")]))
    good = ic.load(run(tmp_path, "b", [("azˤa", b"xz"), ("ala", b"yy")], result="results.intervened.json"))
    r = ic.effect(base, good, rec({"azˤa": 1, "ala": 0}))
    assert r["status"] == "COMPLETE" and r["changed"] == 1 and r["selected_but_identical"] == 0
    leak = ic.load(run(tmp_path, "c", [("azˤa", b"xz"), ("ala", b"yz")], result="results.intervened.json"))
    assert "without a selected token changed" in ic.effect(base, leak, rec({"azˤa": 1, "ala": 0}))["problems"][0]
    none = ic.load(run(tmp_path, "d", [("azˤa", b"xx"), ("ala", b"yy")], result="results.intervened.json"))
    assert ic.effect(base, none, rec({"azˤa": 1, "ala": 0}))["status"] == "FAILED"            # the intervention did not reach the output
    assert ic.effect(base, good, rec({"azˤa": 1}))["status"] == "FAILED"                       # a text the launcher never encoded
    assert ic.effect(base, good, rec({"azˤa": 1, "ala": 0}, null=True))["status"] == "FAILED"
    assert ic.effect(base, leak, rec({"azˤa": 1, "ala": 0}, spec={"out_patch": {}}))["status"] == "COMPLETE"   # no per-text selection for the output site


def test_dump_parity_checks_prefix_and_stop():
    k = ("c", "f0", 11)
    served = {k: {"frames": 3, "hit_max_frames": False}}
    idx = [{"condition": "c", "filename": "f0", "seed": 11, "file": "x"}]
    lg = [-5.0, -4.0, -3.0, -0.5, -6.0, -6.0]
    ok = dc.compare(served, {k: [-5.0, -4.0, -3.0, -0.5]}, idx, lambda r: lg, -1.0, 1, 240)
    assert ok["status"] == "COMPLETE" and ok["matching"] == 1
    assert dc.compare(served, {k: [-5.0, -4.0, -3.1, -0.5]}, idx, lambda r: lg, -1.0, 1, 240)["status"] == "FAILED"     # trace differs
    assert dc.compare({k: {"frames": 2, "hit_max_frames": False}}, {k: [-5.0, -4.0, -3.0]}, idx, lambda r: lg, -1.0, 1, 240)["status"] == "FAILED"
    assert dc.compare(served, {k: [-5.0]}, [], lambda r: lg, -1.0, 1, 240)["problems"] == ["f0: not in the dump"]
    capped = {k: {"frames": 3, "hit_max_frames": True}}
    assert dc.compare(capped, {k: [-5.0, -4.0, -3.0]}, idx, lambda r: [-5.0, -4.0, -3.0, -6.0], -1.0, 1, 3)["status"] == "COMPLETE"   # served cap = replay never fires within the cap
    assert dc.compare({}, {}, idx, lambda r: lg, -1.0, 1, 240)["status"] == "FAILED"
