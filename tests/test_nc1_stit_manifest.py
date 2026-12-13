"""experiments/nc1/stit_manifest.py: evaluator generation directories as a STIT generation manifest."""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stit_manifest", REPO / "experiments/nc1/stit_manifest.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)


def gen(tmp_path, name, weights="raw", n=3, flac=(), missing=(), drop_field=None, dup=False):
    d = tmp_path / name; (d / "wav").mkdir(parents=True)
    recs = []
    for i in range(n):
        r = {"condition": "c", "filename": f"s{i}", "language": "kab", "ipa": "a b", "seed": 11, "wav_file": f"wav/c__s{i}__s11.wav", "frames": 40 + i, "hit_max_frames": i == 2}
        if drop_field and i == 1:
            del r[drop_field]
        recs.append(r)
        if i in missing:
            continue
        (d / "wav" / (f"c__s{i}__s11.flac" if i in flac else f"c__s{i}__s11.wav")).write_bytes(b"x")
    if dup:
        recs.append(dict(recs[0]))
    (d / "results.json").write_text(json.dumps({"contract": {"checkpoint": {"weights": weights, "sha256": "ab", "step": 2000}}, "effective_config": {"cfg": [2.0], "max_frames": 240}, "records": recs}))
    return str(d)


def test_rows_carry_the_matched_key_the_generators_cap_record_and_the_weights(tmp_path):
    out = tmp_path / "m.jsonl"
    assert sm.main([str(out), f"K0L={gen(tmp_path, 'raw')}", f"K0L-EMA={gen(tmp_path, 'ema', 'ema', flac={1})}"]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 6 and {r["system"] for r in rows} == {"K0L", "K0L-EMA"}
    a, b = [r for r in rows if r["system"] == "K0L"], [r for r in rows if r["system"] == "K0L-EMA"]
    assert [(r["item"], r["seed"]) for r in a] == [(r["item"], r["seed"]) for r in b]          # the same matched keys in both systems
    assert [r["hit_cap"] for r in a] == [False, False, True] and [r["frames"] for r in a] == [40, 41, 42]
    assert a[0]["settings"]["weights"] == "raw" and b[0]["settings"]["weights"] == "ema" and b[0]["settings"]["max_frames"] == 240
    assert all(Path(r["audio"]).is_absolute() and Path(r["audio"]).exists() for r in rows) and b[1]["audio"].endswith(".flac")
    assert sm.main([str(out), f"K0L={gen(tmp_path, 'raw2')}"]) == 6


@pytest.mark.parametrize("kw,msg", [({"missing": {1}}, "no audio"), ({"drop_field": "frames"}, "no frame count"), ({"drop_field": "hit_max_frames"}, "no frame count"), ({"dup": True}, "twice"), ({"n": 0}, "no record")])
def test_a_manifest_with_holes_is_refused(tmp_path, kw, msg):
    with pytest.raises(SystemExit, match=msg):
        sm.main([str(tmp_path / "m.jsonl"), f"X={gen(tmp_path, 'g', **kw)}"])
    assert not (tmp_path / "m.jsonl").exists()


def test_a_system_given_twice_is_refused(tmp_path):
    g = gen(tmp_path, "g")
    with pytest.raises(SystemExit, match="twice"):
        sm.main([str(tmp_path / "m.jsonl"), f"X={g}", f"X={g}"])


def test_two_systems_that_are_not_the_same_panel_are_refused(tmp_path):
    a = gen(tmp_path, "a")
    with pytest.raises(SystemExit, match="not the same panel"):
        sm.main([str(tmp_path / "m1.jsonl"), f"A={a}", f"B={gen(tmp_path, 'b', n=2)}"])            # a sentence missing in one system
    c = gen(tmp_path, "c")
    d = json.loads((Path(c) / "results.json").read_text()); d["records"][1]["ipa"] = "other text"; (Path(c) / "results.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="different text or language"):
        sm.main([str(tmp_path / "m2.jsonl"), f"A={a}", f"C={c}"])


def test_a_record_without_an_integer_seed_or_recorded_weights_and_an_empty_audio_file_are_refused(tmp_path):
    g = gen(tmp_path, "g")
    d = json.loads((Path(g) / "results.json").read_text()); d["records"][0]["seed"] = None; (Path(g) / "results.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="integer seed"):
        sm.main([str(tmp_path / "m1.jsonl"), f"X={g}"])
    with pytest.raises(SystemExit, match="which weights"):
        sm.main([str(tmp_path / "m2.jsonl"), f"X={gen(tmp_path, 'h', weights=None)}"])
    e = gen(tmp_path, "e"); (Path(e) / "wav" / "c__s0__s11.wav").write_bytes(b"")
    with pytest.raises(SystemExit, match="no audio"):
        sm.main([str(tmp_path / "m3.jsonl"), f"X={e}"])
