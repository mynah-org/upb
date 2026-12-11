"""Listening laboratory: identities, cache keys, provenance-checked ingestion, rendering (pure Python)."""
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "tools" / "listening_lab"
sys.path.insert(0, str(LAB))
import generate, lab, labcore  # noqa: E402,E401


def world(tmp, sha="A" * 64, status="COMPLETE", weights="raw"):
    gen = tmp / "gen"; (gen / "wav").mkdir(parents=True, exist_ok=True)
    (gen / "wav" / "x.wav").write_bytes(b"RIFF" + b"0" * 2000)
    res = {"status": status, "effective_config": {"cfg": [2.0]}, "contract": {"checks": {k: "PASS" for k in generate.CHECKS}, "checkpoint": {"sha256": sha, "weights": weights, "step": 1000, "arm": "flat_v2"}},
           "records": [{"filename": "f1", "seed": 11, "condition": "c", "ipa": "azˤa", "wav_file": "wav/x.wav", "frames": 30, "duration_s": 2.4, "hit_max_frames": False}]}
    (gen / "results.json").write_text(json.dumps(res))
    ref = tmp / "ref.wav"; ref.write_bytes(b"RIFF" + b"1" * 100)
    case = {"schema": "upb-lab-case/1", "id": "c1", "version": 1, "language": "kab", "kind": "contrast", "category": "held_out_segment", "panel": "p", "ipa": "azˤa", "text": "t",
            "source": {"filename": "f1", "audio": str(ref)}, "prompt": {"audio": str(ref)}, "reference": {"kind": "evaluation_recording", "license": "CC0-1.0", "path": str(ref), "url": "https://example.org"}}
    (tmp / "cases.jsonl").write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp / "models.json").write_text(json.dumps({"models": {"m": {"identity": "A" * 64, "weights": "raw"}, "latest": {"alias_of": "m"}}}))
    spec = {"title": "T", "seed": 11, "condition": "c", "cases": [str(tmp / "cases.jsonl")], "models": str(tmp / "models.json"),
            "columns": [{"label": "m", "model": "m", "readouts": {"p": {"gen": str(gen)}}}, {"label": "latest", "model": "latest", "readouts": {"p": {"gen": str(gen)}}}, {"label": "other", "model": "m", "readouts": {}}]}
    (tmp / "spec.json").write_text(json.dumps(spec))
    return tmp / "spec.json"


def test_build_ingests_checked_audio_resolves_the_alias_and_reports_missing_cells(tmp_path):
    b = lab.build(str(world(tmp_path)), str(tmp_path / "out"))
    c = b["cases"][0]
    assert c["phenomena"] == ["pharyngealization"] and c["_cells"]["m"]["file"] and c["_cells"]["latest"]["meta"]["checkpoint_sha256"] == "A" * 64
    assert b["columns"][1]["model"]["alias"] == "latest" and b["columns"][1]["model"]["resolved_from"] == "m"
    assert "no readout of panel" in c["_cells"]["other"]["reason"] and c["_reference"]["file"].startswith("refs/")
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert "<audio" in page and "http" not in page.replace("https://example.org", "") and b["stats"] == {"cells": 3, "ingested": 1, "cached": 1, "missing": 1}
    assert lab.build(str(tmp_path / "spec.json"), str(tmp_path / "out"))["stats"]["ingested"] == 0          # second build: everything from the store
    spec = json.loads((tmp_path / "spec.json").read_text()); spec.update(listening_candidate="m", compare_model="latest", candidate_note="n")
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    lab.build(str(tmp_path / "spec.json"), str(tmp_path / "out"))
    simple, research = (tmp_path / "out" / "index.html").read_text(encoding="utf-8"), (tmp_path / "out" / "research.html").read_text(encoding="utf-8")
    assert "Listening candidate" in simple and "Text to pronounce" in simple and "NOT the text being spoken" in simple and 'href="research.html"' in simple and "<table>" in research
    import re
    for src in re.findall(r'src="([^"]+)"', simple):                                                    # every asset the page names exists, relative to the pack
        assert (tmp_path / "out" / src).is_file(), src


def test_a_readout_of_another_checkpoint_weights_or_state_is_never_used(tmp_path):
    for i, kw in enumerate(({"sha": "B" * 64}, {"status": "CONTRACT_VIOLATION"}, {"weights": "ema"})):
        d = tmp_path / str(i); d.mkdir()
        b = lab.build(str(world(d, **kw)), str(d / "out"))
        assert b["stats"]["ingested"] == 0 and "reason" in b["cases"][0]["_cells"]["m"]


def test_cache_key_changes_with_identity_weights_prompt_and_settings():
    case = {"id": "c", "version": 1, "ipa": "a", "prompt": {"audio": "p.wav"}}
    k = labcore.cell_key(case, {"identity": "A", "weights": "raw"}, {"seed": 11})
    assert len({k, labcore.cell_key(case, {"identity": "B", "weights": "raw"}, {"seed": 11}), labcore.cell_key(case, {"identity": "A", "weights": "ema"}, {"seed": 11}),
                labcore.cell_key(case, {"identity": "A", "weights": "raw"}, {"seed": 29}), labcore.cell_key({**case, "prompt": {"audio": "q.wav"}}, {"identity": "A", "weights": "raw"}, {"seed": 11}),
                labcore.cell_key({**case, "version": 2}, {"identity": "A", "weights": "raw"}, {"seed": 11})}) == 6


def test_an_intervened_readout_is_used_only_when_declared_labelled_and_never_shares_a_cell_with_the_model(tmp_path):
    """An intervened run has the model's checkpoint and the case's text: without the specification in the key its
    audio would be served as the model's own. It is read only from its quarantined file, only in a column that says so."""
    spec_p = world(tmp_path)
    iv = tmp_path / "iv"; (iv / "wav").mkdir(parents=True)
    (iv / "wav" / "x.wav").write_bytes(b"RIFF" + b"9" * 2000)                                        # other audio than the model's own cell
    std = json.loads((tmp_path / "gen" / "results.json").read_text())
    body = {"status": "COMPLETE", "schema": "upb-native-eval-intervened/1", "effective_config": std["effective_config"], "records": std["records"],
            "intervention": {"specification": {"name": "remove", "select": {"segments": ["zˤ"]}}, "specification_sha256": "S" * 64}, "evaluator_contract_of_unintervened_sources": std["contract"]}
    (iv / "results.intervened.json").write_text(json.dumps(body))
    spec = json.loads(spec_p.read_text())
    spec["columns"] = [{"label": "m", "model": "m", "readouts": {"p": {"gen": str(tmp_path / "gen")}}},
                       {"label": "m intervened: feature removed", "model": "m", "readouts": {"p": {"gen": str(iv), "intervened": True}}},
                       {"label": "m again", "model": "m", "readouts": {"p": {"gen": str(iv), "intervened": True}}},            # label does not say it
                       {"label": "m intervened, wrong directory", "model": "m", "readouts": {"p": {"gen": str(tmp_path / "gen"), "intervened": True}}},
                       {"label": "plain column on an intervened directory", "model": "m", "readouts": {"p": {"gen": str(iv)}}}]
    spec_p.write_text(json.dumps(spec))
    cells = lab.build(str(spec_p), str(tmp_path / "out"))["cases"][0]["_cells"]
    own, ivc = cells["m"], cells["m intervened: feature removed"]
    assert own["file"] != ivc["file"] and ivc["meta"]["origin"] == "intervened_readout" and ivc["meta"]["intervention"]["specification_sha256"] == "S" * 64
    assert (tmp_path / "out" / ivc["file"]).read_bytes() != (tmp_path / "out" / own["file"]).read_bytes()
    assert "label says" in cells["m again"]["reason"] and "results.intervened.json" in cells["m intervened, wrong directory"]["reason"]
    assert cells["plain column on an intervened directory"]["reason"] == "no results.json"
