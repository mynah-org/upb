"""Tests for gallery_coverage (pure, synthetic pack manifests)."""
import json
from pathlib import Path

from experiments.prosody import gallery_coverage as gc


def _row(pack: Path, rid: str, lang: str, *, licence="CC0-1.0",
         with_prompt=True, route_status="CLEAN", asr=None):
    audio = {}
    for role in ("reference", "generated"):
        rel = f"audio/{rid}__{role}.wav"
        p = pack / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFFfake")
        audio[role] = {"player": rel}
    if with_prompt:
        rel = f"audio/{rid}__prompt.wav"
        (pack / rel).write_bytes(b"RIFFfake")
        audio["prompt"] = {"player": rel}
    else:
        audio["prompt"] = {"audio": None, "qc": None, "player_included": False}
        audio["prompt"] = {}
    return {"id": rid, "language": lang, "capability": "multilingual",
            "demo_group": rid, "text": f"text {rid}", "target_text": f"text {rid}",
            "used_ipa": "a b", "frontend_id": "synthetic/1", "ipa_route": "r",
            "ipa_route_status": route_status, "asr_transcript": asr,
            "reference_source": {"license": licence},
            **{role: ({"audio": a} if role != "prompt" or with_prompt else {})
               for role, a in audio.items()}}


def _pack(tmp_path: Path, rows) -> tuple[dict, Path]:
    pack = tmp_path / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "upb-listening-gallery/1",
           "identity": {"name": "synthetic"}, "rows": rows}
    return doc, pack


def test_absent_language_is_absent_never_validated(tmp_path):
    rows = [_row(tmp_path / "pack", "r1", "it")]
    doc, pack = _pack(tmp_path, rows)
    report = gc.audit(doc, pack_dir=pack)
    sw = report["languages"]["sw"]
    assert sw["status"] == "absent" and sw["rows"] == 0
    assert sw["blockers"] == ["no_rows_in_manifest"]
    assert any(a["need"] == "new_generation_needed" for a in sw["actions"])
    assert report["claims_validated_language"] is False
    assert all(v["status"] != "validated" for v in report["languages"].values())
    assert report["summary"]["languages_absent"] == ["sw", "xh", "yo"] or \
        set(report["summary"]["languages_absent"]) == {
            l for l in gc.EXPECTED_LANGS if l != "it"}


def test_present_row_reusable_and_metrics_gap(tmp_path):
    doc, pack = _pack(tmp_path, [_row(tmp_path / "pack", "r1", "it")])
    report = gc.audit(doc, pack_dir=pack)
    needs = [a["need"] for a in report["languages"]["it"]["actions"]]
    assert "reusable" in needs
    assert "compute_metrics" in needs  # no recogniser record yet
    assert report["languages"]["it"]["players_present"] == {
        "prompt": 1, "reference": 1, "generated": 1}


def test_licence_blocker_and_missing_prompt_and_file(tmp_path):
    row = _row(tmp_path / "pack", "bad", "fr", licence="CC BY-NC 4.0",
               with_prompt=False)
    doc, pack = _pack(tmp_path, [row])
    report = gc.audit(doc, pack_dir=pack)
    needs = [a["need"] for a in report["languages"]["fr"]["actions"]]
    assert "licence_blocker" in needs
    assert "missing_prompt" in needs
    assert "reusable" not in needs
    assert "licence_blocker" in report["languages"]["fr"]["blockers"]
    # Delete a player file: the on-disk check must flag it.
    (pack / "audio" / "bad__generated.wav").unlink()
    report2 = gc.audit(doc, pack_dir=pack)
    needs2 = [a["need"] for a in report2["languages"]["fr"]["actions"]]
    assert "new_generation_needed" in needs2


def test_route_blocker_when_status_not_clean(tmp_path):
    doc, pack = _pack(tmp_path, [_row(tmp_path / "pack", "r1", "de",
                                      route_status="FALLBACK_ESPEAK")])
    report = gc.audit(doc, pack_dir=pack)
    needs = [a["need"] for a in report["languages"]["de"]["actions"]]
    assert "route_blocker" in needs
    assert "route_blocker" in report["languages"]["de"]["blockers"]


def test_cli_roundtrip(tmp_path, capsys):
    doc, pack = _pack(tmp_path, [_row(tmp_path / "pack", "r1", "it")])
    manifest = pack / "manifest.json"
    manifest.write_text(json.dumps(doc))
    out = tmp_path / "coverage.json"
    md = tmp_path / "coverage.md"
    assert gc.main(["--manifest", str(manifest), "--out", str(out),
                    "--md", str(md)]) == 0
    loaded = json.loads(out.read_text())
    assert loaded["schema"] == gc.SCHEMA_COVERAGE
    assert "| it (Italian) | 1 |" in md.read_text()
    assert "COMPLETE" in capsys.readouterr().out
