"""experiments/prosody/exposure_replay.py: expected draws, epoch bounds, label honesty.

Tiny fixtures with hand-counted encoder segments (exposure_audit2 keys()):
donor rows (fr): azi / azˤa / zˤz(+phonemes zˤ) / aa  ->  a=5, z=2, i=1, zˤ=3
over 4 rows. Config: steps=100, batch=8, donor_share=0.5 -> 4 donor + 4 replay
rows/step; contrast_batch=2 with twin_weight>0 -> 2 contrast rows/step.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "exposure_replay", REPO / "experiments/prosody/exposure_replay.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)

Z = "zˤ"   # pharyngealised z (modifier segment)


def _manifest(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return str(p)


def _fixtures(tmp_path):
    donor = _manifest(tmp_path, "donor.jsonl", [
        {"ipa": "azi", "language": "fr", "speaker": "sp1", "filename": "d0"},
        {"ipa": f"a{Z}a", "language": "fr", "speaker": "sp1", "filename": "d1"},
        {"ipa": f"{Z}z", "phonemes": Z, "language": "fr", "speaker": "sp2", "filename": "d2"},
        {"ipa": "aa", "language": "de", "speaker": "sp2", "filename": "d3"},  # filtered out (donor_language=fr)
    ])
    replay = _manifest(tmp_path, "replay.jsonl", [
        {"ipa": "ata", "language": "en", "speaker": "rp1", "filename": "rp0"},
        {"ipa": "ta", "language": "en", "speaker": "rp1", "filename": "rp1"},
    ])
    config = {"batch_size": 8, "max_seconds": 20.0,
              "options": {"steps": 100, "donor_share": 0.5, "donor_language": "fr",
                          "replay_languages": "en,it", "contrast_batch": 2,
                          "twin_weight": 0.1, "twin_pairs": {Z: "z", "q": "k"},
                          "exclude_donor_segments": ""}}
    cpath = tmp_path / "config.json"
    cpath.write_text(json.dumps(config, ensure_ascii=False))
    return donor, replay, str(cpath)


def _run(tmp_path, *, realised=None, sampler=None, progress=False):
    donor, replay, config = _fixtures(tmp_path)
    args = [str(tmp_path / "out.json"), "--config", config,
            "--donor", f"FR={donor}", "--replay", f"EN={replay}"]
    if sampler is not None:
        spath = tmp_path / "sampler.json"
        spath.write_text(json.dumps(sampler, ensure_ascii=False))
        args += ["--sampler-state", str(spath)]
    if progress:
        ppath = tmp_path / "progress.jsonl"
        ppath.write_text(json.dumps({"step": 0}) + "\n" + json.dumps({"step": 50}) + "\n")
        args += ["--progress", str(ppath)]
    if realised is not None:
        rpath = tmp_path / "realised.json"
        rpath.write_text(json.dumps(realised, ensure_ascii=False))
        args += ["--realised", str(rpath)]
    code = er.main(args)
    out = tmp_path / "out.json"
    return code, (json.loads(out.read_text()) if out.exists() else None), out


def _pool(rep, kind):
    return next(p for p in rep["pools"] if p["pool"] == kind)


def _seg(pool, segment):
    return next(s for s in pool["segments"] if s["segment"] == segment)


def test_expected_exposure_arithmetic_and_filters(tmp_path):
    code, rep, _ = _run(tmp_path)
    assert code == 0
    assert rep["config_summary"]["donor_rows_per_step"] == 4
    assert rep["config_summary"]["replay_rows_per_step"] == 4
    assert rep["config_summary"]["contrast_rows_per_step"] == 2

    donor = _pool(rep, "donor")
    assert donor["pool_rows"] == 3            # de row filtered by donor_language
    assert donor["expected_draws"] == {"value": 400, "label": "EXPECTED"}
    # offline donor pool = d0,d1,d2 -> a: azi1 + azˤa2 = 3 ; zˤ: d1 1 + d2 (1 ipa + 1 phonemes) = 3
    assert _seg(donor, "a")["manifest_hits"]["value"] == 3
    assert _seg(donor, Z)["manifest_hits"]["value"] == 3
    assert _seg(donor, Z)["expected_hits"]["value"] == pytest.approx(3 * 400 / 3)
    assert _seg(donor, "a")["expected_hits"]["value"] == pytest.approx(3 * 400 / 3)
    assert donor["manifest"]["hits_by_speaker"] == {"sp1": 6, "sp2": 3}

    replay = _pool(rep, "replay")
    assert replay["pool_rows"] == 2
    assert _seg(replay, "a")["manifest_hits"]["value"] == 3
    assert _seg(replay, "a")["expected_hits"]["value"] == pytest.approx(3 * 400 / 2)

    contrast = _pool(rep, "contrast")
    assert contrast["modelled_pool"] is True
    assert contrast["pool_rows"] == 2         # d1, d2 carry zˤ
    assert contrast["expected_draws"]["value"] == 200
    assert _seg(contrast, Z)["manifest_hits"]["value"] == 3
    assert _seg(contrast, Z)["expected_hits"]["value"] == pytest.approx(3 * 200 / 2)
    # acquire3 config carries max_seconds -> cropping uncertainty flagged (top level + pool)
    assert rep["cropping_uncertainty"]["present"] is True
    assert rep["cropping_uncertainty"]["fields"] == {"max_seconds": 20.0}
    assert donor["cropping_uncertainty"]["present"] is True
    assert rep["config_summary"]["max_seconds"] == 20.0


def test_expected_at_progress_step(tmp_path):
    code, rep, _ = _run(tmp_path, progress=True)
    assert code == 0
    assert rep["config_summary"]["completed_steps_from_progress"] == 50
    donor = _pool(rep, "donor")
    # 50 steps * 4 donor rows = 200 draws; a hits 3 * 200/3 = 200
    assert _seg(donor, "a")["expected_hits_at_progress"] == {"value": 200.0, "label": "EXPECTED"}


def test_bounds_from_passes_and_pos(tmp_path):
    # donor pool (offline) rows d0,d1,d2; per-row a counts [1,2,0], zˤ counts [0,1,2].
    # passes=1, pos=2 -> 0 completed passes, 2 distinct rows of current pass seen.
    sampler = {"donor": [[0, 1, 2], 2, 1], "replay": [[0, 1], 2, 1]}
    code, rep, _ = _run(tmp_path, sampler=sampler)
    assert code == 0
    donor = _pool(rep, "donor")
    # a: total 3; two smallest [0,1]->1 ; two largest [1,2]->3
    bk = "epoch_bounds_from_checkpoint_state"
    assert _seg(donor, "a")["bounds"] == {"value": [1, 3], "label": "BOUND", "bound_kind": bk}
    # zˤ: total 3; smallest two [0,1]->1 ; largest two [1,2]->3
    assert _seg(donor, Z)["bounds"] == {"value": [1, 3], "label": "BOUND", "bound_kind": bk}
    replay = _pool(rep, "replay")
    assert _seg(replay, "a")["bounds"] == {"value": [3, 3], "label": "BOUND", "bound_kind": bk}  # pos==pool: 1 full pass
    # collapsed bound is still a checkpoint-state bound, never a trainer counter
    assert _seg(replay, "a")["realised_hits"] == {"value": None, "label": "UNKNOWN"}

    # pure helpers: boundary semantics
    assert er.epoch_completed_partial(0, 0, 4) == (0, 0)
    assert er.epoch_completed_partial(1, 2, 4) == (0, 2)
    assert er.epoch_completed_partial(2, 4, 4) == (2, 0)
    assert er.epoch_completed_partial(2, 0, 4) == (1, 0)
    assert er.segment_bound([1, 2, 0, 2], passes=1, pos=2, pool_size=4) == [1, 4]
    assert er.segment_bound([1, 2, 0, 2], passes=3, pos=4, pool_size=4) == [15, 15]  # 3 full passes * 5


def test_label_honesty_without_realised(tmp_path):
    code, rep, out = _run(tmp_path, sampler={"donor": [[0, 1, 2], 1, 1]})
    assert code == 0
    text = out.read_text()
    assert '"REALISED"' not in text
    donor = _pool(rep, "donor")
    for seg in donor["segments"]:
        assert seg["realised_hits"] == {"value": None, "label": "UNKNOWN"}
    assert "trainer_counter" not in donor
    assert rep["has_trainer_counter"] is False


def test_realised_kind_mismatch_refused(tmp_path):
    # bare counts without kind
    code, rep, out = _run(tmp_path, realised={"a": 10, Z: 3})
    assert code == 3 and rep is None and not out.exists()
    # unknown kind
    code2, rep2, _ = _run(tmp_path, realised={"kind": "upb-exposure-realised/9", "counts": {"a": 1}})
    assert code2 == 3
    # unit-level refusal
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"counts": {"a": 1}}))
    with pytest.raises(ValueError, match="refused"):
        er.load_realised(str(p), {"donor"})


def test_realised_segments_and_rows(tmp_path):
    code, rep, _ = _run(tmp_path, realised={
        "kind": er.KIND_SEGMENTS, "pool": "donor", "counts": {"a": 10, Z: 7, "q": 2}})
    assert code == 0
    donor = _pool(rep, "donor")
    assert _seg(donor, "a")["realised_hits"] == {"value": 10, "label": "REALISED"}
    assert _seg(donor, Z)["realised_hits"] == {"value": 7, "label": "REALISED"}
    assert donor["trainer_counter"]["extra_segments_not_in_manifest"] == {"q": 2}
    assert donor["trainer_counter"]["ess_rows"] == {"value": None, "label": "UNKNOWN"}  # no per-row info
    replay = _pool(rep, "replay")
    assert _seg(replay, "a")["realised_hits"]["label"] == "UNKNOWN"   # dump was donor-only

    code2, rep2, _ = _run(tmp_path, realised={
        "kind": er.KIND_ROWS, "pool": "donor", "row_counts": {"d0": 1, "d1": 2}})
    assert code2 == 0
    donor2 = _pool(rep2, "donor")
    # rows used offline: d0(azi), d1(azˤa), d2(zˤz+zˤ phonemes); counts [1,2,0]
    assert _seg(donor2, "a")["realised_hits"]["value"] == 1 * 1 + 2 * 2
    assert _seg(donor2, Z)["realised_hits"]["value"] == 2 * 1
    tc = donor2["trainer_counter"]
    assert tc["ess_rows"]["value"] == pytest.approx(9 / 5)              # (1+2)^2/(1+4)
    assert tc["ess_rows"]["label"] == "REALISED"
    assert tc["repeat_histogram"] == {"value": {"0": 1, "1": 1, "2": 1}, "label": "REALISED"}


def test_determinism(tmp_path):
    sampler = {"donor": [[2, 0, 1], 1, 1]}
    _code, _rep, out1 = _run(tmp_path, sampler=sampler)
    first = out1.read_bytes()
    # rerun at a second output path with identical inputs
    donor, replay, config = _fixtures(tmp_path)
    spath = tmp_path / "sampler.json"
    out2 = tmp_path / "out2.json"
    assert er.main([str(out2), "--config", config, "--donor", f"FR={donor}",
                    "--replay", f"EN={replay}", "--sampler-state", str(spath)]) == 0
    assert out2.read_bytes() == first


def test_missing_config_makes_expected_unknown(tmp_path):
    donor = _manifest(tmp_path, "d.jsonl", [{"ipa": "azi", "language": "fr", "filename": "d0"}])
    out = tmp_path / "o.json"
    assert er.main([str(out), "--donor", f"FR={donor}"]) == 0
    rep = json.loads(out.read_text())
    pool = _pool(rep, "donor")
    assert pool["expected_draws"] == {"value": None, "label": "UNKNOWN"}
    assert _seg(pool, "a")["expected_hits"] == {"value": None, "label": "UNKNOWN"}
    assert _seg(pool, "a")["bounds"] == {"value": None, "label": "UNKNOWN",
                                         "bound_kind": "epoch_bounds_from_checkpoint_state"}
    assert rep["cropping_uncertainty"]["present"] is False   # no max_seconds-like field in config
