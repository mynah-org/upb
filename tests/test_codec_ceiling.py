"""Pure tests for experiments/prosody/codec_ceiling.py (codec-ceiling calibration runner).

No torch / codec execution: the roundtrip core is driven by injected fakes, the compare builder
is pure arithmetic on synthetic identity_calib outputs, and torch-absence is checked in a
subprocess (the split_loss_eval test style).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import codec_ceiling as cc

REPO = Path(__file__).resolve().parents[1]


def panel_row(filename="a.flac", audio="a.wav", speaker="spk1", ipa="a t a", language="kab", **extra):
    row = {"filename": filename, "audio": audio, "speaker": speaker, "ipa": ipa, "language": language}
    row.update(extra)
    return row


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def write_source(path: Path, data: bytes = b"src-audio") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# --- module imports without torch ----------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import codec_ceiling; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_or_codec_imports_in_source():
    src = (REPO / "experiments/prosody/codec_ceiling.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "from pocket_tts",
                                    "from hybrid", "import soundfile", "import upbn")), line


# --- manifest filtering ----------------------------------------------------

def test_filter_keeps_rows_with_audio_speaker_and_ipa_or_language():
    rows = [
        panel_row("ok1.flac"),
        panel_row("langonly.flac", ipa=""),
        panel_row("ipaonly.flac", language=""),
        panel_row("noaudio.flac", audio=""),
        panel_row("nospeaker.flac", speaker=""),
        panel_row("nonespeaker.flac", speaker="None"),
        panel_row("notext.flac", ipa="", language="  "),
        {"filename": "bare.flac"},
    ]
    kept, skipped = cc.filter_manifest_rows(rows)
    assert [r["filename"] for r in kept] == ["ok1.flac", "langonly.flac", "ipaonly.flac"]
    reasons = {s["filename"]: s["reason"] for s in skipped}
    assert reasons["noaudio.flac"] == "missing audio"
    assert reasons["nospeaker.flac"] == "missing speaker"
    assert reasons["nonespeaker.flac"] == "missing speaker"
    assert reasons["notext.flac"] == "missing ipa and language"
    assert reasons["bare.flac"] == "missing audio"


def test_filter_limit_applies_after_filtering_and_validates():
    rows = [panel_row("bad.flac", audio="")] + [panel_row(f"r{i}.flac") for i in range(5)]
    kept, skipped = cc.filter_manifest_rows(rows, limit=2)
    assert [r["filename"] for r in kept] == ["r0.flac", "r1.flac"]
    assert len(skipped) == 1 and skipped[0]["index"] == 0
    kept_all, _ = cc.filter_manifest_rows(rows, limit=0)
    assert len(kept_all) == 5
    for bad_limit in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError, match="limit"):
            cc.filter_manifest_rows(rows, limit=bad_limit)


def test_load_manifest_fails_closed():
    with pytest.raises(ValueError, match="not found"):
        cc.load_manifest_rows(REPO / "nope.jsonl")


def test_plan_naming_fallbacks_and_collisions(tmp_path):
    out = tmp_path / "out"
    rows = [
        panel_row("sub/dir/a one.flac", audio="x/a.wav"),          # filename stem, sanitised
        panel_row("a one.flac", audio="y/b.wav"),                  # same stem -> __2
        {"audio": "z/c.wav", "speaker": "s", "ipa": "i"},          # audio stem fallback
        panel_row("bad.flac", audio=""),                           # skipped
    ]
    plan = cc.plan_roundtrip(rows, out)
    dests = [Path(j["dest"]) for j in plan["jobs"]]
    assert dests == [out / "wav" / "a_one.wav", out / "wav" / "a_one__2.wav", out / "wav" / "c.wav"]
    assert [j["index"] for j in plan["jobs"]] == [0, 1, 2]
    assert plan["skipped"] == [{"index": 3, "reason": "missing audio", "filename": "bad.flac"}]


# --- roundtripped manifest rows / writer -----------------------------------

def test_roundtrip_manifest_row_preserves_fields_and_records_sha():
    row = panel_row("a.flac", audio="orig/a.wav", duration=1.25, nested={"k": [1, 2]})
    sha = hashlib.sha256(b"orig").hexdigest()
    out = cc.roundtrip_manifest_row(row, "/out/wav/a.wav", sha)
    assert out["audio"] == "/out/wav/a.wav"
    assert out[cc.SOURCE_AUDIO_KEY] == "orig/a.wav"
    assert out[cc.SOURCE_SHA_KEY] == sha
    for k, v in row.items():
        if k != "audio":
            assert out[k] == v, k                      # every other field verbatim
    assert row["audio"] == "orig/a.wav" and cc.SOURCE_SHA_KEY not in row   # input untouched
    with pytest.raises(ValueError, match="roundtrip twice"):
        cc.roundtrip_manifest_row(out, "/out2.wav", sha)


def test_write_roundtrip_manifest_refuses_overwrite(tmp_path):
    path = tmp_path / "roundtripped.jsonl"
    rows = [cc.roundtrip_manifest_row(panel_row(), "o.wav", "ab" * 32)]
    cc.write_jsonl_atomic(path, rows)
    first = path.read_text(encoding="utf-8")
    loaded = [json.loads(x) for x in first.splitlines()]
    assert loaded == rows
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cc.write_jsonl_atomic(path, rows)
    assert path.read_text(encoding="utf-8") == first   # unchanged after refusal


# --- roundtrip orchestration with injected fakes ----------------------------

def fake_roundtrip_factory(calls, fail_on=None):
    def fn(source):
        calls.append(source)
        if fail_on is not None and Path(source).name == fail_on:
            raise RuntimeError("fake codec failure")
        return [0.0, 0.25, -0.25], 24000
    return fn


def fake_write(path, waveform, sample_rate):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(f"wav:{sample_rate}:".encode() + ",".join(str(x) for x in waveform).encode())


def test_run_roundtrip_with_fakes_writes_manifest_and_receipt(tmp_path):
    src_a = write_source(tmp_path / "src" / "a.wav", b"audio-a")
    src_b = write_source(tmp_path / "src" / "b.wav", b"audio-b")
    rows = [
        panel_row("one.flac", audio=str(src_a), extra="keep-me"),
        panel_row(" two.flac", audio=str(src_b)),
        panel_row("skip.flac", audio=""),
    ]
    manifest = write_manifest(tmp_path / "panel.jsonl", rows)
    out_dir = tmp_path / "out"
    calls = []
    receipt = cc.run_roundtrip(manifest, out_dir, limit=0,
                               roundtrip_fn=fake_roundtrip_factory(calls), write_fn=fake_write)
    assert calls == [str(src_a), str(src_b)]                       # streaming, input order
    out_rows = [json.loads(x) for x in (out_dir / "roundtripped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(out_rows) == 2
    assert out_rows[0]["audio"] == str(out_dir / "wav" / "one.wav")
    assert out_rows[0]["extra"] == "keep-me"                       # verbatim preservation
    assert out_rows[0][cc.SOURCE_AUDIO_KEY] == str(src_a)
    assert out_rows[0][cc.SOURCE_SHA_KEY] == hashlib.sha256(b"audio-a").hexdigest()
    assert out_rows[1][cc.SOURCE_SHA_KEY] == hashlib.sha256(b"audio-b").hexdigest()
    assert (out_dir / "wav" / "one.wav").is_file() and (out_dir / "wav" / "two.wav").is_file()
    assert receipt["schema"] == cc.SCHEMA_ROUNDTRIP
    assert receipt["rows_in"] == 3 and receipt["rows_kept"] == 2
    assert receipt["rows_skipped"] == [{"index": 2, "reason": "missing audio", "filename": "skip.flac"}]
    assert receipt["sample_rate"] == 24000
    assert receipt["jobs"][0]["dest_sha256"] == cc.file_sha256(out_dir / "wav" / "one.wav")
    assert json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))["rows_kept"] == 2
    # rerun into the same out-dir refuses before any codec call
    calls2 = []
    with pytest.raises(FileExistsError):
        cc.run_roundtrip(manifest, out_dir, roundtrip_fn=fake_roundtrip_factory(calls2), write_fn=fake_write)
    assert calls2 == []


def test_run_roundtrip_preflight_refusals_write_nothing(tmp_path):
    src = write_source(tmp_path / "a.wav", b"x")
    manifest = write_manifest(tmp_path / "panel.jsonl", [panel_row("one.flac", audio=str(src))])
    out_dir = tmp_path / "out"
    (out_dir / "wav").mkdir(parents=True)
    (out_dir / "wav" / "one.wav").write_bytes(b"old")
    calls = []
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cc.run_roundtrip(manifest, out_dir, roundtrip_fn=fake_roundtrip_factory(calls), write_fn=fake_write)
    assert calls == [] and not (out_dir / "roundtripped.jsonl").exists()

    missing = write_manifest(tmp_path / "missing.jsonl", [panel_row("one.flac", audio=str(tmp_path / "nope.wav"))])
    calls = []
    with pytest.raises(ValueError, match="source audio not found"):
        cc.run_roundtrip(missing, tmp_path / "out2", roundtrip_fn=fake_roundtrip_factory(calls), write_fn=fake_write)
    assert calls == []


def test_run_roundtrip_mid_loop_failure_writes_no_manifest(tmp_path):
    src_a = write_source(tmp_path / "a.wav", b"a")
    src_b = write_source(tmp_path / "b.wav", b"b")
    manifest = write_manifest(tmp_path / "panel.jsonl", [
        panel_row("one.flac", audio=str(src_a)), panel_row("two.flac", audio=str(src_b))])
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="fake codec failure"):
        cc.run_roundtrip(manifest, out_dir,
                         roundtrip_fn=fake_roundtrip_factory([], fail_on="b.wav"), write_fn=fake_write)
    assert (out_dir / "wav" / "one.wav").is_file()          # first WAV left behind...
    assert not (out_dir / "roundtripped.jsonl").exists()    # ...but no manifest/receipt


def test_run_roundtrip_lazy_path_requires_model_args(tmp_path):
    src = write_source(tmp_path / "a.wav", b"x")
    manifest = write_manifest(tmp_path / "panel.jsonl", [panel_row(audio=str(src))])
    with pytest.raises(ValueError, match="model-dir"):
        cc.run_roundtrip(manifest, tmp_path / "out")   # roundtrip_fn=None and no model args


def test_run_roundtrip_refuses_without_torch_deps(tmp_path):
    """With torch import blocked, the lazy path must refuse cleanly (RuntimeError naming torch)
    before writing anything -- subprocess so the blocked import cannot pollute this process."""
    src = write_source(tmp_path / "a.wav", b"x")
    manifest = write_manifest(tmp_path / "panel.jsonl", [panel_row("one.flac", audio=str(src))])
    out_dir = tmp_path / "out"
    code = (
        "import sys; sys.modules['torch'] = None\n"
        f"from experiments.prosody import codec_ceiling as cc\n"
        "try:\n"
        f"    cc.run_roundtrip({str(manifest)!r}, {str(out_dir)!r}, model_dir={str(tmp_path)!r}, pocket_root={str(tmp_path)!r})\n"
        "except RuntimeError as e:\n"
        "    assert 'torch' in str(e), str(e); print('REFUSED_NO_TORCH')\n"
        "else:\n"
        "    raise SystemExit('expected refusal without torch')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "REFUSED_NO_TORCH" in proc.stdout
    assert not (out_dir / "roundtripped.jsonl").exists()


# --- compare report ---------------------------------------------------------

def calib(*, auc=0.96, ba=0.93, threshold=0.5, status="validated", per=None, pairs=None, name="q|k"):
    per = per if per is not None else {"q": {"n": 40, "judged_positive": 0.95}, "k": {"n": 42, "judged_positive": 0.05}}
    pairs = pairs if pairs is not None else {"q|k": {"auc": auc, "balanced_accuracy": ba, "n": [40, 42]}}
    return {
        "schema": "upb-identity-calibration/2", "name": name,
        "feature": "log posterior ratio",
        "positive_symbols": ["q"], "negative_symbols": ["k"],
        "positive_tokens": ["q"], "negative_tokens": ["k"],
        "status": status, "threshold": threshold, "auc": auc, "balanced_accuracy": ba,
        "positive_judged_positive": 0.95, "negative_judged_negative": 0.95,
        "per_token_report_half": per, "pairs": pairs,
    }


def test_compare_pass_arithmetic_and_deltas():
    report = cc.build_compare_report(calib(), calib(auc=0.93, ba=0.90, threshold=0.2))
    assert report["schema"] == cc.SCHEMA_COMPARE
    assert report["verdict"] == "PASS"
    assert report["headline"]["auc_delta"] == pytest.approx(-0.03)
    assert report["headline"]["auc_drop"] == pytest.approx(0.03)
    assert report["headline"]["threshold_delta"] == pytest.approx(-0.3)
    assert report["headline"]["balanced_accuracy_delta"] == pytest.approx(-0.03)
    assert report["codec_ceilings"]["headline"] == "PASS"
    assert report["codec_ceilings"]["pairs"] == {"q|k": "PASS"}
    assert report["per_symbol"]["q"]["delta_judged_positive"] == pytest.approx(0.0)
    assert report["reasons"] == []


def test_compare_fail_when_auc_drop_exceeds_tolerance():
    report = cc.build_compare_report(calib(), calib(auc=0.85, ba=0.80))
    assert report["headline"]["auc_drop"] == pytest.approx(0.11)
    assert report["verdict"] == "FAIL"
    assert report["codec_ceilings"]["pairs"]["q|k"] == "FAIL"
    # a wider tolerance passes the same numbers
    wide = cc.build_compare_report(calib(), calib(auc=0.85, ba=0.80), auc_tolerance=0.15)
    assert wide["verdict"] == "PASS"


def test_compare_codec_improvement_is_a_pass():
    report = cc.build_compare_report(calib(auc=0.90), calib(auc=0.97, ba=0.95))
    assert report["headline"]["auc_drop"] == pytest.approx(-0.07)
    assert report["verdict"] == "PASS"


def test_compare_missing_symbol_fails_closed():
    codec = calib(per={"q": {"n": 40, "judged_positive": 0.9}})   # 'k' symbol missing
    report = cc.build_compare_report(calib(), codec)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["per_symbol"]["k"]["present_in_both"] is False
    assert report["per_symbol"]["k"]["delta_judged_positive"] is None
    assert any("symbol 'k'" in r for r in report["reasons"])


def test_compare_missing_or_not_tested_pair_fails_closed():
    codec = calib(pairs={})                                        # pair missing on codec side
    report = cc.build_compare_report(calib(), codec)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["pairs"]["q|k"]["verdict"] == "INCONCLUSIVE"

    codec2 = calib(pairs={"q|k": {"status": "not_tested", "n": [3, 4]}})
    report2 = cc.build_compare_report(calib(), codec2)
    assert report2["verdict"] == "INCONCLUSIVE"
    assert report2["pairs"]["q|k"]["codec_auc"] is None


def test_compare_mismatched_or_unvalidated_contrast_fails_closed():
    other = calib(name="z|s")
    report = cc.build_compare_report(calib(), other)
    assert report["verdict"] == "INCONCLUSIVE"
    assert any("contrast identity mismatch" in r for r in report["reasons"])

    unvalidated = calib(status="not_tested", auc=None, ba=None, threshold=None)
    report2 = cc.build_compare_report(unvalidated, calib())
    assert report2["verdict"] == "INCONCLUSIVE"
    assert report2["headline"]["auc_delta"] is None
    assert cc.build_compare_report(calib(status="rejected"), calib())["verdict"] == "INCONCLUSIVE"


def test_compare_rejects_bad_inputs_and_tolerance():
    with pytest.raises(ValueError):
        cc.build_compare_report([1, 2], calib())
    with pytest.raises(ValueError, match="auc_tolerance"):
        cc.build_compare_report(calib(), calib(), auc_tolerance=-0.1)
    with pytest.raises(ValueError, match="auc_tolerance"):
        cc.build_compare_report(calib(), calib(), auc_tolerance=float("nan"))
    with pytest.raises(ValueError, match="auc_tolerance"):
        cc.build_compare_report(calib(), calib(), auc_tolerance=1.5)


# --- CLI ----------------------------------------------------------------------

def test_cli_compare_modes_and_exit_codes(tmp_path):
    real, codec = tmp_path / "real.json", tmp_path / "codec.json"
    real.write_text(json.dumps(calib()))
    codec.write_text(json.dumps(calib(auc=0.93)))
    out = tmp_path / "report.json"
    assert cc.main(["--compare", str(real), str(codec), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["verdict"] == "PASS" and report["calib_real"] == str(real)

    with pytest.raises(SystemExit):                                # refuse overwrite
        cc.main(["--compare", str(real), str(codec), "--out", str(out)])

    bad = tmp_path / "bad.json"; bad.write_text(json.dumps(calib(auc=0.80)))
    assert cc.main(["--compare", str(real), str(bad), "--out", str(tmp_path / "r2.json")]) == 1

    incon = tmp_path / "incon.json"; incon.write_text(json.dumps(calib(per={})))
    assert cc.main(["--compare", str(real), str(incon), "--out", str(tmp_path / "r3.json")]) == 4

    missing_pair = calib(pairs={}); codec2 = tmp_path / "c2.json"; codec2.write_text(json.dumps(missing_pair))
    assert cc.main(["--compare", str(real), str(codec2), "--out", str(tmp_path / "r4.json")]) == 4


def test_cli_validation_fails_closed(tmp_path):
    real, codec = tmp_path / "real.json", tmp_path / "codec.json"
    real.write_text(json.dumps(calib())); codec.write_text(json.dumps(calib()))
    manifest = write_manifest(tmp_path / "p.jsonl", [panel_row()])
    for argv in (
        [],
        ["--compare", str(real), str(codec)],                                   # missing --out
        ["--compare", str(real), str(codec), "--out", str(tmp_path / "x.json"), "--manifest", str(manifest)],
        ["--manifest", str(manifest)],                                          # missing --out-dir
        ["--manifest", str(manifest), "--out-dir", str(tmp_path / "o"), "--limit", "-1"],
        ["--manifest", str(manifest), "--out-dir", str(tmp_path / "o"), "--calib-real", str(real)],
        ["--manifest", str(tmp_path / "nope.jsonl"), "--out-dir", str(tmp_path / "o")],
        ["--compare", str(tmp_path / "nope.json"), str(codec), "--out", str(tmp_path / "x.json")],
    ):
        with pytest.raises(SystemExit) as exc:
            cc.main(argv)
        assert exc.value.code != 0
    assert not (tmp_path / "o" / "receipt.json").exists()


def _apply_cross(recall_j=36, recall_n=40, fa_j=4, fa_n=40, cov_read=78, cov_tokens=80):
    return {"schema": "upb-identity-apply/1", "calibration": "q|k",
            "calibration_status": "validated",
            "systems": {"roundtripped": {
                "q": {"tokens": cov_tokens // 2, "read": cov_read // 2,
                      "judged_positive": recall_j, "share": recall_j / recall_n},
                "k": {"tokens": cov_tokens - cov_tokens // 2,
                      "read": cov_read - cov_read // 2,
                      "judged_positive": fa_j, "share": fa_j / fa_n}}}}


def test_tiers_quotable_calibrated_fragile():
    real = calib()                       # auc .96 ba .93 spec .95 -> FA_real .05
    codec_ok = calib(auc=0.93, ba=0.90, threshold=0.2)
    # QUOTABLE: cross recall ~.92, FA ~.077 (dFA +.027), coverage .975
    rep = cc.build_compare_report(real, codec_ok, apply_cross=_apply_cross(fa_j=3))
    assert rep["tiers"]["tier"] == "QUOTABLE"
    assert rep["tiers"]["cross_real_to_codec"]["coverage"] == pytest.approx(0.975)
    # CODEC_CALIBRATED: cross recall collapses (threshold shift), codec gates pass
    rep = cc.build_compare_report(real, codec_ok, apply_cross=_apply_cross(recall_j=20))
    assert rep["tiers"]["tier"] == "CODEC_CALIBRATED"
    # CODEC_FRAGILE: codec-to-codec below the 0.90 AUC gate
    rep = cc.build_compare_report(real, calib(auc=0.85, ba=0.80),
                                  apply_cross=_apply_cross())
    assert rep["tiers"]["tier"] == "CODEC_FRAGILE"
    # no cross measurement: never QUOTABLE
    rep = cc.build_compare_report(real, codec_ok)
    assert rep["tiers"]["tier"] == "CODEC_CALIBRATED_CROSS_UNMEASURED"


def test_cli_help_smoke():
    proc = subprocess.run([sys.executable, str(REPO / "experiments/prosody/codec_ceiling.py"), "--help"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--compare", "--manifest", "--out-dir", "--model-dir", "--pocket-root", "--auc-tolerance"):
        assert flag in proc.stdout, flag
