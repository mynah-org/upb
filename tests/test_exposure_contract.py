"""experiments/r9/exposure_contract.py: fail-closed effective-exposure contract.

Regression tests for the two measured defects (ledger SEQ46-01/02):
- SEQ46-01: a mixed-language replay manifest + no --replay-languages override
  (trainer default excludes a manifest language) must FAIL pre-train and be
  flagged post-train / by the scanner;
- SEQ46-02: a run_train.sh that hard-codes the replay manifest ignoring
  UPB_REPLAY_MANIFEST must FAIL.
Each defective fixture is paired with its corrected form, which must PASS --
so a mutation that breaks the check in either direction is caught.
Pure stdlib fixtures; no torch, no GPU.
"""
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "exposure_contract", REPO / "experiments" / "r9" / "exposure_contract.py")
ec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ec)

PARENT_SHA = "a" * 64
GOOD_LAUNCHER = ("#!/usr/bin/env bash\n"
                 "REPLAY=${UPB_REPLAY_MANIFEST:-$UPB_STAGE/data/r9pool7s/train.jsonl}\n"
                 'exec python3 acquire3.py --replay-manifest "$REPLAY" "$@"\n')
BAD_LAUNCHER = ("#!/usr/bin/env bash\n"
                "REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl\n"
                'exec python3 acquire3.py --replay-manifest "$REPLAY" "$@"\n')


def manifest(tmp_path, name, langs, *, duration=2.0, per_lang=2, extra_rows=()):
    p = tmp_path / name
    rows = []
    for lg in langs:
        for i in range(per_lang):
            rows.append({"language": lg, "duration": duration, "filename": f"{lg}{i}.wav"})
    rows.extend(extra_rows)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def fake_acquire3(tmp_path, default="en,it,hi,xh,yo,sw,cs"):
    p = tmp_path / "acquire3.py"
    p.write_text(f'p.add_argument("--replay-languages", default="{default}")\n')
    return p


def launcher(tmp_path, text=GOOD_LAUNCHER, name="run_train.sh"):
    p = tmp_path / name
    p.write_text(text)
    return p


def train_entry(replay, donor, *, donor_lang="es", args="", fields=None, env_extra=""):
    e = {"id": "SA-T-TRAIN", "status": "PENDING",
         "command": (f"{env_extra}UPB_REPLAY_MANIFEST={replay} UPB_DONOR_MANIFEST={donor} "
                     f"UPB_DONOR_LANGUAGE={donor_lang} bash $HOME/upb/experiments/nc1/run.sh train "
                     f"{{run_dir}}/results.json ARM1 $HOME/parent.pt --steps 500 {args}")}
    if fields:
        e.update(fields)
    return e


def pre(tmp_path, entry, *, default="en,it,hi,xh,yo,sw,cs", script=None, **kw):
    return ec.check_pre_train(
        entry, home=str(tmp_path), acquire3_path=str(fake_acquire3(tmp_path, default)),
        run_train_scripts=(str(script or launcher(tmp_path)),), **kw)


def chk(rep, name):
    hits = [c for c in rep["checks"] if c["check"] == name]
    assert hits, f"no check {name} in {[c['check'] for c in rep['checks']]}"
    return hits[0]


def std_fixtures(tmp_path, replay_langs=("en", "cs", "de")):
    replay = manifest(tmp_path, "replay_mixed.jsonl", list(replay_langs))
    donor = manifest(tmp_path, "donor.jsonl", ["es"], per_lang=3)
    return replay, donor


# --------------------------------------------------------------- pre-train

def test_seq46_01_manifest_with_de_no_flag_fails(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    rep = pre(tmp_path, train_entry(replay, donor))
    assert rep["verdict"] == "FAIL" and not rep["ok"]
    c = chk(rep, "replay_languages_covers_manifest")
    assert c["status"] == "FAIL"
    assert c["data"]["undeclared_missing_languages"] == ["de"]
    assert c["data"]["manifest_languages"] == ["cs", "de", "en"]


def test_seq46_01_corrected_flag_passes(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    rep = pre(tmp_path, train_entry(replay, donor, args="--replay-languages en,it,hi,xh,yo,sw,cs,de"))
    assert rep["verdict"] == "PASS" and rep["ok"], rep["checks"]


def test_seq46_01_real_trainer_default(tmp_path):
    default = ec.parse_trainer_replay_default(REPO / "upbn" / "acquire3.py")["languages"]
    if "de" in default:
        pytest.skip("trainer default now includes de; synthetic SEQ46-01 tests still cover the shape")
    replay, donor = std_fixtures(tmp_path)
    rep = ec.check_pre_train(
        train_entry(replay, donor), home=str(tmp_path),
        acquire3_path=str(REPO / "upbn" / "acquire3.py"),
        run_train_scripts=(str(launcher(tmp_path)),))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_languages_covers_manifest")["data"]["undeclared_missing_languages"] == ["de"]
    assert chk(rep, "trainer_default_resolved")["data"]["default"] == "en,it,hi,xh,yo,sw,cs"


def test_trainer_default_is_parsed_not_hardcoded(tmp_path):
    replay = manifest(tmp_path, "r.jsonl", ["aa", "bb"])
    donor = manifest(tmp_path, "d.jsonl", ["es"], per_lang=1)
    # Fake default WITHOUT bb -> FAIL; same entry, fake default WITH bb -> PASS.
    # The verdict must follow the source text, proving the default is parsed.
    rep1 = pre(tmp_path, train_entry(replay, donor), default="aa")
    assert rep1["verdict"] == "FAIL"
    assert chk(rep1, "replay_languages_covers_manifest")["status"] == "FAIL"
    rep2 = pre(tmp_path, train_entry(replay, donor), default="aa,bb")
    assert rep2["verdict"] == "PASS", rep2["checks"]


def test_declared_exclusion_passes_with_record(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    e = train_entry(replay, donor, fields={"exposure_allow_excluded_languages": ["de"]})
    rep = pre(tmp_path, e)
    assert rep["verdict"] == "PASS_WITH_EXCLUSIONS" and rep["ok"]
    assert rep["excluded_languages"] == ["de"]
    assert rep["excluded_sources"] == {"de": "entry exposure_allow_excluded_languages"}
    # Same declaration via env var.
    e2 = train_entry(replay, donor, env_extra="UPB_EXPOSURE_ALLOW_EXCLUDED=de ")
    rep2 = pre(tmp_path, e2)
    assert rep2["verdict"] == "PASS_WITH_EXCLUSIONS"
    assert rep2["excluded_sources"] == {"de": "env UPB_EXPOSURE_ALLOW_EXCLUDED"}


def test_partial_declaration_still_fails(tmp_path):
    replay = manifest(tmp_path, "r.jsonl", ["en", "de", "fr"])
    donor = manifest(tmp_path, "d.jsonl", ["es"], per_lang=1)
    e = train_entry(replay, donor, fields={"exposure_contract": {"allow_excluded_languages": ["de"]}})
    rep = pre(tmp_path, e)
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_languages_covers_manifest")["data"]["undeclared_missing_languages"] == ["fr"]


def test_seq46_02_hardcoded_run_train_fails(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    e = train_entry(replay, donor, args="--replay-languages en,cs,de")
    rep = pre(tmp_path, e, script=launcher(tmp_path, BAD_LAUNCHER, "bad_run_train.sh"))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "run_train_env_honouring")["status"] == "FAIL"
    # The env-honouring form of the same script passes.
    rep2 = pre(tmp_path, e, script=launcher(tmp_path, GOOD_LAUNCHER, "good_run_train.sh"))
    assert chk(rep2, "run_train_env_honouring")["status"] == "PASS"
    assert rep2["verdict"] == "PASS"


def test_run_train_hash_match_and_mismatch(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    e = train_entry(replay, donor, args="--replay-languages en,cs,de")
    script = launcher(tmp_path)
    good_sha = hashlib.sha256(script.read_bytes()).hexdigest()
    rep_ok = pre(tmp_path, e, script=script, expected_run_train_sha256=good_sha)
    assert chk(rep_ok, "run_train_hash")["status"] == "PASS" and rep_ok["verdict"] == "PASS"
    rep_bad = pre(tmp_path, e, script=script, expected_run_train_sha256="b0567ae" + "0" * 57)
    assert chk(rep_bad, "run_train_hash")["status"] == "FAIL" and rep_bad["verdict"] == "FAIL"
    # Repo launcher: hash must equal the recorded SEQ46-02-fixed deployment hash.
    checks = ec.check_run_train_script(REPO / "standalone" / "run_train.sh",
                                       "84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6")
    by_name = {c["check"]: c["status"] for c in checks}
    assert by_name == {"run_train_env_honouring": "PASS", "run_train_hash": "PASS"}


def test_missing_replay_manifest_fails(tmp_path):
    donor = manifest(tmp_path, "d.jsonl", ["es"], per_lang=1)
    e = train_entry(tmp_path / "nope.jsonl", donor, args="--replay-languages en")
    rep = pre(tmp_path, e)
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_manifest_exists")["status"] == "FAIL"


def test_unresolved_launcher_default_fails_closed(tmp_path):
    donor = manifest(tmp_path, "d.jsonl", ["es"], per_lang=1)
    e = {"id": "SA-T-TRAIN", "status": "PENDING",
         "command": (f"UPB_DONOR_MANIFEST={donor} UPB_DONOR_LANGUAGE=es "
                     "bash $HOME/upb/experiments/nc1/run.sh train {run_dir}/results.json ARM1 "
                     "$HOME/parent.pt --steps 500 --replay-languages en")}
    rep = pre(tmp_path, e)  # no UPB_REPLAY_MANIFEST, no stage/default supplied
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_manifest_exists")["status"] == "UNKNOWN"


def test_donor_language_mismatch_fails(tmp_path):
    replay = manifest(tmp_path, "r.jsonl", ["en"], per_lang=1)
    donor_es = manifest(tmp_path, "d_es.jsonl", ["es"], per_lang=2)
    e = train_entry(replay, donor_es, donor_lang="fr", args="--replay-languages en")
    rep = pre(tmp_path, e)
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "donor_language_match")["status"] == "FAIL"
    # Mixed-language donor manifest also FAILs (trainer would drop the rest).
    donor_mixed = manifest(tmp_path, "d_mix.jsonl", ["es", "pt"], per_lang=1)
    e2 = train_entry(replay, donor_mixed, donor_lang="es", args="--replay-languages en")
    rep2 = pre(tmp_path, e2)
    assert chk(rep2, "donor_language_match")["status"] == "FAIL"


def test_manifest_counts_include_seconds(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    rep = pre(tmp_path, train_entry(replay, donor, args="--replay-languages en,cs,de"))
    counts = chk(rep, "replay_manifest_exists")["data"]
    assert counts["rows_by_language"] == {"cs": 2, "de": 2, "en": 2}
    assert counts["seconds_by_language"] == {"cs": 4.0, "de": 4.0, "en": 4.0}
    assert counts["sha256"] == ec.sha256_file(replay)


def test_manifest_without_duration_field_seconds_absent_not_zero(tmp_path):
    p = tmp_path / "nodur.jsonl"
    p.write_text(json.dumps({"language": "en", "filename": "a.wav"}) + "\n")
    counts = ec.manifest_language_counts(p)
    assert counts["rows_by_language"] == {"en": 1}
    assert counts["seconds_by_language"] == {} and counts["n_rows_with_seconds"] == 0


def test_manifest_row_without_language_fails(tmp_path):
    replay = manifest(tmp_path, "r.jsonl", ["en"], per_lang=1,
                      extra_rows=[{"duration": 1.0, "filename": "nolang.wav"}])
    donor = manifest(tmp_path, "d.jsonl", ["es"], per_lang=1)
    rep = pre(tmp_path, train_entry(replay, donor, args="--replay-languages en"))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_manifest_exists")["status"] == "FAIL"


def test_launcher_arg_override_fails(tmp_path):
    replay, donor = std_fixtures(tmp_path)
    e = train_entry(replay, donor, args="--replay-languages en,cs,de --replay-manifest /elsewhere.jsonl")
    rep = pre(tmp_path, e)
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "launcher_arg_override")["status"] == "FAIL"


def test_pre_train_cli_exit_codes(tmp_path, capsys):
    replay, donor = std_fixtures(tmp_path)
    bad = tmp_path / "entries_bad.json"
    bad.write_text(json.dumps([train_entry(replay, donor)]))
    good = tmp_path / "entries_good.json"
    good.write_text(json.dumps([train_entry(replay, donor, args="--replay-languages en,cs,de")]))
    base = ["--acquire3", str(fake_acquire3(tmp_path)),
            "--run-train-script", str(launcher(tmp_path))]
    assert ec.main(["--entry", str(bad), *base]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "FAIL"
    assert ec.main(["--entry", str(good), *base]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "PASS"
    # Non-training entries in the same file are SKIP, not a failure.
    mixed = tmp_path / "entries_mixed.json"
    mixed.write_text(json.dumps([
        train_entry(replay, donor, args="--replay-languages en,cs,de"),
        {"id": "G1", "status": "PENDING", "command": "bash run_generate.sh x y z 2"}]))
    assert ec.main(["--entry", str(mixed), *base]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["entries"][1]["verdict"] == "SKIP"


# -------------------------------------------------------------- post-train

def post_fixture(tmp_path, *, replay_langs=("en", "cs", "de"), by_lang=None,
                 replay_rows=None, donor_rows=3, donor_seconds=6.0, parent_sha=PARENT_SHA,
                 config_replay_languages="en,it,hi,xh,yo,sw,cs", telemetry=None,
                 max_replay_rows=0, arm="ARM1"):
    replay = manifest(tmp_path, "replay_mixed.jsonl", list(replay_langs))
    donor = manifest(tmp_path, "donor.jsonl", ["es"], per_lang=3)
    if by_lang is None:
        by_lang = {lg: 2 for lg in replay_langs}
    if replay_rows is None:
        replay_rows = sum(by_lang.values())
    train_dir = tmp_path / arm / "train"
    train_dir.mkdir(parents=True)
    config = {
        "replay_manifest": str(replay), "donor_manifest": str(donor),
        "donor_language": "es", "replay_languages": config_replay_languages,
        "replay_rows": replay_rows, "replay_rows_by_language": by_lang,
        "donor_rows": donor_rows, "donor_seconds": donor_seconds,
        "max_replay_rows": max_replay_rows,
        "parent": {"path": "/x/parent.pt", "sha256": parent_sha},
        "manifests_sha256": {str(replay): ec.sha256_file(replay),
                             str(donor): ec.sha256_file(donor)},
    }
    (train_dir / "config.json").write_text(json.dumps(config))
    if telemetry is not None:
        (train_dir / "train_telemetry.jsonl").write_text(
            "\n".join(json.dumps(t) for t in telemetry) + "\n")
    return tmp_path / arm, replay, donor


def test_post_train_seq46_01_signature_fails(tmp_path):
    arm, _, _ = post_fixture(tmp_path, by_lang={"cs": 1100, "en": 999}, replay_rows=2099)
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_manifest_coverage")["status"] == "FAIL"
    assert chk(rep, "replay_manifest_coverage")["data"]["undeclared_missing"] == ["de"]


def test_post_train_correct_passes(tmp_path):
    arm, _, _ = post_fixture(
        tmp_path, config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "PASS", rep["checks"]
    assert chk(rep, "sampled_languages_match")["status"] == "PASS"
    assert chk(rep, "parent_sha_recorded")["status"] == "PASS"
    assert chk(rep, "replay_manifest_sha_recorded")["status"] == "PASS"
    assert chk(rep, "donor_manifest_sha_recorded")["status"] == "PASS"


def test_post_train_declared_exclusion_passes_with_record(tmp_path):
    arm, _, _ = post_fixture(tmp_path, by_lang={"cs": 2, "en": 2}, replay_rows=4)
    rep = ec.check_post_train(str(arm), home=str(tmp_path), allow_excluded=("de",))
    assert rep["verdict"] == "PASS_WITH_EXCLUSIONS", rep["checks"]
    assert rep["excluded_languages"] == ["de"]


def test_post_train_zero_donor_seconds_fails(tmp_path):
    arm, _, _ = post_fixture(tmp_path, donor_seconds=0.0,
                             config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "donor_seconds_positive")["status"] == "FAIL"
    rep2 = ec.check_post_train(str(arm), home=str(tmp_path), allow_zero_donor=True)
    assert chk(rep2, "donor_seconds_positive")["status"] == "WARN"


def test_post_train_missing_parent_sha_fails(tmp_path):
    arm, _, _ = post_fixture(tmp_path, parent_sha="not-a-sha",
                             config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "parent_sha_recorded")["status"] == "FAIL"


def test_post_train_extra_sampled_language_fails(tmp_path):
    arm, _, _ = post_fixture(
        tmp_path, by_lang={"en": 2, "cs": 2, "de": 2, "fr": 1}, replay_rows=7,
        config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "sampled_languages_match")["status"] == "FAIL"


def test_post_train_manifest_sha_mismatch_fails(tmp_path):
    arm, replay, _ = post_fixture(
        tmp_path, config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    cfg_path = arm / "train" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["manifests_sha256"][str(replay)] = "b" * 64
    cfg_path.write_text(json.dumps(cfg))
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "replay_manifest_sha_recorded")["status"] == "FAIL"


def test_post_train_missing_config_fails(tmp_path):
    empty = tmp_path / "EMPTYARM"
    empty.mkdir()
    rep = ec.check_post_train(str(empty), home=str(tmp_path))
    assert rep["verdict"] == "FAIL"
    assert chk(rep, "config_present")["status"] == "FAIL"


def test_during_telemetry_stratified_and_unstratified(tmp_path):
    good_cfg = "en,it,hi,xh,yo,sw,cs,de"
    # Stratified, all expected languages present -> advisory PASS.
    arm, _, _ = post_fixture(
        tmp_path, config_replay_languages=good_cfg, arm="STRATOK",
        telemetry=[{"step": 50, "replay_passes": {"donor": 1, "replay_languages": 3,
                                                  "replay:en": 1, "replay:cs": 1, "replay:de": 1}}])
    rep = ec.check_post_train(str(arm), home=str(tmp_path))
    assert rep["verdict"] == "PASS", rep["checks"]
    assert chk(rep, "during_telemetry_languages")["status"] == "PASS"
    # Stratified but de never drawn -> advisory FAIL fails the verdict.
    arm2, _, _ = post_fixture(
        tmp_path, config_replay_languages=good_cfg, arm="STRATBAD",
        telemetry=[{"step": 50, "replay_passes": {"replay_languages": 3,
                                                  "replay:en": 1, "replay:cs": 1}}])
    rep2 = ec.check_post_train(str(arm2), home=str(tmp_path))
    assert rep2["verdict"] == "FAIL"
    assert chk(rep2, "during_telemetry_languages")["status"] == "FAIL"
    # Non-stratified: no per-language field -> UNKNOWN advisory, verdict from config.
    arm3, _, _ = post_fixture(
        tmp_path, config_replay_languages=good_cfg, arm="NONSTRAT",
        telemetry=[{"step": 50, "replay_passes": {"donor": 1, "replay": 2}}])
    rep3 = ec.check_post_train(str(arm3), home=str(tmp_path))
    assert rep3["verdict"] == "PASS", rep3["checks"]
    c3 = chk(rep3, "during_telemetry_languages")
    assert c3["status"] == "UNKNOWN" and c3.get("advisory") is True


def test_post_train_cli_exit_codes(tmp_path, capsys):
    arm, _, _ = post_fixture(tmp_path, by_lang={"cs": 2, "en": 2}, replay_rows=4)
    assert ec.main(["--run-dir", str(arm)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "FAIL" and out["mode"] == "post-train"
    assert ec.main(["--run-dir", str(arm), "--allow-excluded", "de"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "PASS_WITH_EXCLUSIONS"


# ------------------------------------------------------------------ scanner

def test_scanner_flags_seq46_01_signature(tmp_path):
    root = tmp_path / "nc1"
    root.mkdir()
    # Arm A: SEQ46-01 signature (de in manifest, absent from sampled rows).
    arm_a, _, _ = post_fixture(root, by_lang={"cs": 2, "en": 2}, replay_rows=4, arm="SEQBAD-S11")
    # Arm B: correct arm.
    post_fixture(root, config_replay_languages="en,it,hi,xh,yo,sw,cs,de", arm="SEQOK-S11")
    # Arm C: manifest path unresolvable on this machine.
    arm_c, _, _ = post_fixture(root, arm="SEQLOST-S11")
    cfg_c = arm_c / "train" / "config.json"
    cfg = json.loads(cfg_c.read_text())
    cfg["replay_manifest"] = "/home/someone/elsewhere/gone.jsonl"
    cfg_c.write_text(json.dumps(cfg))
    rows = ec.scan_root(str(root), home=str(tmp_path), arm_glob="SEQ*")
    by_arm = {r["arm"]: r for r in rows}
    assert by_arm["SEQBAD-S11"]["status"] == "SEQ46_01_SIGNATURE"
    assert by_arm["SEQBAD-S11"]["missing_languages"] == "de"
    assert by_arm["SEQBAD-S11"]["manifest_languages"] == "cs;de;en"
    assert by_arm["SEQOK-S11"]["status"] == "OK"
    assert by_arm["SEQLOST-S11"]["status"] == "UNRESOLVABLE_MANIFEST"
    # CSV round-trip through the exact CLI writer.
    parsed = list(csv.DictReader(io.StringIO(ec.scan_csv(rows))))
    assert [r["arm"] for r in parsed] == ["SEQBAD-S11", "SEQLOST-S11", "SEQOK-S11"] or \
        {r["arm"] for r in parsed} == {"SEQBAD-S11", "SEQLOST-S11", "SEQOK-S11"}
    assert list(parsed[0].keys()) == ec.SCAN_COLUMNS


def test_scanner_bounded_by_glob_and_max_arms(tmp_path):
    root = tmp_path / "nc1"
    root.mkdir()
    for arm_name in ("SEQ-A", "SEQ-B", "SEQ-C", "OTHER-A"):
        post_fixture(root, arm=arm_name,
                     config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    rows = ec.scan_root(str(root), home=str(tmp_path), arm_glob="SEQ*", max_arms=2)
    assert [r["arm"] for r in rows] == ["SEQ-A", "SEQ-B"]


def test_module_loads_when_copied_outside_repo(tmp_path):
    # Worker smoke copies this tool to /tmp; module import must not assume
    # the experiments/r9 depth (found by the dgx smoke, 2026-12-18).
    dest = tmp_path / "exposure_contract.py"
    dest.write_bytes((REPO / "experiments" / "r9" / "exposure_contract.py").read_bytes())
    spec = importlib.util.spec_from_file_location("exposure_contract_tmp", str(dest))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must not raise
    assert mod.SCHEMA == ec.SCHEMA
    root = tmp_path / "nc1"
    root.mkdir()
    post_fixture(root, arm="SEQ-A", config_replay_languages="en,it,hi,xh,yo,sw,cs,de")
    rows = mod.scan_root(str(root), home=str(tmp_path))
    assert rows[0]["status"] == "OK"


def test_scanner_cli_writes_csv_and_exits_zero(tmp_path):
    root = tmp_path / "nc1"
    root.mkdir()
    post_fixture(root, by_lang={"en": 2}, replay_rows=2, arm="SEQBAD-S11")
    out_csv = tmp_path / "scan.csv"
    # A found signature is a report row, not a gate failure: exit 0.
    assert ec.main(["--scan-root", str(root), "--home", str(tmp_path),
                    "--out", str(out_csv)]) == 0
    rows = list(csv.DictReader(io.StringIO(out_csv.read_text())))
    assert rows[0]["status"] == "SEQ46_01_SIGNATURE"
    # Missing scan root is a usage error (exit 2).
    assert ec.main(["--scan-root", str(tmp_path / "nope")]) == 2
