"""Entry preflight regression tests: one per production queue-entry incident.

Incidents covered (all observed on workers 2026-12-15):
- cloned completed entries losing status=PENDING (worker never dispatches);
- duplicated --seed token doubling every record (seeds [11, 11]);
- expect records/audio counts cloned from another panel (100 vs 120/94/202);
- EMA weights requested for an arm without the -EMA suffix;
- preserve_score default condition upb_true_cfg2 vs a cfg!=2 generation;
- panel filenames duplicated across prompt conditions (wav collisions);
- SCORE entries whose GENPATH does not match their generation entry.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "nc1"))
import entry_preflight as pf  # noqa: E402


def panel(tmp_path, rows=3, dup=False):
    p = tmp_path / "panel.jsonl"
    lines = []
    for i in range(rows):
        fn = "dup.wav" if (dup and i >= 1) else f"f{i}.wav"
        lines.append(json.dumps({"filename": fn, "language": "fr"}))
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def gen_entry(tmp_path, eid="SA-T-GEN", cfg="2", expect_records=3, extra="", arm="A1-EMA"):
    return {
        "id": eid, "status": "PENDING", "gpu_h": 0.3,
        "command": (f"UPB_EVAL_UPBN_REV=e58f996 bash $HOME/upb/standalone/run_generate.sh "
                    f"$HOME/upb-runtime/exp/nc1/{arm}/gen_fr {tmp_path}/ck.pt {panel(tmp_path)} {cfg} "
                    f"--weights ema {extra} > {{run_dir}}/gen.log 2>&1; true"),
        "expect": {"version": 1, "stages": [
            {"name": "producer", "records": expect_records}]},
    }


def score_entry(gen_id="SA-T-GEN", arm="A1-EMA", cond_env=None):
    env = f"UPB_PRESERVE_CONDITION={cond_env} " if cond_env else ""
    return {
        "id": "SA-T-SCORE", "status": "PENDING", "gpu_h": 0.0,
        "command": (f"{env}bash $HOME/upb/experiments/nc1/preserve_score.sh "
                    f"{arm}@$HOME/upb-runtime/exp/nc1/{arm}/gen_fr > {{run_dir}}/preserve.log 2>&1; true"),
        "depends": [gen_id], "allow_dependency_status": ["PASS"],
    }


def errs(rep, check=None):
    return [e for e in rep["errors"] if check is None or e["check"] == check]


def test_clean_batch_passes(tmp_path):
    rep = pf.preflight([gen_entry(tmp_path), score_entry()], home=str(tmp_path))
    assert rep["ok"], rep["errors"]


def test_missing_status_fails_closed(tmp_path):
    e = gen_entry(tmp_path)
    del e["status"]
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "status") and not rep["ok"]


def test_duplicate_seed_token_fails(tmp_path):
    e = gen_entry(tmp_path, extra="--seed 11 --seed 11")
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "seed_unique")


def test_run_generate_internal_seed_duplication_fails(tmp_path):
    # run_generate.sh already passes --seed 11; repeating it in EVAL_ARGS
    # duplicates every record (the E1 incident).
    e = gen_entry(tmp_path, extra="--seed 11")
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "seed_unique")
    e2 = gen_entry(tmp_path, extra="--seed 29")
    rep2 = pf.preflight([e2], home=str(tmp_path))
    assert not errs(rep2, "seed_unique")


def test_cardinality_mismatch_fails(tmp_path):
    e = gen_entry(tmp_path, expect_records=94)  # panel has 3 rows
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "cardinality")


def test_output_path_uniqueness(tmp_path):
    a = gen_entry(tmp_path, eid="SA-T1-GEN")
    b = gen_entry(tmp_path, eid="SA-T2-GEN")
    rep = pf.preflight([a, b], home=str(tmp_path))
    assert errs(rep, "output_unique")


def test_arm_weights_coherence(tmp_path):
    # run.sh gen template: EMA weights require the -EMA arm suffix (run.sh refuses otherwise)
    e = {"id": "SA-T-RUNSH-GEN", "status": "PENDING", "gpu_h": 0.3,
         "command": ("UPB_GEN_WEIGHTS=ema bash $HOME/upb/experiments/nc1/run.sh gen "
                     "{run_dir}/results.json VI-BAL1000 $HOME/ck.pt frx $HOME/panel.jsonl e58f996")}
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "arm_weights")
    e["command"] = e["command"].replace("VI-BAL1000", "VI-BAL1000-EMA")
    rep2 = pf.preflight([e], home=str(tmp_path))
    assert not errs(rep2, "arm_weights")


def test_scoring_condition_mismatch_and_fix(tmp_path):
    g = gen_entry(tmp_path, cfg="1.35")
    rep = pf.preflight([g, score_entry()], home=str(tmp_path))
    assert errs(rep, "scoring_condition")
    rep2 = pf.preflight([g, score_entry(cond_env="upb_true_cfg1.35")], home=str(tmp_path))
    assert rep2["ok"], rep2["errors"]


def test_gen_score_path_mismatch(tmp_path):
    g = gen_entry(tmp_path)
    s = score_entry()
    s["command"] = s["command"].replace("gen_fr", "gen_other")
    rep = pf.preflight([g, s], home=str(tmp_path))
    assert errs(rep, "gen_score_correspondence")


def test_score_depends_missing(tmp_path):
    rep = pf.preflight([score_entry(gen_id="SA-NOPE-GEN")], home=str(tmp_path))
    assert errs(rep, "gen_score_correspondence")


def test_panel_duplicate_filenames_fail(tmp_path):
    e = gen_entry(tmp_path)
    e["command"] = e["command"].replace(panel(tmp_path), panel(tmp_path, dup=True))
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "panel_filenames_unique")


def test_duplicate_id_against_queue(tmp_path):
    q = [{"id": "SA-T-GEN", "status": "COMPLETE", "command": "true"}]
    rep = pf.preflight([gen_entry(tmp_path)], q, home=str(tmp_path))
    assert errs(rep, "id_unique")


def test_cli_exit_codes(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps([gen_entry(tmp_path)]))
    bad = tmp_path / "bad.json"
    e = gen_entry(tmp_path, eid="SA-BAD-GEN")
    del e["status"]
    bad.write_text(json.dumps([e]))
    assert pf.main([str(good), "--home", str(tmp_path)]) == 0
    assert pf.main([str(bad), "--home", str(tmp_path)]) == 1


def test_unescaped_result_writer_braces_fail(tmp_path):
    # 2026-12-16 D1 incident: a literal {"status": ...} dict in the inline
    # results writer is parsed by the worker's .format(**ctx) and dies as
    # WORKER_EXCEPTION before the command runs; doubled braces are required.
    e = gen_entry(tmp_path)
    e["command"] += """; python3 -c 'import json,sys; json.dump({"status":"COMPLETE"},open(sys.argv[1],"w"))' {run_dir}/results.json"""
    rep = pf.preflight([e], home=str(tmp_path))
    assert errs(rep, "format_braces") and not rep["ok"]


def test_doubled_braces_and_run_dir_pass(tmp_path):
    e = gen_entry(tmp_path)
    e["command"] += """; python3 -c 'import json,sys; json.dump({{"status":"COMPLETE"}},open(sys.argv[1],"w"))' {run_dir}/results.json"""
    rep = pf.preflight([e], home=str(tmp_path))
    assert not errs(rep, "format_braces") and rep["ok"], rep["errors"]


# --- effective-exposure contract wiring (SEQ46-01/02; additive, opt-in) ---

def _exposure_fixtures(tmp_path):
    replay = tmp_path / "replay_mixed.jsonl"
    replay.write_text("\n".join(
        json.dumps({"language": lg, "duration": 1.0, "filename": f"{lg}{i}"})
        for lg in ("en", "de") for i in range(2)) + "\n")
    donor = tmp_path / "donor.jsonl"
    donor.write_text(json.dumps({"language": "es", "duration": 2.0, "filename": "d0"}) + "\n")
    acq = tmp_path / "acquire3.py"
    acq.write_text('p.add_argument("--replay-languages", default="en,it,hi,xh,yo,sw,cs")\n')
    launcher = tmp_path / "run_train.sh"
    launcher.write_text("#!/usr/bin/env bash\n"
                       "REPLAY=${UPB_REPLAY_MANIFEST:-$UPB_STAGE/data/r9pool7s/train.jsonl}\n")
    return replay, donor, acq, launcher


def _train_entry(tmp_path, replay, donor, extra_args="", extra_fields=None):
    e = {"id": "SA-E1-TRAIN", "status": "PENDING", "gpu_h": 0.6,
         "command": (f"UPB_REPLAY_MANIFEST={replay} UPB_DONOR_MANIFEST={donor} "
                     f"UPB_DONOR_LANGUAGE=es bash $HOME/upb/experiments/nc1/run.sh train "
                     f"{{run_dir}}/results.json ARM1 $HOME/parent.pt --steps 500 {extra_args}")}
    if extra_fields:
        e.update(extra_fields)
    return e


def test_exposure_wiring_blocks_seq46_01_shape(tmp_path):
    replay, donor, acq, launcher = _exposure_fixtures(tmp_path)
    e = _train_entry(tmp_path, replay, donor)  # no --replay-languages: default excludes de
    ctx = {"acquire3": str(acq), "run_train_script": str(launcher)}
    rep = pf.preflight([e], home=str(tmp_path), exposure=ctx)
    assert not rep["ok"] and errs(rep, "exposure_contract"), rep
    # Same entry WITHOUT a context: preflight behaviour unchanged (additive only).
    rep2 = pf.preflight([e], home=str(tmp_path))
    assert not errs(rep2, "exposure_contract"), rep2


def _exposure_ctx(acq, launcher):
    return {"acquire3": str(acq), "run_train_script": str(launcher),
            "expected_run_train_sha256": hashlib.sha256(Path(launcher).read_bytes()).hexdigest()}


def test_exposure_wiring_passes_corrected_and_declared(tmp_path):
    replay, donor, acq, launcher = _exposure_fixtures(tmp_path)
    ctx = _exposure_ctx(acq, launcher)
    ok = _train_entry(tmp_path, replay, donor, "--replay-languages en,it,hi,xh,yo,sw,cs,de")
    rep = pf.preflight([ok], home=str(tmp_path), exposure=ctx)
    assert rep["ok"], rep["errors"]
    declared = _train_entry(tmp_path, replay, donor,
                            extra_fields={"exposure_allow_excluded_languages": ["de"]})
    rep2 = pf.preflight([declared], home=str(tmp_path), exposure=ctx)
    assert rep2["ok"], rep2["errors"]
    assert any(w["check"] == "exposure_contract" for w in rep2["warnings"]), rep2["warnings"]


def test_exposure_wiring_unresolved_entry_fails_closed(tmp_path):
    # Review probe W-UNKNOWN: standalone FAILs (UNKNOWNs), preflight must too.
    replay, donor, acq, launcher = _exposure_fixtures(tmp_path)
    e = {"id": "SA-E1-TRAIN", "status": "PENDING", "gpu_h": 0.6,
         "command": (f"UPB_DONOR_MANIFEST={donor} UPB_DONOR_LANGUAGE=es "
                     "bash $HOME/upb/experiments/nc1/run.sh train {run_dir}/results.json "
                     "ARM1 $HOME/parent.pt --steps 500 --replay-languages en,de")}
    rep = pf.preflight([e], home=str(tmp_path), exposure=_exposure_ctx(acq, launcher))
    assert not rep["ok"], rep
    dets = [x["detail"] for x in errs(rep, "exposure_contract")]
    assert any("replay_manifest_exists" in d and "UNKNOWN" in d for d in dets), dets


def test_exposure_wiring_warn_surfaces_as_error(tmp_path):
    # trainer_default_resolved=WARN (entry flag present, default unparseable)
    # must surface as an error when a context was supplied, not vanish.
    replay, donor, acq, launcher = _exposure_fixtures(tmp_path)
    acq.write_text("# no replay-languages default here\n")
    e = _train_entry(tmp_path, replay, donor, "--replay-languages en,de")
    rep = pf.preflight([e], home=str(tmp_path), exposure=_exposure_ctx(acq, launcher))
    assert not rep["ok"], rep
    dets = [x["detail"] for x in errs(rep, "exposure_contract")]
    assert any("trainer_default_resolved" in d and "WARN" in d for d in dets), dets


def test_exposure_wiring_empty_context_fails(tmp_path):
    replay, donor, acq, launcher = _exposure_fixtures(tmp_path)
    e = _train_entry(tmp_path, replay, donor, "--replay-languages en,de")
    rep = pf.preflight([e], home=str(tmp_path), exposure={})
    assert not rep["ok"], rep
    assert any("empty" in x["detail"] for x in errs(rep, "exposure_contract")), rep["errors"]


def test_no_context_train_entry_warns_exposure_not_run(tmp_path):
    replay, donor, acq, launcher = _exposure_fixtures(tmp_path)
    e = _train_entry(tmp_path, replay, donor, "--replay-languages en,de")
    rep = pf.preflight([e], home=str(tmp_path))
    assert rep["ok"], rep["errors"]  # additive: no-context behaviour unchanged
    assert any(w["check"] == "exposure_contract" and "not run" in w["detail"]
               for w in rep["warnings"]), rep["warnings"]


def test_exposure_cli_stage_repeatable_scripts_and_hash(tmp_path):
    # pf CLI can now supply --stage (launcher defaults) and repeat
    # --run-train-script / --expected-run-train-sha256.
    stage = tmp_path / "stage"
    replay = stage / "data" / "r9pool7s" / "train.jsonl"
    replay.parent.mkdir(parents=True)
    replay.write_text("\n".join(
        json.dumps({"language": lg, "duration": 1.0, "filename": f"{lg}{i}"})
        for lg in ("en", "de") for i in range(2)) + "\n")
    donor = stage / "run" / "kab1b" / "kab_train.jsonl"
    donor.parent.mkdir(parents=True)
    donor.write_text(json.dumps({"language": "kab", "duration": 1.0, "filename": "k0"}) + "\n")
    _, _, acq, launcher = _exposure_fixtures(tmp_path)
    launcher2 = tmp_path / "run_train2.sh"
    launcher2.write_text(launcher.read_text() + "# second deployed copy\n")
    e = {"id": "SA-E1-TRAIN", "status": "PENDING", "gpu_h": 0.6,
         "command": ("bash $HOME/upb/experiments/nc1/run.sh train {run_dir}/results.json "
                     "ARM1 $HOME/parent.pt --steps 500 --replay-languages en,de")}
    entries = tmp_path / "entries.json"
    entries.write_text(json.dumps([e]))
    sha1 = hashlib.sha256(launcher.read_bytes()).hexdigest()
    sha2 = hashlib.sha256(launcher2.read_bytes()).hexdigest()
    rc = pf.main([str(entries), "--home", str(tmp_path), "--acquire3", str(acq),
                  "--stage", str(stage),
                  "--run-train-script", str(launcher),
                  "--run-train-script", str(launcher2),
                  "--expected-run-train-sha256", sha1,
                  "--expected-run-train-sha256", f"{launcher2}={sha2}"])
    assert rc == 0
    # Without --stage the same entry is unresolvable and must fail closed.
    rc2 = pf.main([str(entries), "--home", str(tmp_path), "--acquire3", str(acq),
                   "--run-train-script", str(launcher),
                   "--expected-run-train-sha256", sha1])
    assert rc2 == 1
