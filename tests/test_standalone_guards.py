"""Fail-closed guards of the standalone launchers (standalone/guards.sh, standalone/budget.py): pure checks, no GPU.
Each case is a way a training could have started without what the rules require (ledger D12-07, D12-11, D12-12)."""
import calendar
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def load_budget():
    spec = importlib.util.spec_from_file_location("sa_budget", os.path.join(ROOT, "standalone", "budget.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_case_a_standalone_entry_the_budget_guard_would_not_count_is_refused():
    b = load_budget()
    b.uncounted([{"id": "SA-nc1-A-TRAIN"}, {"id": "SA-x"}], "queue")                 # counted ids: accepted
    for bad in ([{"id": "R10-arm"}], [{"id": "nc1-A-TRAIN"}], [{"name": "no id"}], ["not an entry"], [{"id": "SA-ok"}, {"id": "mytest"}]):
        with pytest.raises(SystemExit, match="would not be counted"):
            b.uncounted(bad, "queue")


def world(tmp_path, trainer=b"print('trainer r6')\n", listed=None, stage="R6P", stage_rev="r6", age_s=60, status="COMPLETE", checked=True, tamper_ledger=False):
    """A checkout with one trainer file, a campaign root with the pinned source list, a ledger and a gate result."""
    repo, r9 = tmp_path / "repo", tmp_path / "r9"
    (repo / "upbn").mkdir(parents=True); (r9 / "audit").mkdir(parents=True); (r9 / "v6").mkdir(); (r9 / "v5").mkdir()
    (repo / "upbn" / "acquire3.py").write_bytes(trainer)
    h = hashlib.sha256(listed if listed is not None else trainer).hexdigest()
    (r9 / "v6" / "SOURCES.sha256").write_text(f"{h}  upbn/acquire3.py\n{'0' * 64}  run_acq3_train.sh\n")
    (r9 / "v5" / "SOURCES.sha256").write_text(f"{hashlib.sha256(b'revision 5').hexdigest()}  upbn/acquire3.py\n")
    ledger = r9 / "audit" / "AUDIT_LEDGER.json"
    ledger.write_text(json.dumps({"stages": ["NC1", "R6P"], "stage_revision": {"NC1": "r5", "R6P": "r6"},
                                  "revisions": {"r5": {"sources_file": "v5/SOURCES.sha256"}, "r6": {"sources_file": "v6/SOURCES.sha256"}},
                                  "final_revision": {"sources_file": "v5/SOURCES.sha256"}}))
    sha = hashlib.sha256(ledger.read_bytes()).hexdigest()
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"status": status, "evidence_checked": checked, "ledger_sha256": sha, "stage": stage,
                                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_s))}))
    if tamper_ledger:
        ledger.write_text(ledger.read_text() + " ")
    return repo, ledger, gate


def run_gate(tmp_path, steps, repo=None, ledger=None, gate=None, want="R6P", extra_env=None):
    env = {**os.environ, "UPB_PY": sys.executable, "UPB_REPO": str(repo or tmp_path), "UPB_GATE_RESULT": str(gate or ""), "UPB_LEDGER": str(ledger or ""),
           "UPB_GATE_STAGE": want, **(extra_env or {})}
    d = tmp_path / f"guards_{time.time_ns()}"
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_gate "{d}" "{steps}"'], env=env, capture_output=True, text=True)
    return r.returncode, r.stderr, (d / "gate.txt").read_text() if (d / "gate.txt").exists() else ""


def test_a_bounded_smoke_needs_no_gate_and_a_training_without_one_is_refused(tmp_path):
    rc, _, txt = run_gate(tmp_path, 6)
    assert rc == 0 and "bounded smoke" in txt
    rc, err, txt = run_gate(tmp_path, 1000)
    assert rc != 0 and "needs a passing ledger gate" in err and not txt


def test_a_valid_gate_of_the_checkouts_revision_is_accepted(tmp_path):
    repo, ledger, gate = world(tmp_path)
    rc, err, txt = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc == 0, err
    assert "stage R6P, trainer revision r6" in txt


@pytest.mark.parametrize("kw,why", [
    ({"stage": "NC1"}, "asks for stage R6P"),                       # a gate of ANOTHER stage, whatever its revision
    ({"listed": b"other bytes"}, "is not revision r6"),             # the checkout's trainer differs from the pinned list
    ({"age_s": 90000}, "gate result refused"),                      # older than 24 hours
    ({"age_s": -3600}, "gate result refused"),                      # dated in the future
    ({"status": "BLOCKED"}, "gate result refused"),
    ({"checked": False}, "gate result refused"),                    # a gate computed without reading its evidence
    ({"tamper_ledger": True}, "gate result refused"),               # the installed ledger is not the one the gate was made from
    ({"stage": "UNKNOWN"}, "not in the ledger")])
def test_case_gate_bypasses_are_refused(tmp_path, kw, why):
    repo, ledger, gate = world(tmp_path, **kw)
    rc, err, txt = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc != 0 and why in err and not txt


def test_a_gate_file_that_is_not_json_or_is_missing_is_refused(tmp_path):
    repo, ledger, gate = world(tmp_path)
    gate.write_text("{not json")
    assert run_gate(tmp_path, 1000, repo, ledger, gate)[0] != 0
    assert run_gate(tmp_path, 1000, repo, ledger, tmp_path / "absent.json")[0] != 0
    assert calendar.timegm(time.gmtime()) > 0


def run_donor(tmp_path, manifest, receipt, dev="", lang=""):
    env = {**os.environ, "UPB_PY": sys.executable}
    d = tmp_path / f"g_{time.time_ns()}"
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_donor "{manifest}" "{receipt}" "{d}" "{dev}" "{lang}"'], env=env, capture_output=True, text=True)
    return r.returncode, r.stderr


def test_case_new_speech_without_a_licence_receipt_is_refused(tmp_path):
    """Supervised track: no donor set other than the default enters a training without a record that names the
    manifest by hash and states its source and licence."""
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    sha = hashlib.sha256(man.read_bytes()).hexdigest()
    good = {"manifest_sha256": sha, "source": "Multilingual LibriSpeech, French", "licence": "CC BY 4.0", "licence_status": "RECORDED"}
    rec = tmp_path / "receipt.json"; rec.write_text(json.dumps(good))
    assert run_donor(tmp_path, man, rec)[0] == 0
    for change, why in (({"manifest_sha256": "0" * 64}, "another file"), ({"licence": ""}, "licence"), ({"source": None}, "source"),
                        ({"licence_status": "TO CONFIRM"}, "licence_status")):
        rec.write_text(json.dumps({**good, **change}))
        rc, err = run_donor(tmp_path, man, rec)
        assert rc != 0 and why in err
    assert run_donor(tmp_path, man, tmp_path / "absent.json")[0] != 0 and run_donor(tmp_path, man, "")[0] != 0
    man.write_text('{"filename": "fr__y"}\n')                                 # the manifest changed after the receipt was written
    rec.write_text(json.dumps(good))
    assert run_donor(tmp_path, man, rec)[0] != 0


# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
def test_case_a_gate_of_another_stage_is_refused_even_with_the_same_trainer(tmp_path):
    repo, ledger, gate = world(tmp_path)                       # a valid R6P gate
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate, want="NC1")
    assert rc != 0 and "asks for stage NC1" in err
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate, want="")
    assert rc != 0 and "must name its stage" in err


def test_case_step_counts_that_bash_and_the_trainer_read_differently_are_refused(tmp_path):
    """012 is ten in shell arithmetic and twelve for the trainer; an empty or non-numeric value was zero."""
    for bad in ("012", "008", "", "foo", "1e3", "-5", "0", "9223372036854775808", "18446744073709551616", "1000000000"):
        rc, err, txt = run_gate(tmp_path, bad)                 # the two huge ones overflow shell arithmetic to a negative number
        assert rc != 0 and "not a plain positive integer" in err and not txt, bad
    rc, _, txt = run_gate(tmp_path, 1000, extra_env={"UPB_SMOKE_MAX_STEPS": "100000"})      # the cap is not the caller's to raise
    assert rc != 0 and not txt
    assert run_gate(tmp_path, 10)[0] == 0 and run_gate(tmp_path, 11)[0] != 0


def test_case_a_trainer_file_unknown_to_the_pinned_list_is_refused(tmp_path):
    repo, ledger, gate = world(tmp_path)
    (repo / "upbn" / "extra_objective.py").write_text("x = 1\n")
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc != 0 and "extra_objective.py" in err
    (repo / "upbn" / "extra_objective.py").unlink()
    (repo / "upbn" / "sub").mkdir(); (repo / "upbn" / "sub" / "loss.py").write_text("x = 1\n")      # a sub-package counts too
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc != 0 and "upbn/sub/loss.py" in err


def test_replay_manifest_override_env_is_honoured_and_fail_closed(tmp_path):
    """UPB_REPLAY_MANIFEST override (SEQREP arm): missing override file must refuse (rc4)
    BEFORE the trainer starts; a present one is accepted; the default path is unchanged."""
    src = open(os.path.join(ROOT, "standalone", "run_train.sh")).read()
    assert 'REPLAY=${UPB_REPLAY_MANIFEST:-$UPB_STAGE/data/r9pool7s/train.jsonl}' in src
    assert 'test -s "$REPLAY"' in src
    snippet = 'REPLAY=${UPB_REPLAY_MANIFEST:-$UPB_STAGE/data/r9pool7s/train.jsonl}; test -s "$REPLAY" || exit 4'
    good = tmp_path / "replay.jsonl"; good.write_text("{}\n")
    base = {k: v for k, v in os.environ.items() if not k.startswith("UPB_")}
    r = subprocess.run(["bash", "-c", snippet], env={**base, "UPB_REPLAY_MANIFEST": str(good)}, capture_output=True, text=True)
    assert r.returncode == 0
    r = subprocess.run(["bash", "-c", snippet], env={**base, "UPB_REPLAY_MANIFEST": str(tmp_path / "nope.jsonl")}, capture_output=True, text=True)
    assert r.returncode == 4
    r = subprocess.run(["bash", "-c", snippet], env={**base, "UPB_STAGE": str(tmp_path / "nostage")}, capture_output=True, text=True)
    assert r.returncode == 4  # default path missing -> still fail-closed


def run_args(*args):
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_args "$@"', "x", *args], capture_output=True, text=True)
    return r.returncode, r.stderr


def test_case_options_the_launcher_sets_cannot_be_overridden_or_abbreviated():
    assert run_args("--scope", "joint", "--steps", "1000", "--parent-weights", "ema", "--stop-at", "3", "--seed", "1")[0] == 0
    for bad in (["--donor-manifest", "/x.jsonl"], ["--donor-manifest=/x.jsonl"], ["--out", "/elsewhere"], ["--o=/elsewhere"], ["--replay-manifest", "/r"],
                ["--parent", "/p.pt"], ["--paren", "/p.pt"], ["--donor-lang", "de"], ["--step", "1000"], ["--ste=1000"], ["--model-dir", "/m"]):
        rc, err = run_args("--scope", "joint", *bad)
        assert rc != 0 and "refused" in err, bad


# --- follow-up review of 2026-12-13 ---------------------------------------------------------------------------------
def test_case_the_receipt_covers_the_development_manifest_and_the_language(tmp_path):
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"filename": "fr__d"}\n')
    other = tmp_path / "other_dev.jsonl"; other.write_text('{"filename": "unlicensed"}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = tmp_path / "receipt.json"
    rec.write_text(json.dumps({"manifest_sha256": sha(man), "dev_manifest_sha256": sha(dev), "language": "fr", "source": "S", "licence": "CC BY 4.0", "licence_status": "RECORDED"}))
    assert run_donor(tmp_path, man, rec, dev, "fr")[0] == 0
    rc, err = run_donor(tmp_path, man, rec, other, "fr")
    assert rc != 0 and "dev_manifest_sha256" in err
    rc, err = run_donor(tmp_path, man, rec, dev, "xx")
    assert rc != 0 and "language" in err


def launcher(tmp_path, *args, env=None):
    """run_train.sh itself, with a configuration that points nowhere real: every case here must be refused BEFORE the
    trainer could start, so nothing heavy is ever executed."""
    cfg_root = tmp_path / "checkout"
    if not cfg_root.exists():
        (cfg_root / "standalone").mkdir(parents=True); (cfg_root / "config").mkdir()
        for f in ("run_train.sh", "guards.sh", "env.sh"):
            (cfg_root / "standalone" / f).write_text(open(os.path.join(ROOT, "standalone", f)).read())
        rt = tmp_path / "rt"; (rt / "run" / "kab1b").mkdir(parents=True)
        (rt / "run" / "kab1b" / "kab_train.jsonl").write_text('{"filename": "kab__t"}\n'); (rt / "run" / "kab1b" / "kab_eval.jsonl").write_text('{"filename": "kab__e"}\n')
        (cfg_root / "standalone" / "receipts").mkdir()                        # the default donor set's receipt, for THESE two files
        (cfg_root / "standalone" / "receipts" / "kab_default.json").write_text(json.dumps({
            "manifest_sha256": hashlib.sha256((rt / "run" / "kab1b" / "kab_train.jsonl").read_bytes()).hexdigest(),
            "dev_manifest_sha256": hashlib.sha256((rt / "run" / "kab1b" / "kab_eval.jsonl").read_bytes()).hexdigest(),
            "language": "kab", "source": "S", "licence": "CC0-1.0", "licence_status": "RECORDED"}))
        (cfg_root / "config" / "local.env").write_text("\n".join(f"{k}={v}" for k, v in {
            "UPB_PY": sys.executable, "UPB_RUNTIME": rt, "UPB_FOUNDATION": rt, "UPB_HF_HOME": rt, "UPB_POCKET_ROOT": rt, "UPB_PHONEME_ROOT": rt,
            "UPB_STAGE": rt, "UPB_STIT_HISTORICAL": rt, "UPB_MIN_FREE_GB": 0}.items()) + "\n")
    parent = tmp_path / "parent.pt"; parent.write_bytes(b"x")
    e = {k: v for k, v in os.environ.items() if not k.startswith("UPB_")}
    r = subprocess.run(["bash", str(cfg_root / "standalone" / "run_train.sh"), str(tmp_path / "run"), str(parent), *args], env={**e, **(env or {})}, capture_output=True, text=True)
    return r.returncode, r.stderr


def test_case_the_launcher_itself_refuses_overrides_overflow_and_partial_donor_settings(tmp_path):
    """The guard functions are tested above; this runs run_train.sh, so removing a guard CALL from the launcher fails here."""
    rc, err = launcher(tmp_path, "--scope", "joint", "--donor-manifest", "/unlicensed.jsonl")
    assert rc == 4 and "set by the launcher" in err
    rc, err = launcher(tmp_path, "--steps", "9223372036854775808", "--stop-at", "1000")
    assert rc == 4 and "not a plain positive integer" in err
    rc, err = launcher(tmp_path, "--step", "1000")
    assert rc == 4 and "abbreviates --steps" in err
    rc, err = launcher(tmp_path, "--steps", "1000")                                         # a real training without any gate
    assert rc == 4 and ("must name its stage" in err or "needs a passing ledger gate" in err)
    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05", "UPB_DONOR_LANGUAGE": "de"})    # a language alone
    assert rc == 4 and "go together" in err
    done = tmp_path / "run" / "train"; done.mkdir(parents=True); (done / "results.json").write_text("{}")
    before = sorted(os.listdir(tmp_path / "run"))
    rc, err = launcher(tmp_path, "--steps", "6")
    assert rc == 6 and "finished or stopped run" in err and sorted(os.listdir(tmp_path / "run")) == before      # nothing written into a finished run


# --- third independent review of 2026-12-13 -------------------------------------------------------------------------
def test_case_the_language_of_the_receipt_is_checked_without_a_development_manifest(tmp_path):
    """The language check was nested under the development-manifest check: a call without one skipped it."""
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    rec = tmp_path / "receipt.json"
    rec.write_text(json.dumps({"manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(), "language": "fr", "source": "S", "licence": "CC BY 4.0", "licence_status": "VERIFIED"}))
    assert run_donor(tmp_path, man, rec, "", "fr")[0] == 0                                    # VERIFIED is an accepted status too
    rc, err = run_donor(tmp_path, man, rec, "", "xx")
    assert rc != 0 and "language" in err
    rc, err = run_donor(tmp_path, man, rec, tmp_path / "absent_dev.jsonl", "fr")              # a development manifest that is not there
    assert rc != 0 and "dev manifest not readable" in err and "Traceback" not in err


def test_case_the_donor_record_names_what_was_checked(tmp_path):
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"filename": "fr__d"}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = tmp_path / "receipt.json"
    rec.write_text(json.dumps({"manifest_sha256": sha(man), "dev_manifest_sha256": sha(dev), "language": "fr", "source": "S", "licence": "CC BY 4.0", "licence_status": "RECORDED"}))
    d = tmp_path / "records"
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_donor "{man}" "{rec}" "{d}" "{dev}" fr'], env={**os.environ, "UPB_PY": sys.executable}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    (out,) = list(d.iterdir())
    text = out.read_text()
    assert sha(man) in text and sha(dev) in text and "language fr" in text and "CC BY 4.0" in text


def test_case_the_launcher_calls_the_donor_guard_before_gate_and_budget_and_reads_steps_with_an_equals_sign(tmp_path):
    """Mutations the earlier tests let live: removing the donor guard call, the budget guard call, or the
    `--steps=N` form from run_train.sh."""
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"filename": "fr__d"}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = tmp_path / "receipt.json"
    donor = {"UPB_DONOR_MANIFEST": str(man), "UPB_DONOR_DEV_MANIFEST": str(dev), "UPB_DONOR_LANGUAGE": "fr"}
    rc, err = launcher(tmp_path, "--steps", "6", env={**donor, "UPB_STAGE_ESTIMATE_H": "0.05"})                   # no receipt variable at all
    assert rc == 4 and "go together" in err
    rec.write_text(json.dumps({"manifest_sha256": sha(man), "dev_manifest_sha256": sha(dev), "language": "de", "source": "S", "licence": "CC BY 4.0", "licence_status": "RECORDED"}))
    rc, err = launcher(tmp_path, "--steps", "6", env={**donor, "UPB_DONOR_RECEIPT": str(rec), "UPB_STAGE_ESTIMATE_H": "0.05"})
    assert rc == 4 and "no valid receipt" in err and "language" in err                                          # a smoke: only the donor guard can refuse it
    guards = tmp_path / "run" / "guards"
    assert not guards.exists() or not [f for f in os.listdir(guards) if f.startswith(("gate", "budget"))]       # refused before gate and budget wrote anything
    rc, err = launcher(tmp_path, "--steps", "6", "--steps=1000")                                             # the LAST one counts, as for the trainer: without the equals form this would pass as a smoke
    assert "UPB_STAGE_ESTIMATE_H" not in err
    rc, err = launcher(tmp_path, "--steps=1000")                                                                 # the equals form is a real training too
    assert rc == 4 and ("must name its stage" in err or "needs a passing ledger gate" in err)
    if subprocess.run(["df", "--output=avail", "-BG", "/"], capture_output=True).returncode == 0:               # the free-space check before it needs GNU df (the workers have it)
        rc, err = launcher(tmp_path, "--steps", "6")                                                             # a smoke with no stage estimate: the budget guard refuses
        assert rc == 4 and "UPB_STAGE_ESTIMATE_H is not set" in err


def test_case_every_option_the_launcher_sets_is_forbidden_to_the_caller(tmp_path):
    for opt in ("--pocket-root", "--donor-dev-manifest", "--replay-dev-manifest"):
        rc, err = launcher(tmp_path, "--steps", "6", opt, "/elsewhere")
        assert rc == 4 and "set by the launcher" in err, opt


# --- independent adversarial review of 2026-12-13 (U-23, U-25) ---------------------------------------------------------
def test_case_the_default_donor_set_is_verified_against_its_receipt_too(tmp_path):
    """The default (Kabyle) path copied a record without a manifest hash and checked nothing."""
    rc, err = launcher(tmp_path, "--steps", "1000")                           # baseline: the default set passes its receipt, the gate refuses
    assert rc == 4 and "no valid receipt" not in err and ("must name its stage" in err or "needs a passing ledger gate" in err)
    (tmp_path / "rt" / "run" / "kab1b" / "kab_train.jsonl").write_text('{"filename": "kab__changed"}\n')
    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05"})
    assert rc == 4 and "no valid receipt" in err and "another file" in err
    (tmp_path / "rt" / "run" / "kab1b" / "kab_train.jsonl").write_text('{"filename": "kab__t"}\n')
    (tmp_path / "rt" / "run" / "kab1b" / "kab_eval.jsonl").write_text('{"filename": "kab__other_dev"}\n')
    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05"})
    assert rc == 4 and "dev_manifest_sha256" in err


def test_the_repository_receipt_of_the_default_donor_set_has_the_full_schema():
    r = json.load(open(os.path.join(ROOT, "standalone", "receipts", "kab_default.json"), encoding="utf-8"))
    for k in ("manifest_sha256", "dev_manifest_sha256"):
        assert len(r[k]) == 64 and set(r[k]) <= set("0123456789abcdef")
    assert r["language"] == "kab" and r["licence_status"] in ("RECORDED", "VERIFIED") and r["source"].strip() and r["licence"].strip()


def test_case_abbreviations_of_options_the_launcher_reads_are_refused(tmp_path):
    """argparse accepts --save for --save-every and --resu for --resume; the launcher read only the full spellings."""
    for args, full in ((("--save", "7"), "--save-every"), (("--save-e=7",), "--save-every"), (("--resu", "c.pt"), "--resume"), (("--res=c.pt",), "--resume"), (("--ste", "5"), "--steps")):
        rc, err = launcher(tmp_path, "--steps", "6", *args)
        assert rc == 4 and f"abbreviates {full}" in err, (args, err)
    rc, err = launcher(tmp_path, "--steps", "6", "--save-every", "3", env={"UPB_STAGE_ESTIMATE_H": "0.05"})   # the full spelling is not refused by this guard
    assert "abbreviates" not in err


# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
def test_case_the_default_receipt_must_be_for_kabyle_and_is_the_record_copied_into_the_run(tmp_path):
    rc, err = launcher(tmp_path, "--steps", "1000")                           # builds the fixture
    rec = tmp_path / "checkout" / "standalone" / "receipts" / "kab_default.json"
    good = json.loads(rec.read_text())
    rec.write_text(json.dumps({**good, "language": "ar"}))
    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05"})
    assert rc == 4 and "language" in err
    rec.write_text(json.dumps(good))
    rc, err = launcher(tmp_path, "--steps", "6", "--resume=")
    assert rc == 4 and "has no checkpoint" in err
    src = open(os.path.join(ROOT, "standalone", "run_train.sh")).read()       # the copied record is the verified receipt, not the legacy one
    assert 'cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/standalone/receipts/kab_default.json}" "$RUN/DONOR_RECEIPT.json"' in src


def test_case_resume_needs_a_checkpoint_and_a_real_resume_passes_the_finished_run_check(tmp_path):
    rc, err = launcher(tmp_path, "--steps", "6", "--resume")                  # nothing after it
    assert rc == 4 and "has no checkpoint" in err
    done = tmp_path / "run" / "train"; done.mkdir(parents=True); (done / "results.json").write_text("{}")
    rc, err = launcher(tmp_path, "--steps", "6")
    assert rc == 6                                                           # a finished run is not restarted ...
    rc, err = launcher(tmp_path, "--steps", "6", "--resume", "c.pt")
    assert rc != 6 and "finished or stopped run" not in err and "abbreviates" not in err    # ... but it may be resumed (later guards decide)
