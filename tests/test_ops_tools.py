"""Pure-Python checks of the small gate / readout tools touched by the R3 audit (ledger ids in each test name's
comment): wait_files.sh (NA-D04, NQ-F28), qretry.py (NA-D11), split_table.py (NQ-F05, NQ-F18, NQ-F25, OWN-09, OWN-10)
and the one-off rewire helper (NQ-F11)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "experiments" / "r9" / "v3"


def sh(*args):
    return subprocess.run(["bash", str(V3 / "wait_files.sh"), *map(str, args)], capture_output=True, text=True).returncode


def test_wait_files_passes_only_on_a_passing_status(tmp_path):                      # NA-D04, NQ-F28
    for name, body in (("ok", '{"status": "COMPLETE"}'), ("failed", '{"status": "SCORING_FAILED"}'), ("torn", '{"status":'),
                       ("nostatus", '{"x": 1}'), ("empty", "")):
        (tmp_path / f"{name}.json").write_text(body)
    assert sh(2, tmp_path / "ok.json") == 0
    assert sh(2, tmp_path / "failed.json") == 8                                     # a failed gate ends the wait at once
    assert sh(2, tmp_path / "ok.json", tmp_path / "failed.json") == 8
    for missing in ("torn", "nostatus", "empty", "absent"):
        assert sh(1, tmp_path / "ok.json", tmp_path / f"{missing}.json") == 7, missing   # never "present"
    assert sh(2) == 2                                                               # an empty list is not a pass


def qretry(queue, *ids):
    return subprocess.run([sys.executable, str(ROOT / "experiments" / "r9" / "qretry.py"), str(queue), "test", *ids], capture_output=True, text=True)


def test_qretry_never_releases_a_hold_and_returns_gated_entries_behind_their_gate(tmp_path):    # NA-D11
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "HELD", "status": "HELD", "held_reason": "AUDIT"},
                             {"id": "GATED", "status": "FAILED", "gate": "released_by_gate:SERIAL", "run_id": "r", "blocked_reason": "x", "blocked_origin": "dependency"},
                             {"id": "PLAIN", "status": "FAILED", "run_id": "r", "taxonomy": "TECHNICAL_FAILURE"}]))
    assert qretry(q, "HELD").returncode != 0
    assert json.loads(q.read_text())[0] == {"id": "HELD", "status": "HELD", "held_reason": "AUDIT"}
    assert qretry(q, "GATED", "PLAIN").returncode == 0
    e = {x["id"]: x for x in json.loads(q.read_text())}
    assert e["GATED"]["status"] == "HELD" and e["GATED"]["held_reason"] == "SERIAL" and "gate" not in e["GATED"]
    assert "blocked_reason" not in e["GATED"] and "blocked_origin" not in e["GATED"] and len(e["GATED"]["history"]) == 1
    assert e["PLAIN"]["status"] == "PENDING" and "taxonomy" not in e["PLAIN"] and e["PLAIN"]["history"][0]["status"] == "FAILED"


def test_rewire_helper_refuses_to_run(tmp_path):                                    # NQ-F11
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "r9" / "ops" / "rewire_smoke_hybrid2_20261210.py"), str(tmp_path / "q.json")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "must not be run" in r.stderr and not list(tmp_path.iterdir())


spec = importlib.util.spec_from_file_location("split_table", V3 / "split_table.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def write_eval(d, tokens, frames=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "kab_tokens.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tokens), encoding="utf-8")
    if frames is not None:
        (d / "kab").mkdir(exist_ok=True)
        (d / "kab" / "results.json").write_text(json.dumps({"records": [{"filename": f, "seed": 1, "condition": "c", "frames": n} for f, n in frames]}))


def test_split_halves_are_both_populated_and_disjoint():                            # OWN-09
    names = [f"common_voice_kab_{i}" for i in range(400)]
    halves = [st.half(n) for n in names]
    assert 120 < halves.count("SELECT") < 280 and set(halves) == {"SELECT", "REPORT"}
    assert all(st.half(n) == h for n, h in zip(names, halves))                      # deterministic


def test_split_table_reads_both_token_schemas_and_skips_unscored_legacy_tokens(tmp_path):    # NQ-F05, OWN-10
    legacy = [{"role": "upb", "filename": "a", "pair": "q|k", "member": "marked", "judged_marked": True, "flags": "present"},
              {"role": "upb", "filename": "a", "pair": "q|k", "member": "marked", "judged_marked": None, "flags": "present"},
              {"role": "upb", "filename": "a", "pair": "q|k", "member": "marked", "judged_marked": True, "flags": "absent"},
              {"role": "upb", "filename": "a", "pair": "q|k", "member": "plain", "judged_marked": False, "flags": "present"},
              {"role": "upb", "filename": "a", "pair": "ðˤ|ð", "member": "marked", "judged_marked": True, "flags": "present"}]
    current = [{"rec": "token", "role": "reference", "filename": "a", "sym": "q", "status": "ok", "scores": {"q|k": 1.0}},
               {"rec": "token", "role": "upb", "filename": "a", "sym": "q", "status": "ok", "scores": {"q|k": 1.0}},
               {"rec": "token", "role": "upb", "filename": "a", "sym": "q", "status": "flagged_not_scored", "scores": {"q|k": 1.0}},
               {"rec": "token", "role": "upb", "filename": "a", "sym": "k", "status": "ok", "scores": {"q|k": -1.0}},
               {"rec": "token", "role": "upb", "filename": "a", "sym": "ðˤ", "status": "ok", "scores": {"ðˤ|ð": 2.0}}]
    for name, rows in (("legacy", legacy), ("current", current)):
        write_eval(tmp_path / name, rows)
        k = st.kab(str(tmp_path / name), "ALL")
        assert k["q|k"]["n"] == (1, 1) and k["q|k"]["recall"] == 1.0 and k["q|k"]["fa"] == 0.0, name
        assert k["ðˤ|ð"]["n"] == (1, 0), name
    assert "ðˤ|ð" in st.CONTRASTS                                                    # NQ-F25: the held-out contrast is printed
    assert st.kab(str(tmp_path / "absent"), "ALL") == {} and st.preserve(str(tmp_path / "absent"), "ALL")["mean"] is None


def test_same_contract_check_does_not_count_missing_frame_counts_as_identical(tmp_path):    # NQ-F18
    write_eval(tmp_path / "a", [], frames=[("x", 10), ("y", None), ("z", 7)])
    write_eval(tmp_path / "b", [], frames=[("x", 10), ("y", None), ("z", 8)])
    fa, fb = st.frames(str(tmp_path / "a")), st.frames(str(tmp_path / "b"))
    keys = set(fa["kab"]) & set(fb["kab"])
    same = sum(fa["kab"][k] is not None and fa["kab"][k] == fb["kab"][k] for k in keys)
    assert same == 1 and len(keys) == 3


def test_qrelease_releases_only_against_a_passing_gate_for_this_ledger(tmp_path):    # OWN-07
    import hashlib
    q, gate, ledger = tmp_path / "q.json", tmp_path / "gate.json", tmp_path / "ledger.json"
    ledger.write_text('{"findings": []}')
    sha = hashlib.sha256(ledger.read_bytes()).hexdigest()
    hold = "LEDGER: release only through the audit-ledger gate (R10_RELEASE)"
    pre = "python3 /r/v3/audit_ledger.py gate /r/audit/L.json R10_RELEASE /r/out.json --evidence-root /r"
    entries = [{"id": "R10-A", "status": "HELD", "held_reason": hold, "command": "bash /r/v3/run_acq3_train.sh A p", "preflight": pre},
               {"id": "OTHER", "status": "HELD", "held_reason": "SERIAL"},
               {"id": "OTHER-STAGE", "status": "HELD", "held_reason": hold.replace("R10_RELEASE", "C1"), "command": "x", "preflight": ""},
               {"id": "LOOSE", "status": "HELD", "held_reason": "LEDGER: something else"},
               {"id": "NO-GATE", "status": "HELD", "held_reason": hold, "command": "bash /r/v3/run_acq3_train.sh B p", "preflight": "set -e"},
               {"id": "EVAL", "status": "HELD", "held_reason": hold, "command": "bash /r/acq/run_acq_eval.sh o c l", "preflight": "test -s c"}]
    q.write_text(json.dumps(entries))

    def release(*ids):
        return subprocess.run([sys.executable, str(ROOT / "experiments" / "r9" / "qrelease.py"), str(q), str(gate), "R10_RELEASE", str(ledger), "LEDGER", *ids],
                              capture_output=True, text=True).returncode

    for bad in ({"status": "FAILED", "stage": "R10_RELEASE", "evidence_checked": True, "ledger_sha256": sha, "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())},
                {"status": "COMPLETE", "stage": "C5", "evidence_checked": True, "ledger_sha256": sha},
                {"status": "COMPLETE", "stage": "R10_RELEASE", "evidence_checked": False, "ledger_sha256": sha},
                {"status": "COMPLETE", "stage": "R10_RELEASE", "evidence_checked": True, "ledger_sha256": "0" * 64}):
        gate.write_text(json.dumps(bad))
        assert release("R10-A") != 0 and json.loads(q.read_text()) == entries, bad
    gate.write_text(json.dumps({"status": "COMPLETE", "stage": "R10_RELEASE", "evidence_checked": True, "ledger_sha256": sha, "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())}))
    for other in ("OTHER", "OTHER-STAGE", "LOOSE", "NO-GATE"):                         # LO-08: holds this gate must not release
        assert release(other) != 0 and release("R10-A", other) != 0, other
    assert json.loads(q.read_text()) == entries
    assert release("R10-A", "EVAL") == 0                                              # an evaluation entry follows its training entry
    e = json.loads(q.read_text())
    assert e[0]["status"] == "PENDING" and "held_reason" not in e[0] and e[0]["releases"][0]["gate"]["stage"] == "R10_RELEASE"
    assert e[5]["status"] == "PENDING" and e[1:5] == entries[1:5]


def _eval_dir(d, n=4):                                                                # a complete miniature evaluation
    for sub in ("kab", "host", "kabvoice", "preserve"):
        (d / sub).mkdir(parents=True)
    recs = {"records": [{"filename": f"f{i}", "frames": 10 + i} for i in range(n)]}
    for rel in ("kab/results.json", "host/results.json", "kabvoice/results.json", "preserve/recognition_input.json"):
        (d / rel).write_text(json.dumps(recs))
    (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "scorer_rc": {"kab_probe": 0, "h1_host": 0, "h1_kabvoice": 0}}))
    # as the scorer writes it: one file record per generated file, then its token records
    (d / "kab_tokens.jsonl").write_text(json.dumps({"rec": "file", "role": "m", "filename": "f", "status": "ok"}) + "\n"
                                        + "".join(json.dumps({"rec": "token", "role": "m", "filename": "f", "j": j, "sym": "q", "status": "ok", "scores": {"q|k": 1.0}}) + "\n" for j in range(120))
                                        + "\n" + "".join(json.dumps({"rec": "token", "role": "reference", "filename": "f", "j": j, "sym": "q", "status": "ok", "scores": {"q|k": 2.0}}) + "\n" for j in range(120)))
    (d / "kab_probe.json").write_text(json.dumps({"cells": {"c": {}}}))
    sc = {"records": [{"text_id": f"t{i}", "targets": {"3": {"status": "ok", "scores": {"q|k": 1.0}}}} for i in range(n)]}
    (d / "h1_host_scores.json").write_text(json.dumps(sc)); (d / "h1_kabvoice_scores.json").write_text(json.dumps(sc))
    (d / "preserve" / "recognition.json").write_text(json.dumps({"items": [{"filename": f"f{i}", "ref": ["a"], "hyp": ["a"]} for i in range(n)]}))
    return d


def test_readout_check_accepts_a_complete_evaluation_and_names_every_kind_of_hole(tmp_path):    # NA-I12c
    spec = importlib.util.spec_from_file_location("readout_check", V3 / "readout_check.py")
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    sizes = dict(kab=4, host=4, kabvoice=4, preserve=4)
    assert rc.check_dir(str(_eval_dir(tmp_path / "ok")), sizes) == []
    d = _eval_dir(tmp_path / "text_rc")                                               # the real runner writes "0" as text
    (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "scorer_rc": {"kab_probe": "0", "h1_host": "0\n", "h1_kabvoice": "0"}}))
    assert rc.check_dir(str(d), sizes) == []
    (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "scorer_rc": {"kab_probe": "0", "h1_host": "1", "h1_kabvoice": "0"}}))
    assert rc.check_dir(str(d), sizes)
    breaks = {"empty readout": lambda d: (d / "h1_host_scores.json").write_text(""),
              "missing readout": lambda d: (d / "preserve" / "recognition.json").unlink(),
              "torn json": lambda d: (d / "kab_probe.json").write_text('{"cells": {'),
              "short panel": lambda d: (d / "kab" / "results.json").write_text(json.dumps({"records": [{"filename": "f", "frames": 3}]})),
              "no frames": lambda d: (d / "host" / "results.json").write_text(json.dumps({"records": [{"filename": f"f{i}"} for i in range(4)]})),
              "scorer failed": lambda d: (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "scorer_rc": {"kab_probe": 1}})),
              "not complete": lambda d: (d / "results.json").write_text(json.dumps({"status": "SCORING_FAILED", "scorer_rc": {"kab_probe": 0}})),
              "no scored tokens": lambda d: (d / "kab_tokens.jsonl").write_text(json.dumps({"rec": "token", "role": "m", "status": "flagged_not_scored"}) + "\n"),
              "unrecognised items": lambda d: (d / "preserve" / "recognition.json").write_text(json.dumps({"items": [{"ref": ["a"], "hyp": None}] * 4})),
              "no scored targets": lambda d: (d / "h1_kabvoice_scores.json").write_text(json.dumps({"records": [{"targets": {}}] * 4}))}
    for name, hole in breaks.items():
        d = _eval_dir(tmp_path / name.replace(" ", "_"))
        hole(d)
        assert rc.check_dir(str(d), sizes), name
    out = tmp_path / "out.json"
    ref = _eval_dir(tmp_path / "ref")
    assert rc.main([str(out), "--reference", str(ref), str(tmp_path / "ok"), "--sizes", "kab=4,host=4,kabvoice=4,preserve=4"]) == 0
    assert rc.main([str(out), "--reference", str(ref), str(tmp_path / "ok"), str(tmp_path / "torn_json"), "--sizes", "kab=4,host=4,kabvoice=4,preserve=4"]) == 4
    assert rc.main([str(out)]) == 4 and json.loads(out.read_text())["status"] == "FAILED"         # no directory is not a pass


def test_readout_check_identity_against_a_checked_reference(tmp_path):                # LO-03
    spec = importlib.util.spec_from_file_location("readout_check", V3 / "readout_check.py")
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    sz = "kab=4,host=4,kabvoice=4,preserve=4"
    ref, good, out = _eval_dir(tmp_path / "ref"), _eval_dir(tmp_path / "good"), tmp_path / "out.json"
    assert rc.main([str(out), str(good), "--sizes", sz]) == 4                         # without a reference: never COMPLETE
    assert json.loads(out.read_text())["status"] == "INCOMPLETE_NO_REFERENCE"
    assert rc.main([str(out), "--reference", str(ref), str(good), "--sizes", sz]) == 0
    # the fabricated evaluation of the operations review: right sizes, duplicated dummy records, tokens of nothing
    fake = _eval_dir(tmp_path / "fake")
    dup = {"records": [{"filename": "dummy", "frames": 5}] * 4}
    for rel in ("kab/results.json", "host/results.json", "kabvoice/results.json", "preserve/recognition_input.json"):
        (fake / rel).write_text(json.dumps(dup))
    (fake / "kab_tokens.jsonl").write_text("".join(json.dumps({"judged_marked": False}) + "\n" for _ in range(120)))
    (fake / "h1_host_scores.json").write_text(json.dumps({"records": [{"text_id": "x", "targets": {"1": {"status": "ok"}}}] * 4}))
    (fake / "preserve" / "recognition.json").write_text(json.dumps({"items": [{"ref": True, "hyp": []}] * 4}))
    assert rc.main([str(out), "--reference", str(ref), str(fake), "--sizes", sz]) == 4
    problems = " ".join(json.loads(out.read_text())["directories"][str(fake)])
    for part in ("kab panel", "host panel", "tokens", "host targets", "recognised items"):
        assert part in problems, part
    one = {"other panel": lambda d: (d / "kab" / "results.json").write_text(json.dumps({"records": [{"filename": f"g{i}", "frames": 9} for i in range(4)]})),
           "duplicate item": lambda d: (d / "host" / "results.json").write_text(json.dumps({"records": [{"filename": "f0", "frames": 9}] * 4})),
           "other tokens": lambda d: (d / "kab_tokens.jsonl").write_text("".join(json.dumps({"rec": "token", "role": "m", "filename": "zz", "sym": "q", "status": "ok", "scores": {"q|k": 1.0}}) + "\n" for _ in range(120))),
           "text scores": lambda d: (d / "kab_tokens.jsonl").write_text("".join(json.dumps({"rec": "token", "role": "m", "filename": "f", "sym": "q", "status": "ok", "scores": {"q|k": "high"}}) + "\n" for _ in range(120))),
           "other references": lambda d: (d / "preserve" / "recognition.json").write_text(json.dumps({"items": [{"filename": f"f{i}", "ref": ["b"], "hyp": ["a"]} for i in range(4)]})),
           "extra scorer": lambda d: (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "scorer_rc": {"kab_probe": 0, "h1_host": 0, "h1_kabvoice": 0, "x": 0}})),
           "missing scorer": lambda d: (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "scorer_rc": {"kab_probe": 0}})),
           "other targets": lambda d: (d / "h1_kabvoice_scores.json").write_text(json.dumps({"records": [{"text_id": f"t{i}", "targets": {"9": {"status": "ok", "scores": {"q|k": 1.0}}}} for i in range(4)]}))}
    for name, hole in one.items():
        d = _eval_dir(tmp_path / ("id_" + name.replace(" ", "_")))
        hole(d)
        assert rc.main([str(out), "--reference", str(ref), str(d), "--sizes", sz]) == 4, name
    # review of 2026-12-10, finding 7: the coverage of the table is built on token positions and on the real recordings
    tok = lambda role, j, status="ok", **kw: json.dumps({"rec": "token", "role": role, "filename": "f", "j": j, "sym": "q", "status": status, "scores": {"q|k": 1.0}, **kw}) + "\n"   # noqa: E731
    head = json.dumps({"rec": "file", "role": "m", "filename": "f", "status": "ok"}) + "\n"
    model, real = "".join(tok("m", j) for j in range(120)), "".join(tok("reference", j) for j in range(120))
    pos = {"no real recordings": head + model,
           "other real positions": head + model + "".join(tok("reference", j) for j in range(119)),
           "position scored twice": head + model + tok("m", 5) + real,
           "token without position": head + model + real + json.dumps({"rec": "token", "role": "reference", "filename": "f", "sym": "q", "status": "ok", "scores": {"q|k": 1.0}}) + "\n"}
    for name, text in pos.items():
        d = _eval_dir(tmp_path / ("pos_" + name.replace(" ", "_")))
        (d / "kab_tokens.jsonl").write_text(text)
        assert rc.main([str(out), "--reference", str(ref), str(d), "--sizes", sz]) == 4, name
        assert "tokens" in " ".join(json.loads(out.read_text())["directories"][str(d)]), name
    assert rc.main([str(out), "--reference", str(ref), str(good), "--sizes", sz]) == 0
    assert json.loads(out.read_text())["kab_tokens_scored"] == {str(good): {"model": 120, "real": 120}, str(ref): {"model": 120, "real": 120}}
    bad_ref = _eval_dir(tmp_path / "bad_ref"); (bad_ref / "kab_probe.json").write_text("{")
    assert rc.main([str(out), "--reference", str(bad_ref), str(good), "--sizes", sz]) == 4          # an unchecked reference proves nothing


def test_arm_commands_must_state_the_recipe_and_carry_pin_and_gate(tmp_path):         # NA-I13a
    spec = importlib.util.spec_from_file_location("check_arm_commands", V3 / "check_arm_commands.py")
    ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
    good = ("bash /r/v3/run_acq3_train.sh R3-A0-ANC /p.pt --scope joint --steps 1000 --save-every 500,1000 --max-donor-rows 3000 --max-replay-rows 3000 "
            "--parent-weights ema --flow-batch-multiplier 4 --seed 20261209 --donor-share 0 --batch-size 4 --anchor-z-weight 0.5")
    pre = "set -e; echo 'DIGEST  SOURCES.sha256' | sha256sum -c && python3 /r/v3/audit_ledger.py gate /r/audit/L.json C1 /r/audit/out.json --evidence-root /r"
    e = {"id": "R10g-X-TRAIN", "command": good, "preflight": pre}
    assert ac.problems_of(e, "C1", "DIGEST") == []
    assert ac.problems_of({"id": "R10g-X-EVAL", "command": "bash /r/acq/run_acq_eval.sh a b c", "preflight": ""}, "C1", "DIGEST") == []   # not a training entry
    for missing in ("--flow-batch-multiplier 4", "--parent-weights ema", "--scope joint", "--seed 20261209"):
        assert ac.problems_of({**e, "command": good.replace(" " + missing, "")}, "C1", "DIGEST"), missing
    assert ac.problems_of({**e, "command": good + " --steps 500"}, "C1", "DIGEST") == ["--steps given twice"]
    assert ac.problems_of({**e, "command": good.replace("--scope joint", "--scope selective")}, "C1", "DIGEST")
    assert ac.problems_of(e, "C2", "DIGEST") and ac.problems_of(e, "C1", "OTHER")      # another stage's gate, another revision
    assert ac.problems_of({**e, "command": "bash /r/v3/wait_files.sh 600 /a.json && " + good}, "C1", "DIGEST") == []
    q, out = tmp_path / "q.json", tmp_path / "out.json"
    q.write_text(json.dumps([e, {"id": "OTHER-TRAIN", "command": good.replace(" --seed 20261209", ""), "preflight": pre}]))
    assert ac.main([str(q), "R10g", "C1", "DIGEST", str(out)]) == 0 and json.loads(out.read_text())["status"] == "COMPLETE"
    assert ac.main([str(q), "OTHER", "C1", "DIGEST", str(out)]) == 4
    assert ac.main([str(q), "NONE", "C1", "DIGEST", str(out)]) == 4                    # no training entry is not a pass


def test_budget_guard_counts_finished_running_and_retried_entries_and_refuses_over_the_ceiling(tmp_path):
    spec = importlib.util.spec_from_file_location("budget_guard", V3 / "budget_guard.py")
    bg = importlib.util.module_from_spec(spec); spec.loader.exec_module(bg)
    import datetime as dt
    now = dt.datetime.now(dt.timezone.utc)
    iso = lambda h: (now - dt.timedelta(hours=h)).isoformat()  # noqa: E731
    q, peer, out = tmp_path / "q.json", tmp_path / "peer.json", tmp_path / "out.json"
    q.write_text(json.dumps([{"id": "R10d-A", "started_at": iso(5), "finished_at": iso(4)},                       # 1 h
                             {"id": "R10e-B", "started_at": iso(2), "finished_at": iso(1.5), "history": [{"started_at": iso(4), "finished_at": iso(3.5)}]},   # 0.5 + 0.5
                             {"id": "R10g-C", "status": "RUNNING", "started_at": iso(0.25)},                         # running: 0.25 so far
                             {"id": "R9c-OLD", "started_at": iso(30), "finished_at": iso(20)}, {"id": "R10x-PENDING"}]))
    peer.write_text(json.dumps([{"id": "R10f-REUSE", "started_at": iso(3), "finished_at": iso(2)}]))             # 1 h
    (tmp_path / "snapshot_at.txt").write_text(f"{now.timestamp():.0f}\n")
    assert bg.main([str(out), "26", "1.4", "R10", str(q), str(peer)]) == 0
    r = json.loads(out.read_text())
    assert abs(r["used_h"] - 3.25) < 0.01 and r["status"] == "COMPLETE" and abs(r["remaining_after_stage_h"] - 21.35) < 0.01
    assert bg.main([str(out), "4", "1.4", "R10", str(q), str(peer)]) == 4                                         # 3.25 + 1.4 > 4
    assert bg.main([str(out), "26", "1.4", "R10", str(q), str(tmp_path / "absent.json")]) == 4                    # every queue named must be readable (review 2026-12-10, finding 4)
    assert json.loads(out.read_text())["unreadable"]
    assert bg.main([str(out), "26", "1.4", "R10", str(tmp_path / "absent.json"), str(peer)]) == 4                 # the local queue must be readable


def test_budget_guard_authorised_ceiling_file_raises_the_ceiling_with_a_margin_and_needs_every_queue(tmp_path):
    spec = importlib.util.spec_from_file_location("budget_guard", V3 / "budget_guard.py")
    bg = importlib.util.module_from_spec(spec); spec.loader.exec_module(bg)
    import datetime as dt
    now = dt.datetime.now(dt.timezone.utc)
    iso = lambda h: (now - dt.timedelta(hours=h)).isoformat()  # noqa: E731
    q, peer, out, auth = tmp_path / "q.json", tmp_path / "peer.json", tmp_path / "out.json", tmp_path / "ceiling.json"
    q.write_text(json.dumps([{"id": "R10d-A", "started_at": iso(21), "finished_at": iso(1)}]))                    # 20 h
    peer.write_text(json.dumps([{"id": "R10f-B", "started_at": iso(6), "finished_at": iso(1)}]))                  # 5 h
    (tmp_path / "snapshot_at.txt").write_text(f"{now.timestamp():.0f}\n")
    args = [str(out), "26", "2", "R10", str(q), str(peer)]
    assert bg.main(args, ceiling_file=str(tmp_path / "none.json")) == 4                                           # 25 + 2 > 26 as queued
    auth.write_text(json.dumps({"ceiling_h": 36, "authorised": "owner, 2026-12-10"}))
    assert bg.main(args, ceiling_file=str(auth)) == 0
    r = json.loads(out.read_text())
    assert r["ceiling_h"] == 36 and r["ceiling_h_on_command"] == 26 and abs(r["used_h"] - 25.5) < 0.01 and r["authorisation"]["authorised"]
    assert bg.main([str(out), "26", "9", "R10", str(q), str(peer)], ceiling_file=str(auth)) == 0                 # 25.5 + 9 = 34.5
    assert bg.main([str(out), "26", "10.6", "R10", str(q), str(peer)], ceiling_file=str(auth)) == 4               # margin counted: 36.1
    assert bg.main([str(out), "26", "2", "R10", str(q), str(tmp_path / "absent.json")], ceiling_file=str(auth)) == 4   # shared budget: peer must be readable
    for bad in ('{"ceiling_h": 99}', '{"ceiling_h": 99, "authorised": " "}', "not json"):                        # an invalid authorisation never raises the ceiling
        auth.write_text(bad)
        assert bg.main(args, ceiling_file=str(auth)) == 4 and json.loads(out.read_text())["ceiling_h"] == 26


def test_budget_guard_fails_closed_and_charges_a_stale_peer_once(tmp_path):
    """Review of 2026-12-10, findings 4 and 8: an unreadable peer queue or authorisation let stages through; a stale
    snapshot holding a RUNNING entry was charged twice; a naive timestamp crashed the guard without a verdict; an
    entry with a start, no end and no RUNNING status was billed for ever."""
    spec = importlib.util.spec_from_file_location("budget_guard", V3 / "budget_guard.py")
    bg = importlib.util.module_from_spec(spec); spec.loader.exec_module(bg)
    import datetime as dt
    now = dt.datetime.now(dt.timezone.utc)
    iso = lambda h: (now - dt.timedelta(hours=h)).isoformat()  # noqa: E731
    pd = tmp_path / "peer"; pd.mkdir()
    q, peer, out, auth, snap = tmp_path / "q.json", pd / "peer.json", tmp_path / "out.json", tmp_path / "ceiling.json", pd / "snapshot_at.txt"
    auth.write_text(json.dumps({"ceiling_h": 36, "authorised": "owner", "peer_margin_h": 0.5}))
    q.write_text(json.dumps([{"id": "R10-A", "status": "PASS", "started_at": iso(3).replace("+00:00", ""), "finished_at": iso(2).replace("+00:00", "Z")},   # naive start, Z end: 1 h
                             {"id": "R10-OLD", "status": "PENDING", "started_at": iso(400)}]))                                                     # no end, not running
    peer.write_text(json.dumps([{"id": "R10-P", "status": "RUNNING", "started_at": iso(3)}]))                     # running; the snapshot is 2 h old
    args = [str(out), "26", "1", "R10", str(q), str(peer)]
    assert bg.main(args, ceiling_file=str(auth)) == 4 and "snapshot" in str(json.loads(out.read_text())["stale_peer_snapshots_charged_h"])   # no snapshot time
    snap.write_text(f"{(now - dt.timedelta(hours=2)).timestamp():.0f}\n")
    # R10-OLD (started, never finished, not RUNNING) now refuses the guard outright (0f9ba44e)
    assert bg.main(args, ceiling_file=str(auth)) == 4
    assert json.loads(out.read_text())["started_without_finish"] == {str(q): ["R10-OLD"]}
    q.write_text(json.dumps([{"id": "R10-A", "status": "PASS", "started_at": iso(3).replace("+00:00", ""), "finished_at": iso(2).replace("+00:00", "Z")}]))
    assert bg.main(args, ceiling_file=str(auth)) == 0
    r = json.loads(out.read_text())
    assert abs(r["used_h"] - (0.5 + 1 + 1 + 2)) < 0.01, r                    # margin + local 1 h + peer 1 h up to the snapshot + 2 h since, once
    assert r["started_without_finish"] == {}
    snap.write_text("garbage\n")
    assert bg.main(args, ceiling_file=str(auth)) == 4
    snap.write_text(f"{now.timestamp():.0f}\n")
    assert bg.main(args, ceiling_file=str(auth)) == 0
    q.write_text(json.dumps([{"id": "R10-A", "status": "PASS", "started_at": "yesterday", "finished_at": iso(2)}]))
    assert bg.main(args, ceiling_file=str(auth)) == 4 and json.loads(out.read_text())["unreadable"] == [str(q)]  # a verdict is written, not a crash
    q.write_text(json.dumps([{"id": "R10-A", "status": "PASS", "started_at": iso(3), "finished_at": iso(2)}]))
    auth.write_text('{"ceiling_h": 20')                                         # the owner lowered the ceiling and the file is broken: not "back to 26"
    assert bg.main(args, ceiling_file=str(auth)) == 4
    assert bg.main(args, ceiling_file=str(tmp_path / "none.json")) == 0         # no file at all: the ceiling of the command


def test_token_identity_accounts_for_files_the_scorer_abstained_on():
    """Own finding of 2026-12-10 17:00: the check assumed one token inventory for every model, but the scorer writes
    no token record for a generated file it cannot align. A valid evaluation of a model with such files was refused.
    Identity now: same file records; identical tokens on the files both scorings aligned; nothing unaccounted."""
    spec = importlib.util.spec_from_file_location("readout_check", V3 / "readout_check.py")
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    rfiles = {"a": "ok", "b": "ok", "c": "abstained_unmapped"}
    rinv = {("a", "q"), ("a", "k"), ("b", "z")}
    ident = lambda inv, files: rc.token_identity(inv, False, files, rinv, False, rfiles)   # noqa: E731
    assert ident(set(rinv), dict(rfiles)) == []
    assert ident({("a", "q"), ("a", "k")}, {**rfiles, "b": "abstained_alignment"}) == []            # b not aligned for this model: accounted
    assert ident({("b", "z")}, {**rfiles, "a": "abstained_alignment"}) == []
    assert any("no token record" in p for p in ident(set(), dict(rfiles)))
    assert any("file records differ" in p for p in ident(set(rinv), {"a": "ok", "b": "ok"}))        # a panel file is missing altogether
    assert any("marked ok carry no token" in p for p in ident({("a", "q"), ("a", "k")}, dict(rfiles)))   # b ok but its tokens are gone
    assert any("differ from the reference" in p for p in ident({("a", "q"), ("b", "z")}, dict(rfiles)))  # a token dropped from an aligned file
    assert any("differ from the reference" in p for p in ident(rinv | {("a", "x")}, dict(rfiles)))        # a token invented
    assert any("did not mark ok" in p for p in ident(rinv | {("c", "q")}, dict(rfiles)))                  # tokens for an abstained file
    # an earlier-schema side: inclusion only, as before
    assert rc.token_identity({("a", "q")}, True, {}, rinv, False, rfiles) == [] and rc.token_identity({("z", "q")}, True, {}, rinv, False, rfiles) != []


def test_token_identity_counts_tokens_and_refuses_what_it_cannot_check():
    """Second infrastructure review, finding 16: a set of (file, symbol) hid duplicated / dropped tokens; an evaluation
    scored on files the reference did not score cannot be checked; a directory is never its own reference."""
    from collections import Counter
    spec = importlib.util.spec_from_file_location("readout_check", V3 / "readout_check.py")
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    rfiles = {"a": "ok", "b": "abstained_alignment"}
    rinv = Counter({("a", "q"): 2, ("a", "k"): 1})
    ident = lambda inv, files: rc.token_identity(Counter(inv), False, files, rinv, False, rfiles)   # noqa: E731
    assert ident({("a", "q"): 2, ("a", "k"): 1}, dict(rfiles)) == []
    assert any("with their counts" in p for p in ident({("a", "q"): 1, ("a", "k"): 1}, dict(rfiles)))            # one of two tokens dropped
    assert any("with their counts" in p for p in ident({("a", "q"): 3, ("a", "k"): 1}, dict(rfiles)))            # one duplicated
    swapped = ident({("b", "z"): 1}, {"a": "abstained_alignment", "b": "ok"})                                      # the review's swap: nothing in common
    assert any("cannot be checked" in p for p in swapped) and any("no file is scored in both" in p for p in swapped)
    assert rc.token_identity(Counter({("z", "q"): 1}), True, {}, Counter({("y", "q"): 1}), True, {}) != []        # two earlier-schema sides must be equal
    assert rc.main(["/dev/null", "--reference", "/tmp", "/tmp"]) == 2


def test_revision_equivalence_states_the_declared_difference_and_nothing_else():
    """Own finding 2026-12-10 19:05: the first verdict of revision 4 failed on the one telemetry field the revision
    adds. The corrected verdict names that field, requires its neutral value, and still fails on anything else."""
    spec = importlib.util.spec_from_file_location("revision_equivalence", V3 / "revision_equivalence.py")
    re_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(re_)
    ta = [{"step": s, "flow": 0.1 * s, "twin": 0.05, "elapsed_s": s} for s in (1, 2)]
    tb = [{**t, "twin_history_rms": 0.0, "elapsed_s": 9} for t in ta]
    ca, cb = {"sources": {"a.py": "1", "o.py": "1"}}, {"sources": {"a.py": "1", "o.py": "2"}}
    good = {"c6": {"checkpoint": {"bit_identical": True, "config_differences": [], "payload_keys_not_compared": []}, "progress_equal": True, "telemetry_equal": False, "identical": False}}
    v = lambda **k: re_.verdict(k.get("ta", ta), k.get("tb", tb), ca, k.get("cb", cb), k.get("cmp", good), ["o.py"], k.get("nf", {"twin_history_rms": 0.0}))[0]  # noqa: E731
    assert v() == []
    assert v(tb=[{**t, "flow": 9} for t in tb]) != []                                        # another telemetry difference
    assert v(tb=[{**t, "twin_history_rms": 0.15} for t in tb]) != []                         # the new field is not neutral: the option was on
    assert v(tb=ta) != []                                                                    # the later revision does not log the field at all
    assert v(ta=tb) != []                                                                    # not a NEW field
    assert v(nf={}) != []                                                                    # undeclared difference
    assert v(cmp={"c6": {**good["c6"], "checkpoint": {"bit_identical": False}}}) != [] and v(cmp={"c6": {**good["c6"], "progress_equal": False}}) != [] and v(cmp={}) != []
    assert v(cb={"sources": {"a.py": "2", "o.py": "2"}}) != [] and v(tb=tb[:1]) != []        # another file changed; a shorter log
