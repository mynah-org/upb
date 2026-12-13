"""experiments/nc1/audit_entries.py: NEGATIVE CONTROLS. The auditor must reject a wrong checkpoint identity, an
incomplete preservation panel, a stale (reused) generation output and a mismatched panel manifest — and accept the
untouched fixture, so that a rejection is caused by the tampering and not by the fixture."""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_entries", REPO / "experiments/nc1/audit_entries.py")
ae = importlib.util.module_from_spec(spec); spec.loader.exec_module(ae)
EVAL_SHA = "e110835478202977" + "0" * 48
T0 = time.time() - 100


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def world(tmp_path, monkeypatch, step="gen", weights="ema", seeds=(11,), n=4):
    """One finished generation as the evaluator and the launcher leave it, with its panel and checkpoint."""
    x = tmp_path / "exp"; monkeypatch.setattr(ae, "X", str(x)); monkeypatch.setattr(ae, "HOME", str(tmp_path)); ae._sha.clear()
    ck = tmp_path / "ck" / "checkpoint_002000.pt"; ck.parent.mkdir(parents=True); ck.write_bytes(b"weights-A")
    panel = tmp_path / "panel.jsonl"
    rows = [{"filename": f"s{i}", "ipa": f"text {i}", "language": "kab"} for i in range(n)]
    panel.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if step == "preserve":
        monkeypatch.setattr(ae, "PV_PANEL", str(panel))
    arm, pn = "K0-EMA" if weights == "ema" else "K0", ("pv" if step == "preserve" else "zx")
    d = x / arm / f"gen_{pn}"; (d / "wav").mkdir(parents=True)
    recs = []
    for r in rows:
        for s in seeds:
            w = f"wav/c__{r['filename']}__s{s}.wav"; (d / w).write_bytes(b"audio")
            recs.append({"condition": "c", "filename": r["filename"], "ipa": r["ipa"], "language": r["language"], "seed": s, "wav_file": w, "frames": 40, "hit_max_frames": False})
    res = {"status": "COMPLETE", "elapsed_s": 10.0, "effective_config": {**ae.STD, "seeds": list(seeds)},
           "contract": {"checks": {"encoder_identity": "PASS"}, "sources": {"eval_upb_native.py": EVAL_SHA},
                        "checkpoint": {"path": str(ck), "sha256": sha(ck), "step": 2000, "weights": weights},
                        "rows": {"manifest": str(panel), "manifest_sha256": sha(panel), "chosen": n, "in_manifest": n}}, "records": recs}
    (d / "results.json").write_text(json.dumps(res))
    (d / "standalone_provenance.txt").write_text(f"commit abc\nupbn_rev REV\n{EVAL_SHA}  /b/eval_upb_native.py\n{'1' * 64}  /b/upbn/encoder.py\n{sha(panel)}  {panel}\n{sha(ck)}  {ck}\n")
    env = {"UPB_GEN_WEIGHTS": "ema"} if weights == "ema" else {}
    args = [arm, str(ck), "REV"] if step == "preserve" else [arm, str(ck), pn, str(panel), "REV"]
    return {"d": d, "ck": ck, "panel": panel, "env": env, "args": args, "step": step, "res": res}


def audit(w, t0=T0, t1=None):
    return ae.audit_generation({}, w["env"], w["step"], w["args"], t0, t1 if t1 is not None else time.time() + 5)


def rewrite(w, fn):
    r = json.loads((w["d"] / "results.json").read_text()); fn(r); (w["d"] / "results.json").write_text(json.dumps(r))


def test_positive_control_the_untouched_fixture_is_verified(tmp_path, monkeypatch):
    for step, seeds in (("gen", (11,)), ("preserve", (11, 29))):
        cls, c, problems, unv = audit(world(tmp_path / step, monkeypatch, step=step, seeds=seeds))
        assert cls == "VERIFIED" and not problems and not unv, (step, problems, unv)


def test_wrong_checkpoint_identity_is_rejected(tmp_path, monkeypatch):
    w = world(tmp_path / "a", monkeypatch)
    w["ck"].write_bytes(b"weights-B")                                    # the file at the path is no longer what the evaluator read
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("hash now differs" in p for p in problems)
    w = world(tmp_path / "b", monkeypatch)
    other = tmp_path / "b" / "ck" / "checkpoint_001000.pt"; other.write_bytes(b"weights-A")
    w["args"][1] = str(other)                                            # the entry asked for ANOTHER checkpoint than the one generated from (the reuse defect)
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("another checkpoint path" in p for p in problems)
    w = world(tmp_path / "c", monkeypatch)
    rewrite(w, lambda r: r["contract"]["checkpoint"].update(step=1000))  # the recorded step is not the file's
    assert audit(w)[0] == "FAILED"
    w = world(tmp_path / "d", monkeypatch, weights="raw"); w["env"] = {"UPB_GEN_WEIGHTS": "ema"}     # EMA asked, raw recorded
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("weights" in p for p in problems)


def test_incomplete_preservation_panel_is_rejected(tmp_path, monkeypatch):
    w = world(tmp_path / "a", monkeypatch, step="preserve", seeds=(11, 29))
    rewrite(w, lambda r: r["records"].pop())                             # one sentence lost a seed
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("without every seed" in p for p in problems)
    w = world(tmp_path / "b", monkeypatch, step="preserve", seeds=(11, 29))
    rewrite(w, lambda r: r.__setitem__("records", [x for x in r["records"] if x["filename"] != "s0"]))   # a chosen sentence missing: fewer than the evaluator's own count
    assert audit(w)[0] == "FAILED"
    w = world(tmp_path / "c", monkeypatch, step="preserve", seeds=(11, 29))
    rewrite(w, lambda r: r["records"][0].update(filename="not_in_panel"))
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("not rows of the panel" in p for p in problems)
    w = world(tmp_path / "d", monkeypatch)                               # a Kabyle panel with a sentence missing is rejected too
    rewrite(w, lambda r: r["records"].pop())
    cls, c, problems, _ = audit(w)
    assert cls == "FAILED" and c["records_missing_from_panel"] == 1 and any("have no record" in p for p in problems)
    w = world(tmp_path / "e", monkeypatch)
    os.remove(w["d"] / "wav" / "c__s1__s11.wav")                         # a record without its audio
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("audio" in p for p in problems)


def test_stale_generation_output_is_reported_as_reused_not_verified(tmp_path, monkeypatch):
    w = world(tmp_path / "a", monkeypatch)
    cls, c, problems, _ = audit(w, t0=time.time() + 50, t1=time.time() + 100)     # the entry ran AFTER the directory was complete: results AND audio older than it
    assert cls == "REUSED" and c["written_inside_the_entry_window"] is False and "made nothing" in problems[0]
    w = world(tmp_path / "b", monkeypatch)
    old = time.time() - 5000
    for f in (w["d"] / "wav").iterdir():
        os.utime(f, (old, old))                                         # results rewritten now, audio from an earlier run
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("audio files were not written inside" in p for p in problems)


def test_mismatched_manifests_are_rejected(tmp_path, monkeypatch):
    w = world(tmp_path / "a", monkeypatch)
    w["panel"].write_text(w["panel"].read_text() + json.dumps({"filename": "extra", "ipa": "x", "language": "kab"}) + "\n")   # the panel file changed after the generation
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("panel" in p for p in problems)
    w = world(tmp_path / "b", monkeypatch)
    rewrite(w, lambda r: r["contract"]["rows"].update(manifest_sha256="0" * 64))     # the evaluator read another panel
    assert audit(w)[0] == "FAILED"
    w = world(tmp_path / "c", monkeypatch)
    rewrite(w, lambda r: r["records"][0].update(ipa="another text"))    # a record's text is not the panel's
    assert audit(w)[0] == "FAILED"
    w = world(tmp_path / "d", monkeypatch)
    rewrite(w, lambda r: r["contract"]["checks"].update(encoder_identity="FAIL"))
    assert audit(w)[0] == "FAILED"
    w = world(tmp_path / "e", monkeypatch)
    rewrite(w, lambda r: r["effective_config"].update(eos_threshold=-4.0))          # another inference configuration
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("eos_threshold" in p for p in problems)
    w = world(tmp_path / "f", monkeypatch)
    rewrite(w, lambda r: r["records"].append(dict(r["records"][0])))    # the same sentence and seed twice
    assert audit(w)[0] == "FAILED"
    w = world(tmp_path / "g", monkeypatch)
    (w["d"] / "standalone_provenance.txt").write_text((w["d"] / "standalone_provenance.txt").read_text().replace(ae_eval(), "f" * 64))
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("pinned" in p for p in problems)


def ae_eval():
    return EVAL_SHA


def test_a_checkpoint_that_is_not_the_one_its_training_indexed_is_rejected(tmp_path, monkeypatch):
    w = world(tmp_path / "a", monkeypatch)
    (w["ck"].parent / "checkpoint_002000.json").write_text(json.dumps({"full_sha256": sha(w["ck"])}))
    assert audit(w)[0] == "VERIFIED"
    (w["ck"].parent / "checkpoint_002000.json").write_text(json.dumps({"full_sha256": "0" * 64}))
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("index its training wrote" in p for p in problems)


def test_the_dispatched_command_is_part_of_the_class():
    assert ae.gate_dispatch("VERIFIED", [], [], None, None) == ("VERIFIED", [], [])
    cls, problems, _ = ae.gate_dispatch("VERIFIED", [], [], "the command the worker dispatched is not the queue's command", None)
    assert cls == "FAILED" and problems
    cls, _, unv = ae.gate_dispatch("VERIFIED", [], [], None, "no dispatch record of the worker for this entry")
    assert cls == "UNVERIFIED" and unv
    assert ae.gate_dispatch("FAILED", ["x"], [], None, "no dispatch record")[0] == "FAILED"


def training(tmp_path, monkeypatch, steps=2000, smoke=False, **cfg):
    """A finished training as the trainer and the launcher leave it."""
    x = tmp_path / "exp"; monkeypatch.setattr(ae, "X", str(x)); monkeypatch.setattr(ae, "HOME", str(tmp_path)); ae._sha.clear()
    tmp_path.mkdir(parents=True, exist_ok=True)
    parent = tmp_path / "parent.pt"; parent.write_bytes(b"parent")
    d = (x / "_smoke" / "ARM.20261213T000000Z") if smoke else (x / "ARM"); tr = d / "train"; tr.mkdir(parents=True)
    base = {"seed": 20261209, "twin_weight": 0.0, "exclude_donor_segments": "", "flow_batch_multiplier": 4, "max_donor_rows": 200 if smoke else 3000, "max_replay_rows": 70 if smoke else 3000,
            "parent_weights": "ema", "lr_min_ratio": 1.0, "lr_encoder": 2e-4, "scope": "joint", "parent": {"sha256": sha(parent)}}
    base.update(cfg)
    (tr / "config.json").write_text(json.dumps(base))
    (tr / "results.json").write_text(json.dumps({"status": "COMPLETE", "steps": steps, "elapsed_s": 100.0}))
    (tr / "progress.jsonl").write_text("".join(json.dumps({"step": s, "loss": 0.3}) + "\n" for s in (0, steps)))
    (tr / "train_telemetry.jsonl").write_text("".join(json.dumps({"step": s, "loss": 0.3}) + "\n" for s in (1, steps)))
    if smoke:
        (d / "cleanup.json").write_text("{}")
    else:
        ck = tr / f"checkpoint_{steps:06d}.pt"; ck.write_bytes(b"ck")
        (tr / f"checkpoint_{steps:06d}.json").write_text(json.dumps({"full_sha256": sha(ck)}))
        (d / "gate_R6P.x.json").write_text(json.dumps({"stage": "R6P", "status": "COMPLETE"}))
    args = ["ARM", str(parent), "--scope", "joint", "--flow-batch-multiplier", "4", "--twin-weight", "0", "--parent-weights", "ema", "--seed", "20261209"]
    if not smoke:
        args += ["--max-donor-rows", "3000", "--max-replay-rows", "3000", "--steps", str(steps), "--save-every", str(steps)]
    return {"d": d, "tr": tr, "args": args, "env": {"UPB_GATE_STAGE": "R6P"}, "step": "smoke" if smoke else "train", "parent": parent}


def taudit(w):
    return ae.audit_training({}, w["env"], w["step"], w["args"], T0, time.time() + 5)


def test_training_positive_control_and_the_tampers_it_must_reject(tmp_path, monkeypatch):
    assert taudit(training(tmp_path / "ok", monkeypatch))[0] == "VERIFIED"
    for name, kw in (("seed", {"seed": 1}), ("twin", {"twin_weight": 1.0}), ("exclusion", {"exclude_donor_segments": "q"}), ("rows", {"max_donor_rows": 100000}), ("rate", {"lr_min_ratio": 0.1}), ("fbm", {"flow_batch_multiplier": 1})):
        cls, _, problems, _ = taudit(training(tmp_path / name, monkeypatch, **kw))
        assert cls == "FAILED" and any("recorded options differ" in p for p in problems), name
    w = training(tmp_path / "short", monkeypatch); (w["tr"] / "results.json").write_text(json.dumps({"status": "STOPPED", "steps": 1500, "elapsed_s": 1.0}))
    assert taudit(w)[0] == "FAILED"
    w = training(tmp_path / "nan", monkeypatch); (w["tr"] / "train_telemetry.jsonl").write_text(json.dumps({"step": 1, "loss": float("nan")}) + "\n" + json.dumps({"step": 2000, "loss": 0.3}) + "\n")
    cls, _, problems, _ = taudit(w)
    assert cls == "FAILED" and any("non-finite" in p for p in problems)
    w = training(tmp_path / "log", monkeypatch); (w["tr"] / "progress.jsonl").write_text(json.dumps({"step": 1500, "loss": 0.3}) + "\n")
    assert taudit(w)[0] == "FAILED"
    w = training(tmp_path / "ck", monkeypatch); os.remove(w["tr"] / "checkpoint_002000.pt")
    cls, _, problems, _ = taudit(w)
    assert cls == "FAILED" and any("checkpoints missing" in p for p in problems)
    w = training(tmp_path / "idx", monkeypatch); (w["tr"] / "checkpoint_002000.json").write_text(json.dumps({"full_sha256": "0" * 64}))
    assert taudit(w)[0] == "FAILED"
    w = training(tmp_path / "parent", monkeypatch); w["parent"].write_bytes(b"another parent")
    cls, _, problems, _ = taudit(w)
    assert cls == "FAILED" and any("parent hash" in p for p in problems)
    w = training(tmp_path / "gone", monkeypatch); os.remove(w["parent"])
    assert taudit(w)[0] != "VERIFIED"
    w = training(tmp_path / "gate", monkeypatch); (w["d"] / "gate_R6P.x.json").write_text(json.dumps({"stage": "NC1", "status": "COMPLETE"}))
    assert taudit(w)[0] == "FAILED"


def test_a_smoke_is_judged_by_the_runners_own_row_bounds(tmp_path, monkeypatch):
    assert taudit(training(tmp_path / "ok", monkeypatch, steps=6, smoke=True))[0] == "VERIFIED"
    cls, _, problems, _ = taudit(training(tmp_path / "caps", monkeypatch, steps=6, smoke=True, max_donor_rows=3000))      # a smoke that did NOT run with the runner's bounds
    assert cls == "FAILED" and any("recorded options differ" in p for p in problems)
    assert taudit(training(tmp_path / "seed", monkeypatch, steps=6, smoke=True, seed=5))[0] == "FAILED"
