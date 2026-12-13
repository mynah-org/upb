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
    w = world(tmp_path / "d", monkeypatch)                               # a Kabyle panel with a sentence missing is reported
    rewrite(w, lambda r: r["records"].pop())
    cls, c, _, _ = audit(w)
    assert c["records_missing_from_panel"] == 1
    w = world(tmp_path / "e", monkeypatch)
    os.remove(w["d"] / "wav" / "c__s1__s11.wav")                         # a record without its audio
    cls, _, problems, _ = audit(w)
    assert cls == "FAILED" and any("audio" in p for p in problems)


def test_stale_generation_output_is_reported_as_reused_not_verified(tmp_path, monkeypatch):
    w = world(tmp_path / "a", monkeypatch)
    cls, c, problems, _ = audit(w, t0=time.time() + 50, t1=time.time() + 100)     # the entry ran AFTER the directory was complete
    assert cls in ("REUSED", "FAILED") and cls != "VERIFIED" and c["written_inside_the_entry_window"] is False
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
