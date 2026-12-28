"""Clone-guard regression tests: one per 2026-12-27 LAN-night defect.

Each test first reproduces the defective naive pattern (bare
``str.replace`` / suffix filter / dual-rev handling) on a synthetic
entry mirroring the real stored form, then asserts the ``clone_guard``
helper refuses or repairs it. Evidence: ``reviews/20261227_night2/
NIGHT2_RECEIPT.md`` addendum + ledger S74-06 (Gate1 R1/R2/R4), S74-03
family (wrapper INCONCLUSIVE on complete artifacts).

D1  silent checkpoint substitution ($HOME vs absolute path form)
D2  eval-bundle mismatch (env UPB_EVAL_UPBN_REV vs positional REV)
D3  {run_dir} + {{ }} template substitution for manual/stage-retry runs
D4  scoring filter endswith("SCORE") missing -R4DONOR ids
D5  wrapper INCONCLUSIVE on COMPLETE producer artifacts blocking SCORE
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "nc1"))
import clone_guard as cg  # noqa: E402
import entry_preflight as pf  # noqa: E402

HOME = "/home/gabriele"
PARENT_CK = f"{HOME}/upb-runtime/exp/nc1/SEQSTEP5A2AR-S23/train/checkpoint_000500.pt"
DONOR_CK = f"{HOME}/upb-runtime/exp/nc1/TAMIL1/train/checkpoint_000500.pt"
PARENT_REV = "e58f996"   # bundle the parent A2AR@500 was trained with
DONOR_REV = "b43db463"   # bundle the donor TAMIL1@500 was trained with


def gen_entry(ckpt=DONOR_CK, env_rev=None, pos_rev=None, eid="SA-G1AR4DONOR-GEN",
              arm="TAMIL1G1AR4DONOR-EMA"):
    env = f"UPB_EVAL_UPBN_REV={env_rev} " if env_rev else ""
    rev = f" {pos_rev}" if pos_rev else ""
    return {
        "id": eid, "status": "PENDING",
        "command": (f"{env}bash {HOME}/upb/experiments/nc1/run.sh gen "
                    f"{{run_dir}}/results.json {arm} {ckpt} arv {HOME}/panel.jsonl{rev}"),
        "result_file": "{run_dir}/results.json",
        "depends": [], "allow_dependency_status": ["PASS"],
    }


def score_entry(eid, gen_id):
    return {
        "id": eid, "status": "PENDING",
        "command": (f"bash {HOME}/upb/experiments/nc1/preserve_score.sh "
                    f"TAMIL1G1AR4DONOR-EMA@{HOME}/upb-runtime/exp/nc1/"
                    f"TAMIL1G1AR4DONOR-EMA/gen_arv > {{run_dir}}/preserve.log 2>&1"),
        "result_file": "{run_dir}/results.json",
        "depends": [gen_id], "allow_dependency_status": ["PASS"],
    }


# ---------------------------------------------------------------------------
# D1: silent checkpoint substitution failure
# ---------------------------------------------------------------------------

def test_d1_naive_replace_noops_on_home_form_but_guard_refuses():
    # The real stored form (entries.py expands $HOME at generation time).
    cmd = gen_entry(ckpt=PARENT_CK)["command"]
    assert "$HOME" not in cmd and PARENT_CK in cmd
    # Defective clone: search the $HOME form (as specs are written in the
    # repo), replace no-ops silently, and the clone still measures the
    # parent -- no error anywhere.
    anchor_home_form = "$HOME/" + PARENT_CK[len(HOME) + 1:]
    naive = cmd.replace(anchor_home_form, "$HOME/upb-runtime/exp/nc1/TAMIL1/train/checkpoint_000500.pt")
    assert naive == cmd  # <- the production bug: silent no-op, wrong checkpoint
    with pytest.raises(cg.CloneGuardError) as exc:
        cg.assert_substitution(cmd, f"$HOME/upb-runtime/exp/nc1/SEQSTEP5A2AR-S23/train/checkpoint_000500.pt",
                               "$HOME/upb-runtime/exp/nc1/TAMIL1/train/checkpoint_000500.pt",
                               home=HOME)
    assert "does not occur" in str(exc.value)
    assert "absolute form" in str(exc.value)  # near-miss hint names the form error


def test_d1_guard_substitution_lands_and_clone_entry():
    entry = gen_entry(ckpt=PARENT_CK, eid="SA-G1AR2-GEN", arm="TAMIL1G1AR2-EMA")
    out = cg.assert_substitution(entry["command"], PARENT_CK, DONOR_CK)
    assert DONOR_CK in out and PARENT_CK not in out
    cloned = cg.clone_entry(entry, {PARENT_CK: DONOR_CK}, new_id="SA-G1AR4DONOR-GEN")
    assert DONOR_CK in cloned["command"] and PARENT_CK not in cloned["command"]
    assert cloned["id"] == "SA-G1AR4DONOR-GEN"
    assert PARENT_CK in entry["command"]  # original untouched
    with pytest.raises(cg.CloneGuardError):
        cg.assert_substitution(entry["command"], PARENT_CK, PARENT_CK)  # no-op refused
    with pytest.raises(cg.CloneGuardError, match="does not occur"):
        cg.clone_entry(entry, {"/no/such/anchor.pt": DONOR_CK})


def test_d1_clone_entry_refuses_basename_only_result_file():
    entry = gen_entry(ckpt=PARENT_CK)
    # result_file carries the same checkpoint in the $HOME form while the
    # clone anchor is the absolute form: basename matches, anchor does not.
    entry["result_file"] = "$HOME/" + PARENT_CK[len(HOME) + 1:] + ".results.json"
    with pytest.raises(cg.CloneGuardError, match="basename"):
        cg.clone_entry(entry, {PARENT_CK: DONOR_CK})


# ---------------------------------------------------------------------------
# D2: eval-bundle mismatch (env vs positional, positional wins in run.sh)
# ---------------------------------------------------------------------------

def test_d2_resolve_bundle_conflict_and_agreement():
    assert cg.resolve_bundle(PARENT_REV, PARENT_REV) == PARENT_REV
    assert cg.resolve_bundle(PARENT_REV, None) == PARENT_REV
    assert cg.resolve_bundle(None, DONOR_REV) == DONOR_REV
    assert cg.resolve_bundle(PARENT_REV, PARENT_REV + "0" * 33) == PARENT_REV + "0" * 33
    assert cg.resolve_bundle(None, None, default=DONOR_REV) == DONOR_REV
    with pytest.raises(cg.CloneGuardError) as exc:
        cg.resolve_bundle(PARENT_REV, DONOR_REV)  # R1 shape: env updated, positional stale
    msg = str(exc.value)
    assert PARENT_REV in msg and DONOR_REV in msg and "positional" in msg
    with pytest.raises(cg.CloneGuardError):
        cg.resolve_bundle(None, None)


def test_d2_bundle_revs_parsed_from_r1_and_r4_shapes():
    r1 = gen_entry(env_rev=PARENT_REV, pos_rev=DONOR_REV)   # mismatched slots
    info = cg.bundle_revs_from_entry(r1)
    assert info["env_rev"] == PARENT_REV and info["positional_rev"] == DONOR_REV
    assert info["checkpoint"] == DONOR_CK and info["step"] == "gen"
    with pytest.raises(cg.CloneGuardError):
        cg.resolve_bundle(info["env_rev"], info["positional_rev"])
    r4 = gen_entry(env_rev=DONOR_REV, pos_rev=DONOR_REV)    # corrected shape
    info4 = cg.bundle_revs_from_entry(r4)
    assert cg.resolve_bundle(info4["env_rev"], info4["positional_rev"]) == DONOR_REV


def test_d2_preflight_refuses_conflicting_bundle_slots(tmp_path):
    e = gen_entry(env_rev=PARENT_REV, pos_rev=DONOR_REV, arm="X1-EMA")
    rep = pf.preflight([e], home=HOME)
    assert not rep["ok"]
    assert any(x["check"] == "bundle_rev_conflict" for x in rep["errors"]), rep["errors"]
    e["command"] = e["command"].replace(PARENT_REV, DONOR_REV)  # both slots agree
    rep2 = pf.preflight([e], home=HOME)
    assert not any(x["check"] == "bundle_rev_conflict" for x in rep2["errors"]), rep2["errors"]


# ---------------------------------------------------------------------------
# D3: {run_dir} + {{ }} manual/stage-retry substitution
# ---------------------------------------------------------------------------

def test_d3_naive_replace_leaves_double_braces_guard_renders_worker_pass():
    stored = ("bash $HOME/upb/experiments/nc1/preserve_score.sh A@G "
              "> {run_dir}/preserve.log 2>&1; "
              "python3 -c 'import json,sys; json.dump({{\"status\":\"COMPLETE\"}},open(sys.argv[1],\"w\"))' "
              "{run_dir}/results.json")
    # Naive manual retry: placeholder replaced, literal dict stays doubled
    # (shell/python sees {{"status": ...}} -- a set containing a dict: broken).
    naive = stored.replace("{run_dir}", "/tmp/r1")
    assert '{{"status"' in naive  # <- defect reproduced
    rendered = cg.substitute_queue_template(stored, "/tmp/r1")
    assert "/tmp/r1/preserve.log" in rendered and "/tmp/r1/results.json" in rendered
    assert '{"status":"COMPLETE"}' in rendered
    assert "{run_dir}" not in rendered and "{{" not in rendered


def test_d3_unknown_and_unescaped_fields_refused():
    with pytest.raises(cg.CloneGuardError, match="unknown format field"):
        cg.substitute_queue_template("python3 -c '{\"status\":1}' {run_dir}/r.json", "/tmp/r1")
    with pytest.raises(cg.CloneGuardError, match="unknown format field"):
        cg.substitute_queue_template("bash x {python} {run_dir}/r.json", "/tmp/r1")
    rendered = cg.substitute_queue_template("bash x {python} {run_dir}/r.json", "/tmp/r1",
                                            extra_ctx={"python": "/usr/bin/python3"})
    assert rendered == "bash x /usr/bin/python3 /tmp/r1/r.json"
    with pytest.raises(cg.CloneGuardError):
        cg.substitute_queue_template("bash x {run_dir", "/tmp/r1")  # unbalanced


def test_d3_substitute_entry_for_manual_run():
    entry = score_entry("SA-G1AR4DONOR", "SA-G1AR4DONOR-GEN")
    entry["preflight"] = "set -e; test -s {run_dir}/results.json"
    out = cg.substitute_entry_for_manual_run(entry, "/tmp/stage1")
    assert "/tmp/stage1/results.json" in out["result_file"]
    assert "/tmp/stage1/results.json" in out["preflight"]
    assert "/tmp/stage1/preserve.log" in out["command"]
    assert "{run_dir}" in entry["command"]  # stored original untouched


# ---------------------------------------------------------------------------
# D4: scoring-filter bug (endswith SCORE missed -R4DONOR ids)
# ---------------------------------------------------------------------------

def _queue():
    return [
        gen_entry(eid="SA-GATE1-R4DONOR-GEN", env_rev=DONOR_REV, pos_rev=DONOR_REV),
        score_entry("SA-GATE1-R4DONOR", "SA-GATE1-R4DONOR-GEN"),          # ends in arm name
        score_entry("SA-GATE1-R4DONOR-SCORE", "SA-GATE1-R4DONOR-GEN"),
        score_entry("SA-GATE1-R4FS0-SCORE", "SA-GATE1-R4DONOR-GEN"),
        gen_entry(eid="SA-GATE1-R4FS0-GEN", env_rev=DONOR_REV, pos_rev=DONOR_REV),
    ]


def test_d4_suffix_filter_misses_r4donor_selector_finds_it():
    q = _queue()
    naive = [e["id"] for e in q if e["id"].endswith("SCORE")]  # defective filter
    assert "SA-GATE1-R4DONOR" not in naive  # <- defect reproduced
    assert cg.score_entry_ids(q, "SA-GATE1-R4DONOR") == [
        "SA-GATE1-R4DONOR", "SA-GATE1-R4DONOR-SCORE"]
    assert cg.score_entry_ids(q, "SA-GATE1") == [
        "SA-GATE1-R4DONOR", "SA-GATE1-R4DONOR-SCORE", "SA-GATE1-R4FS0-SCORE"]
    assert cg.score_entry_ids(q) == cg.score_entry_ids(q, "SA-GATE1")
    assert cg.score_entry_ids(q, exact_ids=["SA-GATE1-R4FS0-SCORE"]) == ["SA-GATE1-R4FS0-SCORE"]
    assert cg.is_score_entry(q[1]) and not cg.is_score_entry(q[0])


# ---------------------------------------------------------------------------
# D5: wrapper INCONCLUSIVE on COMPLETE producer artifacts
# ---------------------------------------------------------------------------

def test_d5_producer_allows_dependent_on_verified_complete_artifacts():
    producer = {"id": "SA-L4I-GEN", "status": "INCONCLUSIVE", "raw_status": "COMPLETE",
                "artifact_state": "READY", "verified": True, "returncode": 0}
    allowed, reason = cg.producer_allows_dependent(producer, {"status": "COMPLETE"})
    assert allowed and "COMPLETE on disk" in reason
    producer["artifact_state"] = "INCOMPLETE"
    producer["verified"] = False
    allowed, reason = cg.producer_allows_dependent(producer, {"status": "COMPLETE"})
    assert not allowed and "unverified" in reason  # fail-closed without READY
    assert cg.producer_allows_dependent({"status": "PASS"})[0]
    assert not cg.producer_allows_dependent(
        {"status": "FAIL", "raw_status": "FAILED", "returncode": 0})[0]
    assert not cg.producer_allows_dependent(
        {"status": "INCONCLUSIVE", "raw_status": "COMPLETE",
         "artifact_state": "READY", "verified": True, "returncode": 2})[0]
    assert cg.producer_allows_dependent(
        {"status": "INCONCLUSIVE"}, allow_dependency_status=["INCONCLUSIVE"])[0]


# ---------------------------------------------------------------------------
# verify_entry_before_queue: D1 + D2 end-to-end on synthetic artifacts
# ---------------------------------------------------------------------------

def _fixtures(tmp_path, encoder_sha=None):
    """Bundle dir + checkpoint whose train config.json records the
    training-time encoder hash (the acquire3 config.sources shape)."""
    bundle = tmp_path / "bundle"
    (bundle / "upbn").mkdir(parents=True)
    encoder = bundle / "upbn" / "encoder.py"
    encoder.write_text("# synthetic bundle encoder\n")
    bundle_sha = hashlib.sha256(encoder.read_bytes()).hexdigest()
    train = tmp_path / "TAMIL1" / "train"
    train.mkdir(parents=True)
    ckpt = train / "checkpoint_000500.pt"
    ckpt.write_bytes(b"synthetic checkpoint payload (not a torch file)")
    recorded = encoder_sha or bundle_sha
    (train / "config.json").write_text(json.dumps(
        {"sources": {"upbn/encoder.py": recorded, "upbn/schema_v3.py": "ab" * 32}}))
    return bundle, ckpt, bundle_sha


def test_verify_happy_path_sidecar_bundle(tmp_path):
    bundle, ckpt, bundle_sha = _fixtures(tmp_path)
    entry = gen_entry(ckpt=str(ckpt), env_rev=DONOR_REV, pos_rev=DONOR_REV)
    rep = cg.verify_entry_before_queue(entry, str(ckpt), bundle_dir=str(bundle))
    assert rep["ok"] and rep["bundle_rev"] == DONOR_REV
    assert rep["training_encoder_sha256"] == bundle_sha == rep["bundle_encoder_sha256"]
    assert "config.json" in rep["training_sources_origin"]


def test_verify_catches_d1_entry_measuring_parent(tmp_path):
    bundle, ckpt, _ = _fixtures(tmp_path)
    parent = tmp_path / "SEQSTEP5A2AR-S23" / "train" / "checkpoint_000500.pt"
    entry = gen_entry(ckpt=str(parent), env_rev=DONOR_REV, pos_rev=DONOR_REV)
    with pytest.raises(cg.CloneGuardError) as exc:
        cg.verify_entry_before_queue(entry, str(ckpt), bundle_dir=str(bundle))
    assert "checkpoint mismatch (D1)" in str(exc.value)


def test_verify_catches_d2_bundle_mismatch_and_slot_conflict(tmp_path):
    bundle, ckpt, _ = _fixtures(tmp_path, encoder_sha="00" * 32)  # trained elsewhere
    entry = gen_entry(ckpt=str(ckpt), env_rev=DONOR_REV, pos_rev=DONOR_REV)
    with pytest.raises(cg.CloneGuardError) as exc:
        cg.verify_entry_before_queue(entry, str(ckpt), bundle_dir=str(bundle))
    assert "eval-bundle mismatch (D2)" in str(exc.value)
    conflict = gen_entry(ckpt=str(ckpt), env_rev=PARENT_REV, pos_rev=DONOR_REV)
    with pytest.raises(cg.CloneGuardError) as exc2:
        cg.verify_entry_before_queue(conflict, str(ckpt), bundle_dir=str(bundle))
    assert "revision conflict" in str(exc2.value)


def test_verify_missing_checkpoint_and_not_recorded_fail_closed(tmp_path):
    bundle, ckpt, _ = _fixtures(tmp_path)
    entry = gen_entry(ckpt=str(ckpt), env_rev=DONOR_REV, pos_rev=DONOR_REV)
    with pytest.raises(cg.CloneGuardError, match="does not exist"):
        cg.verify_entry_before_queue(entry, str(tmp_path / "nope.pt"), bundle_dir=str(bundle))
    # No sidecar/config anywhere + unloadable payload: NOT_RECORDED path
    # (guarded torch load must fail quietly into the error, never crash out).
    bare = tmp_path / "bare" / "checkpoint_000500.pt"
    bare.parent.mkdir()
    bare.write_bytes(b"not a torch checkpoint")
    bare_entry = gen_entry(ckpt=str(bare), env_rev=DONOR_REV, pos_rev=DONOR_REV)
    with pytest.raises(cg.CloneGuardError) as exc:
        cg.verify_entry_before_queue(bare_entry, str(bare), bundle_dir=str(bundle))
    assert "NOT_RECORDED" in str(exc.value)


def test_verify_home_form_entry_matches_checkpoint(tmp_path):
    bundle, ckpt, _ = _fixtures(tmp_path)
    entry = gen_entry(ckpt="$HOME/TAMIL1/train/checkpoint_000500.pt",
                      env_rev=DONOR_REV, pos_rev=DONOR_REV)
    rep = cg.verify_entry_before_queue(entry, str(ckpt), bundle_dir=str(bundle),
                                       home=str(tmp_path))
    assert rep["ok"]
