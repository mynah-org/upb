"""upbn/resume_checks.py: resume and save refusals, and the recovery cadence (pure Python; the torch check is in
tests/test_resume_checks_torch.py)."""
import json

import pytest

from upbn import resume_checks as rc

ROWS = {"donor": [{"filename": "a", "audio": "a.wav", "prompt_audio": "p1.wav", "ipa": "aza", "language": "kab", "speaker": "s1"},
                  {"filename": "b", "audio": "b.wav", "prompt_audio": "p2.wav", "ipa": "asa", "language": "kab", "speaker": "s2"}],
        "donor_dev": [], "replay": [{"filename": "r", "audio": "r.wav", "prompt_audio": "r.wav", "ipa": "ti", "language": "it", "speaker": "s3"}], "replay_dev": []}


def stored():
    return {"manifests_sha256_by_role": {r: "h_" + r for r in rc.ROLES}, "tokenizer_sha256": "tok", "effective_pools_sha256": rc.effective_pools_digest(ROWS)}


def now():
    return {r: "h_" + r for r in rc.ROLES}


def test_resume_input_problems_bind_manifests_tokenizer_and_pool_digest():
    assert rc.resume_input_problems(stored(), now(), "tok", rc.effective_pools_digest(ROWS)) == []
    m = now(); m["donor"] = "other"
    assert any("donor manifest" in p for p in rc.resume_input_problems(stored(), m, "tok", rc.effective_pools_digest(ROWS)))
    assert any("tokenizer" in p for p in rc.resume_input_problems(stored(), now(), "another", rc.effective_pools_digest(ROWS)))
    assert any("ordered effective pools" in p for p in rc.resume_input_problems(stored(), now(), "tok", "0" * 64))
    for key in ("manifests_sha256_by_role", "tokenizer_sha256", "effective_pools_sha256"):          # a pre-patch checkpoint is refused
        s = stored(); s.pop(key)
        assert any("not recorded" in p for p in rc.resume_input_problems(s, now(), "tok", rc.effective_pools_digest(ROWS))), key
    s = stored(); s["manifests_sha256_by_role"].pop("replay_dev")
    assert any("replay_dev" in p and "not recorded" in p for p in rc.resume_input_problems(s, now(), "tok", rc.effective_pools_digest(ROWS)))
    s = stored(); s.pop("effective_pools_sha256")                                              # the early call, before the pools exist
    assert rc.resume_input_problems(s, now(), "tok", None, digest_known=False) == []


def test_the_pool_digest_sees_order_prompts_filters_and_roles():
    base = rc.effective_pools_digest(ROWS)
    swapped = {**ROWS, "donor": ROWS["donor"][::-1]}
    prompt = {**ROWS, "donor": [{**ROWS["donor"][0], "prompt_audio": "other.wav"}, ROWS["donor"][1]]}
    dropped = {**ROWS, "donor": ROWS["donor"][:1]}
    moved = {**ROWS, "donor": [], "donor_dev": ROWS["donor"]}                                   # the same rows under another role
    nofield = {**ROWS, "replay": [{k: v for k, v in ROWS["replay"][0].items() if k != "speaker"}]}
    digests = [rc.effective_pools_digest(x) for x in (swapped, prompt, dropped, moved, nofield)]
    assert base not in digests and len(set(digests)) == 5
    assert rc.effective_pools_digest(json.loads(json.dumps(ROWS))) == base
    with pytest.raises(ValueError, match="roles not given"):
        rc.effective_pools_digest({"donor": []})


def ckpt(d, step, body=b"weights", index=True, index_step=None, sha=None):
    p = d / f"checkpoint_{step:06d}.pt"; p.write_bytes(body)
    if index:
        (d / f"checkpoint_{step:06d}.json").write_text(json.dumps({"step": step if index_step is None else index_step, "full_sha256": sha or rc.sha256_file(p)}))
    return p


def test_resume_behind_a_later_checkpoint_in_the_tree_is_refused(tmp_path):
    p = ckpt(tmp_path, 250)
    assert rc.checkpoint_index_problems(tmp_path, p, 250) == []
    ckpt(tmp_path, 500, index=False)                                                           # F9-style leftover is ignored
    assert rc.checkpoint_index_problems(tmp_path, p, 250) == []
    ckpt(tmp_path, 600)                                                                         # a complete later checkpoint still blocks
    assert any("beyond resume step 250" in x and "checkpoint_000600.pt" in x for x in rc.checkpoint_index_problems(tmp_path, p, 250))


def test_checkpoint_index_step_is_read_before_a_checkpoint_is_deserialized(tmp_path):
    p = ckpt(tmp_path, 250, body=b"not a torch archive")
    step, problems = rc.checkpoint_index_step(p)
    assert step == 250 and problems == []


def test_checkpoint_index_payload_returns_the_hashed_bytes(tmp_path):
    p = ckpt(tmp_path, 250, body=b"exact bytes")
    step, payload, problems = rc.checkpoint_index_payload(tmp_path, p)
    assert (step, payload, problems) == (250, b"exact bytes", [])
    p.write_bytes(b"replaced")
    step, payload, problems = rc.checkpoint_index_payload(tmp_path, p)
    assert step is None and payload is None and any("sha256 differs" in problem for problem in problems)


def test_open_verified_checkpoint_reuses_the_hashed_file_handle(tmp_path):
    p = ckpt(tmp_path, 250, body=b"exact bytes")
    step, handle, digest, problems = rc.open_verified_checkpoint(tmp_path, p)
    try:
        assert step == 250 and handle.read() == b"exact bytes" and digest == rc.sha256_file(p) and problems == []
    finally:
        handle.close()


def test_cross_directory_resume_refuses_a_foreign_checkpoint_at_the_same_step(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    out = tmp_path / "out"; out.mkdir()
    resume = ckpt(source, 500, body=b"source")
    ckpt(out, 500, body=b"foreign")
    problems = rc.checkpoint_index_problems(out, resume, 500)
    assert any("same resume step" in problem and "checkpoint_000500.pt" in problem for problem in problems)


def test_an_unindexed_torn_or_misnamed_checkpoint_is_not_a_verified_state(tmp_path):
    assert any("no index file" in x for x in rc.checkpoint_index_problems(tmp_path, ckpt(tmp_path, 100, index=False), 100))
    assert any("sha256 differs" in x for x in rc.checkpoint_index_problems(tmp_path, ckpt(tmp_path, 200, sha="0" * 64), 200))
    assert any("names step 999" in x for x in rc.checkpoint_index_problems(tmp_path, ckpt(tmp_path, 300, index_step=999), 300))
    p = ckpt(tmp_path, 400); p.write_bytes(b"replaced after the index was written")
    assert any("sha256 differs" in x for x in rc.checkpoint_index_problems(tmp_path, p, 400))
    (tmp_path / "checkpoint_000450.json").write_text("{not json")
    (tmp_path / "checkpoint_000450.pt").write_bytes(b"x")
    assert any("cannot be read" in x for x in rc.checkpoint_index_problems(tmp_path, tmp_path / "checkpoint_000450.pt", 450))
    for step, value in ((451, "null"), (452, "[]")):
        p = ckpt(tmp_path, step)
        p.with_suffix(".json").write_text(value)
        assert any("not a JSON object" in x for x in rc.checkpoint_index_problems(tmp_path, p, step))
    assert any("does not exist" in x for x in rc.checkpoint_index_problems(tmp_path, tmp_path / "checkpoint_000999.pt", 999))


def test_incomplete_save_artifacts_are_classified_but_do_not_block_previous_resume(tmp_path):
    p = ckpt(tmp_path, 250)
    temporary_checkpoint = tmp_path / "checkpoint_000500.pt.tmp"
    temporary_checkpoint.write_bytes(b"partial")
    temporary_checkpoint.with_name(temporary_checkpoint.name + ".json").write_text(
        json.dumps({"step": 500, "full_sha256": rc.sha256_file(temporary_checkpoint)}))
    (tmp_path / "checkpoint_000500.json.tmp").write_text("partial")
    (tmp_path / "checkpoint_000600.pt").write_bytes(b"published without index")
    (tmp_path / "checkpoint_000700.json").write_text(json.dumps({"step": 700, "full_sha256": "0" * 64}))
    leftovers = rc.checkpoint_leftovers(tmp_path)
    assert [p.name for p in leftovers["temporary"]] == ["checkpoint_000500.json.tmp", "checkpoint_000500.pt.tmp"]
    assert [p.name for p in leftovers["checkpoint_without_index"]] == ["checkpoint_000600.pt"]
    assert [p.name for p in leftovers["index_without_checkpoint"]] == ["checkpoint_000700.json"]
    assert rc.checkpoint_index_problems(tmp_path, p, 250) == []
    for source, step in ((temporary_checkpoint, 500),
                         (tmp_path / "checkpoint_000500.json.tmp", 500),
                         (tmp_path / "checkpoint_000600.pt", 600),
                         (tmp_path / "checkpoint_000700.json", 700)):
        assert rc.checkpoint_index_problems(tmp_path, source, step)


def test_retry_quarantines_incomplete_save_bytes_but_still_refuses_a_complete_target(tmp_path):
    p = ckpt(tmp_path, 250)
    orphan = tmp_path / "checkpoint_000500.pt"
    orphan.write_bytes(b"orphan")
    (tmp_path / "checkpoint_000500.pt.tmp").write_bytes(b"partial")
    moved = rc.quarantine_incomplete_checkpoint_artifacts(orphan)
    assert {x.name for x in moved} == {"checkpoint_000500.pt.interrupted", "checkpoint_000500.pt.tmp.interrupted"}
    assert orphan not in rc.incomplete_checkpoint_artifacts(orphan)
    assert not orphan.exists() and {x.read_bytes() for x in moved} == {b"orphan", b"partial"}
    complete = ckpt(tmp_path, 600)
    assert rc.incomplete_checkpoint_artifacts(complete) == []
    assert rc.existing_checkpoint_problem(complete, 600)


def test_retry_quarantines_dangling_symlink_counterparts(tmp_path):
    checkpoint = ckpt(tmp_path, 500)
    dangling_index = checkpoint.with_suffix(".json")
    dangling_index.unlink()
    dangling_index.symlink_to(tmp_path / "missing-index.json")
    assert checkpoint in rc.checkpoint_leftovers(tmp_path)["checkpoint_without_index"]
    assert set(rc.incomplete_checkpoint_artifacts(checkpoint)) == {checkpoint, dangling_index}
    moved = rc.quarantine_incomplete_checkpoint_artifacts(checkpoint)
    assert len(moved) == 2
    assert not checkpoint.exists() and not dangling_index.exists() and not dangling_index.is_symlink()
    assert {path.read_bytes() for path in moved if path.is_file()} == {b"weights"}

    orphan_index = tmp_path / "checkpoint_000600.json"
    orphan_index.write_text("{}")
    dangling_checkpoint = orphan_index.with_suffix(".pt")
    dangling_checkpoint.symlink_to(tmp_path / "missing-checkpoint.pt")
    assert orphan_index in rc.checkpoint_leftovers(tmp_path)["index_without_checkpoint"]
    assert set(rc.incomplete_checkpoint_artifacts(dangling_checkpoint)) == {orphan_index, dangling_checkpoint}


def test_quarantine_fsyncs_the_parent_directory(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint_000500.pt"
    checkpoint.write_bytes(b"orphan")
    fsynced = []
    monkeypatch.setattr(rc.os, "fsync", lambda fd: fsynced.append(fd))
    rc.quarantine_incomplete_checkpoint_artifacts(checkpoint)
    assert fsynced


def test_resume_filename_step_must_match_index_and_internal_step(tmp_path):
    p = ckpt(tmp_path, 250, index_step=500)
    problems = rc.checkpoint_index_problems(tmp_path, p, 500)
    assert any("filename" in problem and "250" in problem and "500" in problem for problem in problems)
    ckpt(tmp_path, 1_000_000, index=False)
    assert not any("checkpoint_1000000.pt" in problem for problem in rc.checkpoint_index_problems(tmp_path, p, 500))


def test_checkpoint_filename_patterns_are_ascii_and_strictly_anchored(tmp_path):
    assert rc._CK.match("checkpoint_000020.pt\n") is None
    assert rc._CK.match("checkpoint_٠٠٠٠٢٠.pt") is None
    assert rc._CK_TMP.match("checkpoint_000020.pt.tmp.123.abcdef")
    assert rc._IDX_TMP.match("checkpoint_000020.json.tmp.123.abcdef")

    resume = ckpt(tmp_path, 10)
    later = tmp_path / "checkpoint_0000020.pt"
    later.write_bytes(b"later")
    later.with_suffix(".json").write_text(json.dumps({"step": 20, "full_sha256": rc.sha256_file(later)}))
    problems = rc.checkpoint_index_problems(tmp_path, resume, 10)
    assert any("checkpoint_0000020.pt" in problem for problem in problems)
    assert not any("checkpoint_000020.pt" in problem for problem in problems)


def test_resume_directory_guard_uses_symlink_parent_not_target(tmp_path):
    from upbn.checkpoint_save import output_directory_has_artifacts, resume_directory_problem

    (tmp_path / "only-lock").mkdir()
    (tmp_path / "only-lock" / ".acquire3.lock").write_text("stale")
    assert not output_directory_has_artifacts(tmp_path / "only-lock")

    archive = tmp_path / "archive"; archive.mkdir()
    out = tmp_path / "out"; out.mkdir()
    target = archive / "checkpoint_000010.pt"; target.write_bytes(b"weights")
    link = out / target.name; link.symlink_to(target)
    (out / "checkpoint_000010.json").write_text("{}")
    assert resume_directory_problem(out, link) is None

    foreign = tmp_path / "foreign"; foreign.mkdir()
    foreign_link = foreign / target.name; foreign_link.symlink_to(target)
    assert resume_directory_problem(out, foreign_link)


def test_existing_checkpoint_problem_refuses_reuse(tmp_path):
    p = tmp_path / "checkpoint_000500.pt"
    assert rc.existing_checkpoint_problem(p, 500) is None
    p.write_bytes(b"foreign checkpoint")
    msg = rc.existing_checkpoint_problem(p, 500)
    assert msg and "refusing to reuse existing checkpoint" in msg and "stale or foreign" in msg
    p.unlink()
    p.with_suffix(".json").write_text("{}")
    msg = rc.existing_checkpoint_problem(p, 500)
    assert msg and "refusing to reuse existing checkpoint" in msg


def test_resume_state_problems_refuse_fresh_ema_or_generator_fallbacks():
    good = {"ema": {"p": "state"}, "rng_python": (3, (), None), "rng_cpu": b"cpu", "rng_flow": b"flow", "rng_cuda": None,
            "clip_stats": {"n": {}, "hit": {}, "peak": {}}}
    assert rc.checkpoint_state_problems(good, "cpu", True) == []
    assert rc.checkpoint_state_problems({**good, "rng_cuda": [b"cuda"]}, "cuda", True) == []
    for field in ("ema", "rng_python", "rng_cpu", "rng_flow", "rng_cuda"):
        bad = dict(good); bad.pop(field)
        assert rc.checkpoint_state_problems(bad, "cpu", True), field
    assert rc.checkpoint_state_problems({**good, "rng_cuda": None}, "cuda", True)
    assert rc.checkpoint_state_problems({**good, "ema": None}, "cpu", True)
    assert rc.checkpoint_state_problems(good, "cpu", False) == []
    assert rc.checkpoint_state_problems({**good, "rng_flow": None}, "cpu", True, require_flow_rng=False) == []
    assert rc.checkpoint_state_problems({**good, "rng_flow": None}, "cpu", True, require_flow_rng=True)
    assert rc.checkpoint_state_problems(good, "cpu", True, require_flow_rng=False)


def test_cuda_rng_state_must_be_a_nonempty_list():
    good = {"ema": {"p": "state"}, "rng_python": (3, (), None), "rng_cpu": b"cpu", "rng_flow": b"flow",
            "rng_cuda": [b"cuda"], "clip_stats": {"n": {}, "hit": {}, "peak": {}}}
    assert rc.checkpoint_state_problems({**good, "rng_cuda": []}, "cuda", True)


def test_resume_clip_stats_must_have_n_hit_and_peak():
    good = {"ema": {"p": "state"}, "rng_python": (3, (), None), "rng_cpu": b"cpu", "rng_flow": b"flow", "rng_cuda": None,
            "clip_stats": {"n": {}, "hit": {}, "peak": {}}}
    assert rc.checkpoint_state_problems(good, "cpu", True) == []
    for bad in (None, {}, {"n": {}, "hit": {}}):
        problems = rc.checkpoint_state_problems({**good, "clip_stats": bad}, "cpu", True)
        assert any("clip_stats" in problem for problem in problems), bad


def test_resume_input_manifest_hashes_must_be_nonempty():
    for bad in (None, ""):
        s = stored(); s["manifests_sha256_by_role"]["donor"] = bad
        current = now(); current["donor"] = bad
        assert any("donor manifest" in problem for problem in rc.resume_input_problems(s, current, "tok", rc.effective_pools_digest(ROWS)))


def test_checkpoint_index_step_must_be_an_exact_integer(tmp_path):
    p = ckpt(tmp_path, 0, index_step=False)
    assert any("names step False" in problem for problem in rc.checkpoint_index_problems(tmp_path, p, 0))


def test_ema_state_must_be_a_nonempty_mapping():
    good = {"ema": {"p": "state"}, "rng_python": (3, (), None), "rng_cpu": b"cpu", "rng_flow": b"flow", "rng_cuda": None,
            "clip_stats": {"n": {}, "hit": {}, "peak": {}}}
    assert rc.checkpoint_state_problems({**good, "ema": True}, "cpu", True)


def test_empty_pool_problems_refuse_positive_requests_and_allow_zero_share():
    assert any("empty replay pool" in p for p in rc.empty_pool_problems({"donor": 10, "replay": 0}, {"donor": 4, "replay": 4}))
    assert rc.empty_pool_problems({"donor": 10, "replay": 0}, {"donor": 4, "replay": 0}) == []          # an intentional zero share
    assert rc.empty_pool_problems({"donor": 10, "replay": 3}, {"donor": 4, "replay": 4}) == []
    assert any("empty contrast pool" in p for p in rc.empty_pool_problems({"donor": 10}, {"donor": 4, "contrast": 2}))   # requested, not listed
    assert rc.empty_pool_problems({}, {"donor": -1}) and rc.empty_pool_problems({}, {"donor": 1.5}) and rc.empty_pool_problems({}, {"donor": True})


def test_stratified_quota_zero_is_caught_as_empty_replay():
    # max_replay_rows // n_languages == 0 leaves no replay rows, while the batch still requests replay rows.
    assert any("empty replay pool" in p for p in rc.empty_pool_problems({"donor": 10, "replay": 0}, {"donor": 2, "replay": 6}))


def test_nonfinite_gradient_norm_refused_before_optimizer_step():
    assert rc.nonfinite_grad_problem(7, 1.5, 0.2) is None
    for b, e in ((float("nan"), 0.2), (1.5, float("inf")), (float("-inf"), float("nan")), (None, 0.2)):
        msg = rc.nonfinite_grad_problem(7, b, e)
        assert msg and "step 7" in msg and "refusing optimizer step" in msg
    assert rc.nonfinite_grad_problem(7, True, 0.2)


def test_recovery_cadence_follows_the_expected_duration():
    assert rc.recovery_cadence_minutes(20) is None and rc.recovery_cadence_minutes(30) is None
    assert rc.recovery_cadence_minutes(30.1) == 15 and rc.recovery_cadence_minutes(60) == 15
    assert rc.recovery_cadence_minutes(61) == 10 and rc.recovery_cadence_minutes(120) == 10
    assert rc.recovery_cadence_minutes(121) == 5 and rc.recovery_cadence_minutes(600) == 5
    for bad in (0, -5, float("nan"), float("inf"), "40", None, True):
        with pytest.raises(ValueError):
            rc.recovery_cadence_minutes(bad)


def test_the_cadence_becomes_one_fixed_step_interval_from_a_measured_step_time():
    assert rc.recovery_interval_steps(20, 0.59) is None                      # 2,000 Kabyle steps: nothing extra
    assert rc.recovery_interval_steps(40, 0.59) == 1500                      # 15 min / 0.59 s = 1,525 -> 1,500
    assert rc.recovery_interval_steps(80, 1.2) == 500                        # 10 min / 1.2 s = 500
    assert rc.recovery_interval_steps(240, 1.2) == 250                       # 5 min / 1.2 s = 250
    assert rc.recovery_interval_steps(240, 30.0) == 50                       # never below one multiple
    for bad in (0, -1, float("nan"), None, True):
        with pytest.raises(ValueError):
            rc.recovery_interval_steps(80, bad)
    with pytest.raises(ValueError):
        rc.recovery_interval_steps(80, 1.2, multiple=0)


def test_scientific_saves_are_reused_and_no_point_is_written_just_before_one():
    assert rc.recovery_steps(4000, None, [2000, 4000]) == []
    assert rc.recovery_steps(4000, 500, [1000, 2000, 3000, 4000]) == [500, 1500, 2500, 3500]      # never on a scientific step
    assert rc.recovery_steps(4000, 1500, [2000, 3000, 4000]) == [1500]                            # 3,000 is scientific: reused, not rewritten
    assert rc.recovery_steps(4000, 500, [4000]) == [500, 1000, 1500, 2000, 2500, 3000, 3500]
    assert rc.recovery_steps(4000, 500, [1600, 4000]) == [500, 1000, 2000, 2500, 3000, 3500]      # 1,500 is 100 steps (a fifth) before 1,600: skipped
    assert rc.recovery_steps(4000, 500, [1700, 4000]) == [500, 1000, 1500, 2000, 2500, 3000, 3500]   # 200 steps before: written
    assert 4000 not in rc.recovery_steps(4000, 500, [])
    assert rc.recovery_steps(1020, 500, [1050]) == [500, 1000]
    with pytest.raises(ValueError):
        rc.recovery_steps(1020, -50, [])


def test_no_stretch_without_a_valid_point_exceeds_the_cadence_by_more_than_a_fifth():
    for total, interval, sci in ((4000, 1500, [2000, 3000, 4000]), (4000, 500, [1000, 2000, 3000, 4000]), (4000, 500, [1600, 4000]), (8000, 250, [8000]), (4000, 500, [3000, 4000])):
        rec = rc.recovery_steps(total, interval, sci)
        assert rc.longest_unprotected_stretch(total, rec, sci) <= 1.2 * interval, (total, interval, sci)
    assert rc.longest_unprotected_stretch(4000, [], [2000, 4000]) == 2000                         # what a 40-minute run has today
    assert rc.longest_unprotected_stretch(0, [], []) == 0
