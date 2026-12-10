"""Mutation power of the revision-3 smoke verdict (v3/smoke_check.py): each way a resume or a corrected path can be
silently broken must turn the verdict to FAILED. The first version of the check passed all of these (implementation
audit 2026-12-10, D-01 / D-02 / D-03)."""
import copy
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parents[1]
PATH = next(p for p in (HERE / "experiments" / "r9" / "v3" / "smoke_check.py", HERE / "smoke_check.py") if p.exists())  # repo / deployed
spec = importlib.util.spec_from_file_location("smoke_check", PATH)
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

GROUPS = ["flow_net", "layer_00", "layer_01", "layer_23", "out_eos", "upb_encoder"]
JOINT = sorted([f"layer_{i:02d}" for i in range(24)] + ["flow_net", "out_eos", "input_linear", "out_norm", "upb_encoder", "other_backbone"])


def ckpt(step, jitter=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = {"flow_lm.a": torch.randn(4, 4, generator=g), "flow.w_s_t.6.bias": torch.full((1,), 0.0675)}
    flow = torch.Generator().manual_seed(0)
    for _ in range(step):
        torch.rand((), generator=flow)
    add = lambda t: t + jitter  # noqa: E731
    return {"model": {"flow_lm.a": add(w["flow_lm.a"]), "flow.w_s_t.6.bias": w["flow.w_s_t.6.bias"]},
            "cpe": {"x": add(torch.ones(3))}, "ema": {"model.flow_lm.a": add(w["flow_lm.a"]), "cpe.x": add(torch.ones(3))},
            "optimizer": {"state": {0: {"step": torch.tensor(float(step)), "exp_avg": add(torch.ones(2)), "exp_avg_sq": add(torch.ones(2))}},
                          "param_groups": [{"lr": 1e-5, "params": [0]}]},
            "rng_cpu": torch.arange(8, dtype=torch.uint8), "rng_python": (3, (1, 2), None), "rng_flow": flow.get_state(),
            "rng_cuda": [torch.arange(4, dtype=torch.uint8)], "completed_passes": 1, "acq_sampler": {"donor": [[1, 2], 1, 1]}}


def telem(steps, groups, twin=True, anchor=True, frames=0.25):
    out = []
    for s in steps:
        diag, dist = 0.5 + 0.01 * s, (0.005 if s % 3 == 0 else None)
        t = {"step": s, "flow_diag": diag, "flow_distill": dist, "flow": 0.75 * diag + (dist or 0.0), "eos": 0.02,
             "loss": 0.4, "total": 0.4, "grad_norm_by_group": {g: 0.1 for g in groups}, "donor_passes": 1 if twin else 0}
        if twin:
            t.update({"twin": 0.05, "twin_gap": 0.0, "twin_frames": frames, "twin_dropped_voice": 1, "twin_scale": 0.75})
        if anchor:
            t.update({"anchor_z": 0.0 if s == 1 else 1e-3, "anchor_eos": 0.0 if s == 1 else 2e-3})
        out.append(t)
    return out


def data():
    cfg = lambda groups, donor: {"trainable_by_group": dict.fromkeys(groups, 1), "flow_weight": {}, "recipe_revision": 3,  # noqa: E731
                                 "history_noise": 0.15, "donor_rows_per_step": donor}
    a6 = ckpt(6)
    return {"a3": ckpt(3), "b3": ckpt(3), "a6": a6, "b6": ckpt(6, 1e-7), "c6": [ckpt(6, 5e-8), ckpt(6, -5e-8)],
            "loaded": {"flow.w_s_t.6.bias": torch.full((1,), 0.0675)},
            "tel_a": telem(range(1, 7), GROUPS), "tel_b": telem(range(1, 7), GROUPS), "tel_c": [telem(range(1, 7), GROUPS)] * 2,
            "cfg_a": cfg(GROUPS, 4), "cfg_j": cfg(JOINT, 4), "cfg_z": cfg(JOINT, 0),
            "tel_j": telem((1, 2), JOINT, anchor=False, frames=1.0), "tel_z": telem((1, 2), JOINT, twin=False, anchor=False),
            "lr_backbone": 1e-5, "lr_encoder": 2e-4, "need_cuda": True, "p_equal": 0.75, "distill_weight": 1.0}


def test_sound_runs_pass():
    c = sc.judge(data())
    assert c["status"] == "COMPLETE" and c["resume_equals_rerun"] and not c["resume_exact"]


def break_flow_generator(d):
    torch.rand((), generator=(g := torch.Generator().manual_seed(0))); d["b6"]["rng_flow"] = g.get_state()   # one draw instead of six


def break_ema(d):
    d["b6"]["ema"]["cpe.x"] = d["b6"]["ema"]["cpe.x"] + 5e-6           # EMA restarted from the live weights (audit: about 5e-6)


def break_adam(d):
    d["b6"]["model"]["flow_lm.a"] = d["b6"]["model"]["flow_lm.a"] + 6e-5   # lost moments: below the old 1e-4 limit


def break_opt_step(d):
    d["b6"]["optimizer"]["state"][0]["step"] = torch.tensor(3.0)


def break_cuda_state(d):
    d["b6"]["rng_cuda"] = []


def break_weight(d):
    for t in d["tel_a"]:
        t["flow"] = 0.75 * t["flow_diag"] * 1.0698 - 0.75 * 0.0675 + (t["flow_distill"] or 0.0)   # weight frozen at 0.0675, not 0


def break_anchor(d):
    for t in d["tel_a"]:
        t["anchor_z"] = t["anchor_eos"] = 0.0


def break_frames(d):
    for t in d["tel_a"]:
        t["twin_frames"] = 1.0


def break_units(d):
    for t in d["tel_a"]:
        t["twin_scale"] = 1.0


def break_scope(d):
    for t in d["tel_a"]:
        t["grad_norm_by_group"]["layer_02"] = 0.1


def break_dead_group(d):
    for t in d["tel_a"]:
        t["grad_norm_by_group"]["flow_net"] = 0.0


def break_post_resume_loss(d):
    d["tel_b"][4]["flow"] += 1e-4


def break_distill_cadence(d):
    d["tel_b"][5]["flow_distill"] = None


def break_ema_weight_key(d):
    d["a6"]["ema"]["model.flow.w_s_t.6.bias"] = torch.zeros(1)


def break_joint(d):
    d["cfg_j"]["trainable_by_group"]["flow_objective"] = 1


def break_replay_only(d):
    for t in d["tel_z"]:
        t["donor_passes"] = 1


def break_empty_joint_log(d):
    d["tel_j"] = []


def break_empty_replay_only_log(d):
    d["tel_z"] = []


def break_short_log(d):
    d["tel_a"], d["tel_b"] = d["tel_a"][:5], d["tel_b"][:5]


def break_missing_group_norms(d):
    for t in d["tel_j"]:
        del t["grad_norm_by_group"]


def break_small_term_drift(d):
    d["tel_b"][4]["eos"] += 5e-7                     # above 3 x the 1e-7 floor (the first v2 floor, 1e-6, let it pass)


def break_two_runs_only(d):
    d["c6"], d["tel_c"] = d["c6"][:1], d["tel_c"][:1]


@pytest.mark.parametrize("mutation", [break_flow_generator, break_ema, break_adam, break_opt_step, break_cuda_state, break_weight,
                                      break_anchor, break_frames, break_units, break_scope, break_dead_group,
                                      break_post_resume_loss, break_distill_cadence, break_ema_weight_key, break_joint,
                                      break_replay_only, break_two_runs_only, break_empty_joint_log,
                                      break_empty_replay_only_log, break_short_log, break_missing_group_norms,
                                      break_small_term_drift])
def test_every_silent_failure_is_caught(mutation):
    d = data()
    mutation(d)
    assert sc.judge(d)["status"] == "FAILED", mutation.__name__


def test_truncated_string_comparison_would_not_have_seen_the_generator():
    g = torch.Generator().manual_seed(0)
    s0 = g.get_state(); torch.rand((), generator=g); s1 = g.get_state()
    assert str(s0) == str(s1) and not torch.equal(s0, s1)      # the defect of the first check, kept as a reminder
