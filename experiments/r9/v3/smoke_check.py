#!/usr/bin/env python3
"""Verdict of the revision-3 trainer smoke (run_acq3_smoke.sh). Version 2, written after the implementation audit
of 2026-12-10 (`reviews/20261210_neon_r3_audit/`): the first check compared one generator state through a truncated
string, accepted any resume within 1e-4, and passed with a corrected path silently inactive.

Runs judged: A straight 6 steps, every corrected path on; B the same stopped at 3 and resumed; C1, C2 straight
reruns of A (the measure of run-to-run GPU arithmetic); J two steps of the joint scope with the twin margin (the
bridge arm's path); Z two steps of the joint scope without donor rows (the bridge control's path).

Resume (GPU): equal generator states (byte for byte), sampler, optimiser step counts and groups; tensor differences
of model, encoder, EMA and optimiser moments within 3 x the largest difference among the straight runs (floor 1e-7)
AND below a fixed share (5 %) of one learning-rate step; post-resume differences of every logged term within
3 x the rerun differences (floor 1e-7). Every run's log must hold exactly its expected steps: an empty or short log
is a failure, never a vacuous pass. There is no absolute "close enough" branch. Bit-exactness is reported
(`resume_exact`) and is decided on the CPU by run_acq3_cpu_resume.sh, which is a separate gate.

Corrected paths really active in A: the logged flow loss equals p_equal * flow_diag (+ flow_distill on the steps
that compute it) at log-variance 0; anchor terms 0 at step 1 and positive later; margin on a strict subset of the
frames with voice dropout seen; gradient in exactly the trainable groups, each non-zero; no loss-weight tensor in
optimiser or EMA; stored loss-weight tensors unchanged against the weights that were loaded.

usage: smoke_check.py A_DIR B_DIR PARENT C1_DIR C2_DIR J_DIR Z_DIR -> A_DIR/../smoke.json, exit 0 / 4"""
from __future__ import annotations

import json
import sys

import torch

PARTS = ("model", "cpe", "ema")
TERMS = ("total", "flow", "flow_diag", "flow_distill", "eos", "twin", "twin_gap", "anchor_z", "anchor_eos", "loss")
LR_SHARE = 0.05                      # a resume may differ from a straight run by at most this share of one lr step


def tensor_diff(x: dict, y: dict) -> float:
    if set(x) != set(y):
        return float("inf")
    return max([float((x[k].double() - y[k].double()).abs().max()) for k in x] or [0.0])


def opt_moments_diff(x: dict, y: dict) -> float:
    sx, sy = x["state"], y["state"]
    if set(sx) != set(sy):
        return float("inf")
    return max([float((sx[i][k].double() - sy[i][k].double()).abs().max()) for i in sx for k in ("exp_avg", "exp_avg_sq")] or [0.0])


def opt_structure_equal(x: dict, y: dict) -> bool:
    steps = lambda o: {i: int(s["step"]) for i, s in o["state"].items()}  # noqa: E731
    return steps(x) == steps(y) and x["param_groups"] == y["param_groups"]


def states_equal(x: dict, y: dict, need_cuda: bool) -> bool:
    """Every generator byte for byte, and the sampler. A missing state on either side is a difference."""
    fx, fy = x.get("rng_flow"), y.get("rng_flow")
    cx, cy = x.get("rng_cuda") or [], y.get("rng_cuda") or []
    return (torch.equal(x["rng_cpu"], y["rng_cpu"]) and x["rng_python"] == y["rng_python"]
            and fx is not None and fy is not None and torch.equal(fx, fy)
            and len(cx) == len(cy) and (len(cx) > 0 or not need_cuda) and all(torch.equal(u, v) for u, v in zip(cx, cy))
            and x.get("completed_passes") == y.get("completed_passes")
            and json.dumps(x.get("acq_sampler"), sort_keys=True, default=str) == json.dumps(y.get("acq_sampler"), sort_keys=True, default=str))


def term_diff(tx: list[dict], ty: list[dict], after: int = 0) -> float:
    x, y = {t["step"]: t for t in tx}, {t["step"]: t for t in ty}
    steps = [s for s in x if s in y and s > after]
    if not steps or {s for s in x if s > after} != {s for s in y if s > after}:
        return float("inf")
    worst = 0.0
    for s in steps:
        for k in TERMS:
            u, v = x[s].get(k), y[s].get(k)
            if (u is None) != (v is None):
                return float("inf")                  # e.g. the distillation term computed in one run and not the other
            if u is not None:
                worst = max(worst, abs(u - v))
    return worst


def flow_identity_error(tel: list[dict], p_equal: float, distill_weight: float) -> float:
    """max |flow - (p_equal * flow_diag + distill_weight * flow_distill)|: zero only at log-variance exactly 0."""
    return max([abs(t["flow"] - (p_equal * t["flow_diag"] + (distill_weight * t["flow_distill"] if t["flow_distill"] is not None else 0.0)))
                for t in tel] or [float("inf")])           # an empty log proves nothing


def gradient_groups_ok(tel: list[dict], cfg: dict) -> bool:
    """Every logged step carries the group norms, for exactly the trainable groups, each non-zero. No record, or a
    record without the norms, is a failure (an empty log satisfied the first version: second review 2026-12-10)."""
    want = set(cfg["trainable_by_group"])
    return (bool(tel) and "flow_objective" not in want
            and all(isinstance(t.get("grad_norm_by_group"), dict) and set(t["grad_norm_by_group"]) == want
                    and all(v > 0 for v in t["grad_norm_by_group"].values()) for t in tel))


def steps_of(tel: list[dict]) -> list[int]:
    return [t.get("step") for t in tel]


def judge(d: dict) -> dict:
    """d: checkpoints a3, b3, a6, b6, c6 (list), loaded parent weights `loaded`, telemetry a / b / c (list of lists),
    configs cfg_a / cfg_j / cfg_z, telemetry j / z, lr_backbone, lr_encoder, need_cuda."""
    a6, b6 = d["a6"], d["b6"]
    straight = [a6] + list(d["c6"])
    pairs = [(straight[i], straight[j]) for i in range(len(straight)) for j in range(i + 1, len(straight))]
    c: dict = {"check_version": 2, "straight_runs": len(straight)}
    for part in PARTS:
        c[f"resume_{part}_max_abs_diff"] = tensor_diff(a6[part], b6[part])
        c[f"rerun_{part}_max_abs_diff"] = max(tensor_diff(x[part], y[part]) for x, y in pairs)
    c["resume_optimizer_max_abs_diff"] = opt_moments_diff(a6["optimizer"], b6["optimizer"])
    c["rerun_optimizer_max_abs_diff"] = max(opt_moments_diff(x["optimizer"], y["optimizer"]) for x, y in pairs)
    c["resume_optimizer_structure_equal"] = opt_structure_equal(a6["optimizer"], b6["optimizer"])
    c["resume_states_equal"] = states_equal(a6, b6, d["need_cuda"])
    c["rerun_states_equal"] = all(states_equal(x, y, d["need_cuda"]) for x, y in pairs)
    c["stopped_step3_states_equal"] = states_equal(d["a3"], d["b3"], d["need_cuda"])
    tel_straight = [d["tel_a"]] + list(d["tel_c"])
    c["post_resume_terms_max_abs_diff"] = term_diff(d["tel_a"], d["tel_b"], after=3)
    c["rerun_terms_max_abs_diff"] = max(term_diff(tel_straight[i], tel_straight[j])
                                        for i in range(len(tel_straight)) for j in range(i + 1, len(tel_straight)))
    c["telemetry_steps"] = {"A": [t["step"] for t in d["tel_a"]], "B": [t["step"] for t in d["tel_b"]]}
    caps = {"model": LR_SHARE * d["lr_backbone"], "cpe": LR_SHARE * d["lr_encoder"], "ema": LR_SHARE * d["lr_encoder"]}
    c["resume_lr_caps"] = caps
    within = lambda k, noise_key: c[f"resume_{k}_max_abs_diff"] <= 3 * max(c[noise_key], 1e-7)  # noqa: E731
    c["telemetry_complete"] = (steps_of(d["tel_a"]) == [1, 2, 3, 4, 5, 6] and steps_of(d["tel_b"]) == [1, 2, 3, 4, 5, 6]
                               and all(steps_of(t) == [1, 2, 3, 4, 5, 6] for t in d["tel_c"])
                               and steps_of(d["tel_j"]) == [1, 2] and steps_of(d["tel_z"]) == [1, 2])
    c["resume_exact"] = (all(c[f"resume_{k}_max_abs_diff"] == 0 for k in PARTS) and c["resume_optimizer_max_abs_diff"] == 0
                         and c["resume_states_equal"] and c["resume_optimizer_structure_equal"]
                         and c["stopped_step3_states_equal"] and c["post_resume_terms_max_abs_diff"] == 0)
    c["resume_equals_rerun"] = (
        c["resume_states_equal"] and c["rerun_states_equal"] and c["stopped_step3_states_equal"]
        and c["resume_optimizer_structure_equal"] and len(straight) >= 3
        and all(within(k, f"rerun_{k}_max_abs_diff") for k in PARTS)
        and c["resume_optimizer_max_abs_diff"] <= 3 * max(c["rerun_optimizer_max_abs_diff"], 1e-7)
        and all(c[f"resume_{k}_max_abs_diff"] < caps[k] for k in PARTS)
        and c["post_resume_terms_max_abs_diff"] <= 3 * max(c["rerun_terms_max_abs_diff"], 1e-7))

    # corrected paths really active (run A)
    cfg, tel = d["cfg_a"], d["tel_a"]
    c["loss_weight_in_ema"] = [k for k in a6["ema"] if "w_s_t" in k]
    c["loss_weight_keys_in_checkpoint"] = sorted(k for k in a6["model"] if "w_s_t" in k)
    c["loss_weight_changed_vs_loaded_parent"] = (max(float((a6["model"][k].double() - d["loaded"][k].double().to(a6["model"][k].device)).abs().max())
                                                     for k in c["loss_weight_keys_in_checkpoint"])
                                                 if c["loss_weight_keys_in_checkpoint"] else float("inf"))
    c["optimizer_tensors"] = sum(len(g["params"]) for g in a6["optimizer"]["param_groups"])
    c["flow_weight"] = cfg["flow_weight"]
    c["flow_identity_max_abs_err"] = max(flow_identity_error(t, d["p_equal"], d["distill_weight"]) for t in (tel, d["tel_j"], d["tel_z"]))
    c["distill_steps_seen"] = sum(t["flow_distill"] is not None for t in tel + d["tel_j"] + d["tel_z"])
    c["anchor_active"] = tel[0]["anchor_z"] == 0.0 and tel[0]["anchor_eos"] == 0.0 and tel[-1]["anchor_z"] > 0 and tel[-1]["anchor_eos"] > 0
    c["twin_local_and_voice_dropped"] = (all(0.0 < t["twin_frames"] < 0.5 for t in tel) and sum(t["twin_dropped_voice"] for t in tel) > 0
                                         and all(t.get("twin_scale") == d["p_equal"] for t in tel))
    c["gradient_groups_exact"] = gradient_groups_ok(tel, cfg)
    c["trainable_by_group"] = cfg["trainable_by_group"]
    c["selective_scope_exact"] = set(cfg["trainable_by_group"]) == {"flow_net", "layer_00", "layer_01", "layer_23", "out_eos", "upb_encoder"}
    c["recipe_revision"] = cfg.get("recipe_revision")
    c["history_noise_configured"] = cfg.get("history_noise", 0) > 0

    # the bridge arms' own paths
    cj, cz = d["cfg_j"], d["cfg_z"]
    layers = {f"layer_{i:02d}" for i in range(24)}
    c["joint_scope_groups"] = sorted(set(cj["trainable_by_group"]) - layers)
    c["joint_twin_path_ok"] = (len(d["tel_j"]) == 2 and layers <= set(cj["trainable_by_group"]) and {"flow_net", "out_eos", "input_linear", "upb_encoder"} <= set(cj["trainable_by_group"])
                               and "flow_objective" not in cj["trainable_by_group"] and gradient_groups_ok(d["tel_j"], cj)
                               and all(t.get("twin") is not None and t.get("twin_frames") == 1.0 and t.get("twin_scale") == d["p_equal"]
                                       for t in d["tel_j"]))
    c["joint_replay_only_path_ok"] = (len(d["tel_z"]) == 2 and cz["donor_rows_per_step"] == 0 and cz["trainable_by_group"] == cj["trainable_by_group"]
                                      and gradient_groups_ok(d["tel_z"], cz)
                                      and all("twin" not in t and "anchor_z" not in t and t.get("donor_passes") == 0 for t in d["tel_z"]))
    c["last_step_terms"] = {k: tel[-1].get(k) for k in TERMS + ("twin_frames", "twin_gap_diag")}
    ok = ((c["resume_exact"] or c["resume_equals_rerun"]) and c["telemetry_complete"]
          and not c["loss_weight_in_ema"] and c["loss_weight_changed_vs_loaded_parent"] == 0
          and c["flow_identity_max_abs_err"] < 1e-5 and c["distill_steps_seen"] > 0
          and c["anchor_active"] and c["twin_local_and_voice_dropped"] and c["gradient_groups_exact"]
          and c["selective_scope_exact"] and c["recipe_revision"] == 3 and c["history_noise_configured"]
          and c["joint_twin_path_ok"] and c["joint_replay_only_path_ok"])
    c["status"] = "COMPLETE" if ok else "FAILED"
    return c


def load(a_dir, b_dir, parent, c_dirs, j_dir, z_dir) -> dict:
    ck = lambda d, s: torch.load(f"{d}/checkpoint_{s:06d}.pt", map_location="cpu", weights_only=False)  # noqa: E731
    tel = lambda d: [json.loads(line) for line in open(f"{d}/train_telemetry.jsonl")]  # noqa: E731
    cfg = lambda d: json.load(open(f"{d}/config.json"))  # noqa: E731
    p = torch.load(parent, map_location="cpu", weights_only=False)
    cfg_a = cfg(a_dir)
    loaded = dict(p["model"])
    if cfg_a["parent_weights"] == "ema":             # what the trainer loaded: EMA over raw, in the raw tensor's dtype
        loaded.update({k.split(".", 1)[1]: t.to(loaded[k.split(".", 1)[1]].dtype) for k, t in p["ema"].items() if k.startswith("model.")})
    return {"a3": ck(a_dir, 3), "b3": ck(b_dir, 3), "a6": ck(a_dir, 6), "b6": ck(b_dir, 6), "c6": [ck(c, 6) for c in c_dirs],
            "loaded": loaded, "tel_a": tel(a_dir), "tel_b": tel(b_dir), "tel_c": [tel(c) for c in c_dirs],
            "cfg_a": cfg_a, "cfg_j": cfg(j_dir), "cfg_z": cfg(z_dir), "tel_j": tel(j_dir), "tel_z": tel(z_dir),
            "lr_backbone": cfg_a["lr_backbone"], "lr_encoder": cfg_a["lr_encoder"], "need_cuda": cfg_a["device"] == "cuda",
            "p_equal": 0.75, "distill_weight": 1.0}   # LSD defaults of the base recipe: (1 - p_equal) / distill_prob = 1


def main() -> int:
    a_dir, b_dir, parent, c1, c2, j_dir, z_dir = sys.argv[1:8]
    checks = judge(load(a_dir, b_dir, parent, [c1, c2], j_dir, z_dir))
    import os
    tmp = a_dir + "/../smoke.json.tmp"
    with open(tmp, "w") as f:
        json.dump(checks, f, indent=1, default=str)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, a_dir + "/../smoke.json")
    print(json.dumps(checks, indent=1, default=str))
    return 0 if checks["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main())
