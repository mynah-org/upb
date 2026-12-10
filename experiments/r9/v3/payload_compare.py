#!/usr/bin/env python3
"""Whole-payload comparison of two trainer checkpoints and their logs (CPU; used by run_acq3_cpu_powercut.sh).
Same rules as the CPU resume experiment: every tensor, optimiser state and mapping, every generator, sampler, encoder
configuration, clip statistics, provenance, stored configuration except the fields that name the run, every logged
field except the wall clock; a payload key that is not compared is a failure.
usage: payload_compare.py A_DIR B_DIR STEP [--ignore-config KEY ...] -> JSON on stdout, exit 0 identical / 4"""
import json
import sys

import torch

RUN_ONLY = {"out", "resume", "stop_at", "resumes"}


def compare(x, y, ignore=()):
    out = {}
    canon = lambda v: json.dumps(v, sort_keys=True, default=str)  # noqa: E731
    for part in ("model", "cpe", "ema"):
        out[part] = (max([float((x[part][k].double() - y[part][k].double()).abs().max()) for k in x[part]] or [0.0])
                     if set(x[part]) == set(y[part]) else float("inf"))
    sx, sy = x["optimizer"]["state"], y["optimizer"]["state"]
    out["optimizer_state"] = (max(float((sx[i][k].double() - sy[i][k].double()).abs().max()) if torch.is_tensor(sx[i][k]) else float(sx[i][k] != sy[i][k])
                                  for i in sx for k in sx[i]) if set(sx) == set(sy) else float("inf"))
    out["optimizer_groups_equal"] = canon(x["optimizer"]["param_groups"]) == canon(y["optimizer"]["param_groups"])
    out["rng_cpu_equal"] = torch.equal(x["rng_cpu"], y["rng_cpu"])
    out["rng_python_equal"] = x["rng_python"] == y["rng_python"]
    fx, fy = x.get("rng_flow"), y.get("rng_flow")
    out["rng_flow_equal"] = fx is not None and fy is not None and torch.equal(fx, fy)
    out["rng_cuda_equal"] = canon(x.get("rng_cuda")) == canon(y.get("rng_cuda"))
    out["sampler_equal"] = canon(x["acq_sampler"]) == canon(y["acq_sampler"])
    cfg = lambda c: {k: v for k, v in c["config"].items() if k not in RUN_ONLY | set(ignore)}  # noqa: E731
    rest = ("step", "schema", "cpe_config", "clip_stats", "parent", "completed_passes", "exposure_rows", "sampler_order", "sampler_pos")
    out["rest_equal"] = {k: canon(x.get(k)) == canon(y.get(k)) for k in rest}
    out["config_differences"] = sorted(k for k in set(cfg(x)) | set(cfg(y)) if canon(cfg(x).get(k)) != canon(cfg(y).get(k)))
    compared = {"model", "cpe", "ema", "optimizer", "rng_cpu", "rng_python", "rng_flow", "rng_cuda", "acq_sampler", "config", *rest}
    out["payload_keys_not_compared"] = sorted((set(x) | set(y)) - compared)
    out["bit_identical"] = (all(out[k] == 0.0 for k in ("model", "cpe", "ema", "optimizer_state")) and out["optimizer_groups_equal"]
                            and out["rng_cpu_equal"] and out["rng_python_equal"] and out["rng_flow_equal"] and out["rng_cuda_equal"]
                            and out["sampler_equal"] and all(out["rest_equal"].values()) and not out["config_differences"]
                            and not out["payload_keys_not_compared"])
    return out


def logs_equal(a_dir, b_dir, name):
    def recs(d):
        return [{k: v for k, v in json.loads(line).items() if k != "elapsed_s"} for line in open(f"{d}/{name}")]
    return recs(a_dir) == recs(b_dir)


def main():
    a_dir, b_dir, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ignore = [sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--ignore-config"]
    load = lambda d: torch.load(f"{d}/checkpoint_{step:06d}.pt", map_location="cpu", weights_only=False)  # noqa: E731
    res = {"checkpoint": compare(load(a_dir), load(b_dir), ignore), "telemetry_equal": logs_equal(a_dir, b_dir, "train_telemetry.jsonl"),
           "progress_equal": logs_equal(a_dir, b_dir, "progress.jsonl")}
    res["identical"] = res["checkpoint"]["bit_identical"] and res["telemetry_equal"] and res["progress_equal"]
    print(json.dumps(res, indent=1))
    return 0 if res["identical"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
