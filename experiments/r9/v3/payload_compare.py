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


def deep_diff(x, y, path="", out=None, ignore=()):
    """Every place where two payloads differ, recursively: key sets of every nested dict, lengths, tensors bit for bit,
    leaves. `ignore`: dotted paths to skip. No key of either side is left uncompared."""
    out = [] if out is None else out
    if path in ignore:
        return out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(map(str, x)) | set(map(str, y))):
            kx = next((kk for kk in x if str(kk) == k), None); ky = next((kk for kk in y if str(kk) == k), None)
            if kx is None or ky is None:
                if f"{path}.{k}".lstrip(".") not in ignore:
                    out.append(f"{path}.{k}: only in {'first' if ky is None else 'second'}".lstrip("."))
            else:
                deep_diff(x[kx], y[ky], f"{path}.{k}".lstrip("."), out, ignore)
    elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            out.append(f"{path}: length {len(x)} against {len(y)}")
        else:
            for i, (a, b) in enumerate(zip(x, y)):
                deep_diff(a, b, f"{path}[{i}]", out, ignore)
    elif torch.is_tensor(x) and torch.is_tensor(y):
        if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
            out.append(f"{path}: tensors differ")
    elif type(x) is not type(y) or x != y:
        if not (isinstance(x, float) and isinstance(y, float) and x != x and y != y):      # NaN == NaN here
            out.append(f"{path}: {str(x)[:40]!r} against {str(y)[:40]!r}")
    return out


def strict(a_dir, b_dir, ignore_config=()):
    """Strict comparison of two run directories: every checkpoint step BOTH hold (and the same set of steps unless
    one run saved step 0 and the other did not), whole payload; results.json; telemetry; progress."""
    import glob
    import os
    steps = lambda d: sorted(int(os.path.basename(p)[11:17]) for p in glob.glob(f"{d}/checkpoint_*.pt"))  # noqa: E731
    sa, sb = steps(a_dir), steps(b_dir)
    ignore = {f"config.{k}" for k in RUN_ONLY | set(ignore_config)} | {"config.options.no_initial_save"}
    res = {"steps": [sa, sb], "steps_comparable": [s for s in sa if s in sb], "checkpoint_differences": {}}
    for s in res["steps_comparable"]:
        x = torch.load(f"{a_dir}/checkpoint_{s:06d}.pt", map_location="cpu", weights_only=False)
        y = torch.load(f"{b_dir}/checkpoint_{s:06d}.pt", map_location="cpu", weights_only=False)
        res["checkpoint_differences"][s] = deep_diff(x, y, ignore=ignore)[:20]
    ra, rb = json.load(open(f"{a_dir}/results.json")), json.load(open(f"{b_dir}/results.json"))
    r_ignore = {"elapsed_s", "last_checkpoint"} | {f"config.{k}" for k in RUN_ONLY | set(ignore_config)} | {"config.options.no_initial_save"}
    res["results_differences"] = deep_diff(ra, rb, ignore=r_ignore)[:20]
    res["telemetry_equal"] = logs_equal(a_dir, b_dir, "train_telemetry.jsonl")
    res["progress_equal"] = logs_equal(a_dir, b_dir, "progress.jsonl")
    extra = set(sa) ^ set(sb)
    res["identical"] = (bool(res["steps_comparable"]) and max(sa) == max(sb) and extra <= {0} and not any(res["checkpoint_differences"].values())
                        and not res["results_differences"] and res["telemetry_equal"] and res["progress_equal"])
    return res


def logs_equal(a_dir, b_dir, name):
    def recs(d):
        return [{k: v for k, v in json.loads(line).items() if k != "elapsed_s"} for line in open(f"{d}/{name}")]
    return recs(a_dir) == recs(b_dir)


def main():
    ignore = [sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--ignore-config"]
    if sys.argv[1] == "--strict":                              # payload_compare.py --strict OUT.json LABEL=A_DIR:B_DIR ...
        import time
        out, pairs = sys.argv[2], [a for a in sys.argv[3:] if "=" in a]
        res = {"schema": "upb-strict-compare/1", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pairs": {}}
        for pair in pairs:
            label, dirs = pair.split("=", 1)
            a_dir, b_dir = dirs.split(":")
            res["pairs"][label] = strict(a_dir, b_dir, ignore)
            res.setdefault("sources", json.load(open(f"{a_dir}/config.json")).get("sources"))
            if json.load(open(f"{b_dir}/config.json")).get("sources") != res["sources"]:
                res["pairs"][label]["identical"] = False; res["pairs"][label]["sources_differ"] = True
        res["status"] = "COMPLETE" if pairs and all(p["identical"] for p in res["pairs"].values()) else "FAILED"
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps({k: (v if k != "pairs" else {a: {"identical": b["identical"], "steps": b["steps"], "diffs": sum(map(len, b["checkpoint_differences"].values())) + len(b["results_differences"])} for a, b in v.items()}) for k, v in res.items() if k != "sources"}, indent=1))
        return 0 if res["status"] == "COMPLETE" else 4
    a_dir, b_dir, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
    load = lambda d: torch.load(f"{d}/checkpoint_{step:06d}.pt", map_location="cpu", weights_only=False)  # noqa: E731
    res = {"checkpoint": compare(load(a_dir), load(b_dir), ignore), "telemetry_equal": logs_equal(a_dir, b_dir, "train_telemetry.jsonl"),
           "progress_equal": logs_equal(a_dir, b_dir, "progress.jsonl")}
    res["identical"] = res["checkpoint"]["bit_identical"] and res["telemetry_equal"] and res["progress_equal"]
    print(json.dumps(res, indent=1))
    return 0 if res["identical"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
