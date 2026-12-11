#!/usr/bin/env python3
"""Pretrain a shuffled-arm parent with a DECLARED segment map (relational_shuffle.py) instead of the map the parent
trainer derives from its own corpus. The trainer file is not modified and not copied: this launcher replaces
`upbn.phonetics_v2.build_feature_derangement` in memory and then runs the trainer as the main module, so the recipe,
the data path and the checkpoint format are the matched parents' own.

Fail-closed rules: the arm must be hybrid_v3_shuffled; a fresh start only (--resume and --init-from rebuild the
encoder from the checkpoint, where the map already is: resume the run with the trainer itself); every segment key
of the training corpus must be in the map; the map must be the one its report describes (status COMPLETE, same
sha256); the output directory must not exist. A marker PARENT_MAP.json is written before the trainer starts and the
declared map is compared with the map inside the first checkpoint afterwards (check_checkpoint, CPU).
usage: train_parent_map.py --map MAP.json --trainer-root DIR [--check-only CHECKPOINT] -- <parent trainer arguments>
       (DIR holds the `upbn` package the matched parents were trained with)"""
import hashlib
import json
import os
import re
import runpy
import sys

SCHEMA = "upb-parent-map/1"


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_map(path: str) -> tuple[dict, dict]:
    mapping = json.load(open(path, encoding="utf-8"))
    rep = json.load(open(path + ".report.json", encoding="utf-8"))
    if rep.get("status") != "COMPLETE" or rep.get("schema") != "upb-shuffle-map/3":
        raise SystemExit(f"{path}: the map's report is not a COMPLETE upb-shuffle-map/3")
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in mapping.items()):
        raise SystemExit(f"{path}: not a segment map")
    if rep.get("map_sha256") != sha(path):
        raise SystemExit(f"{path}: not the file its report describes (sha256)")
    if rep.get("segments") != len(mapping):
        raise SystemExit(f"{path}: {len(mapping)} entries, its report describes {rep.get('segments')}")
    return mapping, rep


def trainer_args(argv: list[str]) -> dict:
    """The trainer options this launcher must understand (both --opt value and --opt=value)."""
    out, i = {}, 0
    while i < len(argv):
        x = argv[i]
        if x.startswith("--"):
            k, eq, v = x.partition("=")
            if eq:
                out[k] = v
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[k] = argv[i + 1]; i += 1
            else:
                out[k] = True
        i += 1
    return out


def refusals(targs: dict, out_exists) -> list[str]:
    r = []
    if targs.get("--arm") != "hybrid_v3_shuffled":
        r.append(f"--arm is {targs.get('--arm')!r}: a declared map only makes sense for hybrid_v3_shuffled")
    if any(k.startswith(("--res", "--init")) for k in targs):          # the trainer's parser accepts abbreviations
        r.append("--resume / --init-from take the map from the checkpoint: run the trainer itself")
    if not isinstance(targs.get("--out"), str) or not targs["--out"]:
        r.append("no --out")
    elif out_exists(targs["--out"]):
        r.append(f"output directory {targs['--out']} exists")
    return r


def declared_derangement(mapping: dict, log: dict):
    """Replacement for build_feature_derangement(segments, seed): the declared map, restricted to nothing (the
    encoder looks keys up with .get, and acquisition segments must stay in the map). Refuses a corpus key that is
    not covered: that key would keep its true vector, which is the defect this control exists to remove."""
    def build(segments, seed):
        missing = sorted(set(segments) - set(mapping))
        log["calls"] = log.get("calls", 0) + 1
        log["corpus_keys"] = len(set(segments))
        log["trainer_seed_ignored"] = seed
        if missing:
            raise SystemExit(f"declared map does not cover {len(missing)} corpus segments, e.g. {missing[:10]}")
        return dict(mapping)
    return build


def check_checkpoint(ckpt_config: dict, mapping: dict) -> list[str]:
    p = []
    if ckpt_config.get("arm") != "hybrid_v3_shuffled":
        p.append(f"checkpoint arm {ckpt_config.get('arm')!r}")
    got = ckpt_config.get("shuffle_map")
    if got != mapping:
        n = len(set((got or {}).items()) ^ set(mapping.items()))
        p.append(f"the checkpoint's map differs from the declared one ({n} differing entries, {len(got or {})} against {len(mapping)})")
    return p


def planned_steps(targs: dict):
    """(steps, stop_at) as the trainer will read them (its parser accepts unambiguous abbreviations); None when absent."""
    def one(prefixes):
        v = [targs[k] for k in targs if any(k == p or (len(k) > 3 and p.startswith(k)) for p in prefixes)]
        return int(v[-1]) if v and isinstance(v[-1], str) and v[-1].lstrip("-").isdigit() else None
    return one(["--steps"]), one(["--stop-at"])


def verdict(trainer_status, result_step, steps, stop_at) -> str:
    """The marker's status from the trainer's own record (pure). COMPLETE only for a run that was asked to go to the
    end and whose record says it did: a short run is a test, never a parent."""
    short = stop_at is not None and steps is not None and 0 < stop_at < steps
    if trainer_status == "STOPPED":
        return "STOPPED_EARLY"
    if trainer_status != "COMPLETE":
        return "FAILED_NO_TRAINER_RESULT"
    if short or steps is None or result_step != steps:
        return "FAILED_UNEXPECTED_STATUS"
    return "COMPLETE"


def verify_run(out: str, targs: dict, mapping: dict, marker: dict) -> int:
    try:                                                               # the trainer's own record: it exits 0 also when stopped early
        res = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
    except (OSError, ValueError):
        res = {}
    steps, stop_at = planned_steps(targs)
    marker["trainer_status"], marker["trainer_steps"], marker["planned"] = res.get("status"), res.get("steps"), {"steps": steps, "stop_at": stop_at}
    marker["status"] = verdict(res.get("status"), res.get("steps"), steps, stop_at)
    rc = 0 if marker["status"] in ("COMPLETE", "STOPPED_EARLY") else 4
    last = str(res.get("last_checkpoint") or "")
    if last:                                                           # the file the trainer names, nothing else
        path = last if os.path.isabs(last) else os.path.join(out, last)
        if os.path.dirname(os.path.abspath(path)) != os.path.abspath(out) or not os.path.isfile(path):
            marker["status"] = "FAILED_NO_CHECKPOINT"
            return 4
    else:
        cks = sorted((n for n in os.listdir(out) if re.fullmatch(r"checkpoint_\d+\.pt", n)), key=lambda n: int(n[11:-3]))
        if not cks:
            marker["status"] = "FAILED_NO_CHECKPOINT"
            return 4
        path = os.path.join(out, cks[-1])
    import torch
    probs = check_checkpoint(torch.load(path, map_location="cpu", weights_only=False)["cpe_config"], mapping)
    marker["checkpoint_checked"], marker["checkpoint_problems"] = os.path.basename(path), probs
    want = stop_at if marker["status"] == "STOPPED_EARLY" else steps
    m = re.fullmatch(r"checkpoint_(\d+)\.pt", os.path.basename(path))
    if want is not None and (res.get("steps") != want or not m or int(m.group(1)) != want):        # the state checked is the run's LAST one, at the planned step
        marker["status"] = "FAILED_UNEXPECTED_STATUS"
        return 4
    if probs:
        marker["status"] = "FAILED_MAP_NOT_IN_CHECKPOINT"
        return 4
    return rc


def main(argv: list[str]) -> int:
    if "--" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    own, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    opts = trainer_args(own)
    if not isinstance(opts.get("--map"), str) or not isinstance(opts.get("--trainer-root"), str):
        print(__doc__, file=sys.stderr)
        return 2
    mapping, rep = load_map(opts["--map"])
    if isinstance(opts.get("--check-only"), str):
        import torch
        ck = torch.load(opts["--check-only"], map_location="cpu", weights_only=False)
        p = check_checkpoint(ck["cpe_config"], mapping)
        print(json.dumps({"status": "FAILED" if p else "COMPLETE", "problems": p, "map_sha256": sha(opts["--map"])}))
        return 4 if p else 0
    targs = trainer_args(rest)
    r = refusals(targs, os.path.exists)
    if r:
        print("REFUSED: " + "; ".join(r), file=sys.stderr)
        return 5
    root = os.path.abspath(opts["--trainer-root"])
    trainer = os.path.join(root, "upbn", "train.py")
    if not os.path.isfile(trainer):
        print(f"REFUSED: no upbn/train.py under {root}", file=sys.stderr)
        return 5
    sys.path.insert(0, root)
    from upbn import phonetics_v2 as v2
    if os.path.dirname(os.path.abspath(v2.__file__)) != os.path.join(root, "upbn"):
        print(f"REFUSED: upbn imported from {v2.__file__}, not from {root}", file=sys.stderr)
        return 5
    log: dict = {}
    v2.build_feature_derangement = declared_derangement(mapping, log)
    out = targs["--out"]
    os.makedirs(out)
    marker = {"schema": SCHEMA, "map": os.path.abspath(opts["--map"]), "map_sha256": sha(opts["--map"]), "map_mode": rep["mode"], "map_seed": rep["seed_used"],
              "map_entries": len(mapping), "trainer": trainer, "trainer_sha256": sha(trainer), "phonetics_sha256": sha(v2.__file__), "argv": rest, "status": "STARTED"}
    with open(os.path.join(out, "PARENT_MAP.json"), "w", encoding="utf-8") as f:
        json.dump(marker, f, ensure_ascii=False, indent=1)
    sys.argv = [trainer] + rest
    try:
        runpy.run_path(trainer, run_name="__main__")
        rc = 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if rc:
            print(e.code, file=sys.stderr)
    except BaseException as e:                                          # the marker must not stay at STARTED after a crash
        marker.update(status="TRAINER_CRASHED", error=repr(e)[:500], derangement=log)
        with open(os.path.join(out, "PARENT_MAP.json"), "w", encoding="utf-8") as f:
            json.dump(marker, f, ensure_ascii=False, indent=1)
        raise
    marker.update(status="COMPLETE" if rc == 0 else "TRAINER_FAILED", trainer_rc=rc, derangement=log)       # a closed status vocabulary: the queue lists them
    if rc == 0 and log.get("calls") != 1:
        marker["status"] = "FAILED_MAP_NOT_USED"                      # the trainer never asked for the map: the run is NOT this control
        rc = 4
    if rc == 0:                                                        # the map the run really trained with, read back from its last checkpoint
        try:
            rc = verify_run(out, targs, mapping, marker)
        except BaseException as e:                                     # an unreadable checkpoint must not leave the verdict of the trainer alone
            marker.update(status="FAILED_CHECKPOINT_READ", error=repr(e)[:500])
            rc = 4
    with open(os.path.join(out, "PARENT_MAP.json"), "w", encoding="utf-8") as f:
        json.dump(marker, f, ensure_ascii=False, indent=1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
