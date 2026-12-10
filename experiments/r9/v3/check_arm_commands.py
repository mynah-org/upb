#!/usr/bin/env python3
"""Every revision-3 training command of a campaign stage states its recipe explicitly (audit ledger NA-I13a: the
revision-3 defaults differ from revision 2: multiplier 1 instead of 4, no selective layers, EMA parent; an arm that
relied on a default would change recipe silently). Checked on the queue entries themselves, before release.

Required in every `run_acq3_train.sh` command: --scope, --steps, --save-every, --max-donor-rows, --max-replay-rows,
--parent-weights, --flow-batch-multiplier, --seed; with --scope selective also --selective-modules (and
--selective-layers when layers are trained is the author's statement: its absence means none). An option given
twice is an error. Entries must pin the source digest and carry the ledger gate of the stage in their preflight.

usage: check_arm_commands.py QUEUE.json ID_PREFIX STAGE SOURCES_DIGEST OUT.json   exit 0 / 4"""
from __future__ import annotations

import json
import os
import shlex
import sys

REQUIRED = ("--scope", "--steps", "--save-every", "--max-donor-rows", "--max-replay-rows", "--parent-weights", "--flow-batch-multiplier", "--seed")


def problems_of(entry: dict, stage: str, digest: str) -> list[str]:
    cmd = entry["command"]
    if "run_acq3_train.sh" not in cmd:
        return []
    part = cmd[cmd.index("run_acq3_train.sh"):]
    tokens = shlex.split(part.split("&&")[0])
    opts = [t.split("=")[0] for t in tokens if t.startswith("--")]
    out = [f"{o} not stated" for o in REQUIRED if o not in opts]
    out += [f"{o} given twice" for o in sorted(set(opts)) if opts.count(o) > 1]
    if "--scope" in tokens and tokens[tokens.index("--scope") + 1] == "selective" and "--selective-modules" not in opts:
        out.append("--selective-modules not stated for the selective scope")
    pre = entry.get("preflight", "")
    if digest not in pre:
        out.append("source digest not pinned in the preflight")
    if "audit_ledger.py gate" not in pre or f" {stage} " not in pre:
        out.append(f"ledger gate of stage {stage} not in the preflight")
    return out


def main(argv: list[str]) -> int:
    queue, prefix, stage, digest, out = argv[:5]
    entries = [e for e in json.load(open(queue)) if e["id"].startswith(prefix)]
    trains = {e["id"]: problems_of(e, stage, digest) for e in entries if "run_acq3_train.sh" in e["command"]}
    import time
    res = {"schema": "upb-arm-commands/2", "stage": stage, "prefix": prefix, "entries": len(entries), "training_entries": trains,
           "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sources_digest": digest,
           "status": "COMPLETE" if trains and not any(trains.values()) else "FAILED"}
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
