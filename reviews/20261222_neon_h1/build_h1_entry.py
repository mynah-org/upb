"""Generate the H1 T01 training queue entry by cloning the D3a TRAIN
entry (SA-E1-DGX-SEQSTEP5D3AAR-23-TRAIN) with sec.67 changes:
  - replay manifest -> sb-trimmed build (dgx1 H1PHASE0 output)
  - donor manifest unchanged (verbatim R1, sec.67 amendment)
  - steps 3000 -> 1000, save-every 500,1000
  - run name SEQSTEP5D3AAR-S23 -> H1T01-S23
  - stage estimate 1.3h -> 0.5h
Usage: build_h1_entry.py <d3a_train_entry.json>
Prints one-entry JSON list to stdout (pipe to qadd.py on dgx1).
"""
import json
import sys

RUN = "H1T01-S23"
REPLAY = "/home/gabriele/upb-runtime/exp/nc1/H1PHASE0/trimmed/replay_h1.jsonl"


def main():
    e = json.load(open(sys.argv[1]))
    cmd = e["command"]
    cmd = cmd.replace(
        "UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl",
        f"UPB_REPLAY_MANIFEST={REPLAY}")
    cmd = cmd.replace("UPB_STAGE_ESTIMATE_H=1.3", "UPB_STAGE_ESTIMATE_H=0.5")
    cmd = cmd.replace("SEQSTEP5D3AAR-S23", RUN)
    cmd = cmd.replace("--steps 3000", "--steps 1000")
    cmd = cmd.replace("--save-every 500,1000,1500,2000,2500,3000",
                      "--save-every 500,1000")
    assert RUN in cmd and "replay_h1.jsonl" in cmd and "--steps 3000" not in cmd
    entry = {
        "id": "SA-E1-DGX-H1T01-23-TRAIN",
        "status": "PENDING",
        "command": cmd,
        "depends": [],
        "pass_statuses": ["COMPLETE"],
        "expect": {"version": 1, "stages": [
            {"name": "producer",
             "results": f"/home/gabriele/upb-runtime/exp/nc1/{RUN}/train/results.json",
             "status": "COMPLETE"},
            {"name": "ckpts",
             "glob": f"/home/gabriele/upb-runtime/exp/nc1/{RUN}/train/checkpoint_*.pt",
             "count": 1}]},
    }
    json.dump([entry], sys.stdout, indent=1)


if __name__ == "__main__":
    main()
