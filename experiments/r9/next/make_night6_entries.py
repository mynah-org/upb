#!/usr/bin/env python3
"""Seed replication of the joint holdout {zˤ, sˤ} (stage XZS), written on 2026-12-12 after the seed-1 result
(hybrid − flat +0.63 on zˤ and +0.19 on sˤ, one seed per arm) and before any result of these entries.

worker 2  the hybrid and flat arms with acquisition seeds 2 and 3: the commands of the seed-1 arms of worker 1
          (make_night5_entries.py) with the seed, the run name and — for the hybrid arm — the verified copy of the
          hybrid parent on worker 2. Released only by the audit-ledger gate of stage XZS on worker 2, under the
          owner's 80-hour ceiling (budget guard on the gate).
worker 1  fetch of each arm and its readout on the zˤ and the sˤ panels (one evaluator, one scorer), last in the lane.
Reading rule (fixed now, before any result; tightened after the independent review of these entries):
  measure      per seed and panel, RAW rates (not parent-relative) of the hybrid and of the flat arm on the same
               tokens: target judged marked, and plain twin judged marked; difference hybrid − flat, paired on tokens,
               speaker cluster bootstrap, 95 % percentile interval (iv_table.py); coverage and unread bounds printed.
  zˤ claim     "with neither sibilant emphatic trained, the hybrid arm marks zˤ and the flat arm does not" is
               REPLICATED IN A SEED when hybrid − flat on zˤ is positive with an interval excluding zero, the hybrid
               rate itself is at least 0.50, and the difference of the twin false alarms (plain z) is not positive with
               an interval excluding zero. It stands as replicated over seeds only if BOTH new seeds satisfy it; one
               of two is recorded as NOT REPLICATED (mixed), none as NOT REPLICATED.
  sˤ claim     the same three conditions on the sˤ panel with a floor of 0.25 for the hybrid rate (seed 1: 0.33), read
               and reported as its OWN statement; the zˤ statement neither needs it nor covers it.
  not covered  the base consonant (exploratory decoding, reported beside the rates, not part of either rule).
Release by hand: worker 2's gate first; the worker-1 entries are made PENDING only after that gate has passed, so that a
refused gate cannot leave four seven-hour fetches waiting at the end of worker 1's lane.
NOT added to a queue by this file; every entry is generated HELD.
usage: make_night6_entries.py OUT_DIR -> night6_w1.json, night6_w2.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, HERE / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


n5, tn = _load("night5", "make_night5_entries.py"), _load("tonight", "make_tonight_entries.py")
day, n1, R9, QDIR, FINAL, FLAT, S, NOZS, hold = n5.day, n5.n1, n5.R9, n5.QDIR, n5.FINAL, n5.FLAT, n5.S, n5.NOZS, n5.hold
H = ("Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). "
     "Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. ")
SEEDS = (2, 3)
ARMS = [(f"R10-{arm}-XZS-S{s}", parent, S[s] + NOZS, 1000) for s in SEEDS for arm, parent in (("HYBRID", tn.HYBRID_W2), ("FLAT", FLAT))]


def worker2(prev="R10n-XQH-GATE"):
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    L.entries = []
    L.stage("XZS", prev, H + "Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1.", ARMS, 4.8)
    return hold(L.entries)


def worker1(prev="R10r-XZ2-REL2-PE"):
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    out = []
    for run, _, _, _ in ARMS:                                   # waits without GPU for worker 2's checkpoints: LAST in the lane (ledger OWN-26)
        fid = f"R10u-FETCH-{run}"
        deps = [prev] if not out else [out[-2]["id"], out[-1]["id"]]      # after BOTH panels of the previous arm, whatever their outcome
        out.append({"id": fid, "depends": deps, "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30000,
                    "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} 1000 25200", "preflight": "set -e; true",
                    "hypothesis": H + "Box-to-box copy of a peer checkpoint, verified against its training index."})
        prev = fid
        for kind in ("XZ2", "SX2"):
            e = day.panel(L, kind, run.replace("R10-", ""), day.fp(run), [fid])
            e["hypothesis"] = H + "Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer)."
            out.append(e)
        prev = out[-1]["id"]                                    # the next fetch follows the second panel whatever its outcome
    return hold(out)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    for name, es in (("night6_w1.json", worker1()), ("night6_w2.json", worker2())):
        assert len({e["id"] for e in es}) == len(es)
        with open(out / name, "w", encoding="utf-8") as f:
            json.dump(es, f, ensure_ascii=False, indent=1)
        print(name, len(es), "entries (all HELD)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
