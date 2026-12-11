#!/usr/bin/env python3
"""Overnight chain of 2026-12-11/12 (owner GO in the evening: 80 GPU-hours in total, everything consumed included;
written after the day's results and the two evening reviews, before any result of these entries). NOT added to a
queue by this file; every entry is generated HELD. Acquisition stages go through the audit-ledger gate as every
stage of the campaign; parents are trained by the matched parents' own wrappers.

worker 2  XJF   matched flat arm of the joint holdout {zˤ, ðˤ} (the hybrid arm ran in the evening)
          REL1  relational shuffled parent (declared map, seed 1), then its seen and zˤ-held-out arms (stage RELS)
          REL2  the same with the second relational map (stage RELT): a parent-level reading needs two maps
worker 1  XZS   joint holdout {zˤ, sˤ}, hybrid AND flat arms, read on the zˤ and the sˤ panels: no sibilant emphatic
                is trained, so interpolation from the nearest emphatic is not available to either encoder
          P2H   second hybrid parent (another seed: parent-to-parent variance), then its seen and zˤ-held-out arms
          PEER  fetch and panel readout of worker 2's arms (fetches wait without GPU: last in the lane)
Reading rules: reviews/20261211_evening/NIGHT_PLAN.md (written before the results).
usage: make_night5_entries.py OUT_DIR -> night5_w1.json, night5_w2.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("day", HERE.parent / "night" / "make_day_entries.py")
day = importlib.util.module_from_spec(spec); spec.loader.exec_module(day)
n1, R9, QDIR, FINAL, FLAT, HYBRID, TWIN, S, NOZ = day.n1, day.R9, day.QDIR, day.FINAL, day.FLAT, day.HYBRID, day.TWIN, day.S, day.NOZ
n1.CEILING_H = 80                                            # owner authorisation 2026-12-11 evening (audit/budget_ceiling.json on the workers)
G = "/home/gabriele/fable-upb-staging/gap_cycle_20261211"
MAPS = {"REL1": f"{G}/runs/PREP_FROM_W1/map_relational_free.json", "REL2": f"{G}/runs/PREP_FROM_W1/map_relational_bounded.json"}
NOZD = TWIN + " --exclude-donor-segments zˤ,ðˤ --twin-pairs q:k,ħ:h,tˤ:t,sˤ:s,rˤ:r"
NOZS = TWIN + " --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r"
OWNER = "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
H = "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). "
PARENT_FAIL = ["STARTED", "FAILED", "STOPPED_EARLY", "TRAINER_CRASHED", "TRAINER_FAILED", "FAILED_MAP_NOT_USED", "FAILED_NO_TRAINER_RESULT", "FAILED_UNEXPECTED_STATUS",
               "FAILED_NO_CHECKPOINT", "FAILED_CHECKPOINT_READ", "FAILED_MAP_NOT_IN_CHECKPOINT"]


def hold(entries):
    return [{**e, "status": "HELD", "held_reason": e.get("held_reason") or OWNER} for e in entries]


def rel_parent(L, name, dep):
    run, o = f"W2-{name}", f"{G}/runs/PARENT/W2-{name}"
    return {"id": f"R10u-{name}-PARENT", "depends": [dep], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": PARENT_FAIL, "timeout_s": 14400,
            "result_file": f"{o}/train/PARENT_MAP.json", "preflight": f"set -e; test -s {MAPS[name]}; test -s {MAPS[name]}.report.json; test ! -e {o}; test -s {G}/experiments/r9/next/run_parent_map.sh",
            "command": day.guard(L, f"{name}-PARENT", 2.4) + f"bash {G}/experiments/r9/next/run_parent_map.sh {run} {MAPS[name]} 64000",
            "hypothesis": H + f"Relational shuffled parent {name}: every core deranged, modifiers and tones carried with the segment, trained as the matched parents were (recipe, pool, exposure, seed, schedule). Not a readout."}


def worker2():
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    L.entries = []
    g = L.stage("XJF", "R10u-RELP-CANARY", H + "Stage XJF: the flat arm of the joint holdout {zˤ, ðˤ}, matched to the hybrid arm R10-HYBRID-XJ (same options, same seed). "
                "Read on the zˤ panel on worker 1: hybrid − flat on recall − false alarm, paired.", [("R10-FLAT-XJ", FLAT, S[1] + NOZD, 1000)], 1.2)
    out, prev = list(L.entries), "R10n-XJF-GATE"
    for name, stage in (("REL1", "RELS"), ("REL2", "RELT")):
        p = rel_parent(L, name, prev)
        ck = f"{G}/runs/PARENT/W2-{name}/train/checkpoint_008000.pt"
        L.entries = []
        L.stage(stage, p["id"], H + f"Stage {stage}: seen and zˤ-held-out arms on the relational parent {name} (the options of the hybrid arms, seed 1). Read on the zˤ panel on worker 1 "
                "against the hybrid and flat arms of seed 1; validity gates and decision rules in NIGHT_PLAN.md.",
                [(f"R10-{name}-A4K", ck, S[1] + TWIN, 1000), (f"R10-{name}-XZ", ck, S[1] + NOZ, 1000)], 2.4)
        for e in L.entries:
            if e["id"].endswith("-GATE"):
                e["allow_dependency_status"] = ["PASS"]              # no arm of a parent that did not finish
        out += [p] + L.entries
        prev = f"R10n-{stage}-GATE"        # the gate reaches a final state whatever happens to the parent; a ledger-held arm may never (review 2, finding 20). List order keeps the blocks serial
    return hold(out)


def worker1():
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    L.entries = []
    arms = [("R10-HYBRID-XZS", HYBRID, S[1] + NOZS, 1000), ("R10-FLAT-XZS", FLAT, S[1] + NOZS, 1000)]
    L.stage("XZS", "R10r-XZ2-HYBRID-XJ", H + "Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. "
            "Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest "
            "emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder.", arms, 2.6,
            extra=[day.panel(L, kind, lab, day.ck(run), [f"R10n-XZS-{run}-TRAIN"]) for run, lab in (("R10-HYBRID-XZS", "HYBRID-XZS"), ("R10-FLAT-XZS", "FLAT-XZS")) for kind in ("XZ2", "SX2")])
    out = list(L.entries)
    p2 = f"{R9}/runs/W2-HYBRID-P2/train"
    parent = {"id": "R10u-P2H-PARENT", "depends": ["R10n-XZS-GATE"], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED", "STOPPED"], "timeout_s": 21600,
              "result_file": f"{p2}/results.json",
              "preflight": f"set -e; test ! -e {p2}/results.json; test -s {R9}/runs/W1_SELECTION.json; test -s /home/gabriele/fable-upb-staging/data/r9pool7/pool_audit.json; bash -c 'cd {R9}/v2 && sha256sum -c SOURCES.sha256 --quiet'",
              "command": day.guard(L, "P2H-PARENT", 2.4) + f"bash {R9}/v2/run_wave2_train.sh W2-HYBRID-P2 hybrid_v3 64000 --seed 20261212",
              "hypothesis": H + "Second hybrid parent: the matched parents' wrapper and recipe with another seed (20261212), for parent-to-parent variance of the held-out result. Not a readout."}
    L.entries = []
    ck = f"{p2}/checkpoint_008000.pt"
    L.stage("P2H", parent["id"], H + "Stage P2H: seen and zˤ-held-out arms on the second hybrid parent (acquisition seed 1). Read on the zˤ panel against the first parent's three acquisition seeds: "
            "inside their spread = the held-out result replicates across parents (two parents); a held-out arm at the flat level = the result depended on one parent.",
            [("R10-HYBP2-A4K", ck, S[1] + TWIN, 1000), ("R10-HYBP2-XZ", ck, S[1] + NOZ, 1000)], 2.9,
            extra=[day.panel(L, "XZ2", "HYBP2-PE", ck, ["R10n-P2H-GATE"], ema=True)] + [day.panel(L, "XZ2", f"HYBP2-{k}", day.ck(f"R10-HYBP2-{k}"), [f"R10n-P2H-R10-HYBP2-{k}-TRAIN"]) for k in ("A4K", "XZ")])
    for e in L.entries:
        if e["id"].endswith("-GATE"):
            e["allow_dependency_status"] = ["PASS"]
    out += [parent] + L.entries
    peer, prev = [], "R10n-P2H-GATE"
    for run in ("R10-FLAT-XJ", "R10-REL1-A4K", "R10-REL1-XZ", "R10-REL2-A4K", "R10-REL2-XZ"):       # waits without GPU for worker 2's checkpoints: LAST in the lane (ledger OWN-26)
        fid = f"R10u-FETCH-{run}"
        peer.append({"id": fid, "depends": [prev], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30000,
                     "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} 1000 25200", "preflight": "set -e; true",
                     "hypothesis": H + "Box-to-box copy of a peer checkpoint, verified against its training index."})
        e = day.panel(L, "XZ2", run.replace("R10-", ""), day.fp(run), [fid])
        e["hypothesis"] = H + "Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer)."
        peer.append(e); prev = e["id"]
    return hold(out + peer)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    for name, es in (("night5_w1.json", worker1()), ("night5_w2.json", worker2())):
        assert len({e["id"] for e in es}) == len(es)
        json.dump(es, open(out / name, "w"), ensure_ascii=False, indent=1)
        print(name, len(es), "entries (all HELD)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
