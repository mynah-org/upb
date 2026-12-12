You are an independent reviewer of a small change to an experiment queue generator of a speech-model research campaign. Be adversarial and concrete. Review ONLY what is below.

CONTEXT. Two GPU workers each run one serial queue. An entry is picked when it is PENDING and its `depends` are in `allow_dependency_status` (default PASS). Training arms are generated HELD with a reason starting "LEDGER:" and are released only by their stage's GATE entry (budget guard, arm-command check, audit-ledger gate, then qrelease). Entries whose dependency fails become BLOCKED; FINAL = every terminal status. Stage XZS (joint holdout of two segments) ran tonight on worker 1 with seed 1 (hybrid and flat arms). The change adds the SAME arms with seeds 2 and 3 on worker 2 (where the hybrid parent exists only as a verified copy under runs/FROM-PEER), and on worker 1 a fetch of each arm plus two panel readouts. The hand release procedure will be: add all entries; set the worker-2 GATE and the worker-1 fetch/panel entries to PENDING; training/eval entries stay HELD until the gate releases them.

QUESTIONS. (1) Is any new arm command different from its seed-1 reference in anything other than seed, run name and the hybrid parent path? (2) Can anything start without the ledger gate, or train on a wrong parent? (3) Can the worker-1 chain deadlock, start a panel before its fetch, or stall the lane if a fetch or panel fails? (4) Any id collision or output-path collision with the reference entries (worker 1 already holds R10n-XZS-* entries; worker 2 holds none)? (5) Is the pre-registered reading rule in the docstring sound and free of hindsight? (6) Anything else that could waste GPU hours or corrupt evidence. Give findings as a numbered list with severity (BLOCKER / MAJOR / MINOR) and say explicitly if you find no blocker.

===== GENERATOR (new): experiments/r9/next/make_night6_entries.py =====
#!/usr/bin/env python3
"""Seed replication of the joint holdout {zˤ, sˤ} (stage XZS), written on 2026-12-12 after the seed-1 result
(hybrid − flat +0.63 on zˤ and +0.19 on sˤ, one seed per arm) and before any result of these entries.

worker 2  the hybrid and flat arms with acquisition seeds 2 and 3: the commands of the seed-1 arms of worker 1
          (make_night5_entries.py) with the seed, the run name and — for the hybrid arm — the verified copy of the
          hybrid parent on worker 2. Released only by the audit-ledger gate of stage XZS on worker 2, under the
          owner's 80-hour ceiling (budget guard on the gate).
worker 1  fetch of each arm and its readout on the zˤ and the sˤ panels (one evaluator, one scorer), last in the lane.
Reading rule (fixed now): per seed, hybrid − flat on each panel, paired on tokens, speaker bootstrap, recall AND twin
false alarm; the seed-1 statement stands as replicated only if the difference on zˤ has the same sign with an
interval excluding zero in both new seeds; sˤ is reported the same way and is not required for that statement.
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
        out.append({"id": fid, "depends": [prev], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30000,
                    "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} 1000 25200", "preflight": "set -e; true",
                    "hypothesis": H + "Box-to-box copy of a peer checkpoint, verified against its training index."})
        prev = fid
        for kind in ("XZ2", "SX2"):
            e = day.panel(L, kind, run.replace("R10-", ""), day.fp(run), [fid])
            e["hypothesis"] = H + "Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer)."
            out.append(e)
        prev = out[-1]["id"]                                    # the next fetch follows the second panel whatever its outcome (list order keeps the lane serial)
    return hold(out)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    for name, es in (("night6_w1.json", worker1()), ("night6_w2.json", worker2())):
        assert len({e["id"] for e in es}) == len(es)
        json.dump(es, open(out / name, "w"), ensure_ascii=False, indent=1)
        print(name, len(es), "entries (all HELD)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

===== TEST (new): tests/test_night6_entries.py =====
"""Seed replication of stage XZS: the arms are the seed-1 arms with the seed, the run name and the parent copy changed,
nothing starts by itself, and the lane on worker 1 is one serial chain (pure)."""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / "r9" / "next" / f"make_{name}_entries.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


N6, N5 = load("night6"), load("night5")
W1, W2 = N6.worker1(), N6.worker2()
BY = {e["id"]: e for e in W1 + W2}
REF = {e["id"]: e for e in N5.worker1()}


def test_everything_is_held_and_training_goes_through_the_ledger_gate():
    assert len(BY) == len(W1) + len(W2) and all(e["status"] == "HELD" and e["held_reason"] for e in W1 + W2)
    g = BY["R10n-XZS-GATE"]
    assert "budget_guard.py" in g["command"] and " 80 4.8 " in g["command"] and "audit_ledger.py gate" in g["command"] and "--worker w2" in g["command"]
    trains = [e for e in W2 if "run_acq3_train.sh" in e["command"]]
    assert len(trains) == 4 and all(e["held_reason"].startswith("LEDGER") and e["depends"] == ["R10n-XZS-GATE"] and "audit_ledger.py gate" in e["preflight"] for e in trains)
    assert all(t["id"] in g["command"] for t in trains)


def test_each_arm_is_the_seed_1_arm_with_only_seed_name_and_parent_copy_changed():
    seeds = {2: "20261211", 3: "20261212"}
    for arm in ("HYBRID", "FLAT"):
        ref = REF[f"R10n-XZS-R10-{arm}-XZS-TRAIN"]["command"]
        for s, value in seeds.items():
            cmd = BY[f"R10n-XZS-R10-{arm}-XZS-S{s}-TRAIN"]["command"]
            same = cmd.replace(f"R10-{arm}-XZS-S{s}", f"R10-{arm}-XZS").replace("/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt", "/runs/W2-HYBRID/train/checkpoint_008000.pt")
            assert re.sub(r"--seed \d+", "--seed X", same) == re.sub(r"--seed \d+", "--seed X", ref), (arm, s)
            assert f"--seed {value}" in cmd and "--exclude-donor-segments zˤ,sˤ" in cmd and "sˤ:s" not in cmd and "zˤ:z" not in cmd
    assert "/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt" in BY["R10n-XZS-R10-HYBRID-XZS-S2-TRAIN"]["command"]
    assert "/runs/W2-FLAT/train/checkpoint_008000.pt" in BY["R10n-XZS-R10-FLAT-XZS-S3-TRAIN"]["command"]


def test_worker_1_reads_every_arm_on_both_panels_in_one_serial_chain_that_survives_failures():
    known = set(BY) | {"R10r-XZ2-REL2-PE", "R10n-XQH-GATE"}
    assert all(set(e["depends"]) <= known for e in W1 + W2)
    fetches = [e for e in W1 if e["id"].startswith("R10u-FETCH-")]
    assert len(fetches) == 4 and all("FAILED" in e["allow_dependency_status"] for e in fetches)
    for f in fetches:
        run = f["id"].replace("R10u-FETCH-R10-", "")
        for kind in ("XZ2", "SX2"):
            p = BY[f"R10r-{kind}-{run}"]
            assert p["depends"] == [f["id"]] and p["allow_dependency_status"] == ["PASS"] and "budget_guard.py" in p["command"] and f"/runs/FROM-PEER/R10-{run}/checkpoint_001000.pt" in p["command"]
    assert [e["depends"][0] for e in fetches] == ["R10r-XZ2-REL2-PE", "R10r-SX2-HYBRID-XZS-S2", "R10r-SX2-FLAT-XZS-S2", "R10r-SX2-HYBRID-XZS-S3"]

===== STAGE HELPER (existing, for reference): experiments/r9/night/make_overnight_entries.py =====
        self.peer = peer_snapshot
        self.wflag = worker_flag

    def gate_pre(self, stage):
        return (f"cd {R9}/v3 && echo '{PIN}  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && "
                f"python3 {R9}/v3/audit_ledger.py gate {R9}/audit/AUDIT_LEDGER.json {stage} {R9}/audit/release_gate_{stage}.preflight.json --evidence-root {R9}{self.wflag} > /dev/null")

    def stage(self, stage, prev_gate, hyp, arms, est_h, smoke=None, extra=()):
        """arms: [(run, parent, options, last_step)]. Returns the id of this stage's gate job."""
        pfx, hold = f"R10n-{stage}", f"LEDGER: release only through the audit-ledger gate ({stage})"
        pin = f"cd {R9}/v3 && echo '{PIN}  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet"
        common = {"allow_dependency_status": ["PASS"], "hypothesis": hyp}
        gate_dep, gate_allow = [prev_gate], FINAL
        for tag, cmd, out in (smoke or []):
            sid = f"{pfx}-SMOKE{tag}"
            self.entries.append({"id": sid, "status": "PENDING", "command": cmd, "depends": gate_dep, "allow_dependency_status": gate_allow, "pass_statuses": ["COMPLETE"],
                                 "fail_statuses": ["FAILED"], "timeout_s": 3600, "result_file": out, "preflight": f"set -e; test ! -e {out}; {pin}", "hypothesis": hyp})
            gate_dep, gate_allow = [sid], ["PASS"]
        ids = []
        for run, parent, options, last in arms:
            ids += [f"{pfx}-{run}-TRAIN", f"{pfx}-{run}-EVAL", f"{pfx}-{run}-EVAL-EMA"]
        ids += [e["id"] for e in extra]
        gid = f"{pfx}-GATE"
        ev = f"{R9}/runs/AUDIT-EVIDENCE"
        self.entries.append({"id": gid, "status": "PENDING", "depends": gate_dep, "allow_dependency_status": gate_allow, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"],
                             "timeout_s": 900, "result_file": f"{R9}/audit/release_gate_{stage}.json", "preflight": f"set -e; {pin}", "hypothesis": hyp,
                             "command": (f"python3 {R9}/v3/budget_guard.py {ev}/budget_{stage}.json {CEILING_H} {est_h} R10 {self.queue} {self.peer} && "
                                         f"python3 {R9}/v3/check_arm_commands.py {self.queue} {pfx}- {stage} {PIN} {ev}/arm_commands_{stage}.json && "
                                         f"python3 {R9}/v3/audit_ledger.py gate {R9}/audit/AUDIT_LEDGER.json {stage} {R9}/audit/release_gate_{stage}.json --evidence-root {R9}{self.wflag} && "
                                         f"python3 {R9}/qrelease.py {self.queue} {R9}/audit/release_gate_{stage}.json {stage} {R9}/audit/AUDIT_LEDGER.json LEDGER " + " ".join(ids))})
        for run, parent, options, last in arms:
            d, ck = f"{R9}/runs/{run}", f"{R9}/runs/{run}/train/checkpoint_{last:06d}.pt"
            self.entries.append({"id": f"{pfx}-{run}-TRAIN", "status": "HELD", "held_reason": hold, "command": f"bash {R9}/v3/run_acq3_train.sh {run} {parent} {options}",
                                 "depends": [gid], "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 43200, "result_file": f"{d}/train/results.json",
                                 "preflight": f"set -e; test ! -e {d}/train/results.json; {self.gate_pre(stage)}", **common})
            for out, label, ema in (("eval", run, False), ("eval_ema", run + "E", True)):
                eid = f"{pfx}-{run}-{'EVAL-EMA' if ema else 'EVAL'}"
                self.entries.append({"id": eid, "status": "HELD", "held_reason": hold,
                                     "command": f"bash {R9}/acq/run_acq_eval.sh {d}/{out} {ck} {label}" + (" 200 --weights ema" if ema else ""),
                                     "depends": [f"{pfx}-{run}-TRAIN"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED"], "timeout_s": 18000,
                                     "result_file": f"{d}/{out}/results.json", "preflight": f"set -e; test -s {ck}; test ! -e {d}/{out}/results.json", **common})
        for e in extra:
            self.entries.append({**e, "status": "HELD", "held_reason": hold, "hypothesis": hyp})
        return gid

    def plain(self, eid, cmd, out, pre, deps, hyp, timeout=21600, allow=FINAL, fail=("SCORING_FAILED", "FAILED")):
        self.entries.append({"id": eid, "status": "PENDING", "command": cmd, "depends": deps, "allow_dependency_status": allow, "pass_statuses": ["COMPLETE"],
                             "fail_statuses": list(fail), "timeout_s": timeout, "result_file": out, "preflight": pre, "hypothesis": hyp})


===== GENERATED: worker 2 entries =====
[
 {
  "id": "R10n-XZS-GATE",
  "status": "HELD",
  "depends": [
   "R10n-XQH-GATE"
  ],
  "allow_dependency_status": [
   "PASS",
   "FAIL",
   "FAILED",
   "INCONCLUSIVE",
   "BLOCKED",
   "SKIPPED"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 900,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.json",
  "preflight": "set -e; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1.",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZS.json 80 4.8 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx2r9z.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/check_arm_commands.py /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx2r9z.json R10n-XZS- XZS 3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/arm_commands_XZS.json && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 --worker w2 && python3 /home/user/fable-upb-staging/regression/upb_native_r9/qrelease.py /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx2r9z.json /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json LEDGER R10n-XZS-R10-HYBRID-XZS-S2-TRAIN R10n-XZS-R10-HYBRID-XZS-S2-EVAL R10n-XZS-R10-HYBRID-XZS-S2-EVAL-EMA R10n-XZS-R10-FLAT-XZS-S2-TRAIN R10n-XZS-R10-FLAT-XZS-S2-EVAL R10n-XZS-R10-FLAT-XZS-S2-EVAL-EMA R10n-XZS-R10-HYBRID-XZS-S3-TRAIN R10n-XZS-R10-HYBRID-XZS-S3-EVAL R10n-XZS-R10-HYBRID-XZS-S3-EVAL-EMA R10n-XZS-R10-FLAT-XZS-S3-TRAIN R10n-XZS-R10-FLAT-XZS-S3-EVAL R10n-XZS-R10-FLAT-XZS-S3-EVAL-EMA",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-S2-TRAIN",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/v3/run_acq3_train.sh R10-HYBRID-XZS-S2 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt --scope joint --steps 1000 --save-every 1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261211 --no-initial-save --twin-weight 1.0 --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r",
  "depends": [
   "R10n-XZS-GATE"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 43200,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/train/results.json",
  "preflight": "set -e; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/train/results.json; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.preflight.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 --worker w2 > /dev/null",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-S2-EVAL",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/eval /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/train/checkpoint_001000.pt R10-HYBRID-XZS-S2",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-S2-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/eval/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/eval/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-S2-EVAL-EMA",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/eval_ema /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/train/checkpoint_001000.pt R10-HYBRID-XZS-S2E 200 --weights ema",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-S2-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/eval_ema/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S2/eval_ema/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-S2-TRAIN",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/v3/run_acq3_train.sh R10-FLAT-XZS-S2 /home/user/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt --scope joint --steps 1000 --save-every 1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261211 --no-initial-save --twin-weight 1.0 --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r",
  "depends": [
   "R10n-XZS-GATE"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 43200,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/train/results.json",
  "preflight": "set -e; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/train/results.json; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.preflight.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 --worker w2 > /dev/null",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-S2-EVAL",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/eval /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/train/checkpoint_001000.pt R10-FLAT-XZS-S2",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-S2-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/eval/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/eval/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-S2-EVAL-EMA",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/eval_ema /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/train/checkpoint_001000.pt R10-FLAT-XZS-S2E 200 --weights ema",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-S2-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/eval_ema/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S2/eval_ema/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-S3-TRAIN",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/v3/run_acq3_train.sh R10-HYBRID-XZS-S3 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt --scope joint --steps 1000 --save-every 1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261212 --no-initial-save --twin-weight 1.0 --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r",
  "depends": [
   "R10n-XZS-GATE"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 43200,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/train/results.json",
  "preflight": "set -e; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/train/results.json; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.preflight.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 --worker w2 > /dev/null",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-S3-EVAL",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/eval /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/train/checkpoint_001000.pt R10-HYBRID-XZS-S3",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-S3-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/eval/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/eval/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-S3-EVAL-EMA",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/eval_ema /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/train/checkpoint_001000.pt R10-HYBRID-XZS-S3E 200 --weights ema",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-S3-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/eval_ema/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS-S3/eval_ema/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-S3-TRAIN",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/v3/run_acq3_train.sh R10-FLAT-XZS-S3 /home/user/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt --scope joint --steps 1000 --save-every 1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261212 --no-initial-save --twin-weight 1.0 --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r",
  "depends": [
   "R10n-XZS-GATE"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 43200,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/train/results.json",
  "preflight": "set -e; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/train/results.json; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.preflight.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 --worker w2 > /dev/null",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-S3-EVAL",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/eval /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/train/checkpoint_001000.pt R10-FLAT-XZS-S3",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-S3-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/eval/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/eval/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-S3-EVAL-EMA",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/eval_ema /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/train/checkpoint_001000.pt R10-FLAT-XZS-S3E 200 --weights ema",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-S3-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/eval_ema/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS-S3/eval_ema/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Hybrid and flat arms, acquisition seeds 2 and 3, on worker 2; read on worker 1."
 }
]
===== GENERATED: worker 1 entries =====
[
 {
  "id": "R10u-FETCH-R10-HYBRID-XZS-S2",
  "depends": [
   "R10r-XZ2-REL2-PE"
  ],
  "allow_dependency_status": [
   "PASS",
   "FAIL",
   "FAILED",
   "INCONCLUSIVE",
   "BLOCKED",
   "SKIPPED"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 30000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S2/fetch.json",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/fetch_peer_ckpt.sh R10-HYBRID-XZS-S2 1000 25200",
  "preflight": "set -e; true",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Box-to-box copy of a peer checkpoint, verified against its training index.",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-XZ2-HYBRID-XZS-S2",
  "depends": [
   "R10u-FETCH-R10-HYBRID-XZS-S2"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS-S2/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S2/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS-S2",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZ2-HYBRID-XZS-S2.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS-S2 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S2/checkpoint_001000.pt HYBRID-XZS-S2",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-SX2-HYBRID-XZS-S2",
  "depends": [
   "R10u-FETCH-R10-HYBRID-XZS-S2"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS-S2/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S2/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS-S2",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_SX2-HYBRID-XZS-S2.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS-S2 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S2/checkpoint_001000.pt HYBRID-XZS-S2",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "id": "R10u-FETCH-R10-FLAT-XZS-S2",
  "depends": [
   "R10r-SX2-HYBRID-XZS-S2"
  ],
  "allow_dependency_status": [
   "PASS",
   "FAIL",
   "FAILED",
   "INCONCLUSIVE",
   "BLOCKED",
   "SKIPPED"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 30000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S2/fetch.json",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/fetch_peer_ckpt.sh R10-FLAT-XZS-S2 1000 25200",
  "preflight": "set -e; true",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Box-to-box copy of a peer checkpoint, verified against its training index.",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-XZ2-FLAT-XZS-S2",
  "depends": [
   "R10u-FETCH-R10-FLAT-XZS-S2"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS-S2/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S2/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS-S2",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZ2-FLAT-XZS-S2.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS-S2 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S2/checkpoint_001000.pt FLAT-XZS-S2",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-SX2-FLAT-XZS-S2",
  "depends": [
   "R10u-FETCH-R10-FLAT-XZS-S2"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS-S2/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S2/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS-S2",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_SX2-FLAT-XZS-S2.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS-S2 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S2/checkpoint_001000.pt FLAT-XZS-S2",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "id": "R10u-FETCH-R10-HYBRID-XZS-S3",
  "depends": [
   "R10r-SX2-FLAT-XZS-S2"
  ],
  "allow_dependency_status": [
   "PASS",
   "FAIL",
   "FAILED",
   "INCONCLUSIVE",
   "BLOCKED",
   "SKIPPED"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 30000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S3/fetch.json",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/fetch_peer_ckpt.sh R10-HYBRID-XZS-S3 1000 25200",
  "preflight": "set -e; true",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Box-to-box copy of a peer checkpoint, verified against its training index.",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-XZ2-HYBRID-XZS-S3",
  "depends": [
   "R10u-FETCH-R10-HYBRID-XZS-S3"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS-S3/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S3/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS-S3",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZ2-HYBRID-XZS-S3.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS-S3 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S3/checkpoint_001000.pt HYBRID-XZS-S3",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-SX2-HYBRID-XZS-S3",
  "depends": [
   "R10u-FETCH-R10-HYBRID-XZS-S3"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS-S3/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S3/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS-S3",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_SX2-HYBRID-XZS-S3.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS-S3 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-XZS-S3/checkpoint_001000.pt HYBRID-XZS-S3",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "id": "R10u-FETCH-R10-FLAT-XZS-S3",
  "depends": [
   "R10r-SX2-HYBRID-XZS-S3"
  ],
  "allow_dependency_status": [
   "PASS",
   "FAIL",
   "FAILED",
   "INCONCLUSIVE",
   "BLOCKED",
   "SKIPPED"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 30000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S3/fetch.json",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/fetch_peer_ckpt.sh R10-FLAT-XZS-S3 1000 25200",
  "preflight": "set -e; true",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Box-to-box copy of a peer checkpoint, verified against its training index.",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-XZ2-FLAT-XZS-S3",
  "depends": [
   "R10u-FETCH-R10-FLAT-XZS-S3"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS-S3/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S3/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS-S3",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZ2-FLAT-XZS-S3.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS-S3 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S3/checkpoint_001000.pt FLAT-XZS-S3",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-SX2-FLAT-XZS-S3",
  "depends": [
   "R10u-FETCH-R10-FLAT-XZS-S3"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS-S3/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S3/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS-S3",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_SX2-FLAT-XZS-S3.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS-S3 /home/user/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-XZS-S3/checkpoint_001000.pt FLAT-XZS-S3",
  "hypothesis": "Seed replication of stage XZS (owner ceiling 80 GPU-hours in total; reading rule in make_night6_entries.py, written before any result). Joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin. Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer).",
  "status": "HELD",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 }
]
===== REFERENCE: seed-1 XZS entries of worker 1 (already run) =====
[
 {
  "id": "R10n-XZS-GATE",
  "status": "HELD",
  "depends": [
   "R10r-XZ2-HYBRID-XJ"
  ],
  "allow_dependency_status": [
   "PASS",
   "FAIL",
   "FAILED",
   "INCONCLUSIVE",
   "BLOCKED",
   "SKIPPED"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 900,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.json",
  "preflight": "set -e; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet",
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder.",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZS.json 80 2.6 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/check_arm_commands.py /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json R10n-XZS- XZS 3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/arm_commands_XZS.json && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 && python3 /home/user/fable-upb-staging/regression/upb_native_r9/qrelease.py /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json LEDGER R10n-XZS-R10-HYBRID-XZS-TRAIN R10n-XZS-R10-HYBRID-XZS-EVAL R10n-XZS-R10-HYBRID-XZS-EVAL-EMA R10n-XZS-R10-FLAT-XZS-TRAIN R10n-XZS-R10-FLAT-XZS-EVAL R10n-XZS-R10-FLAT-XZS-EVAL-EMA R10r-XZ2-HYBRID-XZS R10r-SX2-HYBRID-XZS R10r-XZ2-FLAT-XZS R10r-SX2-FLAT-XZS",
  "held_reason": "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-TRAIN",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/v3/run_acq3_train.sh R10-HYBRID-XZS /home/user/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt --scope joint --steps 1000 --save-every 1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261209 --no-initial-save --twin-weight 1.0 --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r",
  "depends": [
   "R10n-XZS-GATE"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 43200,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/results.json",
  "preflight": "set -e; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/results.json; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.preflight.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 > /dev/null",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-EVAL",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/eval /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt R10-HYBRID-XZS",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/eval/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/eval/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "id": "R10n-XZS-R10-HYBRID-XZS-EVAL-EMA",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/eval_ema /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt R10-HYBRID-XZSE 200 --weights ema",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/eval_ema/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/eval_ema/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-TRAIN",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/v3/run_acq3_train.sh R10-FLAT-XZS /home/user/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt --scope joint --steps 1000 --save-every 1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261209 --no-initial-save --twin-weight 1.0 --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r",
  "depends": [
   "R10n-XZS-GATE"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "FAILED"
  ],
  "timeout_s": 43200,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/results.json",
  "preflight": "set -e; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/results.json; cd /home/user/fable-upb-staging/regression/upb_native_r9/v3 && echo '3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a  SOURCES.sha256' | sha256sum -c --quiet && sha256sum -c SOURCES.sha256 --quiet && python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/audit_ledger.py gate /home/user/fable-upb-staging/regression/upb_native_r9/audit/AUDIT_LEDGER.json XZS /home/user/fable-upb-staging/regression/upb_native_r9/audit/release_gate_XZS.preflight.json --evidence-root /home/user/fable-upb-staging/regression/upb_native_r9 > /dev/null",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-EVAL",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/eval /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt R10-FLAT-XZS",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/eval/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/eval/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "id": "R10n-XZS-R10-FLAT-XZS-EVAL-EMA",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "command": "bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/run_acq_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/eval_ema /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt R10-FLAT-XZSE 200 --weights ema",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-TRAIN"
  ],
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED"
  ],
  "timeout_s": 18000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/eval_ema/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/eval_ema/results.json",
  "allow_dependency_status": [
   "PASS"
  ],
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-XZ2-HYBRID-XZS",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-TRAIN"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZ2-HYBRID-XZS.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/HYBRID-XZS /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt HYBRID-XZS",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-SX2-HYBRID-XZS",
  "depends": [
   "R10n-XZS-R10-HYBRID-XZS-TRAIN"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_SX2-HYBRID-XZS.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/HYBRID-XZS /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-HYBRID-XZS/train/checkpoint_001000.pt HYBRID-XZS",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-XZ2-FLAT-XZS",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-TRAIN"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_XZ2-FLAT-XZS.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/XZ2/FLAT-XZS /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt FLAT-XZS",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 },
 {
  "pass_statuses": [
   "COMPLETE"
  ],
  "fail_statuses": [
   "SCORING_FAILED",
   "FAILED",
   "CONTRACT_VIOLATION"
  ],
  "id": "R10r-SX2-FLAT-XZS",
  "depends": [
   "R10n-XZS-R10-FLAT-XZS-TRAIN"
  ],
  "allow_dependency_status": [
   "PASS"
  ],
  "timeout_s": 9000,
  "result_file": "/home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS/results.json",
  "preflight": "set -e; test -s /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt; test -s /home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl; test ! -e /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS",
  "command": "python3 /home/user/fable-upb-staging/regression/upb_native_r9/v3/budget_guard.py /home/user/fable-upb-staging/regression/upb_native_r9/runs/AUDIT-EVIDENCE/budget_SX2-FLAT-XZS.json 60 0.15 R10 /home/user/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json /home/user/fable-upb-staging/regression/upb_native_r9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json > /dev/null && XZ_PANEL=/home/user/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl bash /home/user/fable-upb-staging/regression/upb_native_r9/acq/xz/run_xz_eval.sh /home/user/fable-upb-staging/regression/upb_native_r9/runs/SX2/FLAT-XZS /home/user/fable-upb-staging/regression/upb_native_r9/runs/R10-FLAT-XZS/train/checkpoint_001000.pt FLAT-XZS",
  "status": "HELD",
  "held_reason": "LEDGER: release only through the audit-ledger gate (XZS)",
  "hypothesis": "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder."
 }
]