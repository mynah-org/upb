#!/usr/bin/env python3
"""Queue entries of the overnight campaign of 2026-12-10 (plan: OVERNIGHT_PLAN_20261210.md). Two files:
worker1.json (lane dgx1r9x: every stage that needs a new option combination, on the machine where the preflight
evidence lives) and worker2.json (lane dgx2r9z: extra arms on validated paths, then reuse panels of both machines'
checkpoints). No decision is taken between stages: each stage has its own stage smoke (when it has a new option
combination), its own gate job (budget guard, explicit-recipe check, ledger gate, release) and is independent of the
outcome of the previous one; the list order makes them run one after the other on one GPU.

usage: make_overnight_entries.py OUT_DIR"""
import json
import sys
from pathlib import Path

R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
QDIR = "/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues"
PIN = "3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a"
FINAL = ["PASS", "FAIL", "FAILED", "INCONCLUSIVE", "BLOCKED", "SKIPPED"]     # "the previous stage is over, whatever happened"
CEILING_H = 26
FLAT, HYBRID, W2T = (f"{R9}/runs/{p}/train/checkpoint_008000.pt" for p in ("W2-FLAT", "W2-HYBRID", "W2T-FLAT"))
BASE = "--scope joint --steps 1000 --save-every 500,1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 20261209"
TWIN = " --twin-weight 1.0"
CTRL = " --donor-share 0 --batch-size 4"
ANC = " --anchor-z-weight 0.5 --anchor-eos-weight 0.2"
SYM = "q:k,k:q,ħ:h,h:ħ,ðˤ:ð,ð:ðˤ,zˤ:z,z:zˤ,tˤ:t,t:tˤ,sˤ:s,s:sˤ,rˤ:r,r:rˤ"
NOZ = "q:k,ħ:h,ðˤ:ð,tˤ:t,sˤ:s,rˤ:r"


def opt(base, **changes):
    """BASE with some options replaced (an option is never given twice)."""
    toks = base.split()
    for k, v in changes.items():
        k = "--" + k.replace("_", "-")
        i = toks.index(k)
        toks[i + 1] = str(v)
    return " ".join(toks)


class Lane:
    def __init__(self, worker, queue, peer_snapshot, worker_flag):
        self.worker, self.queue, self.entries = worker, queue, []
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


def smoke(stage, parent, tag=""):
    return (tag, f"bash {R9}/v3/run_acq3_stage_smoke.sh {stage[:3] if stage.startswith('C6Z') else stage} {parent}" + (f" {tag}" if tag else ""),
            f"{R9}/runs/AUDIT-EVIDENCE/stage_smoke_{stage}.json")


def cfg1_eval(eid, run, ckpt, deps, ema=False):
    out = f"{R9}/runs/{run}/eval_cfg1"
    return {"id": eid, "command": f"bash {R9}/v2/run_eval.sh {out} {ckpt} {R9}/panels/panel_test8.jsonl --per-language 12 --seed 11 --seed 29 --cfg 1.0 --unknown-language null" + (" --weights ema" if ema else ""),
            "depends": deps, "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED"], "timeout_s": 7200,
            "result_file": f"{out}/results.json", "preflight": f"set -e; test -s {ckpt}; test ! -e {out}/results.json"}


H = "Overnight campaign 2026-12-10 (owner GO 16:20; OVERNIGHT_PLAN_20261210.md, where question, controls, criteria and branches of each experiment are written before any result). "


def worker1():
    L = Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    A4K = f"{R9}/runs/R10-FLAT-A4K/train/checkpoint_001000.pt"
    cons = "--scope joint --steps 500 --save-every 250,500 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights raw --flow-batch-multiplier 4 --seed 20261209 --twin-weight 1.0 --allow-existing-language"
    g = L.stage("C5", "R10g-C1-GATE", H + "Stage C5, consolidation: 500 more steps from the acquired checkpoint R10-FLAT-A4K (raw, G5 met: q .62 / .00) with donor voice dropout 0.8 in both passes and the anchor to that checkpoint "
                "(CONS), against 500 more steps without those two devices (CONS-CTL). Question: does consolidation raise q under host voices without lowering it under donor voices.",
                [("R10-FLAT-CONS", A4K, cons + " --donor-voice-dropout 0.8" + ANC, 500), ("R10-FLAT-CONS-CTL", A4K, cons, 500)], 1.2, smoke=[smoke("C5", A4K)])
    g = L.stage("HYB", g, H + "Hybrid replication of the bridge pair: the historical hybrid arm acquired less q (.38-.42) and its margin had the strongest unsynchronised dropout (per-segment interaction "
                "dropout). Question: does the corrected margin change acquisition in the hybrid encoder. Control: historical hybrid A4K, and the replay-only pair.",
                [("R10-HYBRID-A4K", HYBRID, BASE + TWIN, 1000), ("R10-HYBRID-A0", HYBRID, BASE + CTRL, 1000)], 1.5)
    g = L.stage("C2", g, H + "Stage C2, scope (amended: without the anchor, control R10-FLAT-A4K with two seeds): flow head + EOS head + encoder only (S-HEAD); joint with the flow head frozen (S-BODY); "
                "joint with the voice projection frozen (S-NOSPK). Question: where is q acquired, and does voice binding pass through the voice projection.",
                [("R10-FLAT-S-HEAD", FLAT, opt(BASE, scope="selective") + " --selective-modules flow_net,out_eos" + TWIN, 1000),
                 ("R10-FLAT-S-BODY", FLAT, BASE + " --freeze-modules flow_net" + TWIN, 1000),
                 ("R10-FLAT-S-NOSPK", FLAT, BASE + " --freeze-modules speaker_proj" + TWIN, 1000)], 2.2, smoke=[smoke("C2", FLAT)])
    g = L.stage("C3", g, H + "Stage C3, margin (on the joint recipe of the bridge): twin pairs in both directions (M-SYM); margin on the 25 % most changed frames (M-LOC). "
                "Question: does a symmetric margin protect the plain twins, does a local margin sharpen the contrast. Control R10-FLAT-A4K.",
                [("R10-FLAT-M-SYM", FLAT, BASE + TWIN + f" --twin-pairs {SYM}", 1000), ("R10-FLAT-M-LOC", FLAT, BASE + TWIN + " --twin-frame-frac 0.25", 1000)], 1.5, smoke=[smoke("C3", FLAT)])
    hn = "R10-FLAT-A0-HN"
    extra = [cfg1_eval("R10n-C4-CFG1-A0-HN", hn, f"{R9}/runs/{hn}/train/checkpoint_001000.pt", ["R10n-C4-R10-FLAT-A0-HN-EVAL-EMA"]),
             cfg1_eval("R10n-C4-CFG1-A0", "R10-FLAT-A0", f"{R9}/runs/R10-FLAT-A0/train/checkpoint_001000.pt", ["R10n-C4-R10-FLAT-A0-HN-EVAL-EMA"]),
             cfg1_eval("R10n-C4-CFG1-PARENT", "W2-FLAT", FLAT, ["R10n-C4-R10-FLAT-A0-HN-EVAL-EMA"], ema=True)]
    g = L.stage("C4", g, H + "Stage C4, history noise: replay-only continuation with noise (sigma 0.15) on the teacher-forced audio history, against R10-FLAT-A0. Question: does it reduce exposure bias "
                "(gap between guidance 1 and 2 on preservation, frame caps) without hurting the guidance-2 readout. Guidance-1 preservation readouts of the arm, its control and the parent are added.",
                [(hn, FLAT, BASE + CTRL + " --history-noise 0.15", 1000)], 1.1, smoke=[smoke("C4", FLAT)], extra=extra)
    noz = BASE + TWIN + f" --exclude-donor-segments zˤ --twin-pairs {NOZ}"
    g = L.stage("C6ZF", g, H + "Composition screen, flat encoder: the emphatic zˤ is held out of the donor data (rows removed) and of the margin; the other emphatics and q are trained as in the bridge. "
                "Question: is the held-out zˤ realised (recall with twin false alarm, validated probe cell) above the parent, towards the arm that saw it (R10-FLAT-A4K). Screen only: 19 tokens, no "
                "atomic / shuffled control tonight.", [("R10-FLAT-XZ", FLAT, noz, 1000)], 0.8, smoke=[smoke("C6ZF", FLAT, "F")])
    g = L.stage("C6ZH", g, H + "Composition screen, hybrid encoder (features with per-segment interaction): same holdout of zˤ; seen reference R10-HYBRID-A4K.",
                [("R10-HYBRID-XZ", HYBRID, noz, 1000)], 0.8, smoke=[smoke("C6ZH", HYBRID, "H")])
    pe = {"id": "R10n-EXTW-PARENT-EVAL", "command": f"bash {R9}/acq/run_acq_eval.sh {R9}/runs/R10-W2T-PE/eval {W2T} R10-W2T-PE 200 --weights ema", "depends": ["R10n-EXTW-GATE"],
          "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED"], "timeout_s": 18000,
          "result_file": f"{R9}/runs/R10-W2T-PE/eval/results.json", "preflight": f"set -e; test -s {W2T}; test ! -e {R9}/runs/R10-W2T-PE/eval/results.json"}
    g = L.stage("EXTW", g, H + "Trimmed parent (W2T-FLAT: pool targets without the trailing silence, the verified EOS defect of the W2 parents): bridge pair on that parent. Question: are the frame caps "
                "that rise in every donor arm a consequence of the untrimmed parent. Controls: the pair on the untrimmed parent, and the trimmed parent's own readout.",
                [("R10-W2T-A4K", W2T, BASE + TWIN, 1000), ("R10-W2T-A0", W2T, BASE + CTRL, 1000)], 1.8, extra=[pe])
    L.plain("R10n-MORNING-W1", f"bash {R9}/night/morning_tables.sh w1", f"{R9}/summaries/overnight_20261210/morning_w1.json", "set -e; true", [g], H + "Morning tables of worker 1 (CPU).", timeout=7200, fail=("FAILED",))
    return L.entries


def worker2():
    L = Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    s3 = opt(BASE, seed=20261212)
    g = L.stage("EXT", "R10f-REUSE-FLAT-R10A4KE", H + "Extra arms on validated paths (joint scope, twin margin; one option changed against the bridge arm R10-FLAT-A4K): third training seed of the bridge pair "
                "(replication); voice dropout 0.5 in both passes (the historical A5 never applied it to the contrast pass); flow-batch multiplier 1 (the historical A4KF had the highest q and host-text "
                "transfer); 2,000 steps (dose). Each is read against R10-FLAT-A4K (two seeds on worker 1) and its replay-only control.",
                [("R10-FLAT-A4K-S3", FLAT, s3 + TWIN, 1000), ("R10-FLAT-A0-S3", FLAT, s3 + CTRL, 1000),
                 ("R10-FLAT-A4K-VD5", FLAT, BASE + TWIN + " --voice-dropout 0.5", 1000),
                 ("R10-FLAT-A4K-F1", FLAT, opt(BASE, flow_batch_multiplier=1) + TWIN, 1000),
                 ("R10-FLAT-A4K-2K", FLAT, opt(BASE, steps=2000, save_every="1000,2000") + TWIN, 2000)], 4.6)
    prev = g
    hyp = H + "Cross-voice reuse panels (12 cells, inference only) of the night's checkpoints, against R10-FLAT-A4K raw / EMA (done) and the parent floors."
    for run, label, w in (("R10-FLAT-A4K-VD5", "FLAT-R10VD5", "raw"), ("R10-FLAT-A4K-F1", "FLAT-R10F1", "raw")):
        ck, o = f"{R9}/runs/{run}/train/checkpoint_001000.pt", f"{R9}/runs/REUSE/{label}"
        L.plain(f"R10n-REUSE-{label}", f"bash {R9}/acq/reuse/run_reuse.sh {o} {ck} {label} {w}", f"{o}/results.json", f"set -e; test -s {ck}; test ! -e {o}/results.json", [prev], hyp, fail=("SCORING_FAILED",))
        prev = f"R10n-REUSE-{label}"
    for run, step, label, w in (("R10-FLAT-A4K-S2", 1000, "FLAT-R10A4KS2", "raw"), ("R10-FLAT-A4K-ANC", 1000, "FLAT-R10ANC", "raw"), ("R10-FLAT-CONS", 500, "FLAT-R10CONS", "raw"),
                                ("R10-FLAT-CONS-CTL", 500, "FLAT-R10CONSCTL", "raw"), ("R10-FLAT-S-NOSPK", 1000, "FLAT-R10NOSPK", "raw"), ("R10-FLAT-CONS", 500, "FLAT-R10CONSE", "ema")):
        o = f"{R9}/runs/REUSE/{label}"
        L.plain(f"R10n-REUSE-{label}", f"bash {R9}/night/fetch_and_reuse.sh {run} {step} {label} {w} 28800", f"{o}/results.json", f"set -e; test ! -e {o}/results.json", [prev], hyp + " Checkpoint of worker 1, "
                "copied box to box with its digest verified; the job waits without GPU until the peer's index arrives.", timeout=36000, fail=("SCORING_FAILED",))
        prev = f"R10n-REUSE-{label}"
    L.plain("R10n-MORNING-W2", f"bash {R9}/night/morning_tables.sh w2", f"{R9}/summaries/overnight_20261210/morning_w2.json", "set -e; true", [prev], H + "Morning tables of worker 2 (CPU).", timeout=7200, fail=("FAILED",))
    return L.entries


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for name, entries in (("worker1", worker1()), ("worker2", worker2())):
        ids = [e["id"] for e in entries]
        assert len(ids) == len(set(ids)), "duplicate ids"
        (out / f"{name}.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n")
        print(name, len(entries), "entries;", sum("run_acq3_train.sh" in e["command"] for e in entries), "trainings")


if __name__ == "__main__":
    main()
