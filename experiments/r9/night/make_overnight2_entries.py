#!/usr/bin/env python3
"""Second part of the overnight campaign of 2026-12-10 (owner GO 17:00 UTC: ceiling 36 GPU-hours, worker 2 must not
run out of gated work; OVERNIGHT_PLAN_20261210.md, addendum). Entries APPENDED to the two campaign lanes:

worker2.json  (lane dgx2r9z)  stage C6ZS  composition control on the shuffled encoder + a second flat seed, with
                                          the held-out zˤ panel (146 sentences) for parents, seen arms, held-out arms
                              stage C5B   acquisition with the donor rows' voice dropped (0.8), with its reuse panel
                              stage EXT2  matched replay-only controls of the dose and voice-dropout arms; reuse panels
                              tail        the peer-checkpoint reuse panels of the first part (they can wait for a
                                          checkpoint without GPU: re-queued behind the GPU work), morning tables
worker1.json  (lane dgx1r9x)  tail        held-out zˤ panel of the hybrid family and of the flat held-out arm, tables
Evaluation-only entries have no ledger stage; each carries the budget guard in its command.
usage: make_overnight2_entries.py OUT_DIR"""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("night1", Path(__file__).resolve().parent / "make_overnight_entries.py")
n1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n1)
n1.CEILING_H = 36                                           # owner authorisation 2026-12-10 17:00 (audit/budget_ceiling.json on the workers)
R9, QDIR, FINAL, FLAT, HYBRID, BASE, TWIN, CTRL, NOZ, opt = n1.R9, n1.QDIR, n1.FINAL, n1.FLAT, n1.HYBRID, n1.BASE, n1.TWIN, n1.CTRL, n1.NOZ, n1.opt
SHUF = f"{R9}/runs/W2-SHUF/train/checkpoint_008000.pt"
H = ("Overnight campaign 2026-12-10, second part (owner GO 17:00: ceiling 36 h; OVERNIGHT_PLAN_20261210.md addendum, where question, controls, criteria and branches "
     "are written before any result). ")
EV = f"{R9}/runs/AUDIT-EVIDENCE"


def guard(lane, tag, est_h):
    return f"python3 {R9}/v3/budget_guard.py {EV}/budget_{tag}.json 36 {est_h} R10 {lane.queue} {lane.peer} > /dev/null && "


def xz(lane, label, ckpt, ema=False):
    out = f"{R9}/runs/XZ/{label}"
    return {"id": f"R10p-XZ-{label}", "command": guard(lane, f"XZ-{label}", 0.3) + f"bash {R9}/acq/xz/run_xz_eval.sh {out} {ckpt} {label}" + (" --weights ema" if ema else ""),
            "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED"], "timeout_s": 9000, "result_file": f"{out}/results.json",
            "preflight": f"set -e; test -s {ckpt}; test -s {R9}/panels/acq_xz/kab_zx.jsonl; test ! -e {out}/results.json"}


def ck(run, step=1000):
    return f"{R9}/runs/{run}/train/checkpoint_{step:06d}.pt"


def worker2():
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    s3 = opt(BASE, seed=20261212)
    noz = TWIN + f" --exclude-donor-segments zˤ --twin-pairs {NOZ}"
    st, pfx = "C6ZS", "R10n-C6ZS"
    gate, tr = f"{pfx}-GATE", lambda run: [f"{pfx}-{run}-TRAIN"]                    # noqa: E731
    pe = {"id": f"{pfx}-SHUF-PARENT-EVAL", "command": f"bash {R9}/acq/run_acq_eval.sh {R9}/runs/R10-SHUF-PE/eval {SHUF} R10-SHUF-PE 200 --weights ema", "depends": [gate],
          "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED"], "timeout_s": 18000,
          "result_file": f"{R9}/runs/R10-SHUF-PE/eval/results.json", "preflight": f"set -e; test -s {SHUF}; test ! -e {R9}/runs/R10-SHUF-PE/eval/results.json"}
    extra = [pe] + [{**xz(L, label, c, ema), "depends": dep, "allow_dependency_status": ["PASS"]} for label, c, ema, dep in (
        ("SHUF-PE", SHUF, True, [gate]), ("FLAT-PE", FLAT, True, [gate]), ("FLAT-A4K", f"{R9}/runs/R10-FLAT-A4K-FROM-W1/checkpoint_001000.pt", False, [gate]),
        ("FLAT-A4K-S3", ck("R10-FLAT-A4K-S3"), False, [gate]), ("SHUF-A4K", ck("R10-SHUF-A4K"), False, tr("R10-SHUF-A4K")),
        ("SHUF-XZ", ck("R10-SHUF-XZ"), False, tr("R10-SHUF-XZ")), ("FLAT-XZ-S3", ck("R10-FLAT-XZ-S3"), False, tr("R10-FLAT-XZ-S3")))]
    g = L.stage(st, "R10n-EXT-GATE", H + "Stage C6ZS, composition control. The shuffled encoder (hybrid capacity, the parent languages' segment -> feature mapping deranged) is trained "
                "as the hybrid arms of worker 1: a seen reference (R10-SHUF-A4K) and an arm with zˤ held out of the donor rows and of the margin (R10-SHUF-XZ); a second flat held-out "
                "arm with the third seed (R10-FLAT-XZ-S3, seen reference R10-FLAT-A4K-S3). Question: is the held-out zˤ realised from its features (flat / hybrid above their parents, "
                "towards their seen arms) and NOT when the features of the known segments carry no phonetics (shuffled at its parent's level). Read on the held-out panel (146 "
                "sentences, 151 tokens of zˤ): recall AND twin false alarm.",
                [("R10-SHUF-A4K", SHUF, BASE + TWIN, 1000), ("R10-SHUF-XZ", SHUF, BASE + noz, 1000), ("R10-FLAT-XZ-S3", FLAT, s3 + noz, 1000)], 4.9,
                smoke=[("S", f"bash {R9}/v3/run_acq3_stage_smoke.sh C6S {SHUF}", f"{EV}/stage_smoke_C6S.json"),
                       ("F", f"bash {R9}/v3/run_acq3_stage_smoke.sh C6Z {FLAT} W2", f"{EV}/stage_smoke_C6ZW2.json")], extra=extra)
    dvd = "R10-FLAT-A4K-DVD8"
    reuse = lambda eid, run, label, deps, allow: {"id": eid, "command": f"bash {R9}/acq/reuse/run_reuse.sh {R9}/runs/REUSE/{label} {ck(run)} {label} raw", "depends": deps,   # noqa: E731
                                                  "allow_dependency_status": allow, "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED"], "timeout_s": 21600,
                                                  "result_file": f"{R9}/runs/REUSE/{label}/results.json", "preflight": f"set -e; test -s {ck(run)}; test ! -e {R9}/runs/REUSE/{label}/results.json"}
    g = L.stage("C5B", g, H + "Stage C5B, access independent of the voice at acquisition time: the bridge arm with the voice of the donor rows dropped with probability 0.8 in both passes "
                "(replay rows keep theirs). Question: does q under host voices on Kabyle text (reuse cell K_HV) rise against R10-FLAT-A4K (three seeds) without q under Kabyle voices "
                "falling. Complements C5 (consolidation after acquisition, worker 1) and VD5 (dropout 0.5 on every row).",
                [(dvd, FLAT, BASE + TWIN + " --donor-voice-dropout 0.8", 1000)], 1.4, smoke=[("", f"bash {R9}/v3/run_acq3_stage_smoke.sh C5B {FLAT}", f"{EV}/stage_smoke_C5B.json")],
                extra=[reuse("R10n-C5B-REUSE-FLAT-R10DVD8", dvd, "FLAT-R10DVD8", [f"R10n-C5B-{dvd}-TRAIN"], ["PASS"])])
    g2 = "R10n-EXT2-GATE"
    g = L.stage("EXT2", g, H + "Stage EXT2, matched controls on validated paths: replay-only 2,000 steps (control of the dose arm R10-FLAT-A4K-2K: is its preservation / cap change the "
                "donor or the extra steps) and replay-only with voice dropout 0.5 (control of R10-FLAT-A4K-VD5). Reuse panels of the third seed and of the dose arm.",
                [("R10-FLAT-A0-2K", FLAT, opt(BASE, steps=2000, save_every="1000,2000") + CTRL, 2000), ("R10-FLAT-A0-VD5", FLAT, BASE + CTRL + " --voice-dropout 0.5", 1000)], 3.1,
                extra=[reuse("R10n-EXT2-REUSE-FLAT-R10A4KS3", "R10-FLAT-A4K-S3", "FLAT-R10A4KS3", [g2], ["PASS"]),
                       {**reuse("R10n-EXT2-REUSE-FLAT-R10A4K2K", "R10-FLAT-A4K-2K", "FLAT-R10A4K2K", [g2], ["PASS"]),
                        "command": f"bash {R9}/acq/reuse/run_reuse.sh {R9}/runs/REUSE/FLAT-R10A4K2K {ck('R10-FLAT-A4K-2K', 2000)} FLAT-R10A4K2K raw",
                        "preflight": f"set -e; test -s {ck('R10-FLAT-A4K-2K', 2000)}; test ! -e {R9}/runs/REUSE/FLAT-R10A4K2K/results.json"}])
    prev = g
    hyp = H + "Cross-voice reuse panel of a worker-1 checkpoint (re-queued behind the GPU work of the second part: the job may wait for the checkpoint without GPU)."
    for run, step, label, w in (("R10-FLAT-A4K-S2", 1000, "FLAT-R10A4KS2", "raw"), ("R10-FLAT-A4K-ANC", 1000, "FLAT-R10ANC", "raw"), ("R10-FLAT-CONS", 500, "FLAT-R10CONS", "raw"),
                                ("R10-FLAT-CONS-CTL", 500, "FLAT-R10CONSCTL", "raw"), ("R10-FLAT-S-NOSPK", 1000, "FLAT-R10NOSPK", "raw"), ("R10-FLAT-CONS", 500, "FLAT-R10CONSE", "ema")):
        o = f"{R9}/runs/REUSE/{label}"
        L.plain(f"R10p-REUSE-{label}", f"bash {R9}/night/fetch_and_reuse.sh {run} {step} {label} {w} 14400", f"{o}/results.json", f"set -e; test ! -e {o}/results.json", [prev], hyp,
                timeout=21600, fail=("SCORING_FAILED",))
        prev = f"R10p-REUSE-{label}"
    L.plain("R10p-MORNING-W2", f"bash {R9}/night/morning_tables.sh w2", f"{R9}/summaries/overnight_20261210/morning_w2.json", "set -e; true", [prev], H + "Morning tables of worker 2 (CPU).", timeout=7200, fail=("FAILED",))
    return L.entries


def worker1():
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    hyp = H + "Held-out zˤ panel (146 sentences; inference only) of the hybrid family and of the flat held-out arm of worker 1; the flat references are read on worker 2."
    prev = "R10n-MORNING-W1"
    for label, c, ema in (("HYBRID-PE", HYBRID, True), ("HYBRID-A4K", ck("R10-HYBRID-A4K"), False), ("HYBRID-XZ", ck("R10-HYBRID-XZ"), False), ("FLAT-XZ", ck("R10-FLAT-XZ"), False),
                          ("FLAT-A4K", ck("R10-FLAT-A4K"), False), ("FLAT-PE", FLAT, True)):
        e = xz(L, label, c, ema)
        L.entries.append({**e, "status": "PENDING", "depends": [prev], "allow_dependency_status": FINAL, "hypothesis": hyp})
        prev = e["id"]
    L.plain("R10p-MORNING-W1B", f"bash {R9}/night/morning_tables.sh w1 b", f"{R9}/summaries/overnight_20261210/morning_w1b.json", "set -e; true", [prev], H + "Morning tables of worker 1, second run (CPU).",
            timeout=7200, fail=("FAILED",))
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
