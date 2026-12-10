#!/usr/bin/env python3
"""Fourth part of the night of 2026-12-10: the atomic composition control (stage C6ZA) on trainer revision 5
(directory v5/ beside revisions 3 and 4: revision 4 + atomic vocabulary extension, ledger OWN-28), appended to worker
1's lane (the atomic parent and the revision-5 evidence live there); and evaluation-only fallback entries for worker 2
behind its queue (reuse panels of existing checkpoints), each behind the budget guard.
usage: make_overnight4_entries.py OUT_DIR"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("night1", HERE / "make_overnight_entries.py")
n1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n1)
spec = importlib.util.spec_from_file_location("night2", HERE / "make_overnight2_entries.py")
n2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n2)
n1.CEILING_H = 36
R9, QDIR, FINAL, BASE, TWIN, NOZ = n1.R9, n1.QDIR, n1.FINAL, n1.BASE, n1.TWIN, n1.NOZ
PIN5 = "0be2f0396f38b3df95592954e3c5cee5de9a62bc567587c03f56fefd42094c89"      # sha256 of the deployed v5/SOURCES.sha256
ATOM = f"{R9}/runs/W2-ATOMIC/train/checkpoint_008000.pt"
EV = f"{R9}/runs/AUDIT-EVIDENCE"
H = ("Overnight campaign 2026-12-10, fourth part (OVERNIGHT_PLAN_20261210.md, third addendum; written before any result). ")


def to_rev(entries, pin, v):
    text = json.dumps(entries, ensure_ascii=False)
    for a, b in ((n1.PIN, pin), (f"cd {R9}/v3 && echo", f"cd {R9}/{v} && echo"), (f"{R9}/v3/run_acq3_train.sh", f"{R9}/{v}/run_acq3_train.sh")):
        assert a in text
        text = text.replace(a, b)
    assert n1.PIN not in text
    return json.loads(text)


def worker1(prev="R10p-MORNING-W1C"):
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    ext = " --atomic-add-donor-segments"
    pfx, gate = "R10n-C6ZA", "R10n-C6ZA-GATE"
    tr = lambda run: [f"{pfx}-{run}-TRAIN"]                     # noqa: E731
    pe = {"id": f"{pfx}-ATOM-PARENT-EVAL", "command": f"bash {R9}/acq/run_acq_eval.sh {R9}/runs/R10-ATOM-PE/eval {ATOM} R10-ATOM-PE 200 --weights ema", "depends": [gate],
          "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED"], "timeout_s": 18000,
          "result_file": f"{R9}/runs/R10-ATOM-PE/eval/results.json", "preflight": f"set -e; test -s {ATOM}; test ! -e {R9}/runs/R10-ATOM-PE/eval/results.json"}
    extra = [pe] + [{**n2.xz(L, label, c, ema), "depends": dep, "allow_dependency_status": ["PASS"]} for label, c, ema, dep in (
        ("ATOM-PE", ATOM, True, [gate]), ("ATOM-A4K", n2.ck("R10-ATOM-A4K"), False, tr("R10-ATOM-A4K")), ("ATOM-XZ", n2.ck("R10-ATOM-XZ"), False, tr("R10-ATOM-XZ")))]
    g = L.stage("C6ZA", prev, H + "Stage C6ZA, atomic composition control on trainer revision 5: the atomic encoder (one row per segment, no features) with its vocabulary extended by "
                "the donor segments used. Seen reference R10-ATOM-A4K; held-out arm R10-ATOM-XZ (zˤ removed from donor rows and margin: it stays the <unk> row). Question: the floor of the "
                "held-out panel for an encoder that CANNOT compose, at matched data, steps, seed and margin, against the flat / hybrid / shuffled held-out arms.",
                [("R10-ATOM-A4K", ATOM, BASE + TWIN + ext, 1000), ("R10-ATOM-XZ", ATOM, BASE + TWIN + f" --exclude-donor-segments zˤ --twin-pairs {NOZ}" + ext, 1000)], 2.6,
                smoke=[("", f"bash {R9}/v5/run_acq3_stage_smoke.sh C6A {ATOM}", f"{EV}/stage_smoke_C6A.json")], extra=extra)
    L.plain("R10p-MORNING-W1D", f"bash {R9}/night/morning_tables.sh w1 d", f"{R9}/summaries/overnight_20261210/morning_w1d.json", "set -e; true", [g], H + "Morning tables, fourth run (CPU).",
            timeout=7200, fail=("FAILED",))
    return to_rev(L.entries, PIN5, "v5")


def worker2():
    """Fallback, evaluation only (existing checkpoints): reuse panels that complete matched comparisons. No dependency:
    the list order puts them last; each is behind the budget guard and refuses to overwrite."""
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    hyp = H + "Fallback (evaluation of existing checkpoints): cross-voice reuse panel completing a matched comparison (replay-only control of the third seed; EMA weights of the third seed and of the donor-voice-dropout arm)."
    out = []
    for run, label, w in (("R10-FLAT-A0-S3", "FLAT-R10A0S3", "raw"), ("R10-FLAT-A4K-S3", "FLAT-R10A4KS3E", "ema"), ("R10-FLAT-A4K-DVD8", "FLAT-R10DVD8E", "ema")):
        ckpt, o = n2.ck(run), f"{R9}/runs/REUSE/{label}"
        out.append({"id": f"R10p-FB-REUSE-{label}", "status": "PENDING", "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED"], "timeout_s": 21600,
                    "command": n2.guard(L, f"FB-{label}", 0.4) + f"bash {R9}/acq/reuse/run_reuse.sh {o} {ckpt} {label} {w}", "result_file": f"{o}/results.json",
                    "preflight": f"set -e; test -s {ckpt}; test ! -e {o}/results.json", "hypothesis": hyp})
    out.append({"id": "R10p-MORNING-W2B", "status": "PENDING", "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 7200, "hypothesis": H + "Morning tables of worker 2, second run (CPU).",
                "command": f"bash {R9}/night/morning_tables.sh w2 b", "result_file": f"{R9}/summaries/overnight_20261210/morning_w2b.json", "preflight": "set -e; true"})
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for name, e in (("worker1", worker1()), ("worker2", worker2())):
        assert len({x["id"] for x in e}) == len(e)
        (out / f"{name}.json").write_text(json.dumps(e, ensure_ascii=False, indent=1) + "\n")
        print(name, len(e), "entries;", sum("run_acq3_train.sh" in x["command"] for x in e), "trainings")
