#!/usr/bin/env python3
"""Third part of the night of 2026-12-10: the donor arm with history noise (stage C4_DONOR), on trainer revision 4
(directory v4/ beside the pinned revision 3: revision 3 + the same history noise in the margin pass, audit ledger
NA-I03). Appended to worker 1's lane, where the revision-4 validation evidence lives. The stage's gate needs: the
revision-4 tests and mutations, its CPU equivalence with revision 3 (option off) and CPU resume (option on), its GPU
resume smoke, its stage smoke (measured noise level on the margin pass), the explicit-recipe check.
usage: make_overnight3_entries.py OUT_DIR"""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("night1", Path(__file__).resolve().parent / "make_overnight_entries.py")
n1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n1)
n1.CEILING_H = 36
R9, QDIR, FINAL, FLAT, BASE, TWIN = n1.R9, n1.QDIR, n1.FINAL, n1.FLAT, n1.BASE, n1.TWIN
PIN4 = "b007b63034cd3b09cbe666633f886e86acf8fd2a4aaa3b8f6ef081ba960e0415"      # sha256 of the deployed v4/SOURCES.sha256
EV = f"{R9}/runs/AUDIT-EVIDENCE"
H = ("Overnight campaign 2026-12-10, third part (OVERNIGHT_PLAN_20261210.md, second addendum; written before any result). Stage C4_DONOR on trainer revision 4: "
     "donor arm with history noise 0.15 in the main AND the margin pass, against R10-FLAT-A4K (three seeds) and the replay-only R10-FLAT-A0-HN. Question: does history noise reduce "
     "exposure bias (guidance-1 gap, frame caps) in a donor arm without costing acquisition (q, twin false alarm) or preservation.")


def to_v4(entries):
    text = json.dumps(entries, ensure_ascii=False)
    for a, b in ((n1.PIN, PIN4), (f"cd {R9}/v3 && echo", f"cd {R9}/v4 && echo"), (f"{R9}/v3/run_acq3_train.sh", f"{R9}/v4/run_acq3_train.sh")):
        assert a in text
        text = text.replace(a, b)
    assert n1.PIN not in text
    return json.loads(text)


def worker1():
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    hn = "R10-FLAT-A4K-HN"
    last = f"R10n-C4_DONOR-{hn}-EVAL-EMA"
    extra = [n1.cfg1_eval("R10n-C4_DONOR-CFG1-A4K-HN", hn, f"{R9}/runs/{hn}/train/checkpoint_001000.pt", [last]),
             n1.cfg1_eval("R10n-C4_DONOR-CFG1-A4K", "R10-FLAT-A4K", f"{R9}/runs/R10-FLAT-A4K/train/checkpoint_001000.pt", [last])]
    g = L.stage("C4_DONOR", "R10p-MORNING-W1B", H, [(hn, FLAT, BASE + TWIN + " --history-noise 0.15", 1000)], 1.4,
                smoke=[("R", f"bash {R9}/v4/run_acq3_smoke.sh R4F {FLAT}", f"{R9}/runs/ACQ3-SMOKE-R4FA/smoke.json"),
                       ("S", f"bash {R9}/v4/run_acq3_stage_smoke.sh C4D {FLAT}", f"{EV}/stage_smoke_C4D.json")], extra=extra)
    L.plain("R10p-MORNING-W1C", f"bash {R9}/night/morning_tables.sh w1 c", f"{R9}/summaries/overnight_20261210/morning_w1c.json", "set -e; true", [g], H + " Morning tables, third run (CPU).",
            timeout=7200, fail=("FAILED",))
    return to_v4(L.entries)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    e = worker1()
    assert len({x["id"] for x in e}) == len(e)
    (out / "worker1.json").write_text(json.dumps(e, ensure_ascii=False, indent=1) + "\n")
    print(len(e), "entries;", sum("run_acq3_train.sh" in x["command"] for x in e), "training")
