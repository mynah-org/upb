"""Rebuild the weekend GPU ledger rows for queue entries A10*/A20*/A31F*/A40F* from the queue's own start/finish stamps
(lane wall time = GPU charge, conservative: CPU-only tails inside a GPU job are charged). Keeps the A00 rows as written.
usage: ledger.py"""
import datetime as dt
import json

L = "/home/gabriele/fable-upb-staging/regression/weekend_dgx1/GPU_LEDGER.tsv"
Q = "/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx1.json"
SLOT = {"A10F": ("A10F(rollover)", 0), "A10": ("A10", 2.45), "A20": ("A20", 2.55), "A31F": ("A30/A31F", 2.80), "A31": ("A30/A31F", 2.80), "A31R": ("A31R(rollover)", 0), "A31N": ("A31R(rollover)", 0), "KR5R": ("ENC(rollover)", 0), "B20A": ("ENC(rollover)", 0), "KR5R": ("ENC(rollover)", 0), "A40F": ("A40F", 1.20)}
MINE = {"A10-train-a","A10-train-b","A10-train-c","A10-eval","A20-train-held","A20-train-ceiling","A20-enc-ho","A20-enc-sh","A20-enc-ceil","A20-eval","A31F-train-b","A31F-eval","A40F-train-n","A40F-train-d","A40F-eval","A40F-eval-n","A40F-eval-d","A40F-summary","A10F-train-a","A10F-train-b","A10F-train-c","A10F-eval","A31-train-i","A31-train-p","A31-eval","A31R-train-i","A31R-train-p","A31R-eval","KR5R-preserve-replayonly","B20A-enc-ta","B20A-enc-ctl","B20A-eval","A31N-train-b","A31N-eval","B20A-enc-ctl-r","B20A-eval-r"}
rows = [l for l in open(L).read().splitlines() if l.split("\t")[0] in ("slot", "A00")]
now = dt.datetime.now(dt.timezone.utc)
tot = {"A00": sum(float(l.split("\t")[5] or 0) for l in rows[1:])}
for e in json.load(open(Q)):
    k = e["id"].split("-")[0]
    if e["id"] not in MINE or not e.get("started_at"):
        continue
    s = dt.datetime.fromisoformat(e["started_at"])
    f = dt.datetime.fromisoformat(e["finished_at"]) if e.get("finished_at") else None
    m = round(((f or now) - s).total_seconds() / 60, 1)
    slot, cap = SLOT[k]
    tot[slot] = tot.get(slot, 0) + m
    rows.append("\t".join([slot, e["id"] + ("" if f else " (running)"), e.get("run_id", ""), s.strftime("%Y-%m-%dT%H:%M:%SZ"),
                           f.strftime("%Y-%m-%dT%H:%M:%SZ") if f else "", str(m), str(cap), e.get("status", "")]))
grand = sum(tot.values())
rows.append(f"TOTAL\t{json.dumps({k: round(v, 1) for k, v in tot.items()})}\t\t\t\t{round(grand, 1)}\t9.75\tused {grand / 60:.2f} GPU-h")
open(L, "w").write("\n".join(rows) + "\n")
print("\n".join(rows[-6:]))
