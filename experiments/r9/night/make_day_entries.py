#!/usr/bin/env python3
"""Day of 2026-12-11 (owner GO: total budget 60 GPU-hours; both workers autonomous until the evening; written before
any result). Entries APPENDED to the two campaign lanes. Training stages go through the audit-ledger gate as every
stage of the campaign (gate entry: budget guard, arm-command check, ledger gate, release); they use option
combinations already validated by stage smokes (C6ZH, C6ZS, C6ZF), with another seed or another held-out segment.

worker 1 (dgx1r9x)  ANALOGY   held-out panel of the analogically initialised atomic checkpoint (derived copy)
                    REPH      hybrid seen + held-out (zˤ) arms, seeds 2 and 3, with the held-out panel
                    XSH       hybrid arm with sˤ held out, with the sˤ panel (parent, seen, held-out; flat parent and seen)
                    EOS       standard readout of the hybrid held-out arm at stop threshold -3 (exploratory)
                    PEER      panel readouts of worker 2's new arms (checkpoints copied box to box when they exist)
                    FINAL     CPU: contrasts of every encoder and seed, consonant identity, listening pack, report, tables
worker 2 (dgx2r9z)  REUSE     cross-voice reuse panels of the hybrid seen and held-out arms (seed 1)
                    REPS      shuffled seen + held-out arms, seeds 2 and 3; flat held-out arm, seed 2
                    XSF       flat and shuffled arms with sˤ held out
usage: make_day_entries.py OUT_DIR"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("night1", HERE / "make_overnight_entries.py")
n1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n1)
n1.CEILING_H = 60                                           # owner authorisation 2026-12-11 (audit/budget_ceiling.json on the workers)
R9, QDIR, FINAL, FLAT, HYBRID, TWIN, opt = n1.R9, n1.QDIR, n1.FINAL, n1.FLAT, n1.HYBRID, n1.TWIN, n1.opt
SHUF = f"{R9}/runs/W2-SHUF/train/checkpoint_008000.pt"
BASE = opt(n1.BASE, save_every="1000") + " --no-initial-save"                         # final checkpoint only (disk: ledger OWN-38)
S = {1: BASE, 2: opt(BASE, seed=20261211), 3: opt(BASE, seed=20261212)}
NOZ = TWIN + f" --exclude-donor-segments zˤ --twin-pairs {n1.NOZ}"
NOS = TWIN + " --exclude-donor-segments sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,rˤ:r"
H = "Day of 2026-12-11 (owner GO: 60 GPU-hours in total; NEXT_STAGE_PLAN.md; written before any result). "
EV = f"{R9}/runs/AUDIT-EVIDENCE"
PANEL = {"XZ2": f"{R9}/panels/acq_xz/kab_zx2.jsonl", "SX2": f"{R9}/panels/acq_xz/kab_sx2.jsonl"}
ck = lambda run, step=1000: f"{R9}/runs/{run}/train/checkpoint_{step:06d}.pt"            # noqa: E731
fp = lambda run, step=1000: f"{R9}/runs/FROM-PEER/{run}/checkpoint_{step:06d}.pt"        # noqa: E731
EVAL = {"pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED", "CONTRACT_VIOLATION"]}


def guard(L, tag, est):
    return f"python3 {R9}/v3/budget_guard.py {EV}/budget_{tag}.json 60 {est} R10 {L.queue} {L.peer} > /dev/null && "


def panel(L, kind, label, c, deps, ema=False, extra="", allow=("PASS",)):
    o = f"{R9}/runs/{kind}/{label}"
    return {**EVAL, "id": f"R10r-{kind}-{label}", "depends": deps, "allow_dependency_status": list(allow), "timeout_s": 9000, "result_file": f"{o}/results.json",
            "preflight": f"set -e; test -s {c}; test -s {PANEL[kind]}; test ! -e {o}",
            "command": guard(L, f"{kind}-{label}", 0.15) + f"XZ_PANEL={PANEL[kind]} bash {R9}/acq/xz/run_xz_eval.sh {o} {c} {label}" + (" --weights ema" if ema else "") + extra}


def pend(entries, hyp):
    return [{"status": "PENDING", "hypothesis": hyp, **e} for e in entries]


def worker1(prev="R10q-MORNING-W1E"):
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    out = []
    ana = f"{R9}/runs/R10-ATOM-XZ-ANALOGY/train/checkpoint_001000.pt"
    out += pend([panel(L, "XZ2", "ATOM-XZ-ANALOGY", ana, [prev], extra=f" --cpe-root {R9}/evalroots/v5", allow=FINAL)],
                H + "Analogical atomic control: a derived copy of the atomic held-out checkpoint whose row of zˤ is row(z) + mean[row(Xˤ) - row(X)] over the trained emphatics "
                    "(nothing else changed; acq/xz/derive_analogy_ckpt.py). Question: do learned atomic rows already carry the pharyngealisation offset.")
    tr = lambda st, run: [f"R10n-{st}-{run}-TRAIN"]                                       # noqa: E731
    arms = [(f"R10-HYBRID-{k}-S{s}", HYBRID, S[s] + (TWIN if k == "A4K" else NOZ), 1000) for s in (2, 3) for k in ("A4K", "XZ")]
    L.entries = []
    g = L.stage("REPH", prev, H + "Stage REPH, independent replication of the hybrid composition result: seen arm and zˤ-held-out arm on seeds 2 and 3 (seed 1: R10-HYBRID-A4K / -XZ). "
                "Read on the replacement held-out panel (150 tokens): recall AND twin false alarm of each seed's held-out arm against its seen arm, the parent and the shuffled twin of the same seed.",
                arms, 4.2, extra=[panel(L, "XZ2", f"HYBRID-{k}-S{s}", ck(f"R10-HYBRID-{k}-S{s}"), tr("REPH", f"R10-HYBRID-{k}-S{s}")) for s in (2, 3) for k in ("A4K", "XZ")])
    sx = [panel(L, "SX2", "HYBRID-PE", HYBRID, ["R10n-XSH-GATE"], ema=True), panel(L, "SX2", "HYBRID-A4K", ck("R10-HYBRID-A4K"), ["R10n-XSH-GATE"]),
          panel(L, "SX2", "HYBRID-XS", ck("R10-HYBRID-XS"), tr("XSH", "R10-HYBRID-XS")), panel(L, "SX2", "FLAT-PE", FLAT, ["R10n-XSH-GATE"], ema=True),
          panel(L, "SX2", "FLAT-A4K", ck("R10-FLAT-A4K"), ["R10n-XSH-GATE"])]
    g = L.stage("XSH", g, H + "Stage XSH, a second held-out segment of the same lane: sˤ removed from the donor rows and from the margin (zˤ and the other emphatics trained), hybrid encoder. "
                "Read on the sˤ panel (every evaluation sentence with sˤ, prompts without it): recall on sˤ AND false alarm on s, against the parent and the seen arm.",
                [("R10-HYBRID-XS", HYBRID, S[1] + NOS, 1000)], 1.6, extra=sx)
    out += L.entries
    o = f"{R9}/runs/R10-HYBRID-XZ/eval_eosthr_m3"
    out += pend([{**EVAL, "id": "R10r-EOSDIAG-HYBRID-XZ-THR-M3", "depends": [g], "allow_dependency_status": FINAL, "timeout_s": 18000, "result_file": f"{o}/results.json",
                  "preflight": f"set -e; test -s {ck('R10-HYBRID-XZ')}; test ! -e {o}",
                  "command": guard(L, "EOSDIAG-HYBRID-XZ-M3", 0.3) + f"bash {R9}/acq/run_acq_eval.sh {o} {ck('R10-HYBRID-XZ')} R10-HYBRID-XZ-T3 200 --eos-threshold -3"}],
                H + "EOS diagnosis (exploratory): the hybrid held-out arm (74 caps of 551) at stop threshold -3, same items, seed and prompts; with worker 1's scorer the Kabyle contrasts and tail verdicts are re-read "
                    "(acquisition and completeness under the lower threshold).")
    peer = []
    for kind, label, run in (("XZ2", "SHUF-A4K-S2", "R10-SHUF-A4K-S2"), ("XZ2", "SHUF-XZ-S2", "R10-SHUF-XZ-S2"), ("XZ2", "FLAT-XZ-S2", "R10-FLAT-XZ-S2"), ("XZ2", "SHUF-A4K-S3", "R10-SHUF-A4K-S3"),
                             ("XZ2", "SHUF-XZ-S3", "R10-SHUF-XZ-S3"), ("SX2", "FLAT-XS", "R10-FLAT-XS"), ("SX2", "SHUF-XS", "R10-SHUF-XS")):
        fid = f"R10r-FETCH-{run}"
        peer.append({"id": fid, "depends": [g], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30000,
                     "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} 1000 25200", "preflight": "set -e; true"})
        peer.append(panel(L, kind, label, fp(run), [fid]))
    peer += [panel(L, "XZ2", "FLAT-A4K-S2", ck("R10-FLAT-A4K-S2"), [g], allow=FINAL), panel(L, "SX2", "SHUF-PE", fp("W2-SHUF", 8000), [g], ema=True, allow=FINAL),
             panel(L, "SX2", "SHUF-A4K", fp("R10-SHUF-A4K"), [g], allow=FINAL)]
    out += pend(peer, H + "Panel readouts of worker 2's arms on worker 1 (one evaluator, one scorer): the checkpoint is copied box to box when its index has arrived (waits without GPU, up to 7 h) and verified.")
    last = [e["id"] for e in peer if e["id"].startswith("R10r-XZ2") or e["id"].startswith("R10r-SX2")]
    out += pend([{"id": "R10r-DAY-FINAL", "depends": last + ["R10r-EOSDIAG-HYBRID-XZ-THR-M3"], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 10800,
                  "result_file": f"{R9}/summaries/day_20261211/day_final.json", "preflight": f"set -e; test ! -e {R9}/summaries/day_20261211/day_final.json", "command": f"bash {R9}/acq/xz/run_day_final.sh"}],
                H + "CPU: contrasts of every encoder and seed on both panels, consonant identity of the realised segment, listening pack and report rebuilt. Runs whatever the earlier entries returned.")
    return out


def worker2(prev="R10q-EOSDIAG-FLAT-A4K-S3-THR-M3"):
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    out = []
    reuse = []
    for run, label in (("R10-HYBRID-A4K", "HYBRID-R10A4K"), ("R10-HYBRID-XZ", "HYBRID-R10XZ")):
        o = f"{R9}/runs/REUSE/{label}"
        reuse.append({**EVAL, "id": f"R10r-REUSE-{label}", "depends": [prev], "allow_dependency_status": FINAL, "timeout_s": 21600, "result_file": f"{o}/results.json",
                      "preflight": f"set -e; test ! -e {o}/results.json", "command": guard(L, f"REUSE-{label}", 0.45) + f"bash {R9}/night/fetch_and_reuse.sh {run} 1000 {label} raw 3600"})
    out += pend(reuse, H + "Cross-voice accessibility of what the hybrid arms acquired: the standard reuse panel (Kabyle text under Kabyle and host voices; host text with one phone edited) for the hybrid seen arm and the "
                           "hybrid zˤ-held-out arm, as read for the flat arms during the night.")
    tr = lambda st, run: [f"R10n-{st}-{run}-TRAIN"]                                       # noqa: E731
    L.entries = []
    arms = [("R10-SHUF-A4K-S2", SHUF, S[2] + TWIN, 1000), ("R10-SHUF-XZ-S2", SHUF, S[2] + NOZ, 1000), ("R10-FLAT-XZ-S2", FLAT, S[2] + NOZ, 1000),
            ("R10-SHUF-A4K-S3", SHUF, S[3] + TWIN, 1000), ("R10-SHUF-XZ-S3", SHUF, S[3] + NOZ, 1000)]
    g = L.stage("REPS", reuse[-1]["id"], H + "Stage REPS, the controls of the replication: shuffled seen and zˤ-held-out arms on seeds 2 and 3, flat held-out arm on seed 2 (flat seen seed 2 and both flat arms of seed 3 exist). "
                "Their panel readouts run on worker 1 (R10r-XZ2-*).", arms, 4.6)
    g = L.stage("XSF", g, H + "Stage XSF, controls of the second held-out segment: flat and shuffled arms with sˤ held out. Panel readouts on worker 1 (R10r-SX2-*).",
                [("R10-FLAT-XS", FLAT, S[1] + NOS, 1000), ("R10-SHUF-XS", SHUF, S[1] + NOS, 1000)], 1.9)
    out += L.entries
    out += pend([{"id": "R10r-MORNING-W2C", "depends": [g], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 7200,
                  "command": f"bash {R9}/night/morning_tables.sh w2 c", "result_file": f"{R9}/summaries/overnight_20261210/morning_w2c.json", "preflight": "set -e; true"}],
                H + "Tables of worker 2, third run (CPU): the reuse panels of the hybrid arms.")
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for name, e in (("worker1", worker1()), ("worker2", worker2())):
        assert len({x["id"] for x in e}) == len(e), [x["id"] for x in e]
        (out / f"{name}.json").write_text(json.dumps(e, ensure_ascii=False, indent=1) + "\n")
        print(name, len(e), "entries;", sum("run_acq3_train.sh" in x["command"] for x in e), "trainings;", [x["id"] for x in e if x["id"].endswith("GATE")])
