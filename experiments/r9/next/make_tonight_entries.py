#!/usr/bin/env python3
"""Queue entries prepared on 2026-12-11 for the evening (written before any of today's results was read; NOT added
to any queue by this file). Every entry is HELD. Inference entries wait for the gap-cycle GPU validation
(R10v-GAP-*) and for the CPU preparation (runs/PREP/SUMMARY.json COMPLETE); training stages go through the
audit-ledger gate like every stage of the campaign (budget guard, arm-command check, ledger gate, release), with the
revision-3 trainer and option combinations already exercised by the stage smokes (a held-out segment with a reduced
margin list; a shuffled-arm parent), under new values. Nothing here changes a file of the running campaign.

worker 1  CAUSAL    the minimal causal table on the hybrid held-out arm (necessity: six interventions on the zˤ panel),
                    then sufficiency on the plain-z panel (untouched, injection with and without the interaction term,
                    random vector); the extended cells come after the peer readouts
          UNSH      OPTIONAL and LAST: unshared-modifier control (nearly implied once necessity is shown)
          EOS       head-silenced dumps of two arms for the head refit (fit, derivation and confirmation are CPU /
                    later entries: the confirmation is queued only after the offline screen is read)
          PEER      panel readouts of worker 2's two arms (fetch entries wait without GPU: last in the lane)
worker 2  XJH       joint holdout {zˤ, ðˤ}: hybrid arm (the nearest trained neighbour of zˤ removed as well)
          XQH       core-lane holdout: q held out, hybrid arm (the modifier lane is not involved)
Decision rules, written before the results (reviews/20261211_afternoon/TONIGHT_PLAN.md has the full text):
  CAUSAL  modifier feature removed and recall does NOT fall towards the false-alarm level  -> stop UNSH / XQH / XJH
          and every new parent: the held-out result is not carried by the modifier, re-examine first.
  UNSH    held-out arm clearly above the floor (lower bound of recall - false alarm above the parent's) with the seen
          arm acquiring -> the transfer does not need the shared modifier: composition NOT supported.
usage: make_tonight_entries.py OUT_DIR   -> OUT_DIR/tonight_w1.json, tonight_w2.json, tonight_summary.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("day", HERE.parent / "night" / "make_day_entries.py")
day = importlib.util.module_from_spec(spec); spec.loader.exec_module(day)
n1, R9, QDIR, FINAL, HYBRID, TWIN, opt, S, EVAL, guard, pend = day.n1, day.R9, day.QDIR, day.FINAL, day.HYBRID, day.TWIN, day.opt, day.S, day.EVAL, day.guard, day.pend
STAGE = "/home/gabriele/fable-upb-staging"
G = f"{STAGE}/gap_cycle_20261211"
PREP = f"{G}/runs/PREP"
SPECS = f"{G}/experiments/r9/next/validation/specs"
H = "Evening of 2026-12-11 (prepared off the LAN, written before today's results were read; HELD until the owner releases it). "
OWNER = "OWNER: prepared entry, release by hand after the validation and the CPU preparation passed"
READY = f"set -e; grep -q '\"status\": \"COMPLETE\"' {PREP}/SUMMARY.json; "
CK = day.ck
MINIMAL = ["zx_remove_feature", "zx_modifier_lane_zero", "zx_interaction_zero", "zx_random_on_marked", "zx_out_target", "zx_out_neighbours"]
SUFFICIENCY = ["null", "z_inject_pharyngeal", "z_inject_pharyngeal_no_inter", "zx_random_vector"]      # plain-z panel: right after the minimal table
EXTENDED = ["zx_lane_and_interaction_zero", "zx_whole_lane_zero", "zx_wrong_modifier", "zx_base_swap_voiceless", "zx_out_half", "zx_random_on_marked_s2", "zx_random_on_marked_s3"]
PLAIN = ["z_interaction_zero", "zx_random_vector_s2", "zx_random_vector_s3"]
IV_H = 0.15                                                  # one panel generation + scoring, as the held-out panel readouts
NOZD = TWIN + " --exclude-donor-segments zˤ,ðˤ --twin-pairs q:k,ħ:h,tˤ:t,sˤ:s,rˤ:r"
NOQ = TWIN + " --exclude-donor-segments q --twin-pairs ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r"


def iv(L, name, panel, label, deps, allow=("PASS",)):
    o = f"{G}/runs/IV/{label}/{name}"
    return {"id": f"R10t-IV-{label}-" + name.upper().replace("_", "-"), "status": "HELD", "held_reason": OWNER, "depends": deps, "allow_dependency_status": list(allow),
            "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED", "CONTRACT_VIOLATION"], "timeout_s": 9000, "result_file": f"{o}/iv_panel.json",
            "preflight": READY + f"test -s {panel}; test ! -e {o}",
            "command": guard(L, f"IV-{label}-{name}", IV_H) + f"bash {G}/experiments/r9/next/run_iv_panel.sh {SPECS}/{name}.json {o} {CK('R10-HYBRID-XZ')} {panel} {label}-{name}"}


def hold(entries):
    return [{**e, "status": "HELD", "held_reason": e.get("held_reason") or OWNER} for e in entries]


def worker1_causal_and_unsh():
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    out, hyp = [], H + ("Causal table on the hybrid zˤ-held-out arm (inference only, through the validated launcher): what carries the held-out segment. "
                        "Read as 'judged marked at the expected position' under each intervention, with the unread rate; decision rule in the generator's header.")
    zx, zt = day.PANEL["XZ2"], f"{PREP}/kab_ztwin.jsonl"
    prev = ["R10v-GAP-CAUSAL"]
    for group, names, panel, label in (("minimal (necessity)", MINIMAL, zx, "ZX"), ("sufficiency", SUFFICIENCY, zt, "ZT"), ("extended", EXTENDED, zx, "ZX"), ("plain, further", PLAIN, zt, "ZT")):
        for n in names:                                            # one serial chain in the declared order
            e = iv(L, n, panel, label, prev)
            e["hypothesis"] = hyp + f" Group: {group}."
            out.append(e)
            prev = [e["id"]]
    core = out[len(MINIMAL) + len(SUFFICIENCY) - 1]["id"]          # necessity + sufficiency: what the later stages wait for
    unsh = f"{PREP}/W2-HYBRID-UNSH/train/checkpoint_008000.pt"
    L.entries = []
    g = L.stage("UNSH", out[-1]["id"], H + "OPTIONAL, LAST (the focused review and our own reading: nearly implied once the causal table shows necessity; release only if budget remains). Stage UNSH, unshared-modifier control of the composition result: the hybrid parent with every Kabyle emphatic re-coded as its true core plus a modifier "
                "that no other core uses and no corpus trained (derived parent, tensors proved equal). Seen arm and zˤ-held-out arm, seed 1, read on the held-out panel: recall AND twin false alarm against "
                "the hybrid arms of the same seed. Held-out at the floor with the seen arm acquiring supports transfer through the shared modifier; held-out above the floor refutes it.",
                [("R10-UNSH-A4K", unsh, S[1] + TWIN, 1000), ("R10-UNSH-XZ", unsh, S[1] + day.NOZ, 1000)], 2.4,
                extra=[day.panel(L, "XZ2", f"UNSH-{k}", CK(f"R10-UNSH-{k}"), [f"R10n-UNSH-R10-UNSH-{k}-TRAIN"]) for k in ("A4K", "XZ")])
    return out, core, L


HYBRID_W2 = f"{R9}/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt"     # the hybrid parent was trained on worker 1: worker 2 trains from its verified copy (sha256 in fetch.json beside it)


def stage_xq(L, g, parent=HYBRID):
    return L.stage("XQH", g, H + "Stage XQH, a held-out segment that does not use the modifier lane: q (uvular place + stop manner, both trained on other segments) removed from the donor rows and from the margin, "
                "hybrid encoder. Read on the q panel (prompts without q): recall on q AND false alarm on k against the parent and the seen arm. Separates 'the modifier lane composes' from 'the factorised core composes'.",
                [("R10-HYBRID-XQ", parent, S[1] + NOQ, 1000)], 1.3)


def worker1():
    day.PANEL["QX2"] = f"{PREP}/kab_qx2.jsonl"
    iv_entries, core, L = worker1_causal_and_unsh()
    n_core = len(MINIMAL) + len(SUFFICIENCY)
    out, later, prev = iv_entries[:n_core], iv_entries[n_core:], ["R10v-GAP-EOSDUMP"]
    for run in ("R10-HYBRID-XZ", "R10-FLAT-A4K"):
        o = f"{G}/runs/EOSDUMP/{run}"
        out.append({"id": f"R10t-EOSDUMP-{run}", "status": "HELD", "held_reason": OWNER, "depends": prev, "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"],
                    "fail_statuses": ["FAILED", "CONTRACT_VIOLATION"], "timeout_s": 14400, "result_file": f"{o}/eos_dump.json", "preflight": READY + f"test ! -e {o}",
                    "command": guard(L, f"EOSDUMP-{run}", 0.6) + f"bash {G}/experiments/r9/next/run_eos_dump.sh {o} {CK(run)}",
                    "hypothesis": H + "Head-silenced trajectory dumps (the states the EOS head reads, to the frame cap) of the Kabyle evaluation rows and of the preservation panel, raw weights, one guidance value: "
                                      "input of the D1-style head refit with the existing fit tool. Not a readout. The fit and the offline screen are CPU; a free-running confirmation is queued only after the screen is read."})
        prev = [out[-1]["id"]]
    peer_at = len(out)
    last = out[-1]["id"]                                       # the peer readouts follow the dumps; fetches wait without GPU (ledger OWN-26)
    out += later + hold(L.entries)                             # extended cells, then the optional stage
    peer = [day.panel(L, "QX2", "HYBRID-PE", HYBRID, [last], ema=True, allow=FINAL)]
    peer.append(day.panel(L, "QX2", "HYBRID-A4K", CK("R10-HYBRID-A4K"), [peer[-1]["id"]], allow=FINAL))            # one serial chain
    for kind, label, run in (("XZ2", "HYBRID-XJ", "R10-HYBRID-XJ"), ("QX2", "HYBRID-XQ", "R10-HYBRID-XQ")):
        fid = f"R10t-FETCH-{run}"                          # waits without GPU for worker 2's checkpoint: placed LAST in the lane (ledger OWN-26)
        peer.append({"id": fid, "depends": [peer[-1]["id"]], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30000,
                     "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} 1000 25200", "preflight": "set -e; true"})
        peer.append(day.panel(L, kind, label, day.fp(run), [fid]))
    for e in peer:
        e["hypothesis"] = H + "Panel readouts of the core-lane holdout (q panel: parent, seen arm, held-out arm) and of the joint holdout (zˤ panel), on worker 1 (one evaluator, one scorer)."
    for e in peer:
        if "run_xz_eval.sh" in e["command"] and "QX2" in e["id"]:
            e["preflight"] = READY + e["preflight"].replace("set -e; ", "", 1)
    assert out[peer_at]["depends"] == [core]                   # the extended cells wait for necessity + sufficiency to PASS; they sit after the peer readouts in the lane
    for e in out:
        if "UNSH" in e["id"] and e["id"].endswith(("-TRAIN", "-GATE")):
            e["preflight"] = READY + e["preflight"].replace("set -e; ", "", 1)      # the derived parent comes from the CPU preparation
    return out[:peer_at] + hold(peer) + out[peer_at:]          # worker 2's arms are read before the extended cells and the optional stage


def worker2():
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    L.entries = []
    g = L.stage("XJH", "R10r-MORNING-W2C", H + "Stage XJH, joint holdout: zˤ AND its nearest trained neighbour ðˤ (voiced emphatic fricative, one place feature away) removed from the donor rows and from the margin, "
                "hybrid encoder. Read on the zˤ panel on worker 1 (R10r-XZ2-HYBRID-XJ): if recall stays near the single holdout's, interpolation from ðˤ does not explain it.",
                [("R10-HYBRID-XJ", HYBRID_W2, S[1] + NOZD, 1000)], 1.2)
    g = stage_xq(L, g, HYBRID_W2)
    return hold(L.entries)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    w1, w2 = worker1(), worker2()
    for name, es in (("tonight_w1.json", w1), ("tonight_w2.json", w2)):
        assert all(e["status"] in ("HELD", "PENDING") for e in es) and len({e["id"] for e in es}) == len(es)
        (out / name).write_text(json.dumps(es, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    est = {"validation (already prepared)": 0.85, "causal minimal (necessity)": len(MINIMAL) * IV_H, "sufficiency on the plain-z panel": len(SUFFICIENCY) * IV_H,
           "XJH (1 arm, readouts, panel on worker 1)": 1.35, "XQH (1 arm, readouts, 3 q panels on worker 1)": 1.75, "EOS dumps (2 arms)": 1.2,
           "later: causal extended": len(EXTENDED) * IV_H, "later: plain-z further": len(PLAIN) * IV_H, "optional, last: UNSH (2 arms, readouts, panels)": 2.4}
    core_h = round(sum(v for k, v in est.items() if not k.startswith(("later", "optional"))), 2)
    summary = {"core_gpu_hours": core_h, "entries": {"w1": len(w1), "w2": len(w2)}, "not_held": [e["id"] for e in w1 + w2 if e["status"] != "HELD"], "estimated_gpu_hours": est, "total": round(sum(est.values()), 2)}
    (out / "tonight_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
