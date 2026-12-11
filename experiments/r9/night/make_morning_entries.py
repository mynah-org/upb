#!/usr/bin/env python3
"""Morning of 2026-12-11 (owner GO: recover the failed evaluations, complete the composition investigation, within
the 36 GPU-hour ceiling). Evaluation-only entries for worker 1's lane, each behind the budget guard, each refusing to
overwrite; no training, no checkpoint is modified.

smoke   end-to-end generation smoke of the evaluator on the two revision-5 atomic checkpoints through the import
        root evalroots/v5 (the revision-5 `upbn` package), with the contract check (acq/eval_contract_check.py)
atom    the four standard readouts of the atomic arms that the evaluator refused during the night (their failed
        entries stay in the queue; their partial output directories were moved aside, not removed)
xz2     the replacement held-out panel (acq/xz/build_xz_panel2.py: the same 146 rows, explicit independent prompts
        from the whole evaluation manifest) for the parent, seen and held-out system of the hybrid, flat, shuffled and
        atomic encoders and the third flat seed: one machine, one evaluator, one scorer; peer checkpoints are copied
        box to box and verified against their index first (CPU)
usage: make_morning_entries.py smoke|atom|xz2|cross OUT.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("night1", HERE / "make_overnight_entries.py")
n1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n1)
spec = importlib.util.spec_from_file_location("night2", HERE / "make_overnight2_entries.py")
n2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n2)
R9, QDIR = n1.R9, n1.QDIR
L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
ROOT5 = f"{R9}/evalroots/v5"
PANEL2 = f"{R9}/panels/acq_xz/kab_zx2.jsonl"
H = "Morning of 2026-12-11 (owner GO; evaluation only, existing checkpoints unchanged). "
SMOKES = ["R10q-ATOMEVAL-SMOKE-A4K", "R10q-ATOMEVAL-SMOKE-XZ"]
BASE = {"status": "PENDING", "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "FAILED", "CONTRACT_VIOLATION"]}


def smoke():
    out = []
    for tag, run in (("A4K", "R10-ATOM-A4K"), ("XZ", "R10-ATOM-XZ")):
        o, c = f"{R9}/runs/AUDIT-EVIDENCE/atomeval_smoke_{tag}", n2.ck(run)
        out.append({**BASE, "id": f"R10q-ATOMEVAL-SMOKE-{tag}", "timeout_s": 3600, "result_file": f"{o}/results.json",
                    "command": n2.guard(L, f"ATOMEVAL-SMOKE-{tag}", 0.1) + f"bash {R9}/acq/run_eval_contract_smoke.sh {o} {c} {ROOT5}",
                    "preflight": f"set -e; test -s {c}; test -d {ROOT5}/upbn; test ! -e {o}; cd {R9}/v5 && sha256sum -c SOURCES.sha256 --quiet",
                    "hypothesis": H + "End-to-end generation smoke of the unchanged evaluator on a revision-5 atomic checkpoint through the revision-5 import root, with the contract "
                                      "check against the training record (sources, checkpoint identity, vocabulary, language schema, inference configuration, recordings)."})
    return out


def atom():
    out = []
    for run, w in (("R10-ATOM-A4K", "raw"), ("R10-ATOM-A4K", "ema"), ("R10-ATOM-XZ", "raw"), ("R10-ATOM-XZ", "ema")):
        d = "eval" if w == "raw" else "eval_ema"
        o, c, label = f"{R9}/runs/{run}/{d}", n2.ck(run), run + ("" if w == "raw" else "E")
        out.append({**BASE, "id": f"R10q-C6ZA-{run}-{d.upper().replace('_', '-')}", "depends": SMOKES, "allow_dependency_status": ["PASS"], "timeout_s": 18000,
                    "result_file": f"{o}/results.json", "preflight": f"set -e; test -s {c}; test ! -e {o}",
                    "command": n2.guard(L, f"C6ZA-{run}-{d}", 0.3) + f"bash {R9}/acq/run_acq_eval.sh {o} {c} {label} 200 --cpe-root {ROOT5}" + (" --weights ema" if w == "ema" else "")
                               + f" && sha256sum {ROOT5}/upbn/*.py > {o}/import_root_hashes.sha256",        # v2/run_eval.sh lists the revision-3 files in preserve/source_hashes.sha256 (review finding)
                    "hypothesis": H + "Standard readout of an atomic arm of stage C6ZA (refused during the night: the evaluator imported the revision-3 encoder source). Same "
                                      "wrapper, panels and options as every other arm; only the import root differs."})
    return out


def xz2():
    out, peer = [], []
    fp = lambda run, step=1000: f"{R9}/runs/FROM-PEER/{run}/checkpoint_{step:06d}.pt"                      # noqa: E731
    for run, step in (("W2-SHUF", 8000), ("R10-SHUF-A4K", 1000), ("R10-SHUF-XZ", 1000), ("R10-FLAT-A4K-S3", 1000), ("R10-FLAT-XZ-S3", 1000)):
        eid = f"R10q-FETCH-{run}"
        out.append({**BASE, "id": eid, "timeout_s": 7200, "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} {step}",
                    "preflight": f"set -e; test -s {R9}/peer/runs/{run}/train/checkpoint_{step:06d}.json", "hypothesis": H + "Box-to-box copy of a peer checkpoint, verified against its index (CPU)."})
        peer.append(eid)
    systems = [("HYBRID-PE", n1.HYBRID, True, False, []), ("HYBRID-A4K", n2.ck("R10-HYBRID-A4K"), False, False, []), ("HYBRID-XZ", n2.ck("R10-HYBRID-XZ"), False, False, []),
               ("FLAT-PE", n1.FLAT, True, False, []), ("FLAT-A4K", n2.ck("R10-FLAT-A4K"), False, False, []), ("FLAT-XZ", n2.ck("R10-FLAT-XZ"), False, False, []),
               ("ATOM-PE", f"{R9}/runs/W2-ATOMIC/train/checkpoint_008000.pt", True, False, []),
               ("ATOM-A4K", n2.ck("R10-ATOM-A4K"), False, True, SMOKES), ("ATOM-XZ", n2.ck("R10-ATOM-XZ"), False, True, SMOKES),
               ("SHUF-PE", fp("W2-SHUF", 8000), True, False, ["R10q-FETCH-W2-SHUF"]), ("SHUF-A4K", fp("R10-SHUF-A4K"), False, False, ["R10q-FETCH-R10-SHUF-A4K"]),
               ("SHUF-XZ", fp("R10-SHUF-XZ"), False, False, ["R10q-FETCH-R10-SHUF-XZ"]),
               ("FLAT-A4K-S3", fp("R10-FLAT-A4K-S3"), False, False, ["R10q-FETCH-R10-FLAT-A4K-S3"]), ("FLAT-XZ-S3", fp("R10-FLAT-XZ-S3"), False, False, ["R10q-FETCH-R10-FLAT-XZ-S3"])]
    for label, c, ema, v5, deps in systems:
        o = f"{R9}/runs/XZ2/{label}"
        out.append({**BASE, "id": f"R10q-XZ2-{label}", "depends": deps, "allow_dependency_status": ["PASS"], "timeout_s": 9000, "result_file": f"{o}/results.json",
                    "preflight": f"set -e; test -s {c}; test -s {PANEL2}; test ! -e {o}",
                    "command": n2.guard(L, f"XZ2-{label}", 0.15) + f"XZ_PANEL={PANEL2} bash {R9}/acq/xz/run_xz_eval.sh {o} {c} {label}" + (" --weights ema" if ema else "") + (f" --cpe-root {ROOT5}" if v5 else ""),
                    "hypothesis": H + "Replacement held-out zˤ panel (146 rows, 151 tokens, explicit independent prompts without the segment): recall AND twin false alarm of the "
                                      "parent, seen and held-out system of each encoder on the SAME recordings, one evaluator and one scorer."})
    return out


def cross():
    """After the full readouts: the vocabulary in use, row by row over the 200 standard rows and the 146 panel rows."""
    out = []
    for tag, a, b, deps in (("STD", f"{R9}/runs/R10-ATOM-A4K/eval/kab/results.json", f"{R9}/runs/R10-ATOM-XZ/eval/kab/results.json", ["R10q-C6ZA-R10-ATOM-A4K-EVAL", "R10q-C6ZA-R10-ATOM-XZ-EVAL"]),
                            ("XZ2", f"{R9}/runs/XZ2/ATOM-A4K/kab/results.json", f"{R9}/runs/XZ2/ATOM-XZ/kab/results.json", ["R10q-XZ2-ATOM-A4K", "R10q-XZ2-ATOM-XZ"])):
        o = f"{R9}/runs/AUDIT-EVIDENCE/atomeval_cross_{tag}.json"
        out.append({**BASE, "id": f"R10q-ATOMEVAL-CROSS-{tag}", "depends": deps, "allow_dependency_status": ["PASS"], "timeout_s": 600, "result_file": o, "preflight": f"set -e; test ! -e {o}",
                    "command": f"python3 {R9}/acq/eval_contract_check.py cross {a} {b} zˤ {o}", "hypothesis": H + "CPU check: unknown-row count of the held-out arm minus the seen arm equals the zˤ tokens, row by row."})
    return out


if __name__ == "__main__":
    e = {"smoke": smoke, "atom": atom, "xz2": xz2, "cross": cross}[sys.argv[1]]()
    assert len({x["id"] for x in e}) == len(e)
    Path(sys.argv[2]).write_text(json.dumps(e, ensure_ascii=False, indent=1) + "\n")
    print(sys.argv[1], len(e), "entries")
