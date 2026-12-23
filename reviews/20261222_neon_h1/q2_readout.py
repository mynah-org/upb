"""Sec.66 Q2 paired readout (CPU, local; inputs are tf trace dirs copied
from the worker). Usage:
  q2_readout.py <panel> <base_tf_dir> <cell_tf_dir> [<cell_tf_dir> ...]
Cell names derive from the receipt stretch_kind (base expected for the
first dir). Prints JSON + human summary to stdout; writes q2_<panel>.json
in the current directory.

Readout discipline (REVIEW_STRETCH_RECONCILIATION.md):
- primary denominator per cell: present in BASE with speech_found truthy,
  BASE tend_frames >= 35, unclipped in BASE (trim_requested <= trim_len),
  and (for manipulation cells) stretch_applied true and unclipped
  (trim_requested <= tend_eff); BASE cell itself: trim_len not None.
- pre-insert identity: exact[0..ins] cell vs BASE must be identical
  (max abs diff 0); divergent items are counted and excluded.
- censored j_fire (None) never counts as firing; window_fired None
  (censored window) excluded from window denominators.
"""
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

CELLS = ["base", "freeze", "silence", "freeze-trunc", "delete",
         "delete-abs", "freeze50", "freeze-trunc50", "trunc", "rate-slow"]
KIND_TO_CELL = {"0": "base", "freeze": "freeze", "silence": "silence",
                "freeze-trunc": "freeze-trunc", "delete": "delete",
                "delete-abs": "delete-abs", "trunc": "trunc",
                "rate-slow": "rate-slow"}


def cell_name(kind, frames):
    """Cell key from receipt kind+frames (sec.71 dose cells: K=50 suffix)."""
    base = KIND_TO_CELL.get(kind, kind)
    if kind in ("freeze", "silence", "freeze-trunc") and frames not in (None, 0, 25):
        return f"{base}{int(frames)}"
    return base


def load_cell(tf_dir):
    receipt = json.load(open(os.path.join(tf_dir, "TF_RECEIPT.json")))
    traces = {}
    order = []
    with open(os.path.join(tf_dir, "tf_traces.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            traces[r["filename"]] = r
            order.append(r["filename"])
    kind = receipt.get("stretch_kind", "0")
    return {"cell": cell_name(kind, receipt.get("stretch_frames")),
            "receipt": receipt, "traces": traces, "order": order}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main(argv):
    panel = argv[1]
    cells = {}
    receipts = {}
    for d in argv[2:]:
        c = load_cell(d)
        cells[c["cell"]] = c
        receipts[c["cell"]] = {"status": c["receipt"].get("status"),
                              "tf_eos_sha256": c["receipt"].get("tf_eos_sha256"),
                              "n_items": c["receipt"].get("n_items"),
                              "n_stretched": c["receipt"].get("n_stretched"),
                              "n_stretch_clipped": c["receipt"].get("n_stretch_clipped"),
                              "n_stretch_unapplied": c["receipt"].get("n_stretch_unapplied")}
        print(f"# cell {c['cell']}: receipt {receipts[c['cell']]}", file=sys.stderr)
    if "base" not in cells:
        print("BASE cell missing (first dir must be kind 0)", file=sys.stderr)
        return 2
    base = cells["base"]["traces"]

    def in_primary(fn, cellname):
        b = base.get(fn)
        if b is None or not b.get("speech_found"):
            return False
        if b.get("tend_frames") is None or b["tend_frames"] < 35:
            return False
        if b.get("trim_len") is None:
            return False
        if b.get("trim_requested") is not None and b["trim_len"] is not None \
                and b["trim_requested"] > b["trim_len"]:
            return False  # clipped in BASE
        if cellname == "base":
            return True
        c = cells[cellname]["traces"].get(fn)
        if c is None or not c.get("stretch_applied"):
            return False
        if c.get("trim_requested") is not None and c.get("tend_eff") is not None \
                and c["trim_requested"] > c["tend_eff"]:
            return False  # clipped in this cell
        return True

    summary = {"panel": panel, "receipts": receipts, "cells": {}}
    # pre-insert identity per manipulation cell
    identity = {}
    for name in CELLS:
        if name == "base" or name not in cells:
            continue
        bad, checked = [], 0
        for fn, c in cells[name]["traces"].items():
            if not c.get("stretch_applied"):
                continue
            b = base.get(fn)
            if b is None:
                continue
            ins = c.get("ins")
            if ins is None:
                continue
            checked += 1
            a, bb = c["logits_exact"][:ins + 1], b["logits_exact"][:ins + 1]
            if len(a) != len(bb) or any(x != y for x, y in zip(a, bb)):
                bad.append(fn)
        identity[name] = {"checked": checked, "divergent": len(bad),
                          "divergent_examples": bad[:5]}
    summary["preinsert_identity"] = identity

    for name in CELLS:
        if name not in cells:
            continue
        tr = cells[name]["traces"]
        denom = [fn for fn in base if in_primary(fn, name)]
        if name != "base":
            bad = set(identity.get(name, {}).get("divergent_examples", []))
            # exclude all divergent (recompute full set cheaply from traces)
            div = set()
            for fn in denom:
                c, b = tr[fn], base[fn]
                ins = c.get("ins") or 0
                if c["logits_exact"][:ins + 1] != b["logits_exact"][:ins + 1]:
                    div.add(fn)
            denom = [fn for fn in denom if fn not in div]
        rows = [tr[fn] for fn in denom]
        fired = [r for r in rows if r.get("fired")]
        win = [r for r in rows if r.get("window_fired") is not None]
        dlog = {}
        for k in ("logit_silence_k3", "logit_silence_k6", "logit_silence_k12"):
            ds = []
            for fn in denom:
                if name == "base":
                    continue
                a, b = tr[fn].get(k), base[fn].get(k)
                if a is not None and b is not None:
                    ds.append(a - b)
            dlog[k] = med(ds)
        summary["cells"][name] = {
            "n_primary": len(denom),
            "n_fired": len(fired),
            "frac_fired": (len(fired) / len(rows)) if rows else None,
            "median_d_orig": med([r.get("d_orig") for r in fired]) if name != "base" else None,
            "median_d_manip": med([r.get("d_manip") for r in fired]) if name != "base" else None,
            "n_fire_during_insert": sum(1 for r in rows
                                         if r.get("fire_during_insert") is True),
            "n_insert_censored": sum(1 for r in rows
                                      if r.get("fire_during_insert") is None),
            "window_fired": sum(1 for r in win if r["window_fired"]),
            "window_judged": len(win),
            "median_dlogit_vs_base": dlog,
            "cls_counts": dict(Counter(r.get("cls") for r in rows)),
        }
    out = f"q2_{panel}.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"# wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
