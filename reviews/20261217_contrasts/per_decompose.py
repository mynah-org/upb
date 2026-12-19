#!/usr/bin/env python3
"""PER decomposition of a matched pair of scorer outputs (pure; no audio, no recogniser).

Two STIT recognition.json files (same eval panel, two systems) are aligned item-by-item on
filename. Each item's ref/hyp phone lists are aligned with an edit-distance backtrace
(same DP/tie preference as experiments/r9/next/identity.py:align, but insertions are
emitted explicitly -- see align()), and ops are classified:
  (i)   substitutions whose REF token is c or x (split: hyp also in {c,x} vs hyp other),
  (ii)  all other substitutions,
  (iii) deletions (subset flags: ref token in {c,x}; item hit_max_frames),
  (iv)  insertions.
SCORER ALPHABET (measured on these two files): the scorer writes ref ç as "c"
(ref c = 226 = manifest ç count on this eval panel; ref x = 70; hyp never emits ç).
TARGET below is therefore {"c", "x"} -- the scorer-alphabet form of the ç|x pair --
and component (i) must be read with that mapping. (Same ç->c collapse as the old
extractor defect in docs/DONOR_ATLAS.md section 2.)
Totals are reported both pooled (sum edits / sum ref_len, the scorer's `per`) and as
mean-utterance PER (mean over items of count/ref_len, the scorer's `mean_utterance_per`),
with the SEQ-minus-DEACQ delta decomposed into the four components in both views, plus the
share of the delta in each. Computed edit totals are checked against each item's `edits`
field; mismatches are counted, not hidden. Ref-list identity across the two files is
checked per filename.

usage: per_decompose.py SEQ.json DEACQ.json OUT.json   (refuses to overwrite OUT)
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

TARGET = {"c", "x"}  # scorer alphabet for ç|x (ref ç written "c"; see docstring)
COMPONENTS = ["sub_target_cx", "sub_other", "del", "ins"]


def align(ref, hyp):
    """Full edit alignment -> [(op, ref_tok_or_None, hyp_tok_or_None)] in forward order.

    Same DP and tie preference as experiments/r9/next/identity.py:align (match >
    substitution > deletion > insertion), but unlike that function -- which returns one
    entry per REF token and drops insertions -- insertions are emitted explicitly,
    because this decomposition needs insertion counts. Total non-match ops equal the
    DP edit distance; the script checks them against each item's scorer `edits` field.
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for k in range(1, m + 1):
        d[0][k] = k
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            d[i][k] = min(d[i - 1][k - 1] + (0 if ref[i - 1] == hyp[k - 1] else 1),
                          d[i - 1][k] + 1, d[i][k - 1] + 1)
    out, i, k = [], n, m
    while i > 0 or k > 0:
        if i > 0 and k > 0 and ref[i - 1] == hyp[k - 1] and d[i][k] == d[i - 1][k - 1]:
            out.append(("match", ref[i - 1], hyp[k - 1])); i, k = i - 1, k - 1
        elif i > 0 and k > 0 and d[i][k] == d[i - 1][k - 1] + 1:
            out.append(("sub", ref[i - 1], hyp[k - 1])); i, k = i - 1, k - 1
        elif i > 0 and d[i][k] == d[i - 1][k] + 1:
            out.append(("del", ref[i - 1], None)); i -= 1
        elif k > 0 and d[i][k] == d[i][k - 1] + 1:
            out.append(("ins", None, hyp[k - 1])); k -= 1
        elif i > 0 and k > 0:  # unreachable if DP is consistent; fail loudly in tests
            raise AssertionError(f"align backtrace stuck at {(i, k)}")
        elif i > 0:
            out.append(("del", ref[i - 1], None)); i -= 1
        else:
            out.append(("ins", None, hyp[k - 1])); k -= 1
    return out[::-1]


def item_components(item):
    """-> (counts, detail, ops) for one recognition item."""
    ref, hyp = list(item.get("ref") or []), list(item.get("hyp") or [])
    ops = align(ref, hyp)
    counts = collections.Counter()
    detail = collections.Counter()
    for op, r, h in ops:
        if op == "ins":
            counts["ins"] += 1
            if h in TARGET:
                detail["ins_target_hyp"] += 1
        elif op == "match":
            counts["match"] += 1
            if r in TARGET:
                detail[f"match_ref_{r}"] += 1
        elif op == "sub":
            if r in TARGET:
                counts["sub_target_cx"] += 1
                detail[f"sub_ref_{r}"] += 1
                if h in TARGET:
                    counts["sub_target_within_pair"] += 1
                    detail[f"sub_{r}_to_{h}"] += 1
                else:
                    detail[f"sub_ref_{r}_to_other"] += 1
            else:
                counts["sub_other"] += 1
                if h in TARGET:
                    detail["sub_other_to_target"] += 1
        elif op == "del":
            counts["del"] += 1
            if r in TARGET:
                counts["del_target_ref"] += 1
                detail[f"del_ref_{r}"] += 1
    return counts, detail, ops


def total_edits(counts):
    return (counts.get("sub_target_cx", 0) + counts.get("sub_other", 0)
            + counts.get("del", 0) + counts.get("ins", 0))


def load_items(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    items = {}
    for it in doc.get("items") or []:
        items[str(it.get("filename", ""))] = it
    agg = (doc.get("by_condition_language") or {}).get("upb_true_cfg2|de") or {}
    return items, {"per": agg.get("per"), "mean_utterance_per": agg.get("mean_utterance_per"),
                   "hit_max_frames_rate": agg.get("hit_max_frames_rate"), "status": doc.get("status")}


def decompose(seq_path, base_path):
    seq_items, seq_agg = load_items(seq_path)
    base_items, base_agg = load_items(base_path)
    common = sorted(set(seq_items) & set(base_items))
    stats = {
        "seq_file": str(seq_path), "deacq_file": str(base_path),
        "n_seq_items": len(seq_items), "n_deacq_items": len(base_items), "n_matched": len(common),
        "only_seq": sorted(set(seq_items) - set(base_items)),
        "only_deacq": sorted(set(base_items) - set(seq_items)),
        "seq_agg_reported": seq_agg, "deacq_agg_reported": base_agg,
        "ref_mismatch_items": 0, "edits_mismatch_seq": 0, "edits_mismatch_deacq": 0,
    }
    # per-system pooled counts + mean-utterance component rates
    systems = {}
    for label, items in (("seq", seq_items), ("deacq", base_items)):
        pooled = collections.Counter()
        rates = collections.Counter()   # sum over items of comp/ref_len
        cap_items = 0
        cap_del = 0
        cap_ref = 0
        for fn in common:
            it = items[fn]
            counts, detail, _ops = item_components(it)
            ref_len = len(it.get("ref") or [])
            pooled.update({k: counts.get(k, 0) for k in COMPONENTS + ["match", "sub_target_within_pair", "del_target_ref"]})
            pooled["edits_computed"] += total_edits(counts)
            pooled["ref_len"] += ref_len
            pooled["hyp_len"] += len(it.get("hyp") or [])
            pooled["items"] += 1
            if ref_len:
                for k in COMPONENTS:
                    rates[k] += counts.get(k, 0) / ref_len
                rates["total"] += total_edits(counts) / ref_len
            if it.get("hit_max_frames"):
                cap_items += 1
                cap_del += counts.get("del", 0)
                cap_ref += ref_len
            if total_edits(counts) != it.get("edits"):
                stats[f"edits_mismatch_{label if label=='seq' else 'deacq'}"] += 1
            for kk, vv in detail.items():
                pooled[f"detail::{kk}"] += vv
        n = max(1, pooled["items"])
        systems[label] = {
            "pooled": {k: pooled.get(k, 0) for k in sorted(pooled)},
            "pooled_per_computed": (pooled.get("sub_target_cx", 0) + pooled.get("sub_other", 0)
                                    + pooled.get("del", 0) + pooled.get("ins", 0)) / pooled["ref_len"]
            if pooled["ref_len"] else None,
            "mean_utterance_per_computed": rates["total"] / n,
            "mean_components": {k: rates.get(k, 0) / n for k in COMPONENTS},
            "hit_max_frames_items": cap_items,
            "del_in_cap_items": cap_del,
            "ref_len_in_cap_items": cap_ref,
        }
    for fn in common:
        if list(seq_items[fn].get("ref") or []) != list(base_items[fn].get("ref") or []):
            stats["ref_mismatch_items"] += 1

    # deltas: pooled and mean-utterance views
    def pooled_rate(label, comp):
        p = systems[label]["pooled"]
        return p.get(comp, 0) / p["ref_len"] if p["ref_len"] else 0.0

    total_pooled_delta = systems["seq"]["pooled_per_computed"] - systems["deacq"]["pooled_per_computed"]
    total_mean_delta = systems["seq"]["mean_utterance_per_computed"] - systems["deacq"]["mean_utterance_per_computed"]
    delta = {"pooled": {}, "mean_utterance": {}}
    for k in COMPONENTS:
        dp = pooled_rate("seq", k) - pooled_rate("deacq", k)
        dm = systems["seq"]["mean_components"][k] - systems["deacq"]["mean_components"][k]
        delta["pooled"][k] = {"delta_per": dp,
                              "share_of_delta": dp / total_pooled_delta if total_pooled_delta else None,
                              "seq_count": systems["seq"]["pooled"].get(k, 0),
                              "deacq_count": systems["deacq"]["pooled"].get(k, 0)}
        delta["mean_utterance"][k] = {"delta_per": dm,
                                      "share_of_delta": dm / total_mean_delta if total_mean_delta else None}
    delta["pooled"]["total"] = total_pooled_delta
    delta["mean_utterance"]["total"] = total_mean_delta
    # deletions split: in SEQ-cap items vs elsewhere (seq counts), and del_target_ref portion
    seq_p = systems["seq"]["pooled"]
    delta["deletions_detail"] = {
        "seq_del_total": seq_p.get("del", 0),
        "seq_del_in_hit_max_frames_items": systems["seq"]["del_in_cap_items"],
        "seq_del_target_ref": seq_p.get("del_target_ref", 0),
        "deacq_del_total": systems["deacq"]["pooled"].get("del", 0),
        "deacq_del_in_hit_max_frames_items": systems["deacq"]["del_in_cap_items"],
        "seq_hit_max_frames_items": systems["seq"]["hit_max_frames_items"],
        "deacq_hit_max_frames_items": systems["deacq"]["hit_max_frames_items"],
    }
    # Neon gate arithmetic on the mean-utterance view (the +0.0372 quantity):
    # share from deletions, and from deletions restricted/upweighted by cap items is
    # reported as counts; gate uses total deletions share.
    delta["neon_gate"] = {
        "mean_delta_total": total_mean_delta,
        "del_share_of_mean_delta": delta["mean_utterance"]["del"]["share_of_delta"],
        "sub_target_cx_share_of_mean_delta": delta["mean_utterance"]["sub_target_cx"]["share_of_delta"],
        "sub_other_share_of_mean_delta": delta["mean_utterance"]["sub_other"]["share_of_delta"],
        "ins_share_of_mean_delta": delta["mean_utterance"]["ins"]["share_of_delta"],
    }
    return {"schema": "upb-per-decompose/1", "stats": stats, "systems": systems, "delta": delta}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seq_json")
    ap.add_argument("deacq_json")
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    res = decompose(a.seq_json, a.deacq_json)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"stats": {k: res["stats"][k] for k in
                                ("n_matched", "ref_mismatch_items", "edits_mismatch_seq", "edits_mismatch_deacq")},
                      "delta_mean": res["delta"]["mean_utterance"],
                      "delta_pooled_total": res["delta"]["pooled"]["total"],
                      "neon_gate": res["delta"]["neon_gate"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
