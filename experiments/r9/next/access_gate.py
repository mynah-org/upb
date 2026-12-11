#!/usr/bin/env python3
"""Verdict rule for cross-voice / cross-language accessibility of an acquired contrast. Pure Python.

The reuse decomposition (acq/reuse) already generates text x voice x language-id cells and reports recall, twin false
alarm and the paired donor-host difference. This file adds what a READING of those numbers needs, as one rule with
every reason listed:

  measurement   the host-voice cell is readable only if (a) the probe's validity under the voice / language shift was
                bounded on real speech (`drift`: the probe's false-alarm rate and recall on real host-condition
                recordings, each with its token count) and (b) the host voice was actually kept (`similarity`:
                speaker similarity of the generations to their host prompts versus to donor speakers). Without
                either: INCONCLUSIVE, whatever the recall.
  donor first   a smaller donor-host gap caused by a deteriorated donor is NOT independence: the donor cell is
                compared with a reference donor value (the same model's standard readout, or the stage before) and a
                drop larger than `max_donor_drop` is reported as DONOR_DEGRADED before any gap is read.
  both members  the quantity compared is recall minus twin false alarm in each cell (high recall with high false
                alarm is not access), and recall and false alarm are returned next to it.
  no equivalence from an interval containing zero: ACCESSIBLE needs the upper bound of the paired gap interval to be
                below `max_gap`; an interval that merely contains zero gives NOT_ESTABLISHED.

Statuses: INCONCLUSIVE (measurement) | DONOR_DEGRADED | ACCESSIBLE | REDUCED (lower bound of the gap above
`max_gap`) | NOT_ESTABLISHED."""
from __future__ import annotations

DEFAULTS = {"max_gap": 0.10, "max_donor_drop": 0.10, "min_drift_tokens": 30, "max_drift_false_alarm": 0.10, "min_drift_recall": 0.80,
            "min_similarity_margin": 0.05}


def measurement_reasons(drift: dict | None, similarity: dict | None, p: dict) -> list[str]:
    out = []
    if not drift:
        out.append("probe validity under the voice / language shift not bounded on real speech")
    else:
        for k, n in (("false_alarm", "n_plain"), ("recall", "n_marked")):
            if drift.get(k) is None or (drift.get(n) or 0) < p["min_drift_tokens"]:
                out.append(f"probe drift: {k} not measured on at least {p['min_drift_tokens']} real tokens")
        if drift.get("false_alarm") is not None and drift["false_alarm"] > p["max_drift_false_alarm"]:
            out.append(f"probe false alarm on real host-condition speech {drift['false_alarm']} > {p['max_drift_false_alarm']}")
        if drift.get("recall") is not None and drift["recall"] < p["min_drift_recall"]:
            out.append(f"probe recall on real host-condition speech {drift['recall']} < {p['min_drift_recall']}")
    if not similarity or similarity.get("to_host_prompt") is None or similarity.get("to_donor_speakers") is None:
        out.append("speaker similarity to the host prompt not measured")
    elif similarity["to_host_prompt"] - similarity["to_donor_speakers"] < p["min_similarity_margin"]:
        out.append(f"the host voice is not kept (similarity to the host prompt {similarity['to_host_prompt']}, to donor speakers {similarity['to_donor_speakers']})")
    return out


def verdict(donor: dict, host: dict, *, gap_ci: list | None, reference_donor: dict | None, drift: dict | None = None,
            similarity: dict | None = None, **params) -> dict:
    """`donor`, `host`, `reference_donor`: {"recall", "false_alarm", "n_marked", "n_plain"}; `gap_ci`: [low, high] of the
    PAIRED difference donor - host of (recall - false alarm), or of recall when the cells have no plain tokens."""
    p = {**DEFAULTS, **params}
    net = lambda c: None if c is None or c.get("recall") is None else c["recall"] - (c.get("false_alarm") or 0.0)   # noqa: E731
    out = {"donor": donor, "host": host, "donor_net": net(donor), "host_net": net(host), "gap_ci": gap_ci, "reasons": []}
    for name, c in (("donor", donor), ("host", host)):
        if c.get("recall") is None or not c.get("n_marked"):
            out["reasons"].append(f"{name} cell has no scored marked tokens")
        if c.get("false_alarm") is None or not c.get("n_plain"):
            out["reasons"].append(f"{name} cell has no twin false alarm")
    out["reasons"] += measurement_reasons(drift, similarity, p)
    if out["reasons"]:
        return {**out, "status": "INCONCLUSIVE"}
    if reference_donor is None or net(reference_donor) is None:
        return {**out, "status": "INCONCLUSIVE", "reasons": ["no reference donor value: a degraded donor could not be told from independence"]}
    drop = net(reference_donor) - net(donor)
    out["donor_drop_vs_reference"] = round(drop, 4)
    if drop > p["max_donor_drop"]:
        return {**out, "status": "DONOR_DEGRADED", "reasons": [f"donor recall minus false alarm fell by {drop:.3f} against its reference: the gap is not read"]}
    if not gap_ci or len(gap_ci) != 2 or gap_ci[0] is None or gap_ci[1] is None:
        return {**out, "status": "INCONCLUSIVE", "reasons": ["no paired interval for the donor-host gap"]}
    if gap_ci[1] < p["max_gap"]:
        return {**out, "status": "ACCESSIBLE"}
    if gap_ci[0] > p["max_gap"]:
        return {**out, "status": "REDUCED"}
    return {**out, "status": "NOT_ESTABLISHED", "reasons": [f"the gap interval {gap_ci} neither lies below nor above {p['max_gap']}"]}
