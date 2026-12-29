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

  something to access: a contrast the donor cell itself does not show (recall minus false alarm below `min_donor_net`)
                cannot be "accessible": NOT_ACQUIRED; a cell that marks its plain twins (false alarm above
                `max_cell_false_alarm`) is INCONCLUSIVE; every number must be finite, every cell must have at least
                `min_cell_tokens` marked and plain tokens, and the interval must be ordered and contain the point gap.

Statuses: INCONCLUSIVE (measurement) | DONOR_DEGRADED | NOT_ACQUIRED | ACCESSIBLE | REDUCED (lower bound of the gap
above `max_gap`) | NOT_ESTABLISHED."""
from __future__ import annotations

import math

DEFAULTS = {"max_gap": 0.10, "max_donor_drop": 0.10, "min_drift_tokens": 30, "max_drift_false_alarm": 0.10, "min_drift_recall": 0.80,
            "min_similarity_margin": 0.05, "min_host_similarity": 0.25, "min_cell_tokens": 30, "min_donor_net": 0.30, "max_cell_false_alarm": 0.20}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def measurement_reasons(drift: dict | None, similarity: dict | None, p: dict) -> list[str]:
    out = []
    if not drift:
        out.append("probe validity under the voice / language shift not bounded on real speech")
    else:
        for k, n in (("false_alarm", "n_plain"), ("recall", "n_marked")):
            if not _num(drift.get(k)) or not _num(drift.get(n)) or drift[n] < p["min_drift_tokens"]:
                out.append(f"probe drift: {k} not measured on at least {p['min_drift_tokens']} real tokens")
        if _num(drift.get("false_alarm")) and drift["false_alarm"] > p["max_drift_false_alarm"]:
            out.append(f"probe false alarm on real host-condition speech {drift['false_alarm']} > {p['max_drift_false_alarm']}")
        if _num(drift.get("recall")) and drift["recall"] < p["min_drift_recall"]:
            out.append(f"probe recall on real host-condition speech {drift['recall']} < {p['min_drift_recall']}")
    if not similarity or not _num(similarity.get("to_host_prompt")) or not _num(similarity.get("to_donor_speakers")):
        out.append("speaker similarity to the host prompt not measured")
    elif similarity["to_host_prompt"] < p["min_host_similarity"]:
        out.append(f"similarity to the host prompt {similarity['to_host_prompt']} below {p['min_host_similarity']}: the host voice is not kept")
    elif similarity["to_host_prompt"] - similarity["to_donor_speakers"] < p["min_similarity_margin"]:
        out.append(f"the host voice is not kept (similarity to the host prompt {similarity['to_host_prompt']}, to donor speakers {similarity['to_donor_speakers']})")
    return out


def verdict(donor: dict, host: dict, *, gap_ci: list | None, reference_donor: dict | None, drift: dict | None = None,
            similarity: dict | None = None, **params) -> dict:
    """`donor`, `host`, `reference_donor`: {"recall", "false_alarm", "n_marked", "n_plain"}; `gap_ci`: [low, high] of the
    PAIRED difference donor - host of (recall - false alarm), or of recall when the cells have no plain tokens."""
    p = {**DEFAULTS, **params}
    net = lambda c: None if c is None or not _num(c.get("recall")) or not _num(c.get("false_alarm")) else c["recall"] - c["false_alarm"]   # noqa: E731  no false alarm, no net
    out = {"donor": donor, "host": host, "donor_net": net(donor), "host_net": net(host), "gap_ci": gap_ci, "reasons": []}
    for name, c in (("donor", donor), ("host", host)):
        if not _num(c.get("recall")) or not _num(c.get("n_marked")) or c["n_marked"] < p["min_cell_tokens"]:
            out["reasons"].append(f"{name} cell: recall not measured on at least {p['min_cell_tokens']} marked tokens")
        if not _num(c.get("false_alarm")) or not _num(c.get("n_plain")) or c["n_plain"] < p["min_cell_tokens"]:
            out["reasons"].append(f"{name} cell: twin false alarm not measured on at least {p['min_cell_tokens']} plain tokens")
    out["reasons"] += measurement_reasons(drift, similarity, p)
    if out["reasons"]:
        return {**out, "status": "INCONCLUSIVE"}
    if reference_donor is None or net(reference_donor) is None:
        return {**out, "status": "INCONCLUSIVE", "reasons": ["no reference donor value: a degraded donor could not be told from independence"]}
    drop = net(reference_donor) - net(donor)
    out["donor_drop_vs_reference"] = round(drop, 4)
    if drop > p["max_donor_drop"]:
        return {**out, "status": "DONOR_DEGRADED", "reasons": [f"donor recall minus false alarm fell by {drop:.3f} against its reference: the gap is not read"]}
    if net(donor) < p["min_donor_net"]:
        return {**out, "status": "NOT_ACQUIRED", "reasons": [f"donor recall minus false alarm {net(donor):.3f} < {p['min_donor_net']}: there is no acquired contrast whose access could be read"]}
    if host["false_alarm"] > p["max_cell_false_alarm"] or donor["false_alarm"] > p["max_cell_false_alarm"]:
        return {**out, "status": "INCONCLUSIVE", "reasons": [f"twin false alarm above {p['max_cell_false_alarm']} (donor {donor['false_alarm']}, host {host['false_alarm']}): the cell marks plain tokens too"]}
    point = net(donor) - net(host)
    if not gap_ci or len(gap_ci) != 2 or not _num(gap_ci[0]) or not _num(gap_ci[1]) or gap_ci[0] > gap_ci[1] or not gap_ci[0] - 1e-6 <= point <= gap_ci[1] + 1e-6:
        return {**out, "status": "INCONCLUSIVE", "reasons": [f"no valid paired interval for the donor-host gap (interval {gap_ci}, point {point:.3f})"]}
    if gap_ci[1] < p["max_gap"]:
        return {**out, "status": "ACCESSIBLE"}
    if gap_ci[0] > p["max_gap"]:
        return {**out, "status": "REDUCED"}
    return {**out, "status": "NOT_ESTABLISHED", "reasons": [f"the gap interval {gap_ci} neither lies below nor above {p['max_gap']}"]}
