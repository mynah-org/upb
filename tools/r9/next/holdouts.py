#!/usr/bin/env python3
"""Declared registry of compositional holdouts and the gate that says whether one can be EVALUATED. Pure Python.

A holdout is a set of segments removed from the acquisition training rows (one segment, or several at once: holding
out zˤ alone leaves the neighbouring ðˤ in training, so "zˤ + ðˤ" is the test against nearest-neighbour
interpolation). The model verdict of a holdout is read on ONE scored pair (marked | plain twin) with a calibrated
probe. This file never produces a model verdict: it answers READY / INCONCLUSIVE, with every reason listed, and
INCONCLUSIVE means "the measurement cannot support a statement", never "the model failed".

Entry (JSON): name, held_out (segments), scored_pair "marked|plain", lane ("modifier": a known base with a known
modifier; "core": a new place / manner combination), probe_positions (positions of the calibrated probe to use; "*" =
pooled), minimum counts, and the evidence gathered for it: panel counts, twin-panel counts, exposure audit, identity
calibration, minimum detectable difference.
Gate conditions (all needed for READY):
  probe       the scored pair has a validated probe cell for every listed position
  tokens      marked tokens >= min_marked_tokens and plain-twin tokens >= min_twin_tokens (false alarms need power too)
  speakers    marked-token speakers >= min_speakers
  exposure    no held-out segment in the parent's and the kept acquisition rows' text (the audit lists what it read;
              an audit that did not cover a corpus is a reason, and the base model's own data is reported as NOT VERIFIED)
  identity    the base-consonant identity rule is validated for the marked member (identity.calibrate)
  features    feature-level exposure of the MARKED member against the segments seen in training (parent + kept rows):
              lane "modifier": every feature of the segment must have been seen in some segment and the exact
              combination in none; lane "core": the features never seen must be exactly the ones the entry declares
              (`new_features`), so a holdout that silently tests a new feature value is not read as composition; and
              every seen segment one feature flip away, the plain twin aside, must be acknowledged in the entry
              (`acknowledged_neighbours`): a nearest neighbour left in training is an alternative explanation that
              the reader of the result has to see
  power       minimum detectable difference between two arms <= max_mdd"""
from __future__ import annotations

REQUIRED = ("name", "held_out", "scored_pair", "lane", "probe_positions")
DEFAULTS = {"min_marked_tokens": 100, "min_twin_tokens": 100, "min_speakers": 30, "min_twin_speakers": 20, "max_mdd": 0.15}


class RegistryError(ValueError):
    pass


def validate(entry: dict) -> dict:
    missing = [k for k in REQUIRED if k not in entry]
    if missing:
        raise RegistryError(f"{entry.get('name')!r}: missing {missing}")
    if not isinstance(entry["held_out"], list) or not entry["held_out"] or len(set(entry["held_out"])) != len(entry["held_out"]):
        raise RegistryError(f"{entry['name']}: held_out must be a non-empty list of distinct segments")
    pair = str(entry["scored_pair"]).split("|")
    if len(pair) != 2 or not all(pair) or pair[0] == pair[1]:
        raise RegistryError(f"{entry['name']}: scored_pair must be 'marked|plain'")
    if pair[0] not in entry["held_out"]:
        raise RegistryError(f"{entry['name']}: the marked member {pair[0]!r} is not held out")
    if pair[1] in entry["held_out"]:
        raise RegistryError(f"{entry['name']}: the plain twin {pair[1]!r} is held out too: false alarms could not be read")
    if entry["lane"] not in ("modifier", "core"):
        raise RegistryError(f"{entry['name']}: lane must be modifier or core")
    if not isinstance(entry["probe_positions"], list) or not entry["probe_positions"]:
        raise RegistryError(f"{entry['name']}: probe_positions must be a non-empty list")
    return {**DEFAULTS, **entry}


def probe_status(calibration: dict, pair: str, positions: list[str]) -> list[str]:
    """Reasons why the probe cannot be used ([] = usable). `calibration` = the scorer's calibration summary."""
    cell = (calibration.get("pairs") or {}).get(pair)
    if cell is None:
        return [f"no calibrated probe for {pair}"]
    out = []
    for p in positions:
        st = ((cell.get("cells") or {}).get(p) or {}).get("status", "not_tested")
        if st != "validated":
            out.append(f"probe {pair} position {p}: {st}")
    return out


def exposure_reasons(audit: dict | None, held_out: list[str], required_corpora=("parent_training", "acquisition_kept")) -> list[str]:
    """`audit`: {"corpora": {name: {"rows": n, "hits": {segment: count}}}}."""
    if not audit:
        return ["no exposure audit"]
    out = [f"exposure audit: required corpus {c} is listed as not audited" for c in required_corpora if c in (audit.get("not_audited") or [])]
    for c in required_corpora:
        rec = (audit.get("corpora") or {}).get(c)
        if rec is None or not rec.get("rows"):
            out.append(f"exposure audit did not read {c}")
            continue
        if "rows_without_phone_field" not in rec:
            out.append(f"exposure audit of {c} is not a second-version record (it does not say how many rows it could not search)")
        if rec.get("rows_without_phone_field"):
            out.append(f"exposure audit of {c}: {rec['rows_without_phone_field']} rows without a phone field were not searched")
        for s in held_out:
            if s not in (rec.get("hits") or {}):
                out.append(f"exposure audit of {c} did not search {s}")
            elif not isinstance(rec["hits"][s], int) or isinstance(rec["hits"][s], bool):
                out.append(f"exposure audit of {c}: the count for {s} is not a number ({rec['hits'][s]!r})")
            elif rec["hits"][s]:
                out.append(f"{rec['hits'][s]} occurrences of {s} in {c}")
    return out


def feature_reasons(entry: dict, fx: dict | None) -> list[str]:
    """`fx`: {"features_never_seen": [...], "combination_seen_in": [...], "neighbours": [[segment, distance], ...]}
    (feature_exposure and neighbours of the marked member against the seen segments)."""
    if not fx or any(k not in fx for k in ("features_never_seen", "combination_seen_in", "neighbours")):
        return ["no feature-level exposure evidence"]
    out = []
    if fx["combination_seen_in"]:
        out.append(f"the feature combination of the marked member was seen as {fx['combination_seen_in']}")
    declared = sorted(entry.get("new_features") or [])
    if entry["lane"] == "modifier" and (fx["features_never_seen"] or declared):
        out.append(f"modifier-lane holdout with features never seen in training: {fx['features_never_seen'] or declared}")
    if entry["lane"] == "core" and sorted(fx["features_never_seen"]) != declared:
        out.append(f"features never seen {sorted(fx['features_never_seen'])} differ from the declared new features {declared}")
    plain = entry["scored_pair"].split("|")[1]
    near = sorted(s for s, d in fx["neighbours"] if d <= 1 and s != plain and s not in entry["held_out"])
    missing = [s for s in near if s not in (entry.get("acknowledged_neighbours") or [])]
    if missing:
        out.append(f"seen segments one feature away are not acknowledged: {missing}")
    return out


def mdd(tokens_per_speaker: list[int], rate: float = 0.5, *, z_alpha: float = 1.96, z_power: float = 0.84) -> float | None:
    """Minimum detectable difference (two-sided 5 %, power 80 %) between two INDEPENDENT arms' rates on this panel,
    with a speaker's tokens fully correlated (the conservative end: all of a speaker's tokens succeed or fail
    together). Closed form, no simulation: the variance of the token-weighted mean of independent speaker outcomes is
    rate (1 - rate) sum(c^2) / (sum c)^2. `rate` 0.5 is the worst case and the default for gating; a paired design
    detects less than this. None for fewer than two speakers or invalid input."""
    cs = list(tokens_per_speaker or [])
    if len(cs) < 2 or not 0.0 < rate < 1.0 or any(not isinstance(c, int) or isinstance(c, bool) or c <= 0 for c in cs):
        return None
    se = (rate * (1.0 - rate) * sum(c * c for c in cs)) ** 0.5 / sum(cs)
    return round((z_alpha + z_power) * (2 ** 0.5) * se, 4)


def neighbours(target_features: set, seen: dict, max_distance: int = 2) -> list[tuple[str, int]]:
    """Seen segments within `max_distance` feature flips of the target (symmetric difference of the feature sets),
    nearest first: the segments a model could interpolate from WITHOUT composing. `seen`: {segment: feature set}."""
    out = [(s, len(target_features ^ f)) for s, f in seen.items()]
    return sorted([x for x in out if x[1] <= max_distance], key=lambda x: (x[1], x[0]))


def feature_exposure(target_features: set, seen: dict) -> dict:
    """Which features of the target occur in some seen segment, and whether the exact combination does."""
    union = set().union(*seen.values()) if seen else set()
    return {"features_never_seen": sorted(target_features - union), "combination_seen_in": sorted(s for s, f in seen.items() if f == target_features)}


def gate(entry: dict, calibration: dict) -> dict:
    """-> {"name", "status": READY | INCONCLUSIVE, "reasons": [...], "checks": {...}}. Reads the evidence in `entry`."""
    e = validate(entry)
    ev = e.get("evidence") or {}
    reasons = list(probe_status(calibration, e["scored_pair"], e["probe_positions"]))
    panel, twin = ev.get("panel") or {}, ev.get("twin_panel") or {}
    if (panel.get("marked_tokens") or 0) < e["min_marked_tokens"]:
        reasons.append(f"marked tokens {panel.get('marked_tokens')} < {e['min_marked_tokens']}")
    if (panel.get("speakers") or 0) < e["min_speakers"]:
        reasons.append(f"speakers {panel.get('speakers')} < {e['min_speakers']}")
    if (twin.get("plain_tokens") or 0) < e["min_twin_tokens"]:
        reasons.append(f"plain-twin tokens {twin.get('plain_tokens')} < {e['min_twin_tokens']}")
    if (twin.get("speakers") or 0) < e["min_twin_speakers"]:
        reasons.append(f"plain-twin speakers {twin.get('speakers')} < {e['min_twin_speakers']}")
    reasons += exposure_reasons(ev.get("exposure"), e["held_out"])
    reasons += feature_reasons(e, ev.get("feature_exposure"))
    ident = ev.get("identity") or {}
    marked = e["scored_pair"].split("|")[0]
    if ident.get("status") != "validated":
        reasons.append(f"identity rule {ident.get('status', 'not_tested')}")
    elif ident.get("segment") != marked:
        reasons.append(f"the identity rule was validated for {ident.get('segment')!r}, not for {marked!r}")
    m = ev.get("mdd")
    if m is None or isinstance(m, bool) or not isinstance(m, (int, float)) or not 0.0 < m <= e["max_mdd"]:
        reasons.append(f"minimum detectable difference {m} > {e['max_mdd']}")
    return {"name": e["name"], "status": "INCONCLUSIVE" if reasons else "READY", "reasons": reasons,
            "base_model_exposure": "NOT VERIFIED", "held_out": e["held_out"], "scored_pair": e["scored_pair"], "lane": e["lane"],
            "acknowledged_neighbours": list(e.get("acknowledged_neighbours") or [])}
