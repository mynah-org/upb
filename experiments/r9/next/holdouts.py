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

import random

REQUIRED = ("name", "held_out", "scored_pair", "lane", "probe_positions")
DEFAULTS = {"min_marked_tokens": 100, "min_twin_tokens": 100, "min_speakers": 30, "max_mdd": 0.15}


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
    out = []
    for c in required_corpora:
        rec = (audit.get("corpora") or {}).get(c)
        if rec is None or not rec.get("rows"):
            out.append(f"exposure audit did not read {c}")
            continue
        for s in held_out:
            if s not in (rec.get("hits") or {}):
                out.append(f"exposure audit of {c} did not search {s}")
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


def mdd(tokens_per_speaker: list[int], rate: float, *, draws: int = 2000, seed: int = 0, z_alpha: float = 1.96, z_power: float = 0.84) -> float | None:
    """Minimum detectable difference (two-sided 5 %, power 80 %) between two INDEPENDENT arms' rates on this panel,
    from the speaker-cluster bootstrap standard error of one arm at `rate`, tokens of a speaker fully correlated
    (the conservative end: a speaker's tokens all succeed or all fail). Paired designs detect less than this."""
    if not tokens_per_speaker or not 0.0 <= rate <= 1.0 or draws < 2 or any(not isinstance(c, int) or c <= 0 for c in tokens_per_speaker):
        return None
    tokens_per_speaker = sorted(tokens_per_speaker, reverse=True)          # the result does not depend on the order the speakers are listed in
    rng = random.Random(seed)
    n = len(tokens_per_speaker)
    flags = [rng.random() < rate for _ in range(n)]                       # one fixed realisation of speaker outcomes
    vals = []
    for _ in range(draws):
        pick = [rng.randrange(n) for _ in range(n)]
        den = sum(tokens_per_speaker[i] for i in pick)
        vals.append(sum(tokens_per_speaker[i] for i in pick if flags[i]) / den)
    m = sum(vals) / len(vals)
    se = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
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
    reasons += exposure_reasons(ev.get("exposure"), e["held_out"])
    reasons += feature_reasons(e, ev.get("feature_exposure"))
    ident = ev.get("identity") or {}
    if ident.get("status") != "validated":
        reasons.append(f"identity rule {ident.get('status', 'not_tested')}")
    m = ev.get("mdd")
    if m is None or m > e["max_mdd"]:
        reasons.append(f"minimum detectable difference {m} > {e['max_mdd']}")
    return {"name": e["name"], "status": "INCONCLUSIVE" if reasons else "READY", "reasons": reasons,
            "base_model_exposure": "NOT VERIFIED", "held_out": e["held_out"], "scored_pair": e["scored_pair"], "lane": e["lane"]}
