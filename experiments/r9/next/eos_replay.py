#!/usr/bin/env python3
"""Exact offline replay of the evaluator's stop rule, labels for a head refit, and the screen that compares a
bias-only shift with a refitted head. Pure Python (no model code).

Why replay is exact: in the pinned generation loop the EOS logit is read from the state and never fed back (it does
not change the latents or the random draws before the stop). So on a trajectory generated with the head silenced
(threshold never reached), the stop frame under ANY head or threshold is the first frame at which the rule fires,
and the audio up to that frame is identical to what a free-running generation with that head would have produced.
A trajectory that DID stop is censored: only rules that fire no later than its own stop can be replayed on it.

The rule, in the evaluator's order (`generate`): at frame t the logit v_t is read; if v_t > threshold and no
countdown is running, countdown := eos_countdown; a running countdown > 0 is decremented; if it is 0 the loop ends
BEFORE frame t is kept. The output therefore holds t frames (0 when the rule fires at the first frame with
countdown 1: an empty output, counted separately and never as a good stop).

Stored traces are rounded to 3 decimals: a logit within 0.0005 of the threshold is AMBIGUOUS and reported, not decided.
Frame rate 12.5 Hz (80 ms).

Classes of a stop against the labelled content end (seconds; `end_min` <= `end_max`, both from the audio):
  empty      no frame kept
  early      stop time < end_min - early_margin_s     (speech cut)
  good       otherwise, up to end_max + late_margin_s
  late       stop time > end_max + late_margin_s
  never      the rule did not fire inside the trajectory (frame cap)
usage (screen of bias shifts on dumped or capped trajectories):
  eos_replay.py screen ITEMS.jsonl OUT.json [--threshold -1] [--countdown 1] [--shifts -3,-2.5,...] [--logits rounded|exact]
ITEMS.jsonl: one object per trajectory: id, split (fit / replay), language, group (free label, e.g. capped / stopped),
logits (list), censored_at (frames kept by the original run, or null when the head was silenced), end_min, end_max
(null when the item was rejected by the labeller), reject (reason or null)."""
from __future__ import annotations

import json
import os
import sys

FPS = 12.5
ROUND_EPS = 0.0005


def stop_frame(logits, threshold: float, countdown: int = 1, shift: float = 0.0, rounded: bool = False):
    """-> (frames kept, fired, ambiguous). `shift` is added to every logit (a bias change of the head)."""
    cd, amb = -1, False
    for t, v in enumerate(logits):
        v = v + shift
        if rounded and abs(v - threshold) <= ROUND_EPS and cd < 0:
            amb = True
        if v > threshold and cd < 0:
            cd = int(countdown)
        if cd > 0:
            cd -= 1
        if cd == 0:
            return t, True, amb
    return len(logits), False, amb


def replay(item: dict, threshold: float, countdown: int = 1, shift: float = 0.0, logits=None, rounded: bool = False) -> dict:
    """Stop of one trajectory under a rule. -> {"frames", "fired", "status"}; status "censored" when the trajectory
    stopped earlier than this rule would (nothing can be said), "ambiguous" when rounding decides."""
    lg = item["logits"] if logits is None else logits
    frames, fired, amb = stop_frame(lg, threshold, countdown, shift, rounded)
    cens = item.get("censored_at")
    if amb:
        return {"frames": frames, "fired": fired, "status": "ambiguous"}
    if cens is not None and not fired:
        return {"frames": None, "fired": False, "status": "censored"}        # the original run stopped first: unknown beyond its end
    return {"frames": frames, "fired": fired, "status": "ok"}


def classify(frames, fired: bool, end_min: float, end_max: float, early_margin_s: float = 0.1, late_margin_s: float = 0.6) -> str:
    if not fired:
        return "never"
    if frames == 0:
        return "empty"
    t = frames / FPS
    if t < end_min - early_margin_s:
        return "early"
    return "late" if t > end_max + late_margin_s else "good"


def frame_labels(n_frames: int, end_min: float, end_max: float, before_s: float = 0.1, after_s: float = 0.3, max_stop_frames: int = 25):
    """Per frame: 0 = keep going (frame ends by end_min - before_s), 1 = should have stopped (frame starts at or after
    end_max + after_s; at most `max_stop_frames` of them, so that a long tail does not dominate the fit), None = not used."""
    out, stops = [], 0
    for t in range(n_frames):
        start, end = t / FPS, (t + 1) / FPS
        if end <= end_min - before_s:
            out.append(0)
        elif start >= end_max + after_s and stops < max_stop_frames:
            out.append(1); stops += 1
        else:
            out.append(None)
    return out


def label_item(*, last_phone_end_s, last_phone_aligned: bool, phone_error_to_end, energy_end_s, duration_s: float,
               max_phone_error: float = 0.5, max_energy_gap_s: float = 0.5, max_tail_gap_s: float = 0.5) -> dict:
    """Conservative content-end label from the audio (the D1 rule). -> {"end_min", "end_max", "reject", "non_speech_tail"}.
    end_min / end_max = the earlier / later of the recogniser's and the energy-based end, so the unlabelled band
    between "keep going" and "stop" covers their disagreement, WHEN they disagree by at most `max_tail_gap_s`.
    When the energy goes on for longer than that after the last aligned phone (the capped items: complete content,
    then babble or noise up to the cap), the energy is not the content end: the label is the recogniser's end alone
    and the item is flagged `non_speech_tail` (these are the items a refit must cure; with the energy end as end_max
    any stop in the tail would count as good and no frame would be labelled "stop")."""
    if last_phone_end_s is None or not last_phone_aligned:
        return {"end_min": None, "end_max": None, "reject": "last_phone_not_aligned"}
    if phone_error_to_end is None or phone_error_to_end >= max_phone_error:
        return {"end_min": None, "end_max": None, "reject": "phone_error"}
    if energy_end_s is None:
        return {"end_min": None, "end_max": None, "reject": "no_energy_end"}
    if energy_end_s < last_phone_end_s - max_energy_gap_s:
        return {"end_min": None, "end_max": None, "reject": "energy_ends_before_last_phone"}
    if last_phone_end_s > duration_s + 1.0 / FPS or energy_end_s > duration_s + 1.0 / FPS:
        return {"end_min": None, "end_max": None, "reject": "end_beyond_audio"}
    if energy_end_s > last_phone_end_s + max_tail_gap_s:
        return {"end_min": last_phone_end_s, "end_max": last_phone_end_s, "reject": None, "non_speech_tail": True}
    return {"end_min": min(last_phone_end_s, energy_end_s), "end_max": max(last_phone_end_s, energy_end_s), "reject": None, "non_speech_tail": False}


def rejection_audit(items: list[dict]) -> dict:
    """Rejections by group (e.g. capped / stopped): a labeller that drops the capped items removes the cases to cure."""
    out: dict = {}
    for it in items:
        g = out.setdefault(str(it.get("group")), {"n": 0, "labelled": 0, "reasons": {}})
        g["n"] += 1
        if it.get("reject"):
            g["reasons"][it["reject"]] = g["reasons"].get(it["reject"], 0) + 1
        else:
            g["labelled"] += 1
    for g in out.values():
        g["labelled_share"] = round(g["labelled"] / g["n"], 4) if g["n"] else None
    return out


def table(items: list[dict], rule, key=lambda it: "all") -> dict:
    """`rule(item)` -> replay dict. Counts per `key(item)`: classes among labelled, replayable items, plus the items
    that could not be judged (rejected / censored / ambiguous), which are never counted as good."""
    out: dict = {}
    for it in items:
        row = out.setdefault(key(it), {"n": 0, "judged": 0, "empty": 0, "early": 0, "good": 0, "late": 0, "never": 0,
                                       "rejected": 0, "censored": 0, "ambiguous": 0})
        row["n"] += 1
        if it.get("reject") or it.get("end_min") is None:
            row["rejected"] += 1
            continue
        r = rule(it)
        if r["status"] != "ok":
            row[r["status"]] += 1
            continue
        row["judged"] += 1
        row[classify(r["frames"], r["fired"], it["end_min"], it["end_max"])] += 1
    for row in out.values():
        for k in ("empty", "early", "good", "late", "never"):
            row[k + "_rate"] = round(row[k] / row["judged"], 4) if row["judged"] else None
    return out


def choose_shift(fit_items: list[dict], shifts: list[float], threshold: float, countdown: int, max_early: float = 0.02, rounded: bool = False,
                 min_judged: int = 100, max_unjudged_share: float = 0.5, max_early_per_language: float = 0.05, min_language_judged: int = 10) -> dict:
    """The D1 selection rule on a RECORDED grid: among the shifts whose early + empty rate on the fit items is at most
    `max_early`, the one with the lowest late + never rate (ties: the smallest absolute shift). The whole grid is
    returned; a grid in which no shift qualifies returns chosen = None (nothing is relaxed). A shift is eligible only
    if at least `min_judged` fit items could be judged under it and at most `max_unjudged_share` of the fit items
    could not (rejected, censored or ambiguous): a selection from a handful of items is not a selection.
    Further conditions: (a) the fit items must be head-silenced trajectories (`censored_at` null): on stopped
    trajectories different shifts are judged on different items, so their rates are not comparable; a fit set with a
    censored item selects nothing; (b) the early + empty rate must also hold PER LANGUAGE (`max_early_per_language`,
    for every language with at least `min_language_judged` judged items): a pooled rate hides a language whose
    speech is cut. With 100 items and no early stop the one-sided 95 % upper bound of the early rate is 3 %; the
    free-running confirmation on other items, not this screen, is what establishes the rate."""
    if any(it.get("censored_at") is not None for it in fit_items):
        return {"grid": [], "chosen": None, "max_early": max_early, "min_judged": min_judged, "max_unjudged_share": max_unjudged_share,
                "refused": "the fit split holds stopped (censored) trajectories: select on head-silenced dumps only"}
    lang_ok = {}
    grid = []
    for s in shifts:
        row = table(fit_items, lambda it, s=s: replay(it, threshold, countdown, s, rounded=rounded))["all"] if fit_items else None
        if not row or not row["judged"]:
            grid.append({"shift": s, "judged": 0})
            continue
        by = table(fit_items, lambda it, s=s: replay(it, threshold, countdown, s, rounded=rounded), key=lambda it: str(it.get("language")))
        worst = {lg: round((r["early"] + r["empty"]) / r["judged"], 4) for lg, r in by.items() if r["judged"] >= min_language_judged}
        lang_ok[s] = all(v <= max_early_per_language for v in worst.values())
        grid.append({"shift": s, "judged": row["judged"], "early_or_empty": round((row["early"] + row["empty"]) / row["judged"], 4),
                     "late_or_never": round((row["late"] + row["never"]) / row["judged"], 4), "not_judged": row["n"] - row["judged"],
                     "early_or_empty_by_language": worst})
    ok = [g for g in grid if g.get("judged", 0) >= min_judged and g["not_judged"] <= max_unjudged_share * (g["judged"] + g["not_judged"])
          and g["early_or_empty"] <= max_early and lang_ok[g["shift"]]]
    best = min(ok, key=lambda g: (g["late_or_never"], abs(g["shift"]))) if ok else None
    return {"grid": grid, "chosen": None if best is None else best["shift"], "max_early": max_early, "min_judged": min_judged, "max_unjudged_share": max_unjudged_share}


def screen(items: list[dict], threshold: float, countdown: int, shifts: list[float], heads: dict | None = None, rounded: bool = False, **selection) -> dict:
    """Bias-only baseline (shift chosen on the fit split, read on the replay split) next to any refitted head
    (`heads`: name -> {item id: logits under that head}), per language and per group. A candidate is read on the
    replay split only; the fit split is shown for the size of the fit-to-replay gap."""
    fit = [it for it in items if it.get("split") == "fit"]
    rep = [it for it in items if it.get("split") == "replay"]
    sel = choose_shift(fit, shifts, threshold, countdown, rounded=rounded, **selection)
    rules = {"served": lambda it: replay(it, threshold, countdown, rounded=rounded)}
    if sel["chosen"] is not None:
        rules["bias_only"] = lambda it: replay(it, threshold, countdown, sel["chosen"], rounded=rounded)
    for name, per_item in (heads or {}).items():
        missing = [it["id"] for it in items if it["id"] not in per_item]
        if missing:
            raise ValueError(f"head {name!r} has no logits for {len(missing)} items (first: {missing[:3]})")
        rules[name] = lambda it, per_item=per_item: replay(it, threshold, countdown, logits=per_item[it["id"]])
    out = {"schema": "upb-eos-replay-screen/1", "threshold": threshold, "countdown": countdown, "bias_selection": sel,
           "rejection_audit": {"fit": rejection_audit(fit), "replay": rejection_audit(rep)}, "candidates": {}}
    for name, rule in rules.items():
        out["candidates"][name] = {split: {"all": table(rows, rule)["all"] if rows else None,
                                           "by_language": table(rows, rule, key=lambda it: str(it.get("language"))),
                                           "by_group": table(rows, rule, key=lambda it: str(it.get("group")))}
                                   for split, rows in (("fit", fit), ("replay", rep))}
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[0] != "screen":
        print(__doc__, file=sys.stderr)
        return 2
    opts = {"--threshold": "-1", "--countdown": "1", "--shifts": "-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1", "--logits": "rounded"}
    rest = argv[3:]
    for i in range(0, len(rest), 2):
        if rest[i] not in opts or i + 1 >= len(rest):
            print(f"unknown option {rest[i]}", file=sys.stderr)
            return 2
        opts[rest[i]] = rest[i + 1]
    if os.path.exists(argv[2]):
        print(f"{argv[2]} exists", file=sys.stderr)
        return 6
    items = [json.loads(x) for x in open(argv[1], encoding="utf-8") if x.strip()]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        print("duplicate item ids", file=sys.stderr)
        return 4
    if opts["--logits"] not in ("rounded", "exact"):
        print("--logits is rounded (3-decimal traces: a logit within 0.0005 of the threshold is ambiguous) or exact (dumped logits)", file=sys.stderr)
        return 2
    body = screen(items, float(opts["--threshold"]), int(opts["--countdown"]), [float(x) for x in opts["--shifts"].split(",")], rounded=opts["--logits"] == "rounded")
    body["logits"] = opts["--logits"]
    body["items"] = argv[1]
    with open(argv[2] + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(argv[2] + ".tmp", argv[2])
    print(json.dumps({"bias_selection": body["bias_selection"]["chosen"], "replay": {k: v["replay"]["all"] for k, v in body["candidates"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
