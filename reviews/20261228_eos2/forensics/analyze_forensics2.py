#!/usr/bin/env python3
"""Panel evaluation of mitigation2 vs run-1 baselines (Mac-only, read-only).

Reads (never modifies) reviews/20261228_forensics/taxonomy.json (categories,
speech_bounds ends, run-1 simulation stops) and the raw generated wavs in
~/Downloads/UPB_listening_20261227 (20 ms dBFS frame levels via STIT
speech_bounds ``frame_levels``, loaded by file path as in run 1).
Completion signals:
  * proxy85  -- run-1 simulation proxy, replicated exactly (comparable
    to the run-1 52.19 s figure);
  * ideal    -- oracle token progress (1.0 at/after the speech_bounds
    speech end): a BOUND, not an achievable signal;
  * absent   -- [None]*n (v2 energy-only fallback semantics);
  * energy1  -- present=1.0 everywhere (v2 adaptive analogue of run-1
    ``none``).
Writes results2.json next to this file and prints summary tables.
Splits: focal-2 design rows vs check-94; fr-7 vs non-fr-89; excess-19;
quiet-risk-19.  See FORENSICS2.md for the design-visible disclosure.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
FORENSICS1 = HERE.parent.parent / "20261228_forensics"
PACK = pathlib.Path.home() / "Downloads/UPB_listening_20261227"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FORENSICS1))

import mitigation as M1  # noqa: E402
import mitigation2 as M2  # noqa: E402

FOCAL2 = ["fr__fr__5232_2432_000076_altB", "fr__fr__4336_3731_000004"]


def load_sb():
    sb_path = pathlib.Path.home() / "source/personal/mynah-stit/src/stit/speech_bounds.py"
    spec = importlib.util.spec_from_file_location("stit_speech_bounds_pin2", sb_path)
    sb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sb
    spec.loader.exec_module(sb)
    return sb, hashlib.sha256(sb_path.read_bytes()).hexdigest()


def proxy85_completions(levels, ref_span, np):
    """Replicates run-1 simulate_row proxy exactly."""
    n = len(levels)
    comp = [0.0] * n
    if levels and ref_span:
        arr = np.asarray(levels, dtype=float)
        thr_sb = max(float(np.percentile(arr, 10)) + 10.0,
                     float(np.percentile(arr, 99)) - 45.0)
        first_active = None
        last_active = None
        for i, v in enumerate(arr):
            if v > thr_sb:
                if first_active is None:
                    first_active = i
                last_active = i
            if last_active is not None and first_active is not None \
                    and (last_active - first_active + 1) * 0.02 >= 0.85 * ref_span:
                comp[i] = 1.0
    return comp


def ideal_completions(n, sb_end):
    if sb_end is None:
        return [0.0] * n
    return [1.0 if (i + 1) * 0.02 >= sb_end else 0.0 for i in range(n)]


def stop_time(stop_frame):
    return None if stop_frame is None else round((stop_frame + 1) * 0.02, 3)


def metrics(rows_sim, ids, sb_end_by_id, dur_by_id):
    """rows_sim: id -> method -> {stop_s, reason?}; returns totals."""
    total = stolen = 0.0
    false_ids = []
    for rid in ids:
        s = rows_sim[rid]
        if s["stop_s"] is None:
            continue
        saved = max(0.0, dur_by_id[rid] - s["stop_s"])
        sb_end = sb_end_by_id.get(rid)
        is_false = sb_end is not None and s["stop_s"] < sb_end - 0.10
        total += saved
        if is_false:
            stolen += saved
            false_ids.append(rid)
    return {"saved_s": round(total, 2), "stolen_s": round(stolen, 2),
            "legit_s": round(total - stolen, 2),
            "false_cut_count": len(false_ids), "false_cut_ids": false_ids}


def synthetic_controls():
    """Labelled-synthetic level sequences (same constructions as tests)."""
    NF, SP, Q = -75.0, -20.0, -69.0

    def both(name, levels, comps, event_end_frame):
        s1 = M1.simulate_gate(levels, comps, M1.GateConfig(hangover_s=0.64))
        s2 = M2.simulate_gate2(levels, comps)
        return {"control": name, "event_end_frame": event_end_frame,
                "v1_stop_frame": s1["stop_frame"], "v1_reason": s1["reason"],
                "v2_stop_frame": s2["stop_frame"], "v2_reason": s2["reason"],
                "v2_allowance_used_s": s2["allowance_used_s"],
                "v2_hangover_eff_s": s2["hangover_eff_s"]}

    out = []
    # quiet terminal consonant, normal 0.30 s (frames 63..77)
    lv = [NF]*10 + [SP]*50 + [NF]*3 + [Q]*15 + [NF]*150
    out.append(both("synthetic_quiet_terminal_consonant_0.30s", lv,
                    [0.0]*60 + [1.0]*(len(lv)-60), 77))
    # quiet terminal consonant, exaggerated 0.80 s (frames 63..102)
    lv = [NF]*10 + [SP]*50 + [NF]*3 + [Q]*40 + [NF]*150
    out.append(both("synthetic_quiet_terminal_consonant_0.80s_exaggerated", lv,
                    [0.0]*60 + [1.0]*(len(lv)-60), 102))
    # unvoiced ending 0.26 s (frames 60..72)
    lv = [NF]*10 + [SP]*50 + [Q]*13 + [NF]*150
    out.append(both("synthetic_unvoiced_ending_0.26s", lv,
                    [0.0]*60 + [1.0]*(len(lv)-60), 72))
    # breath mid-utterance 0.4 s, completion=0 (breath frames 60..79)
    lv = [NF]*10 + [SP]*50 + [Q]*20 + [SP]*50 + [NF]*200
    out.append(both("synthetic_breath_mid_utterance_completion0", lv,
                    [0.0]*130 + [1.0]*(len(lv)-130), 79))
    # breath after completion (frames 60..79, event end = breath end)
    lv = [NF]*10 + [SP]*50 + [Q]*20 + [NF]*150
    out.append(both("synthetic_breath_after_completion", lv,
                    [0.0]*60 + [1.0]*(len(lv)-60), 79))
    # internal pause 1.6 s mid-utterance, completion=0 (pause 60..139)
    lv = [NF]*10 + [SP]*50 + [NF]*80 + [SP]*50 + [NF]*200
    out.append(both("synthetic_internal_pause_1.6s_completion0", lv,
                    [0.0]*190 + [1.0]*(len(lv)-190), 139))
    # LIMIT case: first-ever pause is 0.82 s with completion=1 from the
    # start (proxy-saturated worst case): no completed pause exists yet,
    # so adaptive hangover is still base 0.64 s and BOTH gates fire.
    lv = ([NF]*10 + [SP]*50 + [NF]*41 + [SP]*50 + [NF]*46 + [SP]*50
          + [NF]*200)
    out.append(both("synthetic_first_pause_0.82s_completion1_LIMIT",
                    lv, [1.0]*len(lv), 100))
    # Corrected adaptive case: 0.82 s pause with completion=0 (gate
    # learns it), then 0.92 s pause with completion=1 (proxy saturated):
    # v2 eff 1.23 s rides over; v1 cuts in the second pause.
    comps = [0.0]*151 + [1.0]*(len(lv)-151)
    out.append(both("synthetic_pause_0.92s_completion1_after_learned0.82s",
                    lv, comps, 196))
    # noisy continuous tail floor+6 for 5 s (no event end; escape time)
    lv = [NF]*10 + [SP]*50 + [Q]*250
    out.append(both("synthetic_noisy_tail_floor+6_5s_escape", lv,
                    [0.0]*60 + [1.0]*250, None))
    return out


def main():
    import numpy as np
    import soundfile as sf

    sb, sb_sha = load_sb()
    tax = json.loads((FORENSICS1 / "taxonomy.json").read_text())
    man = json.loads((PACK / "manifest.json").read_text())
    by_id = {r["id"]: r for r in man["rows"]}
    primary = [r for r in tax["rows"] if "main_20261227" in r["pack_membership"]]
    assert len(primary) == 96, len(primary)

    sb_end_by_id = {r["id"]: r.get("sb_end_s") for r in primary}
    dur_by_id = {r["id"]: r.get("duration_s_wav") or 0.0 for r in primary}
    cat_by_id = {r["id"]: r["category"] for r in primary}

    sims = {}          # id -> method -> {stop_s, reason, extra...}
    detail = {}        # id -> method -> full v2 sim dict
    for rec in primary:
        rid = rec["id"]
        rel = by_id[rid]["generated"]["audio"]["raw"]["path"]
        x, sr = sf.read(str(PACK / rel), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        levels = [float(v) for v in sb.frame_levels(x.astype(np.float64), sr, 0.02)]
        n = len(levels)
        tsim = rec["simulation"]
        entry = {}
        for meth, key in (("v1_h064_proxy", "gate_h0.64_progress85"),
                          ("v1_h064_none", "gate_h0.64_none"),
                          ("naive35", "naive_trim_35dBrel"),
                          ("naive50", "naive_trim_50dBrel"),
                          ("oracle_sb", "oracle_sb")):
            entry[meth] = {"stop_s": tsim[key]["stop_s"],
                           "reason": tsim[key].get("reason", meth)}
        proxy = proxy85_completions(levels, rec.get("ref_span_sb_s") or 0.0, np)
        ideal = ideal_completions(n, rec.get("sb_end_s"))
        for meth, comps in (("v2_proxy", proxy), ("v2_ideal", ideal),
                            ("v2_absent", [None] * n), ("v2_energy1", None)):
            sim = M2.simulate_gate2(levels, comps)
            entry[meth] = {"stop_s": stop_time(sim["stop_frame"]),
                           "reason": sim["reason"]}
            detail.setdefault(rid, {})[meth] = sim
        sims[rid] = entry

    methods = ["oracle_sb", "naive35", "naive50", "v1_h064_none",
               "v1_h064_proxy", "v2_energy1", "v2_absent", "v2_proxy",
               "v2_ideal"]
    all_ids = [r["id"] for r in primary]
    excess_ids = [r["id"] for r in primary
                  if r["category"] == "complete_excess_terminal_silence"]
    quiet_ids = tax["quiet_final_consonant_risk_ids"]
    fr_ids = [r["id"] for r in primary if r["language"] == "fr"]
    nonfr_ids = [i for i in all_ids if i not in fr_ids]
    check_ids = [i for i in all_ids if i not in FOCAL2]
    pause_ids = [r["id"] for r in primary
                 if (r.get("max_internal_pause_sb") or 0) >= 0.5]

    def table(ids):
        out = {}
        for m in methods:
            rows_sim = {rid: sims[rid][m] for rid in ids}
            out[m] = metrics(rows_sim, ids, sb_end_by_id, dur_by_id)
        return out

    results = {
        "meta": {
            "version": "eos2/1 (2026-12-28)",
            "packs": {"main": str(PACK), "n_primary": 96},
            "taxonomy_source": str(FORENSICS1 / "taxonomy.json"),
            "sb_sha256": sb_sha,
            "focal_design_ids": FOCAL2,
            "note": "v2_ideal is an oracle-completion BOUND, not an "
                    "achievable serving signal. False cut = stop >0.1 s "
                    "before speech_bounds end (run-1 definition). "
                    "Stolen = seconds saved on false-cut rows.",
        },
        "primary96": table(all_ids),
        "check94_excl_focal2": table(check_ids),
        "focal2_design": table(FOCAL2),
        "fr7_design_side": table(fr_ids),
        "nonfr89_check_side": table(nonfr_ids),
        "excess19_tails_only": table(excess_ids),
        "quiet_risk19": table(quiet_ids),
        "internal_pause_ge0.5s_rows": table(pause_ids),
        "focal_detail": {rid: detail[rid] for rid in FOCAL2},
        "excess_hangover_eff_v2proxy": {
            rid: {"hangover_eff_s": detail[rid]["v2_proxy"]["hangover_eff_s"],
                  "max_completed_pause_s":
                      detail[rid]["v2_proxy"]["max_completed_pause_s"],
                  "allowance_used_s": detail[rid]["v2_proxy"]["allowance_used_s"],
                  "stop_s": sims[rid]["v2_proxy"]["stop_s"],
                  "sb_end_s": sb_end_by_id[rid],
                  "trail_sb": next(r.get("trail_sb") for r in primary
                                   if r["id"] == rid)}
            for rid in excess_ids},
        "pause_rows_detail_v2proxy": {
            rid: {"stop_s": sims[rid]["v2_proxy"]["stop_s"],
                  "false": sims[rid]["v2_proxy"]["stop_s"] is not None
                           and sb_end_by_id[rid] is not None
                           and sims[rid]["v2_proxy"]["stop_s"] < sb_end_by_id[rid] - 0.10,
                  "sb_end_s": sb_end_by_id[rid],
                  "max_internal_pause_sb": next(
                      r.get("max_internal_pause_sb") for r in primary
                      if r["id"] == rid),
                  "hangover_eff_s": detail[rid]["v2_proxy"]["hangover_eff_s"],
                  "max_completed_pause_s":
                      detail[rid]["v2_proxy"]["max_completed_pause_s"]}
            for rid in pause_ids},
        "synthetic_controls": synthetic_controls(),
        "sets": {"excess19": excess_ids, "quiet19": quiet_ids,
                 "fr7": fr_ids, "pause_ge0.5": pause_ids,
                 "categories": cat_by_id},
    }
    (HERE / "results2.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False))
    print(f"wrote {HERE / 'results2.json'}")

    def show(title, tbl):
        print(f"\n== {title} ==")
        print(f"{'method':16s} {'saved':>7s} {'stolen':>7s} {'legit':>7s} fc")
        for m in methods:
            v = tbl[m]
            print(f"{m:16s} {v['saved_s']:7.2f} {v['stolen_s']:7.2f} "
                  f"{v['legit_s']:7.2f} {v['false_cut_count']} {v['false_cut_ids']}")

    show("primary96", results["primary96"])
    show("check94 (excl focal2)", results["check94_excl_focal2"])
    show("focal2 design", results["focal2_design"])
    show("nonfr89 check side", results["nonfr89_check_side"])
    show("excess19 tails only", results["excess19_tails_only"])
    show("quiet-risk19", results["quiet_risk19"])
    show("internal-pause>=0.5s rows", results["internal_pause_ge0.5s_rows"])
    print("\nfocal detail:")
    for rid in FOCAL2:
        for m in ("v2_proxy", "v2_ideal", "v2_absent", "v2_energy1"):
            print(f" {rid} {m}: stop_s={sims[rid][m]['stop_s']} "
                  f"reason={sims[rid][m]['reason']} "
                  f"eff={detail[rid][m]['hangover_eff_s']} "
                  f"maxpause={detail[rid][m]['max_completed_pause_s']} "
                  f"allow={detail[rid][m]['allowance_used_s']} "
                  f"(sb_end={sb_end_by_id[rid]})")
    effs = [v["hangover_eff_s"] for v in results["excess_hangover_eff_v2proxy"].values()]
    print(f"\nexcess19 v2_proxy hangover_eff: median={statistics.median(effs):.2f} "
          f"max={max(effs):.2f} n>0.64={sum(1 for e in effs if e>0.64)}")
    print("\nsynthetic controls:")
    for c in results["synthetic_controls"]:
        print(f" {c['control']}: event_end={c['event_end_frame']} "
              f"v1_stop={c['v1_stop_frame']} v2_stop={c['v2_stop_frame']} "
              f"v2_allow={c['v2_allowance_used_s']} v2_eff={c['v2_hangover_eff_s']}")


if __name__ == "__main__":
    main()
