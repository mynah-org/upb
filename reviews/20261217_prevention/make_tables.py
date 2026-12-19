#!/usr/bin/env python3
"""Print markdown tables from results/*.json (run locally, pure json)."""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"


def pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(float(vals[0]), 3)
    pos = q / 100 * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] * (1 - (pos - lo)) + vals[hi] * (pos - lo), 3)


def frac(vals, thr):
    vals = [v for v in vals if v is not None]
    return round(sum(1 for v in vals if v > thr) / len(vals), 3) if vals else None


def boot_ci(vals, seed=7, reps=2000):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return None
    rng = random.Random(seed)
    meds = sorted(statistics.median([rng.choice(vals) for _ in vals]) for _ in range(reps))
    return (round(meds[int(0.025 * reps)], 3), round(meds[int(0.975 * reps) - 1], 3))


def ea_table():
    files = [("FR R3 (mls_frv)", "ea_FR_R3.json"), ("FR R1 (mls_frv)", "ea_FR_R1.json"),
             ("DE R1 (mls_dev)", "ea_DE_R1_w.json"), ("DE R2 (mls_dev)", "ea_DE_R2_w.json"),
             ("ES R1 (mls_esv)", "ea_ES_R1_w.json"), ("PT R1 (recipe_eu pt)", "ea_PT_R1_w.json"),
             ("FR frag donor (dgx2)", "ea_FR_fragdonor.json"), ("PV pool r9pool7s", "ea_PV.json")]
    print("## E-A restricted to speech_found=True rows (trail=total for not-found rows in raw)")
    print("| corpus | n | found | dur med | trail med | trail p90 | >0.3s | >1s | lead med | lead>0.3 | word_trail med (n) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for label, f in files:
        d = json.loads((RES / f).read_text())
        rows = [r for r in d["rows"] if r.get("speech_found")]
        wt_all = [r["word_trail_s"] for r in d["rows"] if r.get("word_trail_s") is not None]
        wt = [r["word_trail_s"] for r in rows if r.get("word_trail_s") is not None]
        tci = boot_ci([r["trail_s_est"] for r in rows])
        wci = boot_ci(wt_all)
        print(f"| {label} | {d['summary']['n_rows']} | {len(rows)} | {pct([r['total_s'] for r in rows],50)} | "
              f"{pct([r['trail_s_est'] for r in rows],50)} {tci} | {pct([r['trail_s_est'] for r in rows],90)} | "
              f"{frac([r['trail_s_est'] for r in rows],0.3)} | {frac([r['trail_s_est'] for r in rows],1.0)} | "
              f"{pct([r['lead_s_est'] for r in rows],50)} | {frac([r['lead_s_est'] for r in rows],0.3)} | "
              f"{pct(wt_all,50)} {wci} ({len(wt_all)}, >1s {frac(wt_all,1.0)}) |")
    print()
    print("## E-A words-source diagnostics")
    for label, f in files[:2] + [files[6]]:
        d = json.loads((RES / f).read_text())
        print(label, "joined_external=", d["words_manifest_joined"], "sha=", d["manifest_sha256"][:12],
              "manifest_n=", d["manifest_n_rows"])


def ef_tables():
    sets = []
    for f in ("ef_dgx.json", "ef_dgx2.json"):
        sets += json.loads((RES / f).read_text())
    print("## E-F end-repeat / cap / empty")
    print("| set | n | caps | empty | shortgen<=6fr | endrep_strict | endrep_loose4 (caps/noncaps hits) |")
    print("|---|---|---|---|---|---|---|")
    for s in sets:
        a = s["all"]
        loose_caps = sum(1 for r in s["rows"] if r["endrep_loose4_k"] is not None and r["cap"])
        loose_non = sum(1 for r in s["rows"] if r["endrep_loose4_k"] is not None and not r["cap"])
        print(f"| {s['label']} | {a['n']} | {a['n_cap']} ({a['cap_rate']}) | {a['n_empty']} | "
              f"{a['n_short_gen_le6']} | {a['n_endrep_strict']} | {a['n_endrep_loose4']} ({loose_caps}/{loose_non}) |")
    print()
    print("## E-F shortest quartile (ref_len <= Q1)")
    print("| set | n_Q1 | Q1 ref_len<=", "| caps in Q1 | cap_rate Q1 | cap_rate all | empty Q1 | shortgen Q1 |")
    print("|---|---|---|---|---|---|---|")
    for s in sets:
        q = s["shortest_quartile"]
        print(f"| {s['label']} | {q['n']} | {s['ref_len_q1_threshold']} | {q['n_cap']} | {q['cap_rate']} | "
              f"{s['all']['cap_rate']} | {q['n_empty']} | {q['n_short_gen_le6']} |")
    print()
    print("## E-F loose4 hit examples")
    for s in sets:
        for r in s["rows"]:
            if r["endrep_loose4_k"] is not None:
                print(s["label"], r["filename"], "seed", r["seed"], "cap", r["cap"], "k", r["endrep_loose4_k"])
    print()
    print("## #319 simulation (PV sets + targets)")
    print("| set | traces | no_crossing(=caps) | first<6 | first<12 | first_cross_min | first_cross_med | crossing_not_at_last |")
    print("|---|---|---|---|---|---|---|---|")
    for s in sets:
        sim = s["sim319"]
        print(f"| {s['label']} | {sim['n_traces']} | {sim['n_no_crossing_anywhere']} | "
              f"{sim['guards']['min_6_frames']['premature_first_cross_lt_G']} | "
              f"{sim['guards']['min_12_frames']['premature_first_cross_lt_G']} | "
              f"{sim['first_cross_min']} | {sim['first_cross_median']} | {sim['n_first_crossing_not_at_last_index']} |")


def pacing_tables():
    sets = []
    for f in ("pacing_dgx.json", "pacing_dgx2.json"):
        sets += json.loads((RES / f).read_text())
    print("## Pacing noncaps: eff_ratio median by ref_len quartile (gen trail median in s)")
    hdr = "| set | " + " | ".join(f"Q{q} eff (n)" for q in (1, 2, 3, 4)) + " | all-noncap eff | gen_trail med | gen_lead med |"
    print(hdr)
    print("|" + "---|" * (len(sets[0]["by_quartile_noncaps"]) + 2))
    for s in sets:
        cells = []
        for q in ("Q1", "Q2", "Q3", "Q4"):
            b = s["by_quartile_noncaps"][q]
            cells.append(f"{b['eff_ratio_median']} ({b['n']})")
        print(f"| {s['label']} | " + " | ".join(cells) +
              f" | {s['noncaps']['eff_ratio_median']} | {s['noncaps']['gen_trail_median_s']} | {s['noncaps']['gen_lead_median_s']} |")
    print()
    print("## Pacing caps vs noncaps")
    print("| set | caps n | caps eff_ratio med | caps total_ratio med | caps gen_trail med | noncaps gen_trail med | ref_trail med (items) |")
    print("|---|---|---|---|---|---|---|")
    for s in sets:
        cap_rows = [r for r in s["rows"] if r["cap"]]
        print(f"| {s['label']} | {s['caps']['n']} | {s['caps']['eff_ratio_median']} | {s['caps']['total_ratio_median']} | "
              f"{s['caps']['gen_trail_median_s']} | {s['noncaps']['gen_trail_median_s']} | "
              f"{pct([r.get('ref_trail_s') for r in s['rows']],50)} |")


if __name__ == "__main__":
    ea_table()
    print()
    ef_tables()
    print()
    pacing_tables()
