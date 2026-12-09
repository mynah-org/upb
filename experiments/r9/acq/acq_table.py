#!/usr/bin/env python3
"""Compact table of acquisition readouts (read-only). Per stage: in-donor Kabyle probe cells of validated pairs
(rate judged marked on the marked phone, on its plain twin, their difference; the scorer's real-speech reference
model is printed once), host reuse in usable cells, preservation PER on the valid languages, frame-cap rate.
The probes decide only in validated cells; rejected pairs are listed by name, never scored.

usage: acq_table.py RUNS_DIR STAGE_DIR [STAGE_DIR ...]"""
import json
import os
import sys

runs, seen_ref = sys.argv[1], False
for stage in sys.argv[2:]:
    ev = f"{runs}/{stage}/eval"
    if not os.path.exists(f"{ev}/results.json"):
        print(f"== {stage}: no readout"); continue
    print(f"== {stage} {json.load(open(f'{ev}/results.json'))['status']}")
    kp = json.load(open(f"{ev}/kab_probe.json"))
    # A pair is read pooled over positions when its pooled cell is validated; otherwise in each position whose
    # cell is validated (shown as pair@position). A pair with no validated cell at all is rejected by name.
    pooled_ok = {c["pair"] for c in kp["cells"].values() if c["position"] == "*" and c.get("calibration") == "validated"}
    any_ok = {c["pair"] for c in kp["cells"].values() if c.get("calibration") == "validated"}
    cells, rejected = {}, {c["pair"] for c in kp["cells"].values()} - any_ok
    for c in kp["cells"].values():
        if c.get("calibration") != "validated" or (c["position"] == "*") != (c["pair"] in pooled_ok):
            continue
        name = c["pair"] if c["position"] == "*" else f"{c['pair']}@{c['position']}"
        cells.setdefault((c["model"], c["novelty"], name), {})[c["member"]] = c
    models = sorted({k[0] for k in cells})
    for model in models:
        ref = model not in stage and not stage.endswith(model)
        if ref and seen_ref:
            continue
        seen_ref = seen_ref or ref
        for nov in ("all", "novel_word"):
            row = []
            for (m, n, pair), mem in sorted(cells.items()):
                if m != model or n != nov or "marked" not in mem or "plain" not in mem:
                    continue
                a, b = mem["marked"], mem["plain"]
                if a.get("rate_judged_marked") is None or b.get("rate_judged_marked") is None:
                    continue
                row.append(f"{pair} {a['rate_judged_marked']:.2f}/{b['rate_judged_marked']:.2f}"
                           f"(n{a['n_tokens']}/{b['n_tokens']}) d={a['rate_judged_marked'] - b['rate_judged_marked']:+.2f}")
            print(f"  kab {model:10} {nov:10} " + " ; ".join(row))
    print("  rejected probes:", " ".join(sorted(rejected)), "| stats", kp["stats"])
    hr = json.load(open(f"{ev}/host_readout.json"))
    for cond, table in hr["conditions"].items():
        print(f"  {cond:17} " + " ; ".join(
            f"{k.rsplit('|', 1)[0]} ed={v['edited_marked']} ct={v['control_marked']} d={v['d']} ci={v['ci95']} "
            f"n={v['pairs_scored']}/{v['pairs_attempted']} cos={v['voice_cos_to_row_reference']}"
            for k, v in table.items() if k.endswith("usable")))
    r = json.load(open(f"{ev}/preserve/recognition.json"))
    valid = r["valid_languages"]
    by = {}
    for key, v in r["by_condition_language"].items():
        cond, lang = key.rsplit("|", 1)
        if valid.get(lang) and isinstance(v, dict) and v.get("per") is not None:
            by.setdefault(cond, {})[lang] = v["per"]
    for cond, vals in sorted(by.items()):
        print(f"  preserve {cond} mean={sum(vals.values()) / len(vals):.3f} " + " ".join(f"{l}={v:.3f}" for l, v in sorted(vals.items())))
    cap = {}
    for x in json.load(open(f"{ev}/preserve/recognition_input.json"))["records"]:
        a = cap.setdefault((x["condition"], x["language"]), [0, 0]); a[1] += 1; a[0] += bool(x.get("hit_max_frames"))
    tot = [sum(a for a, _ in cap.values()), sum(b for _, b in cap.values())]
    print(f"  cap total {tot[0]}/{tot[1]} " + " ".join(f"{l}={a}/{b}" for (_, l), (a, b) in sorted(cap.items()) if a))
