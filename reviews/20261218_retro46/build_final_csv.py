#!/usr/bin/env python3
"""Join config scan + queue intent into the final per-arm CSV for the retro46 report."""
import csv, json

BASE = "reviews/20261218_retro46"

# queue intent: (worker, arm) -> (entry_id, status, intended)
q = {}
for w in ("dgx", "dgx2"):
    for line in open(f"{BASE}/queue_{w}.tsv"):
        if line.startswith("worker\t") or line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) >= 6:
            q[(p[0], p[4])] = (p[1], p[2], p[5])  # last entry wins (PASS retries)

rows = []
for w in ("dgx", "dgx2"):
    for r in csv.DictReader(open(f"{BASE}/raw_{w}.csv")):
        r["worker"] = w
        rows.append(r)

R9 = "/home/gabriele/fable-upb-staging/data/r9pool7s/train.jsonl"

# signature classification (MEASURED join of queue intent x config actual)
SEQ01_INTENDED_DE = {  # §37-family arms whose prereg intended DE capability rows in replay
    ("dgx", "SEQREP-S11"), ("dgx", "SEQANCH-S11"), ("dgx", "SEQDIST-S11"),
    ("dgx", "SEQDIST2-S11"), ("dgx", "SEQDISTNULL-S11"),
}
SEQ01_BY_DESIGN = {  # signature present, §47 clean arms intended PV-only explicitly
    ("dgx2", "SEQZ2-S11"), ("dgx2", "SEQDIST-S23C"), ("dgx", "SEQREP-S23R"),
}
SEQ01_SMOKE = {("dgx", "R8SMOKE"), ("dgx", "R8NULLSMOKE")}
SEQ02 = {  # intended custom replay, actual r9pool7s (dgx2, 2026-12-17)
    ("dgx2", "TRIM-S23"), ("dgx2", "SEQDIST-S23"), ("dgx2", "SEQZ1-S11"),
}
SEQ02_SMOKE = {("dgx2", "R8SMOKE2")}
CLEAN_CUSTOM = {  # intended custom, honoured, no excluded language
    ("dgx", "TRIM-S11"), ("dgx", "SEQDEREPLAY-S11"), ("dgx", "SEQQDEREPLAY2-S11"),
    ("dgx2", "SEQQDEREPLAY-S23"), ("dgx2", "SEQREPLAYC-S11"),
    ("dgx2", "SEQSTEP3-S23"), ("dgx", "SEQSTEP3-S11"), ("dgx", "SEQSTEP3L2-S11"),
}

DOWNSTREAM = {
    ("dgx", "SEQREP-S11"): "SUPERVISED_TRACK §37/§45/§46-add.; FINDINGS:393,434-439,445; reviews/20261217_seqdist; reviews/20261217_rule0",
    ("dgx", "SEQANCH-S11"): "SUPERVISED_TRACK §41/§45/§46-add.; FINDINGS:394; reviews/20261217_seqdist",
    ("dgx", "SEQDIST-S11"): "SUPERVISED_TRACK §45/§46-add./§47; FINDINGS:444-448,465; reviews/20261217_seqdist,20261217_seqz_t3sh,20261217_cleanarms",
    ("dgx", "SEQDIST2-S11"): "SUPERVISED_TRACK §45; FINDINGS:446; reviews/20261217_seqdist2",
    ("dgx", "SEQDISTNULL-S11"): "SUPERVISED_TRACK §45; FINDINGS:447; reviews/20261217_seqdist2",
    ("dgx2", "SEQZ1-S11"): "SUPERVISED_TRACK §45/§47; FINDINGS:442-443; reviews/20261217_seqz_t3sh (caveat 1)",
    ("dgx2", "SEQDIST-S23"): "SUPERVISED_TRACK §45/§47; FINDINGS:442; reviews/20261217_seqdist2 §6; reviews/20261217_cleanarms §2 (as-run comparator)",
    ("dgx2", "TRIM-S23"): "SUPERVISED_TRACK §44; STATE:292 (TRIM caps 1/7 seed-variable)",
    ("dgx", "TRIM-S11"): "SUPERVISED_TRACK §44; STATE:292 (caps 1 side, fully treated); reviews/20261218_trimprep §2",
    ("dgx2", "SEQZ2-S11"): "SUPERVISED_TRACK §47; FINDINGS:448; reviews/20261217_cleanarms §1",
    ("dgx2", "SEQDIST-S23C"): "SUPERVISED_TRACK §47; FINDINGS:445; reviews/20261217_cleanarms §2",
    ("dgx", "SEQREP-S23R"): "SUPERVISED_TRACK §47 (SEQREP-S23-clean); reviews/20261217_cleanarms §3-4",
    ("dgx", "R8NULLSMOKE"): "SUPERVISED_TRACK §45 (6-step smoke PASS statement)",
    ("dgx", "R8SMOKE"): "none (6-step smoke)",
    ("dgx2", "R8SMOKE2"): "none found (6-step smoke; storage listings only)",
    ("dgx", "SEQDEREPLAY-S11"): "SUPERVISED_TRACK §46-add./§47 readout; FINDINGS:450-454",
    ("dgx2", "SEQQDEREPLAY-S23"): "SUPERVISED_TRACK §47/§49; FINDINGS:450-454",
}

IMPACT = {
    ("dgx", "SEQREP-S11"): "INVALID as capability-replay test (§37 falsification never ran); Δ vs parent MEASURED on PV-only replay",
    ("dgx", "SEQANCH-S11"): "INVALID as capability-replay test; vel-isolation Δ vs SEQDIST MEASURED on PV-only replay",
    ("dgx", "SEQDIST-S11"): "§37 FAIL stands as-run; capability-replay interpretation INVALID; vel gain MEASURED on PV rows only",
    ("dgx", "SEQDIST2-S11"): "λ2 STALLS stands as-run on PV-only replay; capability interpretation INVALID",
    ("dgx", "SEQDISTNULL-S11"): "NULL STALLS stands as-run on PV-only replay; capability interpretation INVALID",
    ("dgx2", "SEQZ1-S11"): "§37 pass as-run stands; anchor_z attribution INCONCLUSIVE (replay pop. changed); narrowed",
    ("dgx2", "SEQDIST-S23"): "exact-recipe claim WITHDRAWN; vs-parent replication stands; superseded by SEQDIST-S23C; narrowed",
    ("dgx2", "TRIM-S23"): "§44 two-seed test INCONCLUSIVE; STATE:292 seed-variable reading INVALID (confounded with replay treatment)",
    ("dgx", "TRIM-S11"): "fully treated as designed; caps 1 MEASURED; stands (single-seed full-trim evidence)",
    ("dgx2", "SEQZ2-S11"): "unaffected (PV-only intended by §47 design; clean anchor_z test)",
    ("dgx2", "SEQDIST-S23C"): "unaffected (PV-only intended by §47 design; clean s23 replication)",
    ("dgx", "SEQREP-S23R"): "unaffected (PV-only intended by §47 design; matched control)",
    ("dgx", "R8SMOKE"): "unaffected (6-step smoke, no conclusion cites it)",
    ("dgx", "R8NULLSMOKE"): "unaffected for smoke purpose (null-mechanics check; PV-row draws suffice)",
    ("dgx2", "R8SMOKE2"): "unaffected (6-step smoke; no downstream conclusion)",
}


def classify(r):
    k = (r["worker"], r["arm"])
    excl = r["excluded_languages"]
    if k in SEQ02:
        return "SEQ46-02" + (" (+SEQ46-01 on intended form)" if k[1] in ("SEQDIST-S23", "SEQZ1-S11") else "")
    if k in SEQ02_SMOKE:
        return "SEQ46-02-smoke"
    if k in SEQ01_INTENDED_DE:
        return "SEQ46-01"
    if k in SEQ01_BY_DESIGN:
        return "SEQ46-01-by-design"
    if k in SEQ01_SMOKE:
        return "SEQ46-01-smoke"
    if k in CLEAN_CUSTOM:
        return "clean-custom-honoured"
    if excl:
        return "SEQ46-01-UNEXPECTED"
    return "clean-default"


out = []
for r in sorted(rows, key=lambda x: (x["worker"], x["config_mtime_utc"], x["arm"])):
    qi = q.get((r["worker"], r["arm"]))
    out.append({
        "worker": r["worker"],
        "arm": r["arm"],
        "config_mtime_utc": r["config_mtime_utc"],
        "signature_class": classify(r),
        "intended_replay (queue entry)": qi[2] if qi else "<no queue entry>",
        "queue_entry": f"{qi[0]} [{qi[1]}]" if qi else "",
        "actual_replay_manifest (config)": r["replay_manifest"],
        "manifest_exists": r["manifest_exists"],
        "manifest_sha_match": r["manifest_sha_match"],
        "manifest_total_rows": r["manifest_total_rows"],
        "excluded_languages": r["excluded_languages"],
        "excluded_rows_in_manifest": r["excluded_rows_in_manifest"],
        "replay_languages": r["replay_languages"],
        "replay_rows": r["replay_rows"],
        "max_replay_rows": r["max_replay_rows"],
        "donor_language": r["donor_language"],
        "donor_rows": r["donor_rows"],
        "donor_manifest": r["donor_manifest"],
        "steps": r["steps"],
        "seed": r["seed"],
        "downstream_docs": DOWNSTREAM.get((r["worker"], r["arm"]), ""),
        "conclusion_impact": IMPACT.get((r["worker"], r["arm"]), "unaffected" if classify(r).startswith("clean") else ""),
    })

# supplementary rows: failed entries (no trained arm) + stray checkpoint dir
out.append({
    "worker": "dgx2", "arm": "SEQDISTZ-S11", "config_mtime_utc": "<no config - entry FAILED 2026-12-17T21:07:48Z>",
    "signature_class": "SEQ46-02-window-failed-entry (untrained)",
    "intended_replay (queue entry)": q[("dgx2", "SEQDISTZ-S11")][2],
    "queue_entry": f"SA-E1-DGX2-SEQDISTZ23-TRAIN [FAILED]",
    "actual_replay_manifest (config)": "<none - no train/config.json, no arm dir>",
    "manifest_exists": "", "manifest_sha_match": "", "manifest_total_rows": "",
    "excluded_languages": "", "excluded_rows_in_manifest": "", "replay_languages": "",
    "replay_rows": "", "max_replay_rows": "", "donor_language": "", "donor_rows": "",
    "donor_manifest": "", "steps": "", "seed": "",
    "downstream_docs": "superseded by SEQZ1-S11 (R1 entry PASS 21:47Z)",
    "conclusion_impact": "none (never trained; cannot classify as trained arm)",
})
out.append({
    "worker": "dgx", "arm": "SEQREP-S23C", "config_mtime_utc": "<no config - entry FAILED 2026-12-17T22:24:10Z>",
    "signature_class": "failed-entry (untrained; intended PV-only by design)",
    "intended_replay (queue entry)": q[("dgx", "SEQREP-S23C")][2],
    "queue_entry": "SA-E1-DGX-SEQREP23C-TRAIN [FAILED]",
    "actual_replay_manifest (config)": "<none - no train/config.json, no arm dir>",
    "manifest_exists": "", "manifest_sha_match": "", "manifest_total_rows": "",
    "excluded_languages": "", "excluded_rows_in_manifest": "", "replay_languages": "",
    "replay_rows": "", "max_replay_rows": "", "donor_language": "", "donor_rows": "",
    "donor_manifest": "", "steps": "", "seed": "",
    "downstream_docs": "superseded by SEQREP-S23R (PASS 22:47Z)",
    "conclusion_impact": "none (never trained)",
})
out.append({
    "worker": "dgx2", "arm": "SEQDIST-S11 (stray train/checkpoint_000500.pt only)", "config_mtime_utc": "ckpt mtime 2026-12-17T20:59:44Z (21:59:44+0100)",
    "signature_class": "UNCLASSIFIABLE (no config/results beside checkpoint)",
    "intended_replay (queue entry)": "<none - no dgx2 SEQDIST-S11 train entry>",
    "queue_entry": "", "actual_replay_manifest (config)": "<unknown - no config>",
    "manifest_exists": "", "manifest_sha_match": "", "manifest_total_rows": "",
    "excluded_languages": "", "excluded_rows_in_manifest": "", "replay_languages": "",
    "replay_rows": "", "max_replay_rows": "", "donor_language": "", "donor_rows": "",
    "donor_manifest": "", "steps": "", "seed": "",
    "downstream_docs": "noticed, not used, in reviews/20261217_seqz_t3sh §7",
    "conclusion_impact": "none identified; provenance NOT verified (hypothesis: EOSPIPE staging copy of dgx SEQDIST-S11)",
})

fields = list(out[0].keys())
with open(f"{BASE}/retro46_per_arm.csv", "w", newline="") as f:
    wtr = csv.DictWriter(f, fieldnames=fields)
    wtr.writeheader()
    wtr.writerows(out)

from collections import Counter
print(Counter(r["signature_class"] for r in out))
print("sha_match values:", Counter(r["manifest_sha_match"] for r in out if r["arm"] and "stray" not in r["arm"] and "FAILED" not in r["config_mtime_utc"]))
print("manifest_exists values:", Counter(r["manifest_exists"] for r in out))
print("total rows:", len(out))
