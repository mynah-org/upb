#!/usr/bin/env python3
"""KA-VEL2 enriched supply census over the FLEURS ka donor pool (dgx1, CPU).

Primary-context rule copied exactly from reviews/20261225_phonetic/ka_readout.py
(VOW = {ɑ, ɛ, i, ɔ, u}; ctx = intervocalic if prev and next in VOW, initial
if prev is the "|" utterance boundary and next in VOW; PRIMARY = both).

Counts kʼ supply per split before/after exclusions (qʼ rows, duration
outside [2,20] s, missing IPA) and after subtracting used filename sets
(KABIG vel sentences, KAVEL v1, KAVEL v2 addendum, KA dose panel).
Validation anchor: the same counter over the v2 panel must reproduce the
prep2 numbers (99 rows / 177 k_any / 30 primary tokens in 18 rows).
Deterministic JSON output (sorted keys, no timestamps).
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

VOW = {"ɑ", "ɛ", "i", "ɔ", "u"}
ST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/gabriele/upb-runtime/staging-ka1")
S0 = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/gabriele/upb-runtime/staging-stage0")
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/ka_census_v1.json")


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def ctx_of(toks, idx):
    prev = toks[idx - 1] if idx > 0 else "|"
    nxt = toks[idx + 1] if idx + 1 < len(toks) else "|"
    if prev in VOW and nxt in VOW:
        return "intervocalic"
    if prev == "|" and nxt in VOW:
        return "initial"
    return "other"


def count_row(r):
    toks = str(r.get("ipa") or "").split()
    k_any = primary = 0
    for i, t in enumerate(toks):
        if t == "kʼ":
            k_any += 1
            if ctx_of(toks, i) in ("intervocalic", "initial"):
                primary += 1
    return k_any, primary, ("qʼ" in toks)


donor = load(ST / "ka_donor.jsonl")
dump = load(ST / "readout_big_fs0_pertoken.jsonl")
kabig_vel = {r["sentence_id"] for r in dump if r.get("place") == "vel" and r.get("cls") == "EJ"}
v1_ids = {r.get("filename") for r in load(S0 / "kavel_v1/kavel_v1_panel.jsonl")}
v2_rows = load(S0 / "kavel_v2/kavel_v2add_panel.jsonl")
v2_ids = {r.get("filename") for r in v2_rows}
dose_ids = {r.get("filename") for r in load(ST / "ka_panel.jsonl")}
used = kabig_vel | v1_ids | v2_ids | dose_ids

# validation anchor on the v2 panel itself
v2_k = sum(count_row(r)[0] for r in v2_rows)
v2_p = sum(count_row(r)[1] for r in v2_rows)
v2_rows_p = sum(1 for r in v2_rows if count_row(r)[1] > 0)
anchor = {"v2_rows": len(v2_rows), "v2_k_any": v2_k, "v2_primary_tokens": v2_p,
          "v2_rows_with_primary": v2_rows_p,
          "prep2_expected": {"rows": 99, "k_any": 177, "primary_tokens": 30, "rows_with_primary": 18},
          "match": (len(v2_rows), v2_k, v2_p, v2_rows_p) == (99, 177, 30, 18)}

per_split = {}
tot = Counter()
for r in donor:
    split = str(r.get("split") or "unknown")
    k_any, primary, has_q = count_row(r)
    dur = r.get("duration")
    dur_ok = (isinstance(dur, (int, float)) and 2.0 <= float(dur) <= 20.0) if dur is not None else None
    is_used = str(r.get("filename") or "") in used
    c = per_split.setdefault(split, Counter())
    c["rows"] += 1
    c["k_any_tokens"] += k_any
    c["primary_tokens"] += primary
    c["rows_with_k_any"] += int(k_any > 0)
    c["rows_with_primary"] += int(primary > 0)
    c["rows_q_excluded"] += int(has_q)
    c["rows_dur_excluded"] += int(dur_ok is False)
    c["rows_used_subtracted"] += int(is_used)
    if not has_q and dur_ok is not False and not is_used:
        c["supply_rows"] += 1
        c["supply_k_any"] += k_any
        c["supply_primary_tokens"] += primary
        c["supply_rows_with_primary"] += int(primary > 0)
    tot.update(c) if False else None

def agg(rows):
    c = Counter()
    for r in rows:
        k_any, primary, has_q = count_row(r)
        dur = r.get("duration")
        dur_ok = (isinstance(dur, (int, float)) and 2.0 <= float(dur) <= 20.0) if dur is not None else None
        is_used = str(r.get("filename") or "") in used
        c["rows"] += 1; c["k_any_tokens"] += k_any; c["primary_tokens"] += primary
        c["rows_with_k_any"] += int(k_any > 0); c["rows_with_primary"] += int(primary > 0)
        c["rows_q_excluded"] += int(has_q); c["rows_dur_excluded"] += int(dur_ok is False)
        c["rows_used_subtracted"] += int(is_used)
        if not has_q and dur_ok is not False and not is_used:
            c["supply_rows"] += 1; c["supply_k_any"] += k_any
            c["supply_primary_tokens"] += primary; c["supply_rows_with_primary"] += int(primary > 0)
    return dict(c)

splits = sorted({str(r.get("split") or "unknown") for r in donor})
report = {
    "donor_pool": str(ST / "ka_donor.jsonl"),
    "donor_sha256": hashlib.sha256((ST / "ka_donor.jsonl").read_bytes()).hexdigest(),
    "used_sets": {"kabig_vel": len(kabig_vel), "kavel_v1": len(v1_ids),
                  "kavel_v2": len(v2_ids), "dose_panel": len(dose_ids), "union": len(used)},
    "validation_anchor": anchor,
    "per_split": {s: agg([r for r in donor if str(r.get("split") or "unknown") == s]) for s in splits},
    "total": agg(donor),
    "targets": {"paired_primary_tokens": 150, "sentence_clusters": 100},
    "note": "supply_* = after q/duration exclusions and used-id subtraction; primary via ka_readout rule.",
}
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True)[:3000])
print("wrote", OUT)
