#!/usr/bin/env python3
"""Audit step 2: holder census of every table capability in the candidate manifest.

usage: census.py CANDIDATES.jsonl VULNERABILITY.json OUT_JSON
Primary encoder-segment hits only (same law as the allocator): holders rows,
hit tokens, holder languages, and the sole-carrier language map. Also reports
rows per language and duration-field presence (frame check needs it).
Exit 0 always (zero-holder capabilities are findings, reported not fatal).
"""
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "replay_allocator_for_census", ROOT / "experiments/prosody/replay_allocator.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)
ea = ra.load_exposure_audit2()
er = ra.load_exposure_replay()


def main(argv):
    cand_path, vuln_path, out_path = argv[1], argv[2], argv[3]
    vuln = ra.load_vulnerability(vuln_path)
    caps = sorted(vuln)
    rows = [json.loads(x) for x in Path(cand_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    holders = Counter()
    hits = Counter()
    holder_langs = defaultdict(set)
    rows_per_lang = Counter()
    dur_ok = 0
    for row in rows:
        lang = er.language_value(row)
        rows_per_lang[lang] += 1
        dur = row.get("duration")
        if isinstance(dur, (int, float)) and dur > 0:
            dur_ok += 1
        h = ea.scan_row(row, caps, {})
        for c in caps:
            n = int(h.get(c, 0))
            if n:
                holders[c] += 1
                hits[c] += n
                if lang is not None:
                    holder_langs[c].add(lang)
    per_cap = {}
    for c in caps:
        langs = sorted(holder_langs[c])
        per_cap[c] = {
            "holders": holders[c],
            "hits": hits[c],
            "min_draws": vuln[c]["min_draws"],
            # holders needed in the FULL 3381-row pool for E[draws] >= min at D=6000
            "holders_needed_at_full_pool_D6000": round(vuln[c]["min_draws"] * len(rows) / 6000, 1) if rows else None,
            "holder_languages": langs,
            "sole_carrier_language": langs[0] if len(langs) == 1 else None,
        }
    rec = {
        "candidates": cand_path,
        "n_rows": len(rows),
        "rows_per_language": {str(k): v for k, v in sorted(rows_per_lang.items(), key=lambda kv: str(kv[0]))},
        "duration_present_rows": dur_ok,
        "duration_present_fraction": (dur_ok / len(rows)) if rows else 0.0,
        "per_capability": per_cap,
        "zero_holder_capabilities": sorted(c for c in caps if holders[c] == 0),
    }
    Path(out_path).write_text(json.dumps(rec, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                              encoding="utf-8")
    print(f"rows={len(rows)} zero_holder={rec['zero_holder_capabilities']} "
          f"duration_present={rec['duration_present_fraction']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
