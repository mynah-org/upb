#!/usr/bin/env python3
"""Worker-CPU IPA character inventory of manifests (read-only, no audio).

Usage (via cpu.sh on a worker):
  python3 ipa_inventory.py --out OUT.json label=PATH [label=PATH ...]

For each manifest counts, per language and overall, over the `ipa` field
(target) and, when present, `split.ipa_full` (full utterance):
rows, rows with any punctuation-set char, rows with stress marks, rows with
length marks, rows with tone letters, total occurrences of each tracked char,
and the set of punctuation chars seen in the IPA strings.
Tracked punctuation = upbn.phonetics_v2.PUNCTUATION (replicated literally here
so the script runs on a worker tree without importing the repo package).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PUNCT = set(".,;:!?…-—–\"'()[]¿¡«»")
STRESS = {"ˈ", "ˌ"}
LENGTH = {"ː", "ˑ", "̆"}
TONE = {"˥", "˦", "˧", "˨", "˩"}
TRACK = sorted(PUNCT | STRESS | LENGTH | TONE | {" "})


def inventory(rows, field_fn):
    by_lang = defaultdict(lambda: {"rows": 0, "punct_rows": 0, "stress_rows": 0,
                                   "length_rows": 0, "tone_rows": 0,
                                   "chars": Counter(), "punct_chars_seen": Counter()})
    tot = by_lang["__all__"]
    for row in rows:
        text = field_fn(row)
        if not isinstance(text, str):
            continue
        lang = str(row.get("language") or "?")
        for dst in (by_lang[lang], tot):
            dst["rows"] += 1
            dst["punct_rows"] += int(any(c in PUNCT for c in text))
            dst["stress_rows"] += int(any(c in STRESS for c in text))
            dst["length_rows"] += int(any(c in LENGTH for c in text))
            dst["tone_rows"] += int(any(c in TONE for c in text))
            for c in text:
                if c in TRACK:
                    dst["chars"][c] += 1
                if c in PUNCT:
                    dst["punct_chars_seen"][c] += 1
    out = {}
    for lang, d in sorted(by_lang.items()):
        out[lang] = {"rows": d["rows"], "punct_rows": d["punct_rows"],
                     "stress_rows": d["stress_rows"], "length_rows": d["length_rows"],
                     "tone_rows": d["tone_rows"], "chars": dict(sorted(d["chars"].items())),
                     "punct_chars_seen": {f"U+{ord(k):04X} {k}": v for k, v in sorted(d["punct_chars_seen"].items(), key=lambda kv: -kv[1])}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("specs", nargs="+", help="label=path.jsonl")
    a = ap.parse_args()
    result = {}
    for spec in a.specs:
        label, _, path = spec.partition("=")
        p = Path(path)
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        result[label] = {
            "path": str(p), "rows_total": len(rows),
            "keys_sample": sorted(rows[0].keys()) if rows else [],
            "ipa_target": inventory(rows, lambda r: r.get("ipa")),
            "ipa_full": inventory(rows, lambda r: (r.get("split") or {}).get("ipa_full") if isinstance(r.get("split"), dict) else None),
            "historical_ipa": inventory(rows, lambda r: r.get("historical_ipa")),
            "mit_ipa": inventory(rows, lambda r: r.get("mit_ipa")),
            "mit_full_ipa": inventory(rows, lambda r: r.get("mit_full_ipa")),
        }
        print(label, len(rows))
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
