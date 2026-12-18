#!/usr/bin/env python3
"""Build panel_pv8_94.jsonl: exactly the rows `run.sh preserve` selects from
panel_test8.jsonl (--per-language 12 --min-seconds 1.5 --max-seconds 14,
all languages). Selection replication verified against both existing
SEQSTEP3TRIM2 PV500 eval_manifest.jsonl files (ordered filename equality).
Pure stdlib; run on dgx via $STAGE/cpu.sh. Writes only under staging-multiseed/.
"""
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
PANEL = HOME / "fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
OUT = HOME / "upb-runtime/staging-multiseed/panel_pv8_94.jsonl"
EVAL_MANIFESTS = [HOME / f"upb-runtime/exp/nc1/SEQSTEP3TRIM2-{t}PV500-EMA/gen_pv/eval_manifest.jsonl"
                  for t in ("S11", "S23")]


def choose_rows(rows, languages, per_language, min_s, max_s):
    out = []
    by_lang = defaultdict(list)
    for r in rows:
        if languages and str(r["language"]) not in languages:
            continue
        d = r.get("duration")
        if d is not None and not (min_s <= float(d) <= max_s):
            continue
        by_lang[str(r["language"])].append(r)
    for lang in sorted(by_lang):
        ordered = sorted(by_lang[lang], key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
        out.extend(ordered[:per_language] if per_language else ordered)
    return out


def main():
    raw = [json.loads(x) for x in PANEL.read_text(encoding="utf-8").splitlines() if x.strip()]
    chosen = choose_rows(raw, set(), 12, 1.5, 14.0)
    assert hashlib.sha256(PANEL.read_bytes()).hexdigest() == \
        "c1d64f18d8aa467136f327792eed9003918a483620f54eb8af8b0e417e0f3711", "panel sha != run.sh preserve pin"
    for em in EVAL_MANIFESTS:
        got = [json.loads(x)["filename"] for x in em.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert got == [r["filename"] for r in chosen], f"replication mismatch vs {em}"
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
    valid = {"cs", "en", "it", "sw", "xh"}
    print(json.dumps({
        "panel_test8_sha256": hashlib.sha256(PANEL.read_bytes()).hexdigest(),
        "panel_pv8_94_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "n": len(chosen),
        "per_language": dict(sorted(Counter(r["language"] for r in chosen).items())),
        "valid_languages_n": sum(1 for r in chosen if r["language"] in valid),
        "valid_per_language": dict(sorted(Counter(r["language"] for r in chosen if r["language"] in valid).items())),
        "invalid_languages_n": sum(1 for r in chosen if r["language"] not in valid),
        "filenames_unique": len({r["filename"] for r in chosen}) == len(chosen),
        "eval_manifest_ordered_equality_both_arms": True,
    }, indent=1))


if __name__ == "__main__":
    main()
