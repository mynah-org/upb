#!/usr/bin/env python3
"""Listening-gallery coverage audit + missing-generations manifest.

Reads a built gallery pack's ``manifest.json`` (schema
``upb-listening-gallery/1``, produced by ``listening_gallery.py``) and
audits expected-vs-present coverage over the 12 anchor languages
(AR CS DE EN ES FR HI IT PT + SW XH YO): per-language row/demo counts,
prompt/reference/generated presence, licence and route blockers, and
per-row actions (``reusable`` / ``missing_reference`` /
``missing_prompt`` / ``new_generation_needed`` / ``compute_metrics`` /
``licence_blocker`` / ``route_blocker`` …). The JSON output is the
missing-generations manifest handed to a worker (LAN): rows marked
``reusable`` need no generation, rows needing audio or metrics are
listed with the exact gap. A language with no rows is ``absent`` —
never ``validated``: genealogy (membership in an anchor set) is not
evidence, and this tool emits no validated-language claim at all.

    python3 experiments/prosody/gallery_coverage.py \
        --manifest ~/Downloads/UPB_listening_latest/manifest.json \
        --out coverage.json [--md coverage.md]

Pure stdlib + the canonical licence allowlist from
``listening_gallery``. No audio decoding, no model, no network.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.prosody.listening_gallery import licence_redistributable  # noqa: E402

SCHEMA_COVERAGE = "upb-listening-gallery-coverage/1"

EXPECTED_LANGS = ("ar", "cs", "de", "en", "es", "fr", "hi", "it", "pt",
                  "sw", "xh", "yo")
LANG_NAMES = {
    "ar": "Arabic", "cs": "Czech", "de": "German", "en": "English",
    "es": "Spanish", "fr": "French", "hi": "Hindi", "it": "Italian",
    "pt": "Portuguese", "sw": "Swahili", "xh": "Xhosa", "yo": "Yoruba",
}


def _player_present(row: dict[str, Any], role: str, pack_dir: Path | None) -> tuple[bool, str | None]:
    """(present, problem): player recorded in manifest and, when a pack
    dir is given, the file actually on disk."""
    audio = ((row.get(role) or {}).get("audio")) or {}
    player = audio.get("player")
    if not player:
        return False, "no_player_in_manifest"
    if pack_dir is not None and not (pack_dir / str(player)).is_file():
        return False, f"player_file_missing:{player}"
    return True, None


def _row_actions(row: dict[str, Any], pack_dir: Path | None) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []

    def add(need: str, detail: str) -> None:
        actions.append({"row_id": row.get("id"), "need": need, "detail": detail})

    present: dict[str, bool] = {}
    for role, need in (("prompt", "missing_prompt"),
                       ("reference", "missing_reference"),
                       ("generated", "new_generation_needed")):
        ok, problem = _player_present(row, role, pack_dir)
        present[role] = ok
        if not ok:
            add(need, f"{role}: {problem}")
    licence = str((row.get("reference_source") or {}).get("license") or "")
    lic_ok, lic_reason = licence_redistributable(licence)
    if present["reference"] and not lic_ok:
        add("licence_blocker", f"reference licence {licence!r}: {lic_reason}")
    route_status = row.get("ipa_route_status")
    if route_status and str(route_status).upper() not in ("CLEAN", "OK", "PASS"):
        add("route_blocker", f"ipa_route_status={route_status!r} (not CLEAN)")
    elif not row.get("frontend_id") and not row.get("ipa_route"):
        add("route_not_recorded", "frontend_id and ipa_route both absent in manifest row")
    if not (row.get("text") or row.get("target_text")):
        add("missing_text", "no target/requested text recorded (IPA only)")
    if not row.get("used_ipa"):
        add("missing_ipa", "no used (sent) IPA recorded")
    if not row.get("recognised_ipa") and not row.get("asr_transcript") \
            and row.get("recognised_per") is None:
        add("compute_metrics", "no recogniser record (recognised IPA/PER/ASR) — "
                               "ASR/PER pass needed; listening pack itself is complete")
    fully = present["prompt"] and present["reference"] and present["generated"] \
        and lic_ok and bool(row.get("used_ipa")) \
        and (bool(row.get("text") or row.get("target_text")))
    if fully:
        add("reusable", "prompt + reference + generated players, sent IPA and "
                        "redistributable licence/off-pack record present; no new generation needed")
    return actions


def audit(manifest_doc: dict[str, Any], pack_dir: Path | None = None) -> dict[str, Any]:
    """Expected-vs-present audit over EXPECTED_LANGS from one pack manifest."""
    rows = manifest_doc.get("rows") or []
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_lang[str(r.get("language"))].append(r)
    languages: dict[str, Any] = {}
    all_actions: list[dict[str, Any]] = []
    for lang in EXPECTED_LANGS:
        lrows = by_lang.get(lang, [])
        counts = {role: 0 for role in ("prompt", "reference", "generated")}
        blockers: list[str] = []
        lang_actions: list[dict[str, Any]] = []
        if not lrows:
            blockers.append("no_rows_in_manifest")
            lang_actions.append({
                "row_id": None, "need": "new_generation_needed",
                "detail": ("no rows for this language in the pack: requires "
                           "licence-clean pool selection + worker generation "
                           "before any listening row can exist")})
        for r in lrows:
            for role in counts:
                ok, _ = _player_present(r, role, pack_dir)
                counts[role] += int(ok)
            for a in _row_actions(r, pack_dir):
                lang_actions.append(a)
                if a["need"] in ("licence_blocker", "route_blocker") \
                        and a["need"] not in blockers:
                    blockers.append(a["need"])
        demos = len({str(r.get("demo_group") or r.get("id")) for r in lrows})
        languages[lang] = {
            "name": LANG_NAMES.get(lang, lang),
            "status": "present" if lrows else "absent",
            "rows": len(lrows),
            "demos": demos,
            "players_present": counts,
            "players_missing": {k: len(lrows) - v for k, v in counts.items()},
            "blockers": blockers,
            "actions": lang_actions,
        }
        all_actions.extend({**a, "language": lang} for a in lang_actions)
    needs = Counter(a["need"] for a in all_actions)
    summary = {
        "languages_expected": len(EXPECTED_LANGS),
        "languages_present": sorted(l for l in EXPECTED_LANGS if languages[l]["rows"]),
        "languages_absent": sorted(l for l in EXPECTED_LANGS if not languages[l]["rows"]),
        "rows_total": len(rows),
        "reusable_rows": needs.get("reusable", 0),
        "rows_needing_generation": len({
            a["row_id"] for a in all_actions
            if a["need"] in ("new_generation_needed", "missing_prompt",
                             "missing_reference") and a["row_id"]}),
        "action_counts": dict(sorted(needs.items())),
    }
    return {
        "schema": SCHEMA_COVERAGE,
        "source": {
            "manifest_rows": len(rows),
            "identity_name": (manifest_doc.get("identity") or {}).get("name"),
            "pack_dir_checked": str(pack_dir) if pack_dir else None,
        },
        "claims_validated_language": False,
        "note": ("Presence in a gallery pack is not validation of a language. "
                 "Absent languages need pool selection + generation; no status "
                 "in this manifest asserts capability for any language."),
        "expected_languages": list(EXPECTED_LANGS),
        "languages": languages,
        "actions": all_actions,
        "summary": summary,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = ["# Listening-gallery coverage audit", "",
             f"Source rows: {report['source']['manifest_rows']} · "
             f"languages present: {', '.join(report['summary']['languages_present']) or '—'} · "
             f"absent: {', '.join(report['summary']['languages_absent']) or '—'}", "",
             "| lang | rows | demos | prompt | reference | generated | blockers |",
             "|---|---|---|---|---|---|---|"]
    for lang in EXPECTED_LANGS:
        info = report["languages"][lang]
        p = info["players_present"]
        lines.append(f"| {lang} ({info['name']}) | {info['rows']} | {info['demos']} "
                     f"| {p['prompt']} | {p['reference']} | {p['generated']} "
                     f"| {', '.join(info['blockers']) or '—'} |")
    lines += ["", "Presence is not validation. Per-row actions are in the JSON manifest.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True,
                    help="gallery pack manifest.json (upb-listening-gallery/1)")
    ap.add_argument("--pack-dir", type=Path, default=None,
                    help="pack dir for on-disk player checks (default: manifest's directory)")
    ap.add_argument("--out", type=Path, required=True, help="coverage / missing-generations JSON output")
    ap.add_argument("--md", type=Path, default=None, help="optional Markdown summary output")
    args = ap.parse_args(argv)
    doc = json.loads(args.manifest.read_text(encoding="utf-8"))
    pack_dir = (args.pack_dir or args.manifest.parent).resolve()
    if not (pack_dir / "audio").is_dir() and (pack_dir / "manifest.json").is_file():
        pass  # manifest-only audit still works; file checks will report missing
    report = audit(doc, pack_dir=pack_dir if pack_dir.is_dir() else None)
    report["source"]["manifest"] = str(args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    if args.md:
        args.md.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "out": str(args.out),
                      "summary": report["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
