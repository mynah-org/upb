#!/usr/bin/env python3
"""Build the EXP contrast panel manifest (SUPERVISED_TRACK §49; cxreview §5).

Selection, exactly as audited in reviews/20261218_cxreview/REPORT.md §5
(sens_cx.py `poolsubset` on the v3a train DE pool):
  source rows whose path contains "mls_dev/audio/", de-duplicated by
  de__<base> (first occurrence in file order wins); reader = first
  underscore field of the base name must be one of REPORT.json's
  eval_readers; filename must not be in eval100 (eval_manifest.jsonl)
  or dev21 (dev.jsonl); duration within [--dur-min, --dur-max]
  (default the eval protocol window 2-14 s, inclusive).

Output rows use the de_dose eval-manifest schema and key order
(filename, audio, ipa, language, duration, speaker, split,
prompt_audio, prompt_policy). Prompts mirror eval100's measured rule:
the first same-speaker row in manifest order other than the row itself
(verified 100/100 on eval100), policy explicit_independent.

Writes the manifest and a JSON receipt (source hashes, stage counts,
an independent recount from the written file, overlaps, prompt stats).
Refuses to overwrite either output. Fail-closed on non-.flac mls_dev
paths, a source-hash mismatch vs REPORT.json, a lone-speaker row, or a
prompt sharing the target text.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="v3a train_ipa.jsonl")
    ap.add_argument("--report", required=True, help="de_dose REPORT.json")
    ap.add_argument("--exclude", action="append", required=True,
                    help="eval100/dev21 manifest to exclude by filename (repeatable)")
    ap.add_argument("--stit-src", required=True, help="STIT src dir (expected_phones)")
    ap.add_argument("--out", required=True, help="output manifest .jsonl (must not exist)")
    ap.add_argument("--receipt", required=True, help="output receipt .json (must not exist)")
    ap.add_argument("--dur-min", type=float, default=2.0)
    ap.add_argument("--dur-max", type=float, default=14.0)
    a = ap.parse_args()

    for p in (a.out, a.receipt):
        if Path(p).exists():
            print(f"refusing to overwrite existing {p}", file=sys.stderr)
            return 2

    sys.path.insert(0, a.stit_src)
    from stit.ctc_tail import expected_phones  # noqa: E402
    import stit.ctc_tail as _ctc_mod

    def count_ipa(text: str):
        n_c = n_x = 0
        variants = collections.Counter()
        for w in str(text).split():
            for seg0 in expected_phones(w):
                seg = unicodedata.normalize("NFC", str(seg0))
                if seg == "ç":
                    n_c += 1
                elif seg == "x":
                    n_x += 1
                else:
                    b = unicodedata.normalize("NFD", seg.replace("ː", "").replace("ˑ", ""))[0] if seg else ""
                    if b in ("ç", "x"):
                        variants[seg] += 1
        return n_c, n_x, variants

    report = json.load(open(a.report, encoding="utf-8"))
    eval_readers = {str(x) for x in report.get("eval_readers", [])}
    excl_by_file, excl_all = {}, set()
    for path in a.exclude:
        names = set()
        for line in open(path, encoding="utf-8"):
            if line.strip():
                names.add(str(json.loads(line).get("filename", "")))
        excl_by_file[path] = names
        excl_all |= names

    stats = collections.Counter()
    nonflac_samples: list[str] = []
    kept_rows: list[dict] = []
    kept_variants: collections.Counter = collections.Counter()
    dur_variants: collections.Counter = collections.Counter()
    src_hash = hashlib.sha256()
    seen: set[str] = set()
    with open(a.source, "rb") as fh:
        for raw in fh:
            src_hash.update(raw)
            if not raw.strip():
                continue
            stats["source_lines"] += 1
            r = json.loads(raw.decode("utf-8"))
            p = str(r.get("path", ""))
            if "mls_dev/audio/" not in p:
                stats["not_mls_dev"] += 1
                continue
            stats["mls_dev_rows"] += 1
            if not p.endswith(".flac"):
                stats["mls_dev_nonflac"] += 1
                if len(nonflac_samples) < 5:
                    nonflac_samples.append(p)
                continue
            base = Path(p).name[:-5]
            fn = f"de__{base}"
            if fn in seen:
                stats["dup_filename_skipped"] += 1
                continue
            seen.add(fn)
            reader = base.split("_")[0]
            if reader not in eval_readers:
                stats["other_reader_files"] += 1
                continue
            if fn in excl_all:
                stats["eval_reader_excluded_files"] += 1
                continue
            dur = float(r.get("duration", 0) or 0)
            text = str(r.get("transcript", ""))
            if not text.strip():
                stats["kept_empty_ipa"] += 1
            c, x, var = count_ipa(text)
            stats["kept_files"] += 1
            stats["kept_c"] += c
            stats["kept_x"] += x
            kept_variants.update(var)
            if a.dur_min <= dur <= a.dur_max:
                stats["kept_dur_ok_files"] += 1
                stats["kept_dur_ok_c"] += c
                stats["kept_dur_ok_x"] += x
                dur_variants.update(var)
                kept_rows.append({
                    "filename": fn, "audio": p, "ipa": text, "language": "de",
                    "duration": dur, "speaker": f"de-{reader}", "split": "eval",
                })

    source_sha256 = src_hash.hexdigest()
    reported_sha = str(report.get("source_sha256", ""))
    if source_sha256 != reported_sha:
        print(f"SOURCE HASH MISMATCH: built {source_sha256} != REPORT.json {reported_sha}",
              file=sys.stderr)
        return 4
    if stats["mls_dev_nonflac"]:
        print(f"FAIL CLOSED: {stats['mls_dev_nonflac']} mls_dev paths do not end .flac: "
              f"{nonflac_samples}", file=sys.stderr)
        return 3

    # Prompts: first same-speaker row in manifest order other than self
    # (the rule measured 100/100 on eval100). Fail closed on lone speakers.
    by_spk: dict[str, list[int]] = collections.defaultdict(list)
    for i, row in enumerate(kept_rows):
        by_spk[row["speaker"]].append(i)
    lone = sorted(s for s, idx in by_spk.items() if len(idx) < 2)
    if lone:
        print(f"FAIL CLOSED: speakers with a single EXP row (no prompt mate): {lone}",
              file=sys.stderr)
        return 5
    prompt_text_clashes = 0
    for i, row in enumerate(kept_rows):
        j = next(k for k in by_spk[row["speaker"]] if k != i)
        if kept_rows[j]["ipa"].strip() == row["ipa"].strip():
            prompt_text_clashes += 1
        row["prompt_audio"] = kept_rows[j]["audio"]
        row["prompt_policy"] = "explicit_independent"
    if prompt_text_clashes:
        print(f"FAIL CLOSED: {prompt_text_clashes} prompts share the target text",
              file=sys.stderr)
        return 6

    with open(a.out, "w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Independent recount from the written file.
    reread = [json.loads(x) for x in open(a.out, encoding="utf-8") if x.strip()]
    rc_c = rc_x = 0
    rc_variants: collections.Counter = collections.Counter()
    for row in reread:
        c, x, var = count_ipa(row["ipa"])
        rc_c += c
        rc_x += x
        rc_variants.update(var)
    audios = {r["audio"] for r in reread}
    audio_spk = {r["audio"]: r["speaker"] for r in reread}
    prompts = collections.Counter(r["prompt_audio"] for r in reread)
    checks = {
        "rows_eq_build": len(reread) == len(kept_rows),
        "c_eq_build": rc_c == stats["kept_dur_ok_c"],
        "x_eq_build": rc_x == stats["kept_dur_ok_x"],
        "filenames_unique": len({r["filename"] for r in reread}) == len(reread),
        "durations_in_window": all(a.dur_min <= float(r["duration"]) <= a.dur_max for r in reread),
        "disjoint_from_exclusions": not ({r["filename"] for r in reread} & excl_all),
        "prompts_in_panel": all(r["prompt_audio"] in audios for r in reread),
        "prompts_same_speaker": all(audio_spk.get(r["prompt_audio"]) == r["speaker"] for r in reread),
        "prompts_not_self": all(r["prompt_audio"] != r["audio"] for r in reread),
        "prompt_policy_all_explicit": all(r["prompt_policy"] == "explicit_independent" for r in reread),
    }
    if not all(checks.values()):
        print(f"FAIL CLOSED: recount checks failed: {checks}", file=sys.stderr)
        return 7

    per_spk = collections.Counter(r["speaker"] for r in reread)
    receipt = {
        "schema": "upb-exp-panel-receipt/1",
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_rule": (
            "v3a train_ipa rows with path containing 'mls_dev/audio/', dedup by "
            "de__<base> first-in-file-order; reader in REPORT.json eval_readers; "
            "filename not in eval100+dev21; 2.0<=duration<=14.0 s; source order kept"
        ),
        "prompt_rule": "first same-speaker row in manifest order other than self; prompt_policy=explicit_independent",
        "builder": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))},
        "stit": {"src": a.stit_src, "ctc_tail_sha256": sha256_file(Path(_ctc_mod.__file__))},
        "sources": {
            a.source: {"sha256": source_sha256, "matches_report_json": reported_sha == source_sha256},
            a.report: {"sha256": sha256_file(Path(a.report))},
            **{p: {"sha256": sha256_file(Path(p)), "rows": len(n)} for p, n in excl_by_file.items()},
        },
        "stage_counts": dict(stats),
        "length_variants_kept": dict(kept_variants),
        "length_variants_dur_ok": dict(dur_variants),
        "output": {
            "path": a.out,
            "sha256": sha256_file(Path(a.out)),
            "rows": len(reread),
            "speakers_n": len(per_spk),
            "speakers_per_row_counts": dict(sorted(per_spk.items())),
            "duration_min_s": min(float(r["duration"]) for r in reread),
            "duration_max_s": max(float(r["duration"]) for r in reread),
            "c_tokens_ipa_recount": rc_c,
            "x_tokens_ipa_recount": rc_x,
            "length_variants": dict(rc_variants),
            "prompts_distinct": len(prompts),
            "prompts_max_reuse": max(prompts.values()) if prompts else 0,
            "checks": checks,
        },
    }
    with open(a.receipt, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(json.dumps({
        "status": "COMPLETE", "rows": len(reread), "speakers": len(per_spk),
        "c_tokens": rc_c, "x_tokens": rc_x,
        "kept_files_no_dur_filter": stats["kept_files"],
        "kept_c_no_dur_filter": stats["kept_c"], "kept_x_no_dur_filter": stats["kept_x"],
        "source_sha256": source_sha256, "out_sha256": receipt["output"]["sha256"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
