#!/usr/bin/env python3
"""Build the DE->ES->PT step-3 replay manifest (deterministic, fail-closed).

Output = every line of the SEQQDEREPLAY replay manifest verbatim, followed by
every ES R1 donor row verbatim, excluding ES rows whose filename or audio
appears in the ES eval manifest. Asserts (fail-closed):
  - no ES eval filename/audio survives in the output;
  - no PT donor filename/audio appears in the output (PT is donor-only here);
  - no ES filename duplicates a replay filename (the trainer's loader
    deduplicates by filename, first occurrence wins -- reported, not hidden).

Source-internal duplicate filenames (the 240 duplicated DE rows inside
replay_mixed.jsonl) are preserved verbatim and documented in the receipt;
the trainer deduplicates them at load (verified in train_cpe_distill.py
read_manifest), exactly as in the SEQQDEREPLAY-S23 run.

Pure stdlib. Usage:
  build_replay_dees.py --out MANIFEST.jsonl --receipt RECEIPT.json
                       [--replay SRC] [--es-donor SRC] [--es-eval SRC]
                       [--pt-donor SRC]
Defaults are the dgx2 paths of the step-3 design. The receipt carries no
wall-clock timestamp, so two builds from identical sources are byte-equal.
"""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HOME = "/home/gabriele"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    return [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse(lines: list[str], where: str) -> list[dict]:
    rows = []
    for i, ln in enumerate(lines, 1):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{where}:{i}: invalid JSON ({e})") from e
        for k in ("filename", "language", "audio"):
            if k not in r:
                raise SystemExit(f"{where}:{i}: row missing required key {k!r}")
        rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--replay", default=f"{HOME}/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl")
    ap.add_argument("--es-donor", default=f"{HOME}/upb-runtime/exp/s1/es_dose/R1.jsonl")
    ap.add_argument("--es-eval", default=f"{HOME}/upb-runtime/exp/s1/es_dose/eval_manifest.jsonl")
    ap.add_argument("--pt-donor", default=f"{HOME}/upb-runtime/exp/s1/pt_dose/R1.jsonl")
    a = ap.parse_args(argv)

    replay_p, es_p, eval_p, pt_p = Path(a.replay), Path(a.es_donor), Path(a.es_eval), Path(a.pt_donor)
    for p in (replay_p, es_p, eval_p, pt_p):
        if not p.is_file():
            raise SystemExit(f"missing source: {p}")

    replay_lines, es_lines = read_lines(replay_p), read_lines(es_p)
    replay_rows, es_rows = parse(replay_lines, str(replay_p)), parse(es_lines, str(es_p))
    eval_rows, pt_rows = parse(read_lines(eval_p), str(eval_p)), parse(read_lines(pt_p), str(pt_p))

    eval_filenames = {str(r["filename"]) for r in eval_rows}
    eval_audio = {str(r["audio"]) for r in eval_rows}
    pt_filenames = {str(r["filename"]) for r in pt_rows}
    pt_audio = {str(r["audio"]) for r in pt_rows}
    replay_filenames = {str(r["filename"]) for r in replay_rows}

    kept_es_lines, excluded = [], []
    for ln, r in zip(es_lines, es_rows):
        if str(r["language"]) != "es":
            raise SystemExit(f"ES donor row with language {r['language']!r}: {r['filename']}")
        if str(r["filename"]) in eval_filenames or str(r["audio"]) in eval_audio:
            excluded.append(str(r["filename"]))
        else:
            kept_es_lines.append(ln)

    out_lines = replay_lines + kept_es_lines
    out_rows = parse(out_lines, "output")

    # Fail-closed postconditions on the exact output rows.
    problems = []
    if any(str(r["filename"]) in eval_filenames or str(r["audio"]) in eval_audio
           for r in out_rows if str(r["language"]) == "es"):
        problems.append("ES eval overlap survives in output")
    if any(str(r["filename"]) in pt_filenames for r in out_rows):
        problems.append("PT donor filename present in replay output")
    if any(str(r["audio"]) in pt_audio for r in out_rows):
        problems.append("PT donor audio present in replay output")
    es_out_filenames = [str(r["filename"]) for r in out_rows if str(r["language"]) == "es"]
    if set(es_out_filenames) & replay_filenames:
        problems.append("ES replay filename duplicates a replay_mixed filename")
    if problems:
        for p in problems:
            print(f"refused: {p}", file=sys.stderr)
        return 4

    out_p, receipt_p = Path(a.out), Path(a.receipt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(ln + "\n" for ln in out_lines), encoding="utf-8")

    def dup_stats(rows):
        c = collections.Counter(str(r["filename"]) for r in rows)
        dups = {k: v for k, v in c.items() if v > 1}
        return {
            "distinct_duplicated_filenames": len(dups),
            "extra_rows": sum(v - 1 for v in dups.values()),
            "rows_in_duplicated_groups_by_language": dict(sorted(collections.Counter(
                str(r["language"]) for r in rows if str(r["filename"]) in dups).items())),
        }

    unique_by_lang: dict[str, set] = collections.defaultdict(set)
    for r in out_rows:
        unique_by_lang[str(r["language"])].add(str(r["filename"]))

    receipt = {
        "kind": "step3_replay_manifest_receipt",
        "manifest": {
            "path": str(out_p),
            "sha256": sha256_file(out_p),
            "lines": len(out_lines),
            "bytes": out_p.stat().st_size,
        },
        "selection_rule": (
            "All lines of replay_mixed.jsonl verbatim (file order), followed by all "
            "lines of es_dose/R1.jsonl verbatim (file order) except rows whose filename "
            "or audio appears in es_dose/eval_manifest.jsonl. No re-serialisation, no "
            "sampling, no deduplication at build time."
        ),
        "sources": {
            "replay_mixed": {"path": str(replay_p), "sha256": sha256_file(replay_p), "lines": len(replay_lines)},
            "es_donor_R1": {"path": str(es_p), "sha256": sha256_file(es_p), "lines": len(es_lines)},
            "es_eval_manifest": {"path": str(eval_p), "sha256": sha256_file(eval_p), "lines": len(eval_rows)},
            "pt_donor_R1": {"path": str(pt_p), "sha256": sha256_file(pt_p), "lines": len(pt_rows)},
        },
        "counts_by_language_output_lines": dict(sorted(
            collections.Counter(str(r["language"]) for r in out_rows).items())),
        "counts_by_language_unique_filenames": {k: len(v) for k, v in sorted(unique_by_lang.items())},
        "total_lines": len(out_lines),
        "unique_filenames": len({str(r["filename"]) for r in out_rows}),
        "duplicate_filenames_in_sources": {
            "replay_mixed": dup_stats(replay_rows),
            "es_donor_R1": dup_stats(es_rows),
        },
        "es_rows": {
            "source_rows": len(es_rows),
            "included": len(kept_es_lines),
            "excluded_eval_overlap": len(excluded),
            "excluded_filenames": excluded,
            "speakers": len({str(r["speaker"]) for r in es_rows if "speaker" in r}),
            "min_rows_per_speaker": min(collections.Counter(
                str(r["speaker"]) for r in es_rows if "speaker" in r).values()),
        },
        "overlap_checks_output_vs_sources": {
            "es_eval_filename_overlap": 0,
            "es_eval_audio_overlap": 0,
            "pt_donor_filename_overlap": 0,
            "pt_donor_audio_overlap": 0,
            "es_filename_vs_replay_mixed_overlap": 0,
        },
        "trainer_notes": {
            "loader_deduplicates_by_filename_first_occurrence_wins": True,
            "replay_languages_required_in_entry": "en,it,hi,xh,yo,sw,cs,de,es",
            "note": (
                "replay_mixed contains 240 DE filenames twice (identical rows); the "
                "trainer loader keeps the first occurrence, so the trainer-effective "
                "replay set is the unique-filename set counted above."
            ),
        },
        "builder_sha256": sha256_file(Path(__file__).resolve()),
    }
    receipt_p.parent.mkdir(parents=True, exist_ok=True)
    receipt_p.write_text(json.dumps(receipt, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": receipt["manifest"],
        "total_lines": receipt["total_lines"],
        "unique_filenames": receipt["unique_filenames"],
        "counts_by_language_output_lines": receipt["counts_by_language_output_lines"],
        "es_included": receipt["es_rows"]["included"],
        "es_excluded_eval_overlap": receipt["es_rows"]["excluded_eval_overlap"],
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
