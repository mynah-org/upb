#!/usr/bin/env python3
"""Build PROP10P: prompt-aware 10% proportional replay pool (CPU-only, stdlib).

Purpose: SEQPROP10's 258-row sha256(filename)-within-language pool lost 31
rows at trainer admission (replay seed 13 prompt assignment), so the
*effective* de dose was 26 rows, not the designed 48
(reviews/20261218_covprop/REPORT.md §B1). PROP10P targets the PROP10 design
counts as EFFECTIVE counts.

Trainer prompt-assignment rule being simulated (read precisely):
- upbn/acquire3.py:513-524 builds replay_raw = trainer-filtered manifest rows
  (--replay-languages en,it,hi,xh,yo,sw,cs,de), then the --max-replay-rows
  cap (3000 in the SEQPROP10 entry; pool sizes here are far below it, so the
  cap is a no-op and is NOT simulated beyond recording this).
- upbn/acquire3.py:531: replay_raw, d3 = assign_independent_prompts(
  replay_raw, replay_raw, a.seed + 2)  -> seed 13 for train seed 11.
- runtime/cpe/bin/train_cpe_distill.py:120-138 assign_independent_prompts:
  pool grouped by (str(language), str(speaker)); a row is KEPT if
  (a) r.get("self_prompt") and r.get("prompt_audio") are both truthy
      (self-prompt rows are exempt: no same-speaker mate needed; its own
      prompt_audio is used), or
  (b) at least one other pool row shares (language, speaker) with a
      different filename (mates sorted by filename; the pick is
      mates[Random(f"{seed}:{filename}").randrange(len(mates))]).
  Otherwise the row is dropped (dropped_prompt).
- read_manifest (train_cpe_distill.py:100-117) deduplicates by filename,
  first occurrence. The builder mirrors that for source and validation pools.
- cache_audio_rows (train_cpe_distill.py:162-179) can additionally drop rows
  whose ACTUAL audio duration (soundfile info) exceeds --max-seconds
  (default 20.0, acquire3.py:153). That stage is NOT part of the prompt
  simulation; the builder records the manifest 'duration' field of selected
  rows (fail-closed if > 20.0) and the report treats actual-duration as a
  separately audited / NOT-verified item. For PROP25/PROP10 this extra stage
  dropped zero rows: the trainer configs' replay_rows equal
  pool_rows - dropped_prompt exactly (629 = 647-18; 227 = 258-31).

Simulation validation (fail-closed, built in): before building, the builder
simulates the assignment on the PROP25 and PROP10 pool manifests and asserts
the trainer-config effective counts (reviews/20261218_covprop REPORT §A1/§B1,
from train/config.json of SEQPROP25R-S11 / SEQPROP10-S11):
  PROP25: pool 647 -> effective 629, dropped_prompt 18 (de 121->111, it 94->86)
  PROP10: pool 258 -> effective 227, dropped_prompt 31 (de 48->26, it 37->28)

Selection (deterministic): source rows deduplicated by filename (first
occurrence, as the PROP10 builder). Per language, rows are ordered by
ascending sha256(filename) exactly as the PROP10 builder ordered them, and
the pool takes the smallest such PREFIX whose simulated effective count
reaches the per-language target (= PROP10 design count). The builder asserts
the effective count at that prefix equals the target exactly (fail closed on
overshoot: effective count can jump by 2 when the added row is the second
row of a speaker). Extending the prefix beyond the PROP10 size is what
"adds same-speaker mates as needed": rows of the same speaker later in sha
order enter the pool and rescue earlier singleton primaries. The resulting
pool is a superset of PROP10 per language (asserted). Output rows are the
original source JSON objects re-dumped with json.dumps(..., ensure_ascii=
False), sorted globally by sha256(filename), one per line + trailing newline
(PROP10 builder formatting). Receipt is deterministic (no timestamps, output
recorded by basename), so two builds produce byte-identical outputs.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

# Trainer-config effective counts to reproduce (fail-closed validation).
EXPECTED = {
    "prop25": {"pool_total": 647, "effective_total": 629, "dropped": 18,
               "effective_by_language": {"cs": 85, "de": 111, "en": 82, "hi": 71,
                                         "it": 86, "sw": 90, "xh": 18, "yo": 86}},
    "prop10": {"pool_total": 258, "effective_total": 227, "dropped": 31,
               "effective_by_language": {"cs": 34, "de": 26, "en": 33, "hi": 28,
                                         "it": 28, "sw": 36, "xh": 7, "yo": 35}},
}
REPLAY_SEED = 13  # train seed 11 + 2 (acquire3.py:531)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fn_sha(row: dict) -> str:
    fn = row.get("filename")
    if not fn:
        raise ValueError(f"row without filename: {str(row)[:120]!r}")
    return sha256_bytes(str(fn).encode("utf-8"))


def load_dedup(path: Path):
    """Mirror read_manifest: skip blank lines, dedup filename first occurrence."""
    rows, seen, blanks, dups = [], set(), 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            blanks += 1
            continue
        r = json.loads(line)
        fn = r.get("filename")
        if not fn:
            raise ValueError(f"{path}: row without filename")
        if fn in seen:
            dups += 1
            continue
        seen.add(fn)
        rows.append(r)
    return rows, {"blank_lines": blanks, "duplicate_filenames_dropped": dups}


def simulate_assign(rows: list[dict], seed: int = REPLAY_SEED):
    """Exact mirror of assign_independent_prompts(rows, rows, seed).

    Returns (kept_rows, dropped_rows). Kept rows carry the trainer's
    prompt_filename assignment; counts are what the builder uses.
    """
    by_spk: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    kept, dropped = [], []
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):
            kept.append({**r, "prompt_filename": r["filename"]})
            continue
        mates = sorted(
            (m for m in by_spk[(str(r["language"]), str(r["speaker"]))]
             if m["filename"] != r["filename"]),
            key=lambda m: m["filename"])
        if not mates:
            dropped.append(r)
            continue
        pick = mates[random.Random(f"{seed}:{r['filename']}").randrange(len(mates))]
        kept.append({**r, "prompt_audio": pick["audio"],
                     "prompt_filename": pick["filename"]})
    return kept, dropped


def validate_pool(name: str, path: Path, expected: dict) -> dict:
    rows, load_info = load_dedup(path)
    kept, dropped = simulate_assign(rows)
    eff_by = dict(sorted(collections.Counter(
        str(r["language"]) for r in kept).items()))
    pool_by = dict(sorted(collections.Counter(
        str(r["language"]) for r in rows).items()))
    rec = {
        "pool": name,
        "path": str(path),
        "sha256": sha256_file(path),
        "rows_after_dedup": len(rows),
        "load": load_info,
        "pool_by_language": pool_by,
        "simulated_effective_total": len(kept),
        "simulated_dropped_prompt": len(dropped),
        "simulated_effective_by_language": eff_by,
        "expected_effective_total": expected["effective_total"],
        "expected_dropped_prompt": expected["dropped"],
        "expected_effective_by_language": expected["effective_by_language"],
        "match": (len(rows) == expected["pool_total"]
                  and len(kept) == expected["effective_total"]
                  and len(dropped) == expected["dropped"]
                  and eff_by == expected["effective_by_language"]),
    }
    if not rec["match"]:
        raise SystemExit(f"FAIL CLOSED: simulation does not reproduce trainer "
                         f"config for {name}: {json.dumps(rec, sort_keys=True)}")
    return rec, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="prompt-aware PROP10P pool builder")
    ap.add_argument("--source", required=True)
    ap.add_argument("--prop10", required=True)
    ap.add_argument("--prop25", required=True)
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--receipt", required=True, help="receipt JSON path")
    ap.add_argument("--targets", required=True,
                    help="comma-separated lang=effective_count, e.g. cs=34,de=48")
    args = ap.parse_args(argv)

    targets = {}
    for part in args.targets.split(","):
        lang, _, val = part.partition("=")
        targets[lang.strip()] = int(val)
    if not targets or any(v <= 0 for v in targets.values()):
        ap.error("--targets must give positive counts")

    source_path, out_path = Path(args.source), Path(args.out)
    receipt_path = Path(args.receipt)

    # 1. Fail-closed simulation validation on the two reference pools.
    val25, prop25_rows = validate_pool("prop25", Path(args.prop25), EXPECTED["prop25"])
    val10, prop10_rows = validate_pool("prop10", Path(args.prop10), EXPECTED["prop10"])
    prop10_by_lang = dict(sorted(collections.Counter(
        str(r["language"]) for r in prop10_rows).items()))
    if dict(sorted(targets.items())) != prop10_by_lang:
        raise SystemExit(f"FAIL CLOSED: --targets {targets} != PROP10 design "
                         f"counts {prop10_by_lang}")

    # 2. Deduped source universe (PROP10 builder convention).
    source_rows, source_load = load_dedup(source_path)
    by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    for r in source_rows:
        if "speaker" not in r:
            raise SystemExit(f"FAIL CLOSED: source row without speaker: {r.get('filename')!r}")
        by_lang[str(r["language"])].append(r)
    missing = [fn for fn in (r["filename"] for r in prop10_rows)
               if fn not in {r["filename"] for r in source_rows}]
    if missing:
        raise SystemExit(f"FAIL CLOSED: {len(missing)} PROP10 rows absent from "
                         f"deduped source (e.g. {missing[:3]})")

    # 3. Per-language smallest sha-prefix with simulated effective == target.
    selected: list[dict] = []
    per_lang = {}
    prop10_fns_by_lang: dict[str, set[str]] = collections.defaultdict(set)
    for r in prop10_rows:
        prop10_fns_by_lang[str(r["language"])].add(r["filename"])
    for lang in sorted(targets):
        ordered = sorted(by_lang.get(lang, []), key=fn_sha)
        tgt = targets[lang]
        chosen_k, chosen_kept = None, None
        for k in range(1, len(ordered) + 1):
            kept, dropped = simulate_assign(ordered[:k])
            if len(kept) >= tgt:
                chosen_k, chosen_kept = k, kept
                if len(kept) != tgt:
                    raise SystemExit(
                        f"FAIL CLOSED: {lang}: effective count jumps over target "
                        f"at prefix {k}: {len(kept)} != {tgt} (no exact prefix)")
                break
        if chosen_k is None:
            raise SystemExit(f"FAIL CLOSED: {lang}: source exhausted at "
                             f"effective < target {tgt}")
        prefix = ordered[:chosen_k]
        kept_fns = {r["filename"] for r in chosen_kept}
        prefix_fns = {r["filename"] for r in prefix}
        dropped_in_pool = sorted(prefix_fns - kept_fns)
        overlap = prefix_fns & prop10_fns_by_lang[lang]
        if not prop10_fns_by_lang[lang] <= prefix_fns:
            raise SystemExit(f"FAIL CLOSED: {lang}: prefix is not a superset "
                             f"of PROP10 rows")
        durs = [r.get("duration") for r in prefix
                if isinstance(r.get("duration"), (int, float))
                and not isinstance(r.get("duration"), bool)]
        if any(d > 20.0 for d in durs):
            raise SystemExit(f"FAIL CLOSED: {lang}: selected row(s) with "
                             f"manifest duration > 20.0 s")
        per_lang[lang] = {
            "source_rows_deduped": len(ordered),
            "target_effective": tgt,
            "pool_rows_prefix": chosen_k,
            "simulated_effective": len(kept_fns),
            "dropped_in_pool": len(dropped_in_pool),
            "dropped_in_pool_filenames": dropped_in_pool,
            "prop10_pool_rows": len(prop10_fns_by_lang[lang]),
            "overlap_with_prop10_rows": len(overlap),
            "new_rows_vs_prop10": chosen_k - len(prop10_fns_by_lang[lang]),
            "max_manifest_duration_s": max(durs) if durs else None,
        }
        selected.extend(prefix)

    # 4. Final whole-pool simulation (must match per-language sums exactly).
    kept_all, dropped_all = simulate_assign(selected)
    eff_by_lang = dict(sorted(collections.Counter(
        str(r["language"]) for r in kept_all).items()))
    if eff_by_lang != dict(sorted(targets.items())):
        raise SystemExit(f"FAIL CLOSED: whole-pool simulation {eff_by_lang} "
                         f"!= targets {targets}")

    selected_sorted = sorted(selected, key=fn_sha)
    out_text = "\n".join(json.dumps(r, ensure_ascii=False)
                         for r in selected_sorted) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8")
    out_sha = sha256_bytes(out_text.encode("utf-8"))

    receipt = {
        "schema": "upb-prop10p-replay/1",
        "method": (
            "per-language smallest sha256(filename) prefix of the deduped "
            "source whose simulated assign_independent_prompts effective "
            "count (replay seed 13 = train seed 11 + 2) equals the PROP10 "
            "design count; prefix extension adds same-speaker rows that "
            "rescue singleton primaries; output sorted by sha256(filename)"),
        "trainer_rule": {
            "admission": "upbn/acquire3.py:513-524 (language filter; "
                         "--max-replay-rows 3000 cap is a no-op at these sizes)",
            "prompt_assignment": "upbn/acquire3.py:531 -> "
                                 "runtime/cpe/bin/train_cpe_distill.py:120-138",
            "self_prompt_exempt": "self_prompt and prompt_audio truthy -> kept "
                                  "unconditionally (train_cpe_distill.py:126)",
            "mate_rule": "non-self row kept iff another in-pool row shares "
                         "(language, speaker) with different filename "
                         "(train_cpe_distill.py:129-137)",
            "dedup": "read_manifest first-occurrence filename dedup "
                     "(train_cpe_distill.py:100-117)",
            "not_simulated": "cache_audio_rows actual-duration >20s drop "
                             "(train_cpe_distill.py:162-179; manifest duration "
                             "field checked <=20.0 instead)",
        },
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "simulation_validation": [val25, val10],
        "source": {"path": str(source_path), "sha256": sha256_file(source_path),
                   "rows_after_dedup": len(source_rows), "load": source_load},
        "targets_effective": dict(sorted(targets.items())),
        "output": {"basename": out_path.name, "sha256": out_sha,
                   "pool_rows": len(selected_sorted),
                   "effective_rows_simulated": len(kept_all),
                   "dropped_in_pool_simulated": len(dropped_all),
                   "pool_by_language": {lg: per_lang[lg]["pool_rows_prefix"]
                                        for lg in sorted(per_lang)},
                   "effective_by_language": eff_by_lang},
        "per_language": per_lang,
        "totals": {
            "target_effective": sum(targets.values()),
            "pool_rows": len(selected_sorted),
            "simulated_effective": len(kept_all),
            "simulated_dropped_in_pool": len(dropped_all),
            "prop10_pool_rows": len(prop10_rows),
            "overlap_with_prop10_rows": sum(
                per_lang[lg]["overlap_with_prop10_rows"] for lg in per_lang),
        },
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    print("counts pool", receipt["output"]["pool_by_language"],
          "total", len(selected_sorted))
    print("counts effective", eff_by_lang, "total", len(kept_all),
          "dropped_in_pool", len(dropped_all))
    print("sha256", out_sha)
    print("receipt", str(receipt_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
