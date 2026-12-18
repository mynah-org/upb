#!/usr/bin/env python3
"""Build TRIM17P: prompt-aware ~17% compressed trimmed step-3 replay pool.

Generalisation of reviews/20261218_prop10p/build_prop10p.py to the trimmed
step-3 source (staging-trim3/replay_dees_trim.jsonl, 3065 raw rows): for each
of the 9 replay languages, take the smallest sha256(filename)-ordered prefix
of the deduped source whose SIMULATED effective count (trainer replay prompt
assignment, seed train_seed+2 = 13) equals the 17% effective target
(cs58 de82 en56 hi48 it64 sw61 xh12 yo59 es41; total 481).

Trainer admission chain simulated exactly (fail-closed validation first):
  read_manifest dedup by filename, first occurrence
  (train_cpe_distill.py:100-117; raw 3065 -> deduped 2825, 240 duplicates)
  -> language filter to --replay-languages (upbn/train.py:111-112 filtered;
     en,it,hi,xh,yo,sw,cs,de,es in the SEQSTEP3TRIM2 entry)
  -> --max-replay-rows cap: sorted by sha256(filename)[:3000]
     (upbn/acquire3.py:509,523-524; a no-op here: 2825 < 3000, and the new
     pool is far below the cap)
  -> assign_independent_prompts(rows, rows, seed+2)
     (upbn/acquire3.py:531 -> train_cpe_distill.py:120-138; self-prompt rows
     exempt, others kept iff a same-(language,speaker) mate with a different
     filename is in the pool).
Validation asserts this chain on the full trimmed source reproduces the
SEQSTEP3TRIM2-S11 trainer config exactly (read from --validate-config):
replay_rows 2824, dropped_prompt[2] 1, replay_rows_by_language
{cs340 de484 en327 es241 hi284 it373 sw360 xh70 yo345}. Any mismatch exits
non-zero before any pool is written.

Not simulated: cache_audio_rows actual-duration >20 s drop
(train_cpe_distill.py:162-179, sf.info duration > --max-seconds 20.0). The
builder fails closed if a selected row's manifest duration exceeds 20.0 s;
actual file durations are audited separately (audit_trim17p.py). For the
validation pool the cache stage dropped 0 rows in SEQSTEP3TRIM2 (config
replay_rows 2824 = post-prompt simulated count), and every row kept in the
new subset was kept in that full run (self-exempt, or a mate in the subset
implies a mate in the full pool), so no cache drop is predicted.

Output: original source JSON objects re-dumped with json.dumps(...,
ensure_ascii=False), sorted globally by sha256(filename), one per line plus
trailing newline. Receipt is deterministic (no timestamps, output recorded
by basename), so two builds are byte-identical.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

EXPECTED_SOURCE_SHA256 = "b745ae4ed6b7ebb653f7a4ac83975e8993350db413d28fe553b46f7e160cbd2a"
EXPECTED_RAW_ROWS = 3065
EXPECTED_REPLAY_ROWS = 2824
EXPECTED_DROPPED_PROMPT_REPLAY = 1
EXPECTED_TRAIN_SEED = 11
EXPECTED_MAX_REPLAY_ROWS = 3000
EXPECTED_TOTAL_EFFECTIVE = 481


def fail(msg: str):
    raise SystemExit(f"FAIL CLOSED: {msg}")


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
        fail(f"row without filename: {str(row)[:120]!r}")
    return sha256_bytes(str(fn).encode("utf-8"))


def load_dedup(path: Path):
    """Mirror read_manifest: skip blank lines, dedup filename first occurrence.
    Returns (deduped_rows, raw_rows, load_info)."""
    rows, raw, seen, blanks, dups = [], [], set(), 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            blanks += 1
            continue
        r = json.loads(line)
        if not r.get("filename"):
            fail(f"{path}: row without filename")
        raw.append(r)
        if r["filename"] in seen:
            dups += 1
            continue
        seen.add(r["filename"])
        rows.append(r)
    return rows, raw, {"blank_lines": blanks,
                       "duplicate_filenames_dropped": dups,
                       "raw_rows": len(raw)}


def simulate_assign(rows: list[dict], seed: int):
    """Exact mirror of assign_independent_prompts(rows, rows, seed).
    Returns (kept_rows, dropped_rows); the trainer returns a dropped count,
    the lists here carry the same counts plus the filenames."""
    by_spk: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        if "speaker" not in r or "language" not in r:
            fail(f"row without speaker/language: {r.get('filename')!r}")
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


def trainer_chain(deduped_rows, replay_langs, max_replay_rows, seed):
    """read_manifest output -> filtered -> cap -> assign_independent_prompts.
    Returns (kept, dropped, stage_counts)."""
    filtered = [r for r in deduped_rows if str(r.get("language")) in replay_langs]
    stages = {"deduped_rows": len(deduped_rows),
              "filtered_rows": len(filtered),
              "filtered_out_rows": len(deduped_rows) - len(filtered)}
    if max_replay_rows:
        capped = sorted(filtered, key=fn_sha)[:max_replay_rows]
    else:
        capped = filtered
    stages["after_cap_rows"] = len(capped)
    stages["cap_applied"] = max_replay_rows > 0 and len(capped) < len(filtered)
    kept, dropped = simulate_assign(capped, seed)
    return kept, dropped, stages


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="prompt-aware TRIM17P pool builder")
    ap.add_argument("--source", required=True)
    ap.add_argument("--validate-config", required=True,
                    help="SEQSTEP3TRIM2-S11 train/config.json to reproduce")
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--receipt", required=True, help="receipt JSON path")
    ap.add_argument("--targets", required=True,
                    help="comma-separated lang=effective_count, e.g. cs=58,de=82")
    args = ap.parse_args(argv)

    targets = {}
    for part in args.targets.split(","):
        lang, _, val = part.partition("=")
        targets[lang.strip()] = int(val)
    if not targets or any(v <= 0 for v in targets.values()):
        ap.error("--targets must give positive counts")
    if sum(targets.values()) != EXPECTED_TOTAL_EFFECTIVE:
        fail(f"targets sum {sum(targets.values())} != {EXPECTED_TOTAL_EFFECTIVE}")

    source_path = Path(args.source)
    config_path = Path(args.validate_config)
    out_path, receipt_path = Path(args.out), Path(args.receipt)

    # 1. Source identity (full sha256, task-stated and config-recorded).
    source_sha = sha256_file(source_path)
    if source_sha != EXPECTED_SOURCE_SHA256:
        fail(f"source sha256 {source_sha} != {EXPECTED_SOURCE_SHA256}")

    # 2. Fail-closed simulation validation against STEP3TRIM2 config.
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("seed") != EXPECTED_TRAIN_SEED:
        fail(f"validate-config seed {cfg.get('seed')} != {EXPECTED_TRAIN_SEED}")
    if cfg.get("max_replay_rows") != EXPECTED_MAX_REPLAY_ROWS:
        fail(f"validate-config max_replay_rows {cfg.get('max_replay_rows')} "
             f"!= {EXPECTED_MAX_REPLAY_ROWS}")
    if cfg.get("replay_stratified"):
        fail("validate-config replay_stratified=true: cap chain not modelled")
    recorded = (cfg.get("manifests_sha256") or {}).get(cfg.get("replay_manifest", ""))
    if recorded != source_sha:
        fail(f"config manifests_sha256 for replay manifest {recorded!r} "
             f"!= source sha {source_sha}")
    replay_langs = {x.strip() for x in str(cfg["replay_languages"]).split(",")
                    if x.strip()}
    if set(targets) != replay_langs:
        fail(f"target languages {sorted(targets)} != config replay_languages "
             f"{sorted(replay_langs)}")
    replay_seed = int(cfg["seed"]) + 2

    source_rows, raw_rows, source_load = load_dedup(source_path)
    kept, dropped, stages = trainer_chain(
        source_rows, replay_langs, int(cfg["max_replay_rows"]), replay_seed)
    eff_by_lang = dict(sorted(collections.Counter(
        str(r["language"]) for r in kept).items()))
    expected_eff = dict(sorted(cfg["replay_rows_by_language"].items()))
    validation = {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config_replay_rows": cfg["replay_rows"],
        "config_dropped_prompt": cfg["dropped_prompt"],
        "config_replay_rows_by_language": expected_eff,
        "expected_replay_rows": EXPECTED_REPLAY_ROWS,
        "expected_dropped_prompt_replay": EXPECTED_DROPPED_PROMPT_REPLAY,
        "replay_seed": replay_seed,
        "chain_stages": stages,
        "simulated_effective_total": len(kept),
        "simulated_dropped_prompt_replay": len(dropped),
        "simulated_effective_by_language": eff_by_lang,
    }
    if source_load["raw_rows"] != EXPECTED_RAW_ROWS:
        fail(f"raw rows {source_load['raw_rows']} != {EXPECTED_RAW_ROWS}")
    if cfg["replay_rows"] != EXPECTED_REPLAY_ROWS:
        fail(f"validate-config replay_rows {cfg['replay_rows']} != "
             f"{EXPECTED_REPLAY_ROWS}")
    if list(cfg["dropped_prompt"])[2] != EXPECTED_DROPPED_PROMPT_REPLAY:
        fail(f"validate-config dropped_prompt[2] {cfg['dropped_prompt'][2]} "
             f"!= {EXPECTED_DROPPED_PROMPT_REPLAY}")
    if sum(expected_eff.values()) != EXPECTED_REPLAY_ROWS:
        fail("validate-config replay_rows_by_language does not sum to replay_rows")
    if not (len(kept) == EXPECTED_REPLAY_ROWS
            and len(dropped) == EXPECTED_DROPPED_PROMPT_REPLAY
            and eff_by_lang == expected_eff):
        fail(f"simulation does not reproduce STEP3TRIM2 config: "
             f"{json.dumps(validation, sort_keys=True)}")
    validation["match"] = True
    if stages.get("cap_applied"):
        fail(f"validation chain cap applied unexpectedly: {stages}")

    # 3. Per-language smallest sha-prefix with simulated effective == target.
    by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    for r in source_rows:
        by_lang[str(r["language"])].append(r)
    raw_by_lang = collections.Counter(str(r.get("language")) for r in raw_rows)

    selected: list[dict] = []
    per_lang = {}
    for lang in sorted(targets):
        lang_rows = by_lang.get(lang, [])
        groups: dict[str, int] = collections.Counter(str(r["speaker"]) for r in lang_rows)
        self_exempt = sum(1 for r in lang_rows
                          if r.get("self_prompt") and r.get("prompt_audio"))
        source_singletons = sum(
            1 for r in lang_rows
            if not (r.get("self_prompt") and r.get("prompt_audio"))
            and groups[str(r["speaker"])] == 1)
        ordered = sorted(lang_rows, key=fn_sha)
        tgt = targets[lang]
        chosen_k, chosen_kept = None, None
        prev_eff = 0
        for k in range(1, len(ordered) + 1):
            kept_k, _ = simulate_assign(ordered[:k], replay_seed)
            if len(kept_k) >= tgt:
                chosen_k, chosen_kept = k, kept_k
                if len(kept_k) != tgt:
                    fail(f"{lang}: effective count jumps over target at prefix "
                         f"{k}: {len(kept_k)} != {tgt} (prev {prev_eff}; "
                         f"no exact prefix)")
                break
            prev_eff = len(kept_k)
        if chosen_k is None:
            fail(f"{lang}: source exhausted at effective < target {tgt}")
        prefix = ordered[:chosen_k]
        kept_fns = {r["filename"] for r in chosen_kept}
        dropped_in_pool = sorted({r["filename"] for r in prefix} - kept_fns)
        durs = [r.get("duration") for r in prefix
                if isinstance(r.get("duration"), (int, float))
                and not isinstance(r.get("duration"), bool)]
        over = sorted(r["filename"] for r in prefix
                      if isinstance(r.get("duration"), (int, float))
                      and not isinstance(r.get("duration"), bool)
                      and r["duration"] > 20.0)
        if over:
            fail(f"{lang}: selected row(s) with manifest duration > 20.0 s: {over}")
        per_lang[lang] = {
            "source_rows_raw": raw_by_lang.get(lang, 0),
            "source_rows_deduped": len(ordered),
            "source_self_prompt_exempt": self_exempt,
            "source_non_self_prompt": len(ordered) - self_exempt,
            "source_speakers": len(groups),
            "source_singleton_non_self_rows": source_singletons,
            "target_effective": tgt,
            "pool_rows_prefix": chosen_k,
            "simulated_effective": len(kept_fns),
            "dropped_in_pool": len(dropped_in_pool),
            "dropped_in_pool_filenames": dropped_in_pool,
            "max_manifest_duration_s": max(durs) if durs else None,
        }
        selected.extend(prefix)

    # 4. Final whole-pool trainer-chain simulation (cap must be a no-op).
    if len(selected) > int(cfg["max_replay_rows"]):
        fail(f"pool rows {len(selected)} exceed trainer cap "
             f"{cfg['max_replay_rows']}: predicted config would truncate")
    kept_all, dropped_all, final_stages = trainer_chain(
        selected, replay_langs, int(cfg["max_replay_rows"]), replay_seed)
    eff_by_lang_all = dict(sorted(collections.Counter(
        str(r["language"]) for r in kept_all).items()))
    if eff_by_lang_all != dict(sorted(targets.items())):
        fail(f"whole-pool simulation {eff_by_lang_all} != targets {targets}")
    if len({r['filename'] for r in selected}) != len(selected):
        fail("duplicate filenames in selected pool")

    selected_sorted = sorted(selected, key=fn_sha)
    out_text = "\n".join(json.dumps(r, ensure_ascii=False)
                         for r in selected_sorted) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8")
    out_sha = sha256_bytes(out_text.encode("utf-8"))

    receipt = {
        "schema": "upb-trim17p-replay/1",
        "method": (
            "per-language smallest sha256(filename) prefix of the deduped "
            "trimmed step-3 source whose simulated assign_independent_prompts "
            "effective count (replay seed 13 = train seed 11 + 2) equals the "
            "17% effective target; prefix extension adds same-speaker rows "
            "that rescue singleton primaries; output sorted by "
            "sha256(filename)"),
        "trainer_rule": {
            "admission": "upbn/acquire3.py:513-524 (language filter, then "
                         "--max-replay-rows 3000 cap sorted by "
                         "sha256(filename); cap is a no-op at 2825 deduped "
                         "rows for validation and at the new pool size)",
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
                             "field checked <=20.0 instead; actual durations "
                             "audited separately)",
        },
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "simulation_validation": validation,
        "source": {"path": str(source_path), "sha256": source_sha,
                   "rows_raw": source_load["raw_rows"],
                   "rows_after_dedup": len(source_rows),
                   "load": source_load,
                   "pool_by_language_deduped": {
                       lg: per_lang[lg]["source_rows_deduped"]
                       for lg in sorted(per_lang)},
                   "effective_by_language_step3trim2": expected_eff},
        "targets_effective": dict(sorted(targets.items())),
        "output": {"basename": out_path.name, "sha256": out_sha,
                   "pool_rows": len(selected_sorted),
                   "effective_rows_simulated": len(kept_all),
                   "dropped_in_pool_simulated": len(dropped_all),
                   "pool_by_language": {lg: per_lang[lg]["pool_rows_prefix"]
                                        for lg in sorted(per_lang)},
                   "effective_by_language": eff_by_lang_all,
                   "final_chain_stages": final_stages},
        "per_language": per_lang,
        "totals": {
            "target_effective": sum(targets.values()),
            "pool_rows": len(selected_sorted),
            "simulated_effective": len(kept_all),
            "simulated_dropped_in_pool": len(dropped_all),
            "source_rows_raw": source_load["raw_rows"],
            "source_rows_deduped": len(source_rows),
            "step3trim2_effective": EXPECTED_REPLAY_ROWS,
        },
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    print("counts pool", receipt["output"]["pool_by_language"],
          "total", len(selected_sorted))
    print("counts effective", eff_by_lang_all, "total", len(kept_all),
          "dropped_in_pool", len(dropped_all))
    print("sha256", out_sha)
    print("receipt", str(receipt_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
