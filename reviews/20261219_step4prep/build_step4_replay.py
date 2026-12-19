#!/usr/bin/env python3
"""Build the step-4 full trimmed replay pool PV+DE+ES+PT (CPU-only, stdlib).

Manifest UNION of already-trimmed rows (no re-trimming):
  - staging-trim3/replay_dees_trim.jsonl (3065 raw rows; PV7+de+es, trimmed)
  - staging-trim4/pt_dose/R1.jsonl       (196 rows; pt, trimmed)
Dedup by filename, first occurrence, dees rows first (task specification).
Output rows are the original source JSON objects re-dumped with
json.dumps(..., ensure_ascii=False), sorted globally by sha256(filename),
one per line plus trailing newline (prior builders' convention).

Trainer admission chain simulated exactly (generalises
reviews/20261218_trim17prep/build_trim17p.py, which generalises
reviews/20261218_prop10p/build_prop10p.py):
  read_manifest dedup by filename, first occurrence
  (train_cpe_distill.py:100-117)
  -> language filter to --replay-languages (upbn/train.py:111-112 filtered)
  -> --max-replay-rows cap: sorted by sha256(filename)[:cap]
     (upbn/acquire3.py:509,523-524)
  -> assign_independent_prompts(rows, rows, seed+2)
     (upbn/acquire3.py:531 -> train_cpe_distill.py:120-138; self-prompt rows
     exempt, others kept iff a same-(language,speaker) mate with a
     different filename is in the pool).

Fail-closed validation FIRST: the same chain on the trimmed dees source
must reproduce the SEQSTEP3TRIM2-S11 trainer config exactly (read from
--validate-config: replay_rows 2824, dropped_prompt[2] 1,
replay_rows_by_language {cs340 de484 en327 es241 hi284 it373 sw360 xh70
yo345}; cap 3000 a no-op at 2825 deduped rows). Any mismatch exits
non-zero before any pool is written.

For the union pool the receipt records BOTH chain readings:
  - uncapped: prompt assignment on the full deduped union;
  - cap3000: the STEP3TRIM2 entry's --max-replay-rows 3000 applied
    (the union exceeds 3000 rows, so if the step-4 entry keeps cap 3000
    the trainer truncates by sha256(filename) BEFORE prompt assignment;
    the coordinator's step-4 prereg decides the entry cap).
Kept/dropped prompt counts are seed-invariant (the seed only picks WHICH
mate); a seed-25 (= train seed 23 + 2) uncapped recount is recorded.

Not simulated: cache_audio_rows actual-duration >20s drop
(train_cpe_distill.py:162-179). Manifest durations are recorded per
language; actual sf.info durations are audited separately
(audit_step4_replay.py).

Receipt is deterministic (no timestamps, output recorded by basename),
so two builds are byte-identical.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
from pathlib import Path

EXPECTED_DEES_SHA256 = "b745ae4ed6b7ebb653f7a4ac83975e8993350db413d28fe553b46f7e160cbd2a"
EXPECTED_RAW_ROWS = 3065
EXPECTED_REPLAY_ROWS = 2824
EXPECTED_DROPPED_PROMPT_REPLAY = 1
EXPECTED_TRAIN_SEED = 11
EXPECTED_MAX_REPLAY_ROWS = 3000
# PV7 + de + es + pt
STEP4_LANGS = {"cs", "de", "en", "es", "hi", "it", "pt", "sw", "xh", "yo"}
REQUIRED_PRESENT = {"de", "es", "pt"}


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


def load_rows(path: Path):
    """All rows in file order (blank lines counted, no dedup)."""
    rows, blanks = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            blanks += 1
            continue
        r = json.loads(line)
        if not r.get("filename"):
            fail(f"{path}: row without filename")
        rows.append(r)
    return rows, blanks


def dedup_first(rows):
    seen, out, dups = set(), [], []
    for r in rows:
        if r["filename"] in seen:
            dups.append(r["filename"])
            continue
        seen.add(r["filename"])
        out.append(r)
    return out, dups


def simulate_assign(rows: list[dict], seed: int):
    """Exact mirror of assign_independent_prompts(rows, rows, seed)."""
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
    stages["cap_truncated_rows"] = len(filtered) - len(capped)
    kept, dropped = simulate_assign(capped, seed)
    return kept, dropped, stages


def lang_counts(rows):
    return dict(sorted(collections.Counter(str(r["language"]) for r in rows).items()))


def lang_table(rows):
    by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_lang[str(r["language"])].append(r)
    out = {}
    for lang in sorted(by_lang):
        lr = by_lang[lang]
        groups = collections.Counter(str(r["speaker"]) for r in lr)
        self_ex = [r for r in lr if r.get("self_prompt") and r.get("prompt_audio")]
        singletons = sorted(
            r["filename"] for r in lr
            if not (r.get("self_prompt") and r.get("prompt_audio"))
            and groups[str(r["speaker"])] == 1)
        durs = [r["duration"] for r in lr
                if isinstance(r.get("duration"), (int, float))
                and not isinstance(r.get("duration"), bool)]
        over20 = sorted(r["filename"] for r in lr
                        if isinstance(r.get("duration"), (int, float))
                        and not isinstance(r.get("duration"), bool)
                        and r["duration"] > 20.0)
        out[lang] = {
            "pool_rows": len(lr),
            "speakers": len(groups),
            "self_prompt_exempt_rows": len(self_ex),
            "non_self_rows": len(lr) - len(self_ex),
            "singleton_non_self_rows": len(singletons),
            "singleton_non_self_filenames": singletons,
            "max_manifest_duration_s": max(durs) if durs else None,
            "manifest_duration_gt_20_rows": len(over20),
            "manifest_duration_gt_20_filenames": over20,
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="step-4 PV+DE+ES+PT trimmed replay union builder")
    ap.add_argument("--dees", required=True, help="staging-trim3/replay_dees_trim.jsonl")
    ap.add_argument("--pt", required=True, help="staging-trim4/pt_dose/R1.jsonl")
    ap.add_argument("--validate-config", required=True,
                    help="SEQSTEP3TRIM2-S11 train/config.json to reproduce")
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--receipt", required=True, help="receipt JSON path")
    ap.add_argument("--cap", type=int, default=3000,
                    help="--max-replay-rows of the validation entry (default 3000)")
    args = ap.parse_args(argv)

    dees_path, pt_path = Path(args.dees), Path(args.pt)
    config_path = Path(args.validate_config)
    out_path, receipt_path = Path(args.out), Path(args.receipt)

    # 1. Fail-closed simulation validation against STEP3TRIM2 config.
    dees_sha = sha256_file(dees_path)
    if dees_sha != EXPECTED_DEES_SHA256:
        fail(f"dees source sha256 {dees_sha} != {EXPECTED_DEES_SHA256}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("seed") != EXPECTED_TRAIN_SEED:
        fail(f"validate-config seed {cfg.get('seed')} != {EXPECTED_TRAIN_SEED}")
    if cfg.get("max_replay_rows") != args.cap:
        fail(f"validate-config max_replay_rows {cfg.get('max_replay_rows')} != {args.cap}")
    if cfg.get("replay_stratified"):
        fail("validate-config replay_stratified=true: cap chain not modelled")
    recorded = (cfg.get("manifests_sha256") or {}).get(cfg.get("replay_manifest", ""))
    if recorded != dees_sha:
        fail(f"config manifests_sha256 for replay manifest {recorded!r} != source sha {dees_sha}")
    replay_langs9 = {x.strip() for x in str(cfg["replay_languages"]).split(",") if x.strip()}
    replay_seed = int(cfg["seed"]) + 2

    dees_raw, dees_blanks = load_rows(dees_path)
    if len(dees_raw) != EXPECTED_RAW_ROWS:
        fail(f"dees raw rows {len(dees_raw)} != {EXPECTED_RAW_ROWS}")
    dees_deduped, dees_dups = dedup_first(dees_raw)
    kept_v, dropped_v, stages_v = trainer_chain(dees_deduped, replay_langs9, args.cap, replay_seed)
    eff_v = lang_counts(kept_v)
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
        "chain_stages": stages_v,
        "simulated_effective_total": len(kept_v),
        "simulated_dropped_prompt_replay": len(dropped_v),
        "simulated_effective_by_language": eff_v,
    }
    if cfg["replay_rows"] != EXPECTED_REPLAY_ROWS:
        fail(f"validate-config replay_rows {cfg['replay_rows']} != {EXPECTED_REPLAY_ROWS}")
    if list(cfg["dropped_prompt"])[2] != EXPECTED_DROPPED_PROMPT_REPLAY:
        fail(f"validate-config dropped_prompt[2] {cfg['dropped_prompt'][2]} != {EXPECTED_DROPPED_PROMPT_REPLAY}")
    if not (len(kept_v) == EXPECTED_REPLAY_ROWS
            and len(dropped_v) == EXPECTED_DROPPED_PROMPT_REPLAY
            and eff_v == expected_eff):
        fail(f"simulation does not reproduce STEP3TRIM2 config: {json.dumps(validation, sort_keys=True)}")
    if stages_v.get("cap_applied"):
        fail(f"validation chain cap applied unexpectedly: {stages_v}")
    validation["match"] = True
    print("validation STEP3TRIM2 reproduced: effective", len(kept_v),
          "dropped_prompt[2]", len(dropped_v), eff_v)

    # 2. Union dedup (dees first, first occurrence).
    pt_raw, pt_blanks = load_rows(pt_path)
    pt_sha = sha256_file(pt_path)
    union_rows, union_dups = dedup_first(dees_raw + pt_raw)
    dees_fn = {r["filename"] for r in dees_raw}
    cross_dups = [fn for fn in union_dups if fn in {r["filename"] for r in pt_raw} and fn in dees_fn]
    pt_only_dups = [fn for fn in union_dups if fn not in dees_fn]
    by_lang_pool = lang_counts(union_rows)
    if set(by_lang_pool) != STEP4_LANGS:
        fail(f"union languages {sorted(by_lang_pool)} != expected {sorted(STEP4_LANGS)}")
    missing_present = sorted(REQUIRED_PRESENT - set(by_lang_pool))
    if missing_present:
        fail(f"required languages absent from union pool: {missing_present}")
    for r in union_rows:
        for k in ("filename", "language", "speaker", "audio"):
            if k not in r or r[k] in (None, ""):
                fail(f"union row lacks {k}: {str(r)[:160]!r}")

    # 3. Audio existence (audio always; prompt_audio when truthy).
    missing_audio, missing_prompt = [], []
    for r in union_rows:
        if not os.path.exists(r["audio"]):
            missing_audio.append(r["filename"])
        pa = r.get("prompt_audio")
        if pa and not os.path.exists(pa):
            missing_prompt.append(r["filename"])
    if missing_audio:
        fail(f"{len(missing_audio)} union audio files missing (e.g. {missing_audio[:5]})")
    print("audio existence ok:", len(union_rows), "audio;",
          "prompt_audio missing:", len(missing_prompt))

    # 4. Simulations of the union pool.
    table = lang_table(union_rows)
    kept_u, dropped_u = simulate_assign(union_rows, replay_seed)
    kept_c, dropped_c, stages_c = trainer_chain(union_rows, STEP4_LANGS, args.cap, replay_seed)
    kept_u25, dropped_u25 = simulate_assign(union_rows, replay_seed + 12)  # train seed 23 + 2
    kept_c25, dropped_c25 = simulate_assign(sorted(union_rows, key=fn_sha)[:args.cap], replay_seed + 12)
    sim_uncapped = {
        "seed": replay_seed,
        "pool_rows": len(union_rows),
        "effective_total": len(kept_u),
        "dropped_prompt_total": len(dropped_u),
        "effective_by_language": lang_counts(kept_u),
        "dropped_by_language": lang_counts(dropped_u),
        "dropped_filenames_by_language": {
            lg: sorted(r["filename"] for r in dropped_u if str(r["language"]) == lg)
            for lg in sorted({str(r["language"]) for r in dropped_u})},
        "margin": "language filter 10 langs (all rows pass); no cap applied",
    }
    sim_capped = {
        "seed": replay_seed,
        "cap": args.cap,
        "chain_stages": stages_c,
        "effective_total": len(kept_c),
        "dropped_prompt_total": len(dropped_c),
        "effective_by_language": lang_counts(kept_c),
        "dropped_by_language": lang_counts(dropped_c),
        "dropped_filenames_by_language": {
            lg: sorted(r["filename"] for r in dropped_c if str(r["language"]) == lg)
            for lg in sorted({str(r["language"]) for r in dropped_c})},
        "margin": "STEP3TRIM2 entry cap 3000 applied before prompt assignment; "
                  "the step-4 entry cap is the coordinator prereg's decision",
    }
    seed_check = {
        "uncapped_effective_seed13": len(kept_u),
        "uncapped_effective_seed25": len(kept_u25),
        "cap3000_effective_seed13": len(kept_c),
        "cap3000_effective_seed25": len(kept_c25),
        "note": "kept/dropped counts are seed-invariant (seed selects the mate, "
                "not survival); recorded as a demonstrated check",
    }

    # 5. Deterministic output sorted by sha256(filename).
    selected_sorted = sorted(union_rows, key=fn_sha)
    if len({r["filename"] for r in selected_sorted}) != len(selected_sorted):
        fail("duplicate filenames in union pool")
    out_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in selected_sorted) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8")
    out_sha = sha256_bytes(out_text.encode("utf-8"))

    receipt = {
        "schema": "upb-step4-replay-union/1",
        "method": (
            "manifest union of already-trimmed rows (no re-trimming): "
            "staging-trim3/replay_dees_trim.jsonl then staging-trim4/pt_dose/R1.jsonl, "
            "dedup by filename first occurrence (dees first); output original source "
            "JSON objects sorted by sha256(filename)"),
        "trainer_rule": {
            "admission": "upbn/acquire3.py:513-524 (language filter, then "
                         "--max-replay-rows cap sorted by sha256(filename))",
            "prompt_assignment": "upbn/acquire3.py:531 -> "
                                 "runtime/cpe/bin/train_cpe_distill.py:120-138",
            "self_prompt_exempt": "self_prompt and prompt_audio truthy -> kept "
                                  "unconditionally (train_cpe_distill.py:126)",
            "mate_rule": "non-self row kept iff another in-pool row shares "
                         "(language, speaker) with different filename "
                         "(train_cpe_distill.py:129-137)",
            "dedup": "read_manifest first-occurrence filename dedup "
                     "(train_cpe_distill.py:100-117); builder dedups across the "
                     "two sources dees-first so trainer dedup is a no-op on the output",
            "not_simulated": "cache_audio_rows actual-duration >20s drop "
                             "(train_cpe_distill.py:162-179; manifest durations "
                             "recorded; actual sf.info durations audited separately)",
        },
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "simulation_validation": validation,
        "sources": {
            "dees": {"path": str(dees_path), "sha256": dees_sha,
                     "raw_rows": len(dees_raw), "blank_lines": dees_blanks,
                     "rows_after_dedup_within_source": len(dees_deduped),
                     "duplicate_filenames_dropped_within_source": len(dees_dups),
                     "by_language_raw": lang_counts(dees_raw)},
            "pt": {"path": str(pt_path), "sha256": pt_sha,
                   "raw_rows": len(pt_raw), "blank_lines": pt_blanks,
                   "by_language_raw": lang_counts(pt_raw)},
        },
        "union": {
            "raw_rows_dees_plus_pt": len(dees_raw) + len(pt_raw),
            "rows_after_cross_dedup": len(union_rows),
            "duplicate_filenames_dropped_total": len(union_dups),
            "cross_source_duplicates_pt_shadowed_by_dees": cross_dups,
            "within_pt_duplicates": pt_only_dups,
            "pool_by_language": by_lang_pool,
            "audio_files_missing": missing_audio,
            "prompt_audio_files_missing_for_rows": missing_prompt,
            "per_language": table,
        },
        "simulations": {
            "uncapped_seed13": sim_uncapped,
            "cap3000_seed13": sim_capped,
            "seed_sensitivity": seed_check,
        },
        "output": {"basename": out_path.name, "sha256": out_sha,
                   "pool_rows": len(selected_sorted),
                   "pool_by_language": by_lang_pool},
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    print("counts pool", by_lang_pool, "total", len(selected_sorted))
    print("uncapped effective", sim_uncapped["effective_total"],
          "dropped", sim_uncapped["dropped_prompt_total"],
          sim_uncapped["effective_by_language"])
    print("cap3000 effective", sim_capped["effective_total"],
          "dropped", sim_capped["dropped_prompt_total"],
          "stages", stages_c)
    print("sha256", out_sha)
    print("receipt", str(receipt_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
