#!/usr/bin/env python3
"""Replay exposure accounting for PROP17P / PROP10P / PROP25R / PROP10 / FULL pools.

Method (mirrors the validated PROP10P simulation in
reviews/20261218_prop10p/REPORT.md sections 1-2):
  - read_manifest dedup by filename (first occurrence);
  - assign_independent_prompts (seed 13 for train seed 11): keep a row iff
    (self_prompt and prompt_audio) or another pool row shares
    (language, speaker) with a different filename; otherwise dropped.
  - the --max-replay-rows cap (3000) is a no-op for deduped pools below it
    (asserted); the cache stage (actual duration > 20s) is NOT simulated --
    effective counts are validated against each arm's train config.json
    (replay_rows / replay_rows_by_language / dropped_prompt), which is the
    trainer's own count after all stages.
Effective seconds = sum of manifest `duration` over effective rows.
Draws = steps * replay_rows_per_step read from the arm config.
Mean repetitions per row = draws / effective_rows (expectation under
uniform sampling from the effective pool). Expected presented replay
seconds = mean_repetitions * effective_seconds (= draws * mean duration).

usage: exposure_accounting.py OUTDIR   (paths fixed below; dgx2)
"""
from __future__ import annotations
import collections, csv, json, sys
from pathlib import Path

POOLS = [
    ("PROP17P", "staging-prop17p/replay_prop17p.jsonl",
     "exp/nc1/SEQPROP17P-S11/train/config.json"),
    ("PROP10P", "staging-prop10p/replay_prop10p.jsonl",
     "exp/nc1/SEQPROP10P-S11/train/config.json"),
    ("PROP25R", "staging-prop25/replay_prop25.jsonl",
     "exp/nc1/SEQPROP25R-S11/train/config.json"),
    ("PROP10", "staging-prop10/replay_prop10.jsonl",
     "exp/nc1/SEQPROP10-S11/train/config.json"),
    ("FULL", "exp/s1/seqrep_replay/replay_mixed.jsonl",
     "nc1mirror/SEQDEREPLAY-S11/train/config.json"),
]


def dedup(rows):
    seen, out = set(), []
    for r in rows:
        if r["filename"] in seen:
            continue
        seen.add(r["filename"])
        out.append(r)
    return out


def effective_rows(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(str(r.get("language")), str(r.get("speaker")))].append(r["filename"])
    kept, dropped = [], []
    for r in rows:
        key = (str(r.get("language")), str(r.get("speaker")))
        mates = [f for f in groups[key] if f != r["filename"]]
        if r.get("self_prompt") and r.get("prompt_audio"):
            kept.append(r)
        elif mates:
            kept.append(r)
        else:
            dropped.append(r)
    return kept, dropped


def main(argv):
    home = Path.home()
    outdir = Path(argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    summary, rows_csv, bylang_csv = [], [], []
    for name, manifest_rel, config_rel in POOLS:
        mpath = home / "upb-runtime" / manifest_rel if not manifest_rel.startswith("nc1mirror") else Path(argv[2]) / manifest_rel.split("/", 1)[1]
        cpath = home / "upb-runtime" / config_rel if not config_rel.startswith("nc1mirror") else Path(argv[2]) / config_rel
        # FULL config lives in the mirror copy; manifest is native on dgx2.
        if name == "FULL":
            mpath = home / "upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl"
            cpath = Path(argv[2]) / "SEQDEREPLAY-S11/train/config.json"
        else:
            mpath = home / "upb-runtime" / manifest_rel
            cpath = home / "upb-runtime" / config_rel
        raw = [json.loads(x) for x in mpath.read_text(encoding="utf-8").splitlines() if x.strip()]
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        dd = dedup(raw)
        assert len(dd) <= cfg.get("max_replay_rows", 3000), f"{name}: deduped pool exceeds cap"
        kept, dropped = effective_rows(dd)
        steps = cfg["steps"]; per_step = cfg["replay_rows_per_step"]
        draws = steps * per_step
        eff_s = sum(float(r["duration"]) for r in kept)
        pool_s = sum(float(r["duration"]) for r in dd)
        entry = {
            "pool": name, "manifest": str(manifest_rel), "manifest_rows_raw": len(raw),
            "manifest_rows_deduped": len(dd), "pool_seconds_deduped": round(pool_s, 3),
            "effective_rows_simulated": len(kept),
            "effective_seconds_simulated": round(eff_s, 3),
            "dropped_prompt_simulated": len(dropped),
            "config_replay_rows": cfg.get("replay_rows"),
            "config_dropped_prompt_total": sum(cfg.get("dropped_prompt") or []),
            "config_dropped_prompt": cfg.get("dropped_prompt"),
            "steps": steps, "replay_rows_per_step": per_step, "draws": draws,
            "mean_repetitions_per_row": draws / len(kept) if kept else None,
            "mean_duration_s": (eff_s / len(kept)) if kept else None,
            "expected_presented_seconds": draws * (eff_s / len(kept)) if kept else None,
            "effective_match_config": len(kept) == cfg.get("replay_rows"),
            "per_language": {},
        }
        by_lang_cfg = cfg.get("replay_rows_by_language") or {}
        for lang in sorted({str(r.get("language")) for r in kept} | set(by_lang_cfg)):
            k = [r for r in kept if str(r.get("language")) == lang]
            dsql = [r for r in dropped if str(r.get("language")) == lang]
            ps = sum(float(r["duration"]) for r in dd if str(r.get("language")) == lang)
            es = sum(float(r["duration"]) for r in k)
            entry["per_language"][lang] = {
                "effective_rows_simulated": len(k), "config_rows": by_lang_cfg.get(lang),
                "dropped_simulated": len(dsql), "pool_seconds": round(ps, 3),
                "effective_seconds": round(es, 3),
                "effective_speakers": len({str(r.get("speaker")) for r in k}),
            }
            bylang_csv.append({"pool": name, "language": lang, **entry["per_language"][lang]})
        assert entry["effective_match_config"], f"{name}: simulated {len(kept)} != config {cfg.get('replay_rows')}"
        rows_csv.append({k: v for k, v in entry.items() if k != "per_language"})
        summary.append(entry)
        print(f"{name}: raw={len(raw)} dedup={len(dd)} eff={len(kept)} (cfg {cfg.get('replay_rows')}) "
              f"drop_sim={len(dropped)} cfg_drop={entry['config_dropped_prompt_total']} "
              f"eff_s={eff_s:.1f} draws={draws} reps/row={entry['mean_repetitions_per_row']:.3f}")
    (outdir / "exposure.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(outdir / "exposure_accounting.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys())); w.writeheader(); w.writerows(rows_csv)
    with open(outdir / "exposure_by_language.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bylang_csv[0].keys())); w.writeheader(); w.writerows(bylang_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
