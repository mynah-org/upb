#!/usr/bin/env python3
"""Part 1B-prep — Independent Rollout Selector for On-Policy Phonetic Distillation.

Consumes `results.json` from `run_contrastive_cfg_oracle.py` (train split ONLY!) and
constructs verified training manifests for:
  1. `selected_pairs.jsonl`: high-confidence `(chosen, rejected)` pairs passing strict
     EOS, duration-ratio, outer-carrier preservation, and acoustic cue margin gates.
  2. `random_control_pairs.jsonl`: matched-count pairs selecting RANDOM non-capped
     rollouts (proving Part 1B gains come from phonetic selection, not self-distillation).

Strictly excludes `split == "heldout"` rows so held-out carriers are never touched.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle-results", type=Path, required=True, help="results.json from run_contrastive_cfg_oracle.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--contrasts", default="es_rhotic,cs_r_caron,it_gemination")
    ap.add_argument("--min-outer-cos", type=float, default=0.88, help="minimum outer-carrier log-mel cosine preservation")
    ap.add_argument("--max-dur-ratio", type=float, default=1.35, help="reject candidates whose duration drifts >35%")
    ap.add_argument("--min-dur-ratio", type=float, default=0.70)
    ap.add_argument("--min-cue-margin", type=float, default=0.05, help="chosen.score - rejected.score threshold")
    ap.add_argument("--seed", type=int, default=20261201)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    data = json.loads(args.oracle_results.read_text(encoding="utf-8"))
    oracle_dir = args.oracle_results.parent
    allowed_contrasts = {x.strip() for x in args.contrasts.split(",") if x.strip()}

    records = [
        r for r in data["records"]
        if r["split"] == "train" and r["contrast"] in allowed_contrasts and r.get("latent_file")
    ]
    if not records:
        raise RuntimeError("no train-split records with saved latents found in oracle results")

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["voice"], r["case_id"])].append(r)

    rng = random.Random(args.seed)
    selected_pairs: list[dict] = []
    random_pairs: list[dict] = []
    audit = {
        "groups_total": len(groups),
        "candidates_total": 0,
        "rejected_capped": 0,
        "rejected_duration": 0,
        "rejected_preservation": 0,
        "groups_with_valid_pair": 0,
    }

    for (voice, case_id), recs in sorted(groups.items()):
        base_pos = [r for r in recs if r["arm"] == "base_pos" and not r["hit_max_frames"]]
        if not base_pos:
            continue
        median_base_dur = sorted(r["duration"]["total_s"] for r in base_pos)[len(base_pos) // 2]

        # Candidate pool for winners: positive-target arms (base_pos, ccfg with gamma > 0, relabel)
        pos_cands = [
            r for r in recs
            if r["control_mode"] == "none" and (r["arm"] == "base_pos" or r["arm"] == "relabel" or r["gamma"] > 0.0)
        ]
        # Candidate pool for losers: base_pos (low score), base_neg, or negative-gamma reversal
        neg_cands = [
            r for r in recs
            if r["control_mode"] == "none" and (r["arm"] in ("base_pos", "base_neg") or r["gamma"] < 0.0)
        ]

        valid_pos = []
        for r in pos_cands:
            audit["candidates_total"] += 1
            if r["hit_max_frames"] or r["frames"] < 3:
                audit["rejected_capped"] += 1
                continue
            ratio = r["duration"]["total_s"] / max(median_base_dur, 0.1)
            if not (args.min_dur_ratio <= ratio <= args.max_dur_ratio):
                audit["rejected_duration"] += 1
                continue
            if r["preservation"]["outer_mel_cos"] < args.min_outer_cos:
                audit["rejected_preservation"] += 1
                continue
            valid_pos.append(r)

        valid_neg = [r for r in neg_cands if not r["hit_max_frames"] and r["frames"] >= 3]
        if not valid_pos or not valid_neg:
            continue

        valid_pos.sort(key=lambda r: r["cue"]["score"], reverse=True)
        valid_neg.sort(key=lambda r: r["cue"]["score"])
        win = valid_pos[0]
        lose = next((r for r in valid_neg if r["latent_file"] != win["latent_file"]), None)
        if lose is None:
            continue
        margin = float(win["cue"]["score"]) - float(lose["cue"]["score"])
        if margin < args.min_cue_margin:
            continue

        audit["groups_with_valid_pair"] += 1
        selected_pairs.append(
            {
                "voice": voice,
                "case_id": case_id,
                "contrast": win["contrast"],
                "language": win["language"],
                "win_arm": win["arm"],
                "lose_arm": lose["arm"],
                "win_score": float(win["cue"]["score"]),
                "lose_score": float(lose["cue"]["score"]),
                "cue_margin": margin,
                "win_outer_cos": float(win["preservation"]["outer_mel_cos"]),
                "win_latent_pt": str((oracle_dir / win["latent_file"]).resolve()),
                "lose_latent_pt": str((oracle_dir / lose["latent_file"]).resolve()),
            }
        )

        # Matched random-rollout control from the exact same valid candidate pool
        rand_win = rng.choice(valid_pos)
        rand_lose = rng.choice([r for r in valid_neg if r["latent_file"] != rand_win["latent_file"]] or valid_neg)
        random_pairs.append(
            {
                "voice": voice,
                "case_id": case_id,
                "contrast": rand_win["contrast"],
                "language": rand_win["language"],
                "win_arm": rand_win["arm"],
                "lose_arm": rand_lose["arm"],
                "win_score": float(rand_win["cue"]["score"]),
                "lose_score": float(rand_lose["cue"]["score"]),
                "cue_margin": float(rand_win["cue"]["score"]) - float(rand_lose["cue"]["score"]),
                "win_outer_cos": float(rand_win["preservation"]["outer_mel_cos"]),
                "win_latent_pt": str((oracle_dir / rand_win["latent_file"]).resolve()),
                "lose_latent_pt": str((oracle_dir / rand_lose["latent_file"]).resolve()),
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selected_pairs.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in selected_pairs), encoding="utf-8"
    )
    (args.out / "random_control_pairs.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in random_pairs), encoding="utf-8"
    )
    summary = {
        "status": "COMPLETE",
        "oracle_results": str(args.oracle_results.resolve()),
        "selected_pairs": len(selected_pairs),
        "random_control_pairs": len(random_pairs),
        "audit": audit,
    }
    (args.out / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
